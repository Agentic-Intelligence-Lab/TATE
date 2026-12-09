from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .errors import ConfigError


@dataclass(frozen=True)
class RtcConfig:
    enabled: bool = False
    mode: str = "inference_guidance"
    delay_steps: int = 5
    transition_steps: int = 8
    transition_type: str = "exponential"
    transition_decay: float = 0.5
    guidance_scale: float = 0.5
    guidance_schedule: str = "noisy_to_clean_linear"
    max_grad_norm: float = 1.0
    log_diagnostics: bool = True
    horizon: int = 50

    def validate(self) -> None:
        if self.horizon != 50:
            raise ConfigError("RTC model horizon is fixed at 50")
        if not 0 <= self.delay_steps <= self.horizon:
            raise ConfigError("RTC delay_steps must be in [0, 50]")
        if self.transition_steps < 0:
            raise ConfigError("RTC transition_steps cannot be negative")
        if self.mode != "inference_guidance":
            raise ConfigError("RTC mode must be inference_guidance")
        if self.transition_type != "exponential":
            raise ConfigError("RTC transition_type must be exponential")
        if self.guidance_schedule != "noisy_to_clean_linear":
            raise ConfigError("RTC guidance_schedule must be noisy_to_clean_linear")
        for label, value in (
            ("transition_decay", self.transition_decay),
            ("guidance_scale", self.guidance_scale),
            ("max_grad_norm", self.max_grad_norm),
        ):
            if not math.isfinite(value) or value < 0:
                raise ConfigError(f"RTC {label} must be finite and non-negative")


def build_rtc_weights(config: RtcConfig, valid_length: int) -> tuple[float, ...]:
    """Return a fixed-H mask with a frozen prefix and normalized exponential tail."""

    config.validate()
    if not 0 <= valid_length <= config.horizon:
        raise ConfigError("prev_action_valid_length must be in [0, 50]")
    weights = [0.0] * config.horizon
    prefix_end = min(config.delay_steps, valid_length)
    for index in range(prefix_end):
        weights[index] = 1.0

    available = max(0, valid_length - config.delay_steps)
    transition_length = min(config.transition_steps, available)
    if transition_length:
        if transition_length == 1:
            transition = [1.0]
        elif config.transition_decay == 0:
            transition = [
                1.0 - offset / (transition_length - 1)
                for offset in range(transition_length)
            ]
        else:
            floor = math.exp(-config.transition_decay * (transition_length - 1))
            denominator = 1.0 - floor
            transition = [
                (math.exp(-config.transition_decay * offset) - floor) / denominator
                for offset in range(transition_length)
            ]
        for offset, weight in enumerate(transition):
            weights[config.delay_steps + offset] = weight
    return tuple(weights)


def pad_prev_actions(
    actions: Sequence[Sequence[float]], *, horizon: int = 50, action_dim: int = 14
) -> tuple[tuple[tuple[float, ...], ...], int]:
    if horizon != 50:
        raise ConfigError("RTC model horizon is fixed at 50")
    if action_dim <= 0:
        raise ConfigError("action_dim must be positive")
    if len(actions) > horizon:
        raise ConfigError("prev_action cannot exceed the model horizon")
    padded: list[tuple[float, ...]] = []
    for index, action in enumerate(actions):
        if len(action) != action_dim:
            raise ConfigError(
                f"prev_action[{index}] has dimension {len(action)}, expected {action_dim}"
            )
        values = tuple(float(value) for value in action)
        if not all(math.isfinite(value) for value in values):
            raise ConfigError(f"prev_action[{index}] contains NaN or Inf")
        padded.append(values)
    valid_length = len(padded)
    zero = (0.0,) * action_dim
    padded.extend(zero for _ in range(horizon - valid_length))
    return tuple(padded), valid_length


@dataclass(frozen=True)
class GenerationRequest:
    request_id: int
    source_generation: int
    sent_count_at_request: int


class GenerationTracker:
    """Measure effective_d from actual sends and generation takeover boundaries."""

    def __init__(self) -> None:
        self._generation = 0
        self._sent_count = 0
        self._request_id = 0
        self._pending: GenerationRequest | None = None

    @property
    def generation(self) -> int:
        return self._generation

    def record_send(self) -> None:
        self._sent_count += 1

    def begin_request(self) -> GenerationRequest:
        if self._pending is not None:
            raise ConfigError("an inference request is already pending")
        self._request_id += 1
        self._pending = GenerationRequest(
            request_id=self._request_id,
            source_generation=self._generation,
            sent_count_at_request=self._sent_count,
        )
        return self._pending

    def takeover(self, request: GenerationRequest) -> int:
        if self._pending != request:
            raise ConfigError("response does not match the pending generation request")
        if request.source_generation != self._generation:
            raise ConfigError("source generation changed before response takeover")
        effective_d = self._sent_count - request.sent_count_at_request
        if effective_d < 0:
            raise ConfigError("action send counter moved backwards")
        self._generation += 1
        self._pending = None
        return effective_d

    def invalidate(self) -> None:
        self._pending = None
