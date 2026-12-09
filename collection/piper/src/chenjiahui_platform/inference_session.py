from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from .errors import PlatformError


class InferenceStateError(PlatformError):
    """An inference-session transition is unsafe in the current state."""


class SessionOperation(str, Enum):
    IDLE = "idle"
    LOADING = "loading"
    RESTORING = "restoring"
    STARTING = "starting"
    STOPPING = "stopping"
    FINALIZING = "finalizing"
    REVIEWING = "reviewing"
    COMMITTING = "committing"
    UNLOADING = "unloading"
    SHUTTING_DOWN = "shutting_down"


class ServerState(str, Enum):
    UNLOADED = "unloaded"
    READY = "ready"
    UNKNOWN = "unknown"


class ClientState(str, Enum):
    STOPPED = "stopped"
    RUNNING = "running"
    UNKNOWN = "unknown"


class FaultState(str, Enum):
    NONE = "none"
    LATCHED = "fault_latched"


class TakeoverState(str, Enum):
    IDLE = "idle"
    POLICY = "policy"
    REQUESTED = "takeover_requested"
    PAUSED = "policy_paused"
    ALIGNING = "aligning"
    WAITING_HUMAN = "waiting_human_motion"
    RECORDING = "human_recording"
    FINISH_REQUESTED = "finish_requested"


class LoadDisposition(str, Enum):
    STARTED = "started"
    REUSED = "reused"


@dataclass(frozen=True)
class InferenceSelection:
    project_id: str
    asset_identity: str
    merge_strategy: str
    selection_contract_sha256: str
    runtime_prompts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        from .prompt_overrides import validate
        object.__setattr__(self, "runtime_prompts", validate(self.runtime_prompts))
        if not self.project_id:
            raise InferenceStateError("project_id cannot be empty")
        if not self.asset_identity:
            raise InferenceStateError("asset_identity cannot be empty")
        if self.merge_strategy not in {"legacy", "rtc", "rtc_prefix"}:
            raise InferenceStateError(
                f"unsupported merge strategy: {self.merge_strategy}"
            )
        if (
            len(self.selection_contract_sha256) != 64
            or any(
                char not in "0123456789abcdef"
                for char in self.selection_contract_sha256
            )
        ):
            raise InferenceStateError(
                "selection_contract_sha256 must be a lowercase SHA-256 digest"
            )

    @property
    def display_identity(self) -> str:
        return (
            f"{self.project_id} / {self.asset_identity} / "
            f"{self.merge_strategy.upper()}"
        )


@dataclass(frozen=True)
class InferenceCapabilities:
    """Reviewed capabilities for one exact project/checkpoint/mode selection."""

    checkpoint_ready: bool
    full_hash_gate_ready: bool
    project_enabled: bool
    asset_execution_ready: bool
    contract_ready: bool
    task_prompt_ready: bool
    project_mode_ready: bool
    runtime_adapter_ready: bool
    runtime_binding_ready: bool
    start_pose_ready: bool
    active_control_ready: bool
    policy_ready: bool
    global_lock_ready: bool
    rollout_review_ready: bool
    dagger_ready: bool
    rtc_guidance_ready: bool
    real_launch_ready: bool
    model_load_ready: bool = False
    model_load_blockers: tuple[str, ...] = ()
    model_server_adapter_ready: bool = False
    blockers: tuple[str, ...] = ()

    @classmethod
    def from_preview(cls, preview: dict[str, Any]) -> InferenceCapabilities:
        raw = preview.get("capabilities")
        if not isinstance(raw, dict):
            raw = {}
        strategy = preview.get("merge_strategy")
        return cls(
            checkpoint_ready=bool(preview.get("mock_ready")),
            full_hash_gate_ready=bool(raw.get("full_hash_gate_ready")),
            project_enabled=bool(raw.get("project_enabled")),
            asset_execution_ready=bool(raw.get("asset_execution_ready")),
            contract_ready=bool(raw.get("contract_ready")),
            task_prompt_ready=bool(raw.get("task_prompt_match")),
            project_mode_ready=bool(raw.get("project_mode_ready")),
            runtime_adapter_ready=bool(raw.get("runtime_adapter_ready")),
            runtime_binding_ready=bool(raw.get("runtime_binding_ready")),
            start_pose_ready=bool(raw.get("start_pose_ready")),
            active_control_ready=bool(raw.get("active_control_ready")),
            policy_ready=bool(raw.get("policy_ready")),
            global_lock_ready=bool(raw.get("global_lock_ready")),
            rollout_review_ready=bool(raw.get("rollout_review_ready")),
            dagger_ready=bool(raw.get("dagger_ready")),
            rtc_guidance_ready=(
                strategy != "rtc" or bool(raw.get("rtc_guidance_ready"))
            ),
            real_launch_ready=bool(preview.get("real_launch_ready")),
            model_load_ready=bool(preview.get("model_load_ready")),
            model_load_blockers=tuple(
                str(item) for item in preview.get("model_load_blockers", ())
            ),
            model_server_adapter_ready=bool(
                raw.get("model_server_adapter_ready")
            ),
            blockers=tuple(str(item) for item in preview.get("real_launch_blockers", ())),
        )

    @property
    def load_ready(self) -> bool:
        """Whether the exact checkpoint may enter the model-server-only path.

        This deliberately does not imply that cameras, CAN, or robot control
        are ready.  Restore/start retain the complete execution gate below.
        """

        return self.model_load_ready

    @property
    def restore_ready(self) -> bool:
        return all(
            (
                self.real_launch_ready,
                self.project_enabled,
                self.project_mode_ready,
                self.runtime_adapter_ready,
                self.start_pose_ready,
                self.active_control_ready,
                self.global_lock_ready,
            )
        )

    @property
    def start_ready(self) -> bool:
        return all(
            (
                self.real_launch_ready,
                self.load_ready,
                self.restore_ready,
                self.rollout_review_ready,
            )
        )


@dataclass(frozen=True)
class InferenceButtonState:
    project_selector_enabled: bool
    checkpoint_selector_enabled: bool
    strategy_selector_enabled: bool
    offline_check_enabled: bool
    load_enabled: bool
    unload_enabled: bool
    restore_enabled: bool
    start_enabled: bool
    stop_enabled: bool
    takeover_enabled: bool
    finish_takeover_enabled: bool

    @property
    def selectors_enabled(self) -> bool:
        """Compatibility shorthand for checkpoint/strategy selection."""

        return self.checkpoint_selector_enabled and self.strategy_selector_enabled


class InferenceRuntimeAdapter(Protocol):
    """Backend boundary used by a future reviewed Logistics runtime.

    The GUI and state machine do not import RISE task-specific scripts.  A real
    implementation must satisfy this interface inside the current project and
    pass the project/checkpoint capability gates before it can be registered.
    """

    adapter_id: str
    implementation_sha256: str

    def strategy_fingerprint(self, strategy: str) -> tuple[str, str]: ...

    def validate_checkpoint(self, selection: InferenceSelection) -> None: ...

    def load(self, selection: InferenceSelection) -> None: ...

    def transport_preflight(self, selection: InferenceSelection) -> None: ...

    def restore_start_pose(self, selection: InferenceSelection) -> None: ...

    def start_rollout(self, selection: InferenceSelection, *, record_capture: bool = True) -> None: ...

    def stop_rollout(self) -> None: ...

    def finalize_rollout(self) -> None: ...

    def review_rollout(
        self,
        accepted: bool = True,
        score: float | int | None = None,
        note: str = "",
    ) -> bool: ...

    def commit_rollout(self) -> None: ...

    def request_takeover(self) -> None: ...

    def finish_takeover(self) -> None: ...

    def unload(self) -> None: ...

    def shutdown(self) -> None: ...


class InferenceSession:
    """Pure RISE-style orchestration state, independent of Qt and hardware.

    Selection and loaded identity are deliberately separate.  Stopping a
    rollout leaves the server ready so repeated episodes can reuse weights;
    switching project/checkpoint/mode is locked from load start until unload.
    """

    def __init__(self) -> None:
        self.selection: InferenceSelection | None = None
        self.capabilities: InferenceCapabilities | None = None
        self.loaded_selection: InferenceSelection | None = None
        self.pose_restored_selection: InferenceSelection | None = None
        self.server_state = ServerState.UNLOADED
        self.client_state = ClientState.STOPPED
        self.takeover_state = TakeoverState.IDLE
        self.operation = SessionOperation.IDLE
        self.fault_state = FaultState.NONE
        self.last_error: str | None = None

    @property
    def has_resources(self) -> bool:
        return (
            self.server_state in {ServerState.READY, ServerState.UNKNOWN}
            or self.client_state in {ClientState.RUNNING, ClientState.UNKNOWN}
            or self.operation is not SessionOperation.IDLE
            or self.fault_state is FaultState.LATCHED
        )

    @property
    def loaded_matches_selection(self) -> bool:
        return (
            self.server_state is ServerState.READY
            and self.selection is not None
            and self.loaded_selection == self.selection
        )

    @property
    def buttons(self) -> InferenceButtonState:
        busy = self.operation is not SessionOperation.IDLE
        running = self.client_state is ClientState.RUNNING
        client_active = self.client_state in {ClientState.RUNNING, ClientState.UNKNOWN}
        faulted = self.fault_state is FaultState.LATCHED
        selected = self.selection is not None and self.capabilities is not None
        operation_locked = busy or client_active or faulted
        project_locked = operation_locked or self.server_state is ServerState.READY
        load_slot_available = bool(
            self.server_state is ServerState.UNLOADED
            or self.loaded_matches_selection
        )
        capabilities = self.capabilities
        return InferenceButtonState(
            project_selector_enabled=not project_locked,
            checkpoint_selector_enabled=not operation_locked,
            strategy_selector_enabled=not operation_locked,
            offline_check_enabled=bool(
                selected
                and capabilities is not None
                and capabilities.checkpoint_ready
                and not operation_locked
            ),
            load_enabled=bool(
                selected
                and capabilities is not None
                and capabilities.load_ready
                and not operation_locked
                and load_slot_available
            ),
            unload_enabled=bool(
                self.server_state is ServerState.READY
                and self.client_state is ClientState.STOPPED
                and self.fault_state is FaultState.NONE
                and not busy
            ),
            restore_enabled=bool(
                selected
                and capabilities is not None
                and capabilities.restore_ready
                and not busy
                and self.client_state is ClientState.STOPPED
                and not faulted
                and self.server_state in {ServerState.UNLOADED, ServerState.READY}
                and (self.server_state is ServerState.UNLOADED or self.loaded_matches_selection)
            ),
            start_enabled=bool(
                selected
                and capabilities is not None
                and capabilities.start_ready
                and not busy
                and self.client_state is ClientState.STOPPED
                and not faulted
                and self.server_state is ServerState.READY
                and self.loaded_matches_selection
                and self.pose_restored_selection == self.selection
            ),
            stop_enabled=client_active and self.operation not in {
                SessionOperation.STOPPING,
                SessionOperation.SHUTTING_DOWN,
            },
            takeover_enabled=bool(
                running
                and not faulted
                and not busy
                and capabilities is not None
                and capabilities.dagger_ready
                and self.takeover_state is TakeoverState.POLICY
            ),
            finish_takeover_enabled=bool(
                running
                and not faulted
                and self.operation is SessionOperation.IDLE
                and self.takeover_state
                in {
                    TakeoverState.REQUESTED,
                    TakeoverState.PAUSED,
                    TakeoverState.ALIGNING,
                    TakeoverState.WAITING_HUMAN,
                    TakeoverState.RECORDING,
                }
            ),
        )

    def select(
        self,
        selection: InferenceSelection,
        capabilities: InferenceCapabilities,
    ) -> None:
        if (
            self.operation is not SessionOperation.IDLE
            or self.client_state is not ClientState.STOPPED
            or self.fault_state is FaultState.LATCHED
        ) and selection != self.selection:
            raise InferenceStateError(
                "cannot change project/checkpoint/mode while inference resources are active"
            )
        if (
            self.server_state is ServerState.READY
            and self.loaded_selection is not None
            and selection.project_id != self.loaded_selection.project_id
        ):
            raise InferenceStateError(
                "unload the current server before switching projects"
            )
        if self.selection != selection:
            self.pose_restored_selection = None
        self.selection = selection
        self.capabilities = capabilities
        self.last_error = None

    def clear_selection(self) -> None:
        if self.has_resources:
            raise InferenceStateError(
                "cannot clear selection while inference resources are active"
            )
        self.selection = None
        self.capabilities = None
        self.pose_restored_selection = None
        self.last_error = None

    def begin_load(self, revalidated_contract_sha256: str) -> LoadDisposition:
        self._require_revalidated_contract(revalidated_contract_sha256)
        if self.loaded_matches_selection and self.operation is SessionOperation.IDLE:
            return LoadDisposition.REUSED
        if not self.buttons.load_enabled:
            raise InferenceStateError("selected checkpoint is not ready to load")
        self.operation = SessionOperation.LOADING
        self.last_error = None
        return LoadDisposition.STARTED

    def finish_load(self) -> None:
        self._require_operation(SessionOperation.LOADING)
        if self.selection is None:
            raise InferenceStateError("load completed without an exact selection")
        self.loaded_selection = self.selection
        self.pose_restored_selection = None
        self.server_state = ServerState.READY
        self.operation = SessionOperation.IDLE
        self.fault_state = FaultState.NONE

    def begin_restore(self, revalidated_contract_sha256: str) -> None:
        self._require_revalidated_contract(revalidated_contract_sha256)
        if not self.buttons.restore_enabled:
            raise InferenceStateError("start pose is not ready to restore")
        self.operation = SessionOperation.RESTORING
        self.last_error = None

    def finish_restore(self) -> None:
        self._require_operation(SessionOperation.RESTORING)
        if self.selection is None:
            raise InferenceStateError("start pose restored without an exact selection")
        self.pose_restored_selection = self.selection
        self.operation = SessionOperation.IDLE
        self.fault_state = FaultState.NONE

    def begin_start(self, revalidated_contract_sha256: str) -> None:
        self._require_revalidated_contract(revalidated_contract_sha256)
        if not self.buttons.start_enabled:
            raise InferenceStateError("selected inference session is not ready to start")
        self.operation = SessionOperation.STARTING
        self.last_error = None

    def finish_start(self) -> None:
        self._require_operation(SessionOperation.STARTING)
        if not self.loaded_matches_selection:
            raise InferenceStateError(
                "rollout started without the exact reviewed checkpoint loaded"
            )
        self.client_state = ClientState.RUNNING
        self.pose_restored_selection = None
        self.takeover_state = TakeoverState.POLICY
        self.operation = SessionOperation.IDLE
        self.fault_state = FaultState.NONE

    def request_takeover(self) -> None:
        if not self.buttons.takeover_enabled:
            raise InferenceStateError("DAgger takeover is not available")
        self.takeover_state = TakeoverState.REQUESTED

    def update_takeover(self, state: TakeoverState) -> None:
        if self.client_state is not ClientState.RUNNING:
            raise InferenceStateError("takeover status requires a running client")
        if state in {TakeoverState.IDLE, TakeoverState.POLICY}:
            raise InferenceStateError("use rollout lifecycle methods for policy state")
        allowed = {
            TakeoverState.REQUESTED: {
                TakeoverState.PAUSED,
                TakeoverState.ALIGNING,
            },
            TakeoverState.PAUSED: {
                TakeoverState.ALIGNING,
                TakeoverState.WAITING_HUMAN,
            },
            TakeoverState.ALIGNING: {
                TakeoverState.ALIGNING,
                TakeoverState.WAITING_HUMAN,
            },
            TakeoverState.WAITING_HUMAN: {TakeoverState.RECORDING},
            TakeoverState.RECORDING: {TakeoverState.RECORDING},
        }
        if state not in allowed.get(self.takeover_state, set()):
            raise InferenceStateError(
                "invalid DAgger transition: "
                f"{self.takeover_state.value} -> {state.value}"
            )
        self.takeover_state = state

    def request_finish_takeover(self) -> None:
        if not self.buttons.finish_takeover_enabled:
            raise InferenceStateError("no active DAgger takeover to finish")
        self.takeover_state = TakeoverState.FINISH_REQUESTED

    def begin_stop(self) -> None:
        if not self.buttons.stop_enabled:
            raise InferenceStateError("inference client is not running")
        self.operation = SessionOperation.STOPPING

    def finish_stop(self, *, finalize_capture: bool = True) -> None:
        self._require_operation(SessionOperation.STOPPING)
        self.client_state = ClientState.STOPPED
        self.takeover_state = TakeoverState.IDLE
        self.operation = (
            SessionOperation.FINALIZING
            if finalize_capture
            else SessionOperation.IDLE
        )

    def finish_finalize(self, *, review_required: bool = True) -> None:
        self._require_operation(SessionOperation.FINALIZING)
        self.operation = (
            SessionOperation.REVIEWING if review_required else SessionOperation.IDLE
        )

    def finish_review(self, *, commit_requested: bool) -> None:
        self._require_operation(SessionOperation.REVIEWING)
        self.operation = (
            SessionOperation.COMMITTING
            if commit_requested
            else SessionOperation.IDLE
        )

    def finish_commit(self) -> None:
        self._require_operation(SessionOperation.COMMITTING)
        self.operation = SessionOperation.IDLE

    def begin_unload(self) -> None:
        if not self.buttons.unload_enabled:
            raise InferenceStateError("no idle loaded checkpoint to unload")
        self.operation = SessionOperation.UNLOADING

    def finish_unload(self) -> None:
        self._require_operation(SessionOperation.UNLOADING)
        self.loaded_selection = None
        self.pose_restored_selection = None
        self.server_state = ServerState.UNLOADED
        self.operation = SessionOperation.IDLE
        self.fault_state = FaultState.NONE

    def fail_operation(
        self,
        message: str,
        *,
        server_state_known_safe: bool = False,
        client_confirmed_stopped: bool = False,
        robot_state_known_safe: bool = False,
    ) -> None:
        if self.operation is SessionOperation.IDLE:
            raise InferenceStateError("no active operation to fail")
        failed_operation = self.operation
        self.last_error = message
        if failed_operation in {
            SessionOperation.LOADING,
            SessionOperation.RESTORING,
            SessionOperation.STARTING,
            SessionOperation.STOPPING,
            SessionOperation.SHUTTING_DOWN,
        }:
            self.pose_restored_selection = None
        client_may_have_changed = failed_operation in {
            SessionOperation.STARTING,
            SessionOperation.STOPPING,
            SessionOperation.SHUTTING_DOWN,
        }
        robot_may_have_changed = failed_operation in {
            SessionOperation.RESTORING,
            SessionOperation.STARTING,
            SessionOperation.STOPPING,
            SessionOperation.SHUTTING_DOWN,
        }
        operation_confirmed_safe = bool(
            server_state_known_safe
            and (not client_may_have_changed or client_confirmed_stopped)
            and (not robot_may_have_changed or robot_state_known_safe)
        )
        if operation_confirmed_safe:
            self.fault_state = FaultState.NONE
            if client_may_have_changed:
                self.client_state = ClientState.STOPPED
                self.takeover_state = TakeoverState.IDLE
        else:
            self.fault_state = FaultState.LATCHED
            if failed_operation in {
                SessionOperation.LOADING,
                SessionOperation.UNLOADING,
                SessionOperation.SHUTTING_DOWN,
            }:
                self.loaded_selection = None
                self.server_state = ServerState.UNKNOWN
            if client_may_have_changed:
                self.client_state = ClientState.UNKNOWN
                self.takeover_state = TakeoverState.IDLE
        self.operation = SessionOperation.IDLE

    def begin_shutdown(self) -> None:
        if self.operation is SessionOperation.SHUTTING_DOWN:
            return
        if self.operation is not SessionOperation.IDLE:
            raise InferenceStateError(
                "cannot shutdown while another inference operation is active"
            )
        self.operation = SessionOperation.SHUTTING_DOWN

    def finish_shutdown(self) -> None:
        self._require_operation(SessionOperation.SHUTTING_DOWN)
        self.loaded_selection = None
        self.pose_restored_selection = None
        self.server_state = ServerState.UNLOADED
        self.client_state = ClientState.STOPPED
        self.takeover_state = TakeoverState.IDLE
        self.operation = SessionOperation.IDLE
        self.fault_state = FaultState.NONE

    def _require_operation(self, expected: SessionOperation) -> None:
        if self.operation is not expected:
            raise InferenceStateError(
                f"expected operation {expected.value}, got {self.operation.value}"
            )

    def _require_revalidated_contract(self, value: str) -> None:
        if self.selection is None:
            raise InferenceStateError("no exact inference selection")
        if value != self.selection.selection_contract_sha256:
            raise InferenceStateError(
                "selection contract changed; resolve capabilities again before action"
            )
