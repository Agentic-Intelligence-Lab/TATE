from __future__ import annotations

from .can_binding import resolve_can

import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import uuid
import fcntl
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable, Mapping, TextIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .checkpoint_assets import CheckpointAsset, load_checkpoint_asset
from .config import canonical_digest, read_json_object
from .errors import ConfigError, PlatformError
from .inference_bindings import InferenceBinding, load_inference_bindings
from .inference_session import InferenceSelection, InferenceStateError
from .paths import validate_identifier
from .workflow_plans import inference_preview


RUNTIME_ADAPTER_ID = "logistics_pi05_runtime_v1"
LEGACY_STRATEGY_ADAPTER_ID = "logistics_pi05_legacy_v1"
RTC_PREFIX_STRATEGY_ADAPTER_ID = "logistics_pi05_rtc_prefix_v1"
LOOPBACK_HOST = "127.0.0.1"
CAMERA_ROLES = ("head", "left_wrist", "right_wrist")
STATE_DIM = 14
ACTION_DIM = 14
ACTION_HORIZON = 50
EXECUTE_CONFIRM_TOKEN = "EXECUTE_LOGISTICS_PI05"
WORKSPACE_HARDWARE_LOCK = Path("state/locks/piper_real_robot_global.lock")
LEGACY_HARDWARE_LOCK = Path("/tmp/rise_pi05base_piper_3cam.lock")
RESTORE_SCRIPT_RELATIVE = Path(
    "piper_scripts/pose_restore_positioning/run_piper_dual_arm_restore.sh"
)
CLIENT_READY_MARKER = b"FIRST_ACTION_CHUNK_READY"

_SETTINGS_REQUIRED_FIELDS = {
    "schema_version",
    "model_python",
    "bundle_root",
    "device",
}
_SETTINGS_FIELDS = _SETTINGS_REQUIRED_FIELDS | {
    "robot_python",
    "robot_runtime_root",
    "rise_client_path",
}
_DEVICE_RE = re.compile(r"^(?:cpu|cuda(?::(?:0|[1-9][0-9]*))?)$")
_MAX_RUNTIME_JSON_BYTES = 64 * 1024
_SOURCE_FILES = (
    "__init__.py",
    "checkpoint_assets.py",
    "config.py",
    "errors.py",
    "inference_bindings.py",
    "inference_runtime.py",
    "can_binding.py",
    "inference_session.py",
    "logistics_pi05_server.py",
    "hard_sft_contract.py",
    "prompt_overrides.py",
    "hard_sft_perception.py",
    "soft_phase_gate.py",
    "rtc_prefix.py",
    "rise_logistics_client.py",
    "rollout_staging.py",
    "paths.py",
    "registry.py",
    "rtc_protocol.py",
    "runs.py",
    "workflow_plans.py",
)
_PROFILE_IDENTITY_KEYS = (
    "project_sha256",
    "binding_registry_sha256",
    "robot_profile_sha256",
    "policy_profile_sha256",
    "inference_profile_sha256",
    "runtime_profile_id",
    "runtime_profile_sha256",
    "rollout_profile_sha256",
    "dagger_profile_sha256",
)
_REQUIRED_BUNDLE_SOURCES = {
    "src/openpi_value/training/config.py",
    "src/openpi_value/policies/policy_config.py",
    "src/openpi_value/serving/websocket_policy_server.py",
}


class InferenceRuntimeError(PlatformError):
    """A model-server operation failed without authorizing robot motion."""


class HardwareBusyError(InferenceStateError):
    """Lock acquisition failed before this adapter could send any motion."""


@dataclass(frozen=True)
class RuntimeSettings:
    model_python: Path
    bundle_root: Path
    device: str
    source_path: Path
    robot_python: Path | None = None
    robot_runtime_root: Path | None = None
    rise_client_path: Path | None = None


@dataclass(frozen=True)
class RuntimeDependency:
    profile_id: str
    profile_sha256: str
    bundle_manifest_sha256: str
    tokenizer_path: Path
    tokenizer_sha256: str
    source_sha256: tuple[tuple[str, str], ...]
    python_environment: Mapping[str, Any]
    profile_dependency: Mapping[str, Any]


@dataclass(frozen=True)
class _ValidatedCheckpoint:
    asset: CheckpointAsset
    binding: InferenceBinding
    manifest_sha256: str
    model_sha256: str
    norm_sha256: str
    metadata_path: Path
    metadata_sha256: str
    binding_registry_sha256: str
    selection_contract: Mapping[str, Any]
    binding_identity: Mapping[str, Any]
    profile_identity: Mapping[str, Any]
    server_identity: Mapping[str, Any]
    runtime_dependency: RuntimeDependency


@dataclass(frozen=True)
class _RuntimePaths:
    run_id: str
    run_dir: Path
    artifact_dir: Path
    state_dir: Path
    cache_dir: Path
    ready_file: Path
    server_log: Path
    launch_contract_file: Path
    launch_contract_sha256: str
    ready_identity: Mapping[str, Any]
    source_snapshot: Mapping[str, Any]
    runtime_dependency: RuntimeDependency


@dataclass(frozen=True)
class _StartPoseContract:
    pose: tuple[float, ...]
    restore_steps: int
    step_seconds: float
    settle_seconds: float
    joint_tolerance_rad: float = 0.03
    gripper_tolerance_m: float = 0.005


@dataclass(frozen=True)
class _ActiveControlContext:
    process: subprocess.Popen[bytes]
    runtime_paths: _RuntimePaths
    host: str
    port: int
    selection_contract: Mapping[str, Any]
    asset: CheckpointAsset
    robot_profile: Mapping[str, Any]
    start_pose: _StartPoseContract


@dataclass(frozen=True)
class _RestoreContext:
    artifact_dir: Path
    selection_contract: Mapping[str, Any]
    robot_profile: Mapping[str, Any]
    start_pose: _StartPoseContract


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint(domain: str) -> str:
    """Fingerprint both sides of the local adapter/server trust boundary."""

    module_root = Path(__file__).resolve(strict=True).parent
    digest = hashlib.sha256()
    digest.update(domain.encode("utf-8"))
    digest.update(b"\0")
    for filename in _SOURCE_FILES:
        source = module_root / filename
        if not source.is_file() or source.is_symlink():
            raise ConfigError(
                f"Runtime fingerprint source is missing or not regular: {source}"
            )
        digest.update(filename.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _strict_json_bytes(payload: bytes, *, label: str) -> dict[str, Any]:
    if len(payload) > _MAX_RUNTIME_JSON_BYTES:
        raise InferenceRuntimeError(f"{label} exceeds {_MAX_RUNTIME_JSON_BYTES} bytes")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise InferenceRuntimeError(f"{label} contains duplicate key {key!r}")
            value[key] = item
        return value

    def reject_constant(value: str) -> None:
        raise InferenceRuntimeError(f"{label} contains non-finite value {value}")

    try:
        decoded = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except InferenceRuntimeError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise InferenceRuntimeError(f"Cannot parse {label}: {exc}") from exc
    if not isinstance(decoded, dict):
        raise InferenceRuntimeError(f"{label} must contain a JSON object")
    return decoded


def _read_runtime_json(path: Path, *, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise InferenceRuntimeError(f"{label} is missing or not a regular file: {path}")
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise InferenceRuntimeError(f"Cannot read {label} {path}: {exc}") from exc
    return _strict_json_bytes(payload, label=label)


def _absolute_existing_path(value: Any, *, label: str, directory: bool) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty absolute path")
    lexical = Path(value)
    if not lexical.is_absolute():
        raise ConfigError(f"{label} must be an absolute path: {value!r}")
    try:
        resolved = lexical.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ConfigError(f"{label} does not resolve: {lexical}") from exc
    if directory:
        if not resolved.is_dir():
            raise ConfigError(f"{label} must resolve to a directory: {lexical}")
    elif not resolved.is_file():
        raise ConfigError(f"{label} must resolve to a regular file: {lexical}")
    return resolved


def _load_runtime_settings(registry: Any, settings_path: Path | str | None) -> RuntimeSettings:
    paths = registry.paths
    if settings_path is None:
        configured_path = paths.storage_path("state/runtime/piper.local.json")
    else:
        requested = Path(settings_path)
        configured_path = (
            paths.storage_path(requested) if not requested.is_absolute() else requested
        )
    raw = read_json_object(paths, configured_path)
    unknown = sorted(set(raw) - _SETTINGS_FIELDS)
    if unknown:
        raise ConfigError(f"runtime settings contain unknown fields: {unknown}")
    if raw.get("schema_version") != 1:
        raise ConfigError("runtime settings.schema_version must be 1")
    if not _SETTINGS_REQUIRED_FIELDS.issubset(raw):
        missing = sorted(_SETTINGS_REQUIRED_FIELDS - set(raw))
        raise ConfigError(f"runtime settings are missing required fields: {missing}")

    model_python = _absolute_existing_path(
        raw.get("model_python"), label="runtime settings.model_python", directory=False
    )
    if not os.access(model_python, os.X_OK):
        raise ConfigError(
            f"runtime settings.model_python is not executable: {model_python}"
        )
    bundle_root = _absolute_existing_path(
        raw.get("bundle_root"), label="runtime settings.bundle_root", directory=True
    )
    device = raw.get("device")
    if not isinstance(device, str) or not _DEVICE_RE.fullmatch(device):
        raise ConfigError(
            "runtime settings.device must be 'cpu', 'cuda', or 'cuda:<nonnegative index>'"
        )
    robot_values = (
        raw.get("robot_python"),
        raw.get("robot_runtime_root"),
        raw.get("rise_client_path"),
    )
    if any(value is not None for value in robot_values) and not all(
        isinstance(value, str) and value.strip() for value in robot_values
    ):
        raise ConfigError(
            "runtime settings robot_python, robot_runtime_root, and rise_client_path "
            "must be configured together"
        )
    robot_python = (
        _absolute_existing_path(
            raw["robot_python"],
            label="runtime settings.robot_python",
            directory=False,
        )
        if all(robot_values)
        else None
    )
    if robot_python is not None and not os.access(robot_python, os.X_OK):
        raise ConfigError(
            f"runtime settings.robot_python is not executable: {robot_python}"
        )
    robot_runtime_root = (
        _absolute_existing_path(
            raw["robot_runtime_root"],
            label="runtime settings.robot_runtime_root",
            directory=True,
        )
        if all(robot_values)
        else None
    )
    rise_client_path = (
        _absolute_existing_path(
            raw["rise_client_path"],
            label="runtime settings.rise_client_path",
            directory=False,
        )
        if all(robot_values)
        else None
    )
    return RuntimeSettings(
        model_python=model_python,
        bundle_root=bundle_root,
        device=device,
        source_path=paths.require_regular_file(configured_path),
        robot_python=robot_python,
        robot_runtime_root=robot_runtime_root,
        rise_client_path=rise_client_path,
    )


def _profile_digest(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ConfigError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _json_snapshot(value: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    """Detach one JSON identity from mutable registry/preview objects."""

    try:
        snapshot = json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise InferenceRuntimeError(f"{label} is not canonical JSON: {exc}") from exc
    if not isinstance(snapshot, dict):
        raise InferenceRuntimeError(f"{label} must be a JSON object")
    return snapshot


def _binding_identity(binding: InferenceBinding) -> dict[str, Any]:
    """Capture every execution-relevant identity from one reviewed binding."""

    attestation = binding.contract_attestation
    return {
        "project_id": binding.project_id,
        "asset_identity": binding.identity,
        "project_config_sha256": binding.project_config_sha256,
        "asset_manifest_sha256": binding.asset_manifest_sha256,
        "model_sha256": binding.model_sha256,
        "norm_sha256": binding.norm_sha256,
        "model_family": binding.model_family,
        "policy_profile_id": binding.policy_profile_id,
        "policy_profile_sha256": binding.policy_profile_sha256,
        "robot_profile_id": binding.robot_profile_id,
        "robot_profile_sha256": binding.robot_profile_sha256,
        "rollout_profile_id": binding.rollout_profile_id,
        "rollout_profile_sha256": binding.rollout_profile_sha256,
        "dagger_profile_id": binding.dagger_profile_id,
        "dagger_profile_sha256": binding.dagger_profile_sha256,
        "contract_attestation": {
            "execution_reviewed": attestation.execution_reviewed,
            "state_action_order": list(attestation.state_action_order or ()),
            "control_type": attestation.control_type,
            "state_units": list(attestation.state_units or ()),
            "action_units": list(attestation.action_units or ()),
        },
        "runtime": {
            "adapter_id": binding.runtime.adapter_id,
            "implementation_sha256": binding.runtime.implementation_sha256,
            "full_hash_before_load": binding.runtime.full_hash_before_load,
            "mode_profile_id": binding.runtime.mode_profile_id,
            "mode_profile_sha256": binding.runtime.mode_profile_sha256,
        },
        "legacy": {
            "adapter_id": binding.legacy.adapter_id,
            "implementation_sha256": binding.legacy.implementation_sha256,
            "execution_reviewed": binding.legacy.execution_reviewed,
        },
        **({"rtc_prefix": {"adapter_id": binding.rtc_prefix.adapter_id,
             "implementation_sha256": binding.rtc_prefix.implementation_sha256,
             "execution_reviewed": binding.rtc_prefix.execution_reviewed}} if getattr(binding, "rtc_prefix", None) else {}),
    }


def _profile_identity(selection_contract: Mapping[str, Any]) -> dict[str, Any]:
    missing = [key for key in _PROFILE_IDENTITY_KEYS if key not in selection_contract]
    if missing:
        raise InferenceRuntimeError(
            "Selection contract is missing profile identities: " + ", ".join(missing)
        )
    return {key: selection_contract[key] for key in _PROFILE_IDENTITY_KEYS}


def _validate_runtime_dependency(
    registry: Any,
    settings: RuntimeSettings,
    *,
    implementation_sha256: str,
    legacy_implementation_sha256: str,
) -> RuntimeDependency:
    """Bind the local override to one tracked and byte-verified OpenPI bundle."""

    mode = registry.load_profile("modes", "inference")
    runtime_profile_id = mode.raw.get("runtime_profile_id")
    if not isinstance(runtime_profile_id, str):
        raise ConfigError("inference.runtime_profile_id must be a string")
    validate_identifier(runtime_profile_id, label="inference runtime profile ID")
    profile_path = registry.paths.contained(
        Path("profiles/inference_runtimes") / f"{runtime_profile_id}.json"
    )
    profile = read_json_object(registry.paths, profile_path)
    if profile.get("schema_version") != 1 or profile.get("runtime_id") != runtime_profile_id:
        raise ConfigError("inference runtime profile schema/identity mismatch")
    runtime_profile_sha256 = canonical_digest(profile)

    mode_strategies = mode.raw.get("strategy_adapters")
    mode_legacy = (
        mode_strategies.get("legacy")
        if isinstance(mode_strategies, dict)
        else None
    )
    profile_strategies = profile.get("strategies")
    profile_legacy = (
        profile_strategies.get("legacy")
        if isinstance(profile_strategies, dict)
        else None
    )
    identity_checks = (
        mode.raw.get("adapter_id") == RUNTIME_ADAPTER_ID,
        mode.raw.get("implementation_sha256") == implementation_sha256,
        mode.raw.get("runtime_profile_id") == runtime_profile_id,
        mode.raw.get("runtime_profile_sha256") == runtime_profile_sha256,
        mode.raw.get("model_server_implemented") is True,
        mode.raw.get("active_client_implemented") is True,
        mode.raw.get("full_hash_before_load") is True,
        isinstance(mode_legacy, dict),
        isinstance(mode_legacy, dict)
        and mode_legacy.get("adapter_id") == LEGACY_STRATEGY_ADAPTER_ID,
        isinstance(mode_legacy, dict)
        and mode_legacy.get("implementation_sha256")
        == legacy_implementation_sha256,
        profile.get("adapter_id") == RUNTIME_ADAPTER_ID,
        profile.get("implementation_sha256") == implementation_sha256,
        profile.get("model_server_implemented") is True,
        profile.get("active_control_implemented") is True,
        profile.get("full_hash_before_load") is True,
        isinstance(profile_legacy, dict),
        isinstance(profile_legacy, dict)
        and profile_legacy.get("adapter_id") == LEGACY_STRATEGY_ADAPTER_ID,
        isinstance(profile_legacy, dict)
        and profile_legacy.get("implementation_sha256")
        == legacy_implementation_sha256,
    )
    if not all(identity_checks):
        raise ConfigError(
            "Inference mode/runtime profile does not match the local model-server code"
        )

    # Optional for old deployments; when registered, both tracked profiles must
    # identify the exact owned prefix implementation.
    for group in (mode_strategies, profile_strategies):
        prefix = group.get("rtc_prefix") if isinstance(group, dict) else None
        if prefix is not None and (not isinstance(prefix, dict)
                or prefix.get("adapter_id") != RTC_PREFIX_STRATEGY_ADAPTER_ID
                or prefix.get("implementation_sha256") != _source_fingerprint(RTC_PREFIX_STRATEGY_ADAPTER_ID)):
            raise ConfigError("RTC prefix runtime fingerprint mismatch")

    contract = profile.get("contract")
    expected_contract = {
        "physical_state_dim": STATE_DIM,
        "physical_action_dim": ACTION_DIM,
        "action_horizon": ACTION_HORIZON,
        "continuous_state_input": True,
        "action_type": "absolute",
        "control_type": "joint",
        "normalization": "quantile_q01_q99",
        "camera_roles": list(CAMERA_ROLES),
        "control_hz": 30,
        "inference_hz": 3,
    }
    if not isinstance(contract, dict) or any(
        contract.get(key) != expected for key, expected in expected_contract.items()
    ):
        raise ConfigError("Inference runtime profile model contract is stale")

    dependency = profile.get("dependency")
    if not isinstance(dependency, dict):
        raise ConfigError("Inference runtime profile requires a dependency object")
    bundle_manifest_sha256 = _profile_digest(
        dependency.get("bundle_manifest_sha256"),
        label="runtime dependency.bundle_manifest_sha256",
    )
    tokenizer_sha256 = _profile_digest(
        dependency.get("tokenizer_sha256"),
        label="runtime dependency.tokenizer_sha256",
    )
    source_values = dependency.get("required_source_sha256")
    if not isinstance(source_values, dict) or set(source_values) != _REQUIRED_BUNDLE_SOURCES:
        raise ConfigError(
            "runtime dependency.required_source_sha256 has an unexpected source set"
        )
    from .logistics_pi05_server import (
        parse_pinned_bundle_sources,
        validate_python_environment_profile,
    )

    records = parse_pinned_bundle_sources(
        settings.bundle_root, bundle_manifest_sha256
    )
    record_by_profile_path = {
        record.source_relative.removeprefix(
            "code/policy_offline_and_value/"
        ): record.sha256
        for record in records
    }
    for relative_text in sorted(_REQUIRED_BUNDLE_SOURCES):
        expected = _profile_digest(
            source_values.get(relative_text),
            label=f"runtime dependency source {relative_text}",
        )
        if record_by_profile_path.get(relative_text) != expected:
            raise ConfigError(
                f"Pinned PI0.5 runtime source SHA-256 mismatch: {relative_text}"
            )
    python_environment = validate_python_environment_profile(
        dependency.get("python_environment")
    )

    tokenizer = settings.bundle_root / "cache/openpi/big_vision/paligemma_tokenizer.model"
    if tokenizer.is_symlink() or not tokenizer.is_file():
        raise ConfigError(f"Pinned PI0.5 tokenizer is missing: {tokenizer}")
    if _sha256_file(tokenizer) != tokenizer_sha256:
        raise ConfigError("Pinned PI0.5 tokenizer SHA-256 mismatch")

    return RuntimeDependency(
        profile_id=runtime_profile_id,
        profile_sha256=runtime_profile_sha256,
        bundle_manifest_sha256=bundle_manifest_sha256,
        tokenizer_path=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        source_sha256=tuple(
            (record.source_relative, record.sha256) for record in records
        ),
        python_environment=python_environment,
        profile_dependency=_json_snapshot(
            dependency, label="runtime profile dependency"
        ),
    )


class LogisticsPi05RuntimeAdapter:
    """Own the Logistics PI0.5 server and one RISE-compatible Piper client.

    Model loading remains hardware-free.  Hardware is opened only by an explicit
    Restore to the exact checkpoint's training-derived pose.  Start then delegates
    the 3-camera, 14D temporal-buffer and command-limit loop to the existing RISE
    client.  Stop ends future sends and flushes capture; it is not an emergency stop.
    """

    adapter_id = RUNTIME_ADAPTER_ID
    legacy_strategy_adapter_id = LEGACY_STRATEGY_ADAPTER_ID

    def __init__(
        self,
        registry: Any,
        log_callback: Callable[[str], None] | None = None,
        settings_path: Path | str | None = None,
    ) -> None:
        self.registry = registry
        self.paths = registry.paths
        self.settings = _load_runtime_settings(registry, settings_path)
        self.implementation_sha256 = _source_fingerprint(RUNTIME_ADAPTER_ID)
        self._legacy_implementation_sha256 = _source_fingerprint(
            LEGACY_STRATEGY_ADAPTER_ID
        )
        self.dependency = _validate_runtime_dependency(
            registry,
            self.settings,
            implementation_sha256=self.implementation_sha256,
            legacy_implementation_sha256=self._legacy_implementation_sha256,
        )
        self._log_callback = log_callback
        self._lock = threading.RLock()
        self._process: subprocess.Popen[bytes] | None = None
        self._process_group_id: int | None = None
        self._log_handle: BinaryIO | None = None
        self._loaded_selection: InferenceSelection | None = None
        self._runtime_paths: _RuntimePaths | None = None
        self._host: str | None = None
        self._port: int | None = None
        self._hardware_lock_handle: TextIO | None = None
        self._legacy_hardware_lock_handle: TextIO | None = None
        self._client_process: subprocess.Popen[bytes] | None = None
        self._client_process_group_id: int | None = None
        self._client_log_handle: BinaryIO | None = None
        self._client_log_path: Path | None = None
        self._active_selection: InferenceSelection | None = None
        self._rollout_attempt: Any | None = None
        self._rollout_finalized = False
        self._rollout_accepted = False
        self._rollout_staging: Any | None = None
        self._restored_selection: InferenceSelection | None = None
        self._restored_contract_sha256: str | None = None
        self._transport_preflight_selection: InferenceSelection | None = None

    @property
    def loaded_selection(self) -> InferenceSelection | None:
        return self._loaded_selection

    @property
    def server_pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def strategy_fingerprint(self, strategy: str) -> tuple[str, str]:
        if strategy == "rtc_prefix":
            return RTC_PREFIX_STRATEGY_ADAPTER_ID, _source_fingerprint(RTC_PREFIX_STRATEGY_ADAPTER_ID)
        if strategy != "legacy":
            raise InferenceStateError(
                "Logistics PI0.5 RTC is not implemented; only the bound Legacy "
                "model-server strategy is available"
            )
        return self.legacy_strategy_adapter_id, self._legacy_implementation_sha256

    def validate_checkpoint(self, selection: InferenceSelection) -> None:
        self._validate_checkpoint(selection)

    def _validate_checkpoint(self, selection: InferenceSelection) -> _ValidatedCheckpoint:
        model_id, asset_id = self._selection_parts(selection)
        runtime_dependency = _validate_runtime_dependency(
            self.registry,
            self.settings,
            implementation_sha256=self.implementation_sha256,
            legacy_implementation_sha256=self._legacy_implementation_sha256,
        )
        # Always reload the exact immutable asset.  No object retained from GUI preview
        # is trusted for this full-byte load gate.
        asset = load_checkpoint_asset(
            self.paths, selection.project_id, model_id, asset_id
        )
        if asset.identity != selection.asset_identity:
            raise InferenceRuntimeError(
                "Reloaded checkpoint identity differs from the exact selection"
            )

        binding_registry = load_inference_bindings(self.paths, selection.project_id)
        binding_registry_sha256 = _profile_digest(
            binding_registry.digest,
            label="inference binding registry SHA-256",
        )
        binding = binding_registry.get(model_id, asset_id)
        if binding is None:
            raise InferenceRuntimeError(
                f"No execution binding exists for {selection.asset_identity}"
            )

        manifest_sha256 = canonical_digest(asset.raw)
        expected_identity = (
            binding.project_id == selection.project_id
            and binding.identity == selection.asset_identity
            and binding.asset_manifest_sha256 == manifest_sha256
            and binding.model_sha256 == asset.model_sha256
            and binding.norm_sha256 == asset.norm_sha256
            and binding.model_family == asset.model_family
        )
        if not expected_identity:
            raise InferenceRuntimeError(
                "Checkpoint manifest or binding identity/digests changed before load"
            )
        binding_identity = _binding_identity(binding)

        # Model-server loading has a dedicated, hardware-free capability gate.  It
        # still requires the exact current project/profile/contract attestation and
        # runtime/strategy fingerprints, but deliberately does not claim that active
        # robot execution has been reviewed.  Restore/Start remain locked elsewhere.
        preview = inference_preview(
            self.registry, selection.project_id, asset, selection.merge_strategy
        )
        preview_contract_raw = preview.get("selection_contract")
        if not isinstance(preview_contract_raw, Mapping):
            raise InferenceRuntimeError(
                "Exact inference preview has no selection_contract object"
            )
        selection_contract = _json_snapshot(
            preview_contract_raw, label="selection contract"
        )
        if (
            preview.get("selection_contract_sha256")
            != selection.selection_contract_sha256
            or canonical_digest(selection_contract)
            != selection.selection_contract_sha256
            or selection_contract.get("runtime_profile_id")
            != runtime_dependency.profile_id
            or selection_contract.get("runtime_profile_sha256")
            != runtime_dependency.profile_sha256
            or preview.get("model_load_ready") is not True
        ):
            blockers = preview.get("model_load_blockers")
            details = "; ".join(str(item) for item in blockers or ())
            raise InferenceRuntimeError(
                "Exact selection is not approved for hardware-free model load"
                + (f": {details}" if details else "")
            )

        attestation = binding.contract_attestation
        selected_strategy = getattr(binding, selection.merge_strategy)
        strategy_id, strategy_digest = self.strategy_fingerprint(selection.merge_strategy)
        if not (
            attestation.execution_reviewed
            and len(attestation.state_action_order or ()) == STATE_DIM
            and len(attestation.state_units or ()) == STATE_DIM
            and len(attestation.action_units or ()) == ACTION_DIM
            and bool(attestation.control_type)
            and binding.runtime.full_hash_before_load
            and binding.runtime.adapter_id == self.adapter_id
            and binding.runtime.implementation_sha256 == self.implementation_sha256
            and selected_strategy is not None
            and selected_strategy.adapter_id == strategy_id
            and selected_strategy.implementation_sha256 == strategy_digest
        ):
            raise InferenceRuntimeError(
                "Checkpoint model-load contract or runtime/Legacy code binding is stale"
            )

        checkpoint = asset.raw.get("checkpoint")
        if not isinstance(checkpoint, dict):
            raise InferenceRuntimeError("Checkpoint manifest has no checkpoint object")
        metadata_path = self._asset_relative_file(
            asset,
            checkpoint.get("metadata_file"),
            label="checkpoint.metadata_file",
        )
        metadata_expected = self._sha256_value(
            checkpoint.get("metadata_sha256"),
            label="checkpoint.metadata_sha256",
        )

        actual: dict[str, str] = {}
        for label, path in (
            ("model", asset.model_path),
            ("normalization", asset.norm_path),
            ("metadata", metadata_path),
        ):
            self.paths.require_no_symlink_components(path)
            if path.is_symlink() or not path.is_file():
                raise InferenceRuntimeError(
                    f"{label} payload is missing or not regular: {path}"
                )
            actual[label] = _sha256_file(path)

        expected = {
            "model": asset.model_sha256,
            "normalization": asset.norm_sha256,
            "metadata": metadata_expected,
        }
        mismatches = [label for label in expected if actual[label] != expected[label]]
        if mismatches:
            raise InferenceRuntimeError(
                "Full checkpoint SHA-256 mismatch: " + ", ".join(mismatches)
            )
        # Re-read every mutable identity after hashing multi-GB model bytes.  The exact
        # post-hash snapshot is written to a launch contract and is the only identity
        # accepted from the child; ready validation never derives expectations from a
        # later mutable manifest.
        reloaded = load_checkpoint_asset(
            self.paths, selection.project_id, model_id, asset_id
        )
        if canonical_digest(reloaded.raw) != manifest_sha256:
            raise InferenceRuntimeError("Checkpoint manifest changed during full hashing")
        reloaded_registry = load_inference_bindings(
            self.paths, selection.project_id
        )
        if reloaded_registry.digest != binding_registry_sha256:
            raise InferenceRuntimeError(
                "Inference binding registry changed during full hashing"
            )
        reloaded_binding = reloaded_registry.get(model_id, asset_id)
        if (
            reloaded_binding is None
            or _binding_identity(reloaded_binding) != binding_identity
        ):
            raise InferenceRuntimeError(
                "Exact inference binding changed during full hashing"
            )
        reloaded_preview = inference_preview(
            self.registry,
            selection.project_id,
            reloaded,
            selection.merge_strategy,
        )
        reloaded_contract = reloaded_preview.get("selection_contract")
        if (
            not isinstance(reloaded_contract, Mapping)
            or _json_snapshot(reloaded_contract, label="reloaded selection contract")
            != selection_contract
            or reloaded_preview.get("selection_contract_sha256")
            != selection.selection_contract_sha256
            or reloaded_preview.get("model_load_ready") is not True
        ):
            raise InferenceRuntimeError(
                "Selection/profile contract changed during full hashing"
            )

        # The standard-library server contract parser binds metadata, training config,
        # prompt, norm asset and camera/action semantics before the launch file is
        # sealed.  It does not import Torch/OpenPI or touch hardware.
        from .logistics_pi05_server import load_server_contract

        server_contract = load_server_contract(
            self.paths, selection.project_id, model_id, asset_id
        )
        server_identity = _json_snapshot(
            server_contract.server_metadata(), label="PI0.5 server identity"
        )
        fixed_hashes = {
            "asset_manifest_sha256": manifest_sha256,
            "model_sha256": actual["model"],
            "norm_sha256": actual["normalization"],
            "metadata_sha256": actual["metadata"],
        }
        mismatched_server_hashes = [
            key for key, expected_value in fixed_hashes.items()
            if server_identity.get(key) != expected_value
        ]
        if mismatched_server_hashes:
            raise InferenceRuntimeError(
                "Server contract differs from parent full hashes: "
                + ", ".join(mismatched_server_hashes)
            )

        # Close the smaller metadata/training-config parsing window as well.
        final_asset = load_checkpoint_asset(
            self.paths, selection.project_id, model_id, asset_id
        )
        final_registry = load_inference_bindings(self.paths, selection.project_id)
        final_preview = inference_preview(
            self.registry,
            selection.project_id,
            final_asset,
            selection.merge_strategy,
        )
        final_contract = final_preview.get("selection_contract")
        if (
            canonical_digest(final_asset.raw) != manifest_sha256
            or final_registry.digest != binding_registry_sha256
            or not isinstance(final_contract, Mapping)
            or _json_snapshot(final_contract, label="final selection contract")
            != selection_contract
            or final_preview.get("selection_contract_sha256")
            != selection.selection_contract_sha256
            or final_preview.get("model_load_ready") is not True
        ):
            raise InferenceRuntimeError(
                "Checkpoint/binding/profile identity changed while sealing launch contract"
            )
        final_runtime_dependency = _validate_runtime_dependency(
            self.registry,
            self.settings,
            implementation_sha256=self.implementation_sha256,
            legacy_implementation_sha256=self._legacy_implementation_sha256,
        )
        if final_runtime_dependency != runtime_dependency:
            raise InferenceRuntimeError(
                "Runtime profile/dependency changed while sealing launch contract"
            )
        return _ValidatedCheckpoint(
            asset=final_asset,
            binding=reloaded_binding,
            manifest_sha256=manifest_sha256,
            model_sha256=actual["model"],
            norm_sha256=actual["normalization"],
            metadata_path=metadata_path,
            metadata_sha256=actual["metadata"],
            binding_registry_sha256=binding_registry_sha256,
            selection_contract=selection_contract,
            binding_identity=_json_snapshot(
                binding_identity, label="inference binding identity"
            ),
            profile_identity=_profile_identity(selection_contract),
            server_identity=server_identity,
            runtime_dependency=final_runtime_dependency,
        )

    def load(self, selection: InferenceSelection) -> None:
        with self._lock:
            if self._process is not None:
                if (
                    self._loaded_selection == selection
                    and self._process.poll() is None
                ):
                    return
                raise InferenceStateError(
                    "Unload the adapter-owned model server before loading another selection"
                )

            validated = self._validate_checkpoint(selection)
            runtime_paths = self._prepare_runtime_paths(selection, validated)
            host = LOOPBACK_HOST
            port = self._reserve_loopback_port()
            command = self._server_command(
                selection, validated, runtime_paths, host=host, port=port
            )
            environment = self._server_environment(runtime_paths)
            log_handle = runtime_paths.server_log.open("ab", buffering=0)
            process: subprocess.Popen[bytes] | None = None
            process_group_id: int | None = None
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(self.paths.root),
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
                process_group_id = self._capture_owned_process_group(process)
                self._process = process
                self._process_group_id = process_group_id
                self._log_handle = log_handle
                self._runtime_paths = runtime_paths
                self._host = host
                self._port = port
                self._log(
                    f"PI0.5 server starting for {selection.asset_identity} "
                    f"on {host}:{port} (pid={process.pid})"
                )
                self._wait_until_ready(selection, runtime_paths, process, host, port)
                self._loaded_selection = selection
                self._log(
                    f"PI0.5 server ready for exact selection {selection.display_identity}"
                )
            except Exception:
                if process is not None:
                    if process_group_id is None:
                        # PGID capture is the trust boundary for group signalling.
                        # If that invariant failed, kill only the Popen child we
                        # unquestionably own and never guess at a process group.
                        self._terminate_uncaptured_leader(process)
                    else:
                        self._terminate_owned_process(process, process_group_id)
                self._clear_process_state(close_log=True)
                raise

    def transport_preflight(self, selection: InferenceSelection) -> None:
        with self._lock:
            process, runtime_paths, host, port = self._require_loaded(selection)
            try:
                ready = _read_runtime_json(
                    runtime_paths.ready_file, label="PI0.5 server ready file"
                )
                self._validate_identity_document(
                    ready,
                    selection,
                    process=process,
                    runtime_paths=runtime_paths,
                    host=host,
                    port=port,
                )
                self._health_check(host, port)

                result_file = runtime_paths.state_dir / (
                    f"transport_preflight_{uuid.uuid4().hex}.json"
                )
                command = self._preflight_command(
                    selection,
                    runtime_paths,
                    host=host,
                    port=port,
                    result_file=result_file,
                )
                probe = subprocess.Popen(
                    command,
                    cwd=str(self.paths.root),
                    env=self._server_environment(runtime_paths),
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_handle or subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
                probe_group_id: int | None = None
                try:
                    probe_group_id = self._capture_owned_process_group(probe)
                    try:
                        return_code = probe.wait(timeout=120.0)
                    except subprocess.TimeoutExpired as exc:
                        raise InferenceRuntimeError(
                            "Synthetic three-camera transport preflight timed out"
                        ) from exc
                finally:
                    # wait() observes only the preflight leader.  The client and any
                    # libraries it starts own a new session, so verify that its entire
                    # process group is empty even when the leader already exited.
                    if probe_group_id is None:
                        self._terminate_uncaptured_leader(probe)
                    else:
                        self._terminate_owned_process(probe, probe_group_id)
                if return_code != 0:
                    raise InferenceRuntimeError(
                        f"Synthetic three-camera transport preflight exited {return_code}"
                    )
                result = _read_runtime_json(
                    result_file, label="PI0.5 transport preflight result"
                )
                self._validate_preflight_result(
                    result,
                    selection,
                    process=process,
                    runtime_paths=runtime_paths,
                    host=host,
                    port=port,
                )
                self._transport_preflight_selection = selection
                self._log(f"Synthetic 3-camera / 14D -> {result['actions_shape']} preflight passed")
            except Exception:
                # A live server with an unverified or stale transport identity is not
                # reusable.  Tear down only the process group owned by this adapter.
                process_group_id = self._process_group_id
                if process_group_id is None:
                    raise InferenceRuntimeError(
                        "Adapter-owned server lost its process-group identity"
                    )
                self._terminate_owned_process(process, process_group_id)
                self._clear_process_state(close_log=True)
                raise

    def restore_start_pose(self, selection: InferenceSelection) -> None:
        with self._lock:
            if self._client_process is not None:
                raise InferenceStateError(
                    "Cannot restore while the rollout client is running"
                )
            standalone = self._process is None
            context = (self._standalone_restore_context(selection) if standalone
                       else self._active_control_context(selection))
            self._require_robot_runtime_settings()
            self._acquire_hardware_locks()
            self._restored_selection = None
            self._restored_contract_sha256 = None
            try:
                self._run_start_pose_restore(context)
                # A checkpoint/profile switch while positioning must not authorize a
                # later Start.  Re-read the exact selection after the restore script
                # has closed its robot connection.
                if standalone:
                    self._standalone_restore_context(selection, artifact_dir=context.artifact_dir)
                else:
                    self._active_control_context(selection)
            except BaseException:
                self._release_hardware_locks()
                raise
            self._restored_selection = selection
            self._restored_contract_sha256 = selection.selection_contract_sha256
            self._active_selection = selection
            self._log(
                "Training-derived start pose restored for exact selection "
                f"{selection.display_identity}"
            )
            if standalone:
                # A pose-only action must not hold the robot while no model is loaded.
                # Start will verify a fresh restore under its own continuous lock.
                self._release_hardware_locks()

    def _standalone_restore_context(
        self, selection: InferenceSelection, *, artifact_dir: Path | None = None
    ) -> _RestoreContext:
        """Resolve and seal a pose-only run without loading weights or opening cameras."""
        model, asset_id = self._selection_parts(selection)
        asset = load_checkpoint_asset(self.paths, selection.project_id, model, asset_id)
        preview = inference_preview(self.registry, selection.project_id, asset, selection.merge_strategy)
        contract = preview.get("selection_contract")
        caps = preview.get("capabilities", {})
        if (not isinstance(contract, Mapping)
                or canonical_digest(contract) != selection.selection_contract_sha256
                or preview.get("selection_contract_sha256") != selection.selection_contract_sha256
                or preview.get("real_launch_ready") is not True
                or not all(caps.get(k) is True for k in (
                    "start_pose_ready", "active_control_ready", "global_lock_ready"))
                or _source_fingerprint(RUNTIME_ADAPTER_ID) != self.implementation_sha256):
            raise InferenceRuntimeError("起始位或机械臂配置已变化，请重新选择当前任务")
        bindings = load_inference_bindings(self.paths, selection.project_id)
        binding = bindings.get(model, asset_id)
        if binding is None:
            raise InferenceRuntimeError("所选任务缺少机械臂配置")
        robot_id = _binding_identity(binding)["robot_profile_id"]
        robot = self.registry.load_profile("robots", robot_id)
        if (robot.digest != contract.get("robot_profile_sha256")
                or robot.raw.get("execution_ready") is not True
                or robot.raw.get("active_control_ready") is not True):
            raise InferenceRuntimeError("机械臂配置与起始位不匹配")
        pose = self._parse_start_pose_contract(contract.get("start_pose_contract"))
        if artifact_dir is None:
            run_id = "pose_restore_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
            artifact_dir = self.paths.artifact_root(selection.project_id) / "pose_restore" / run_id
            self.paths.require_no_symlink_components(artifact_dir)
            artifact_dir.mkdir(parents=True, exist_ok=False)
            self._atomic_write_json(artifact_dir / "resolved_config.json", {
                "kind": "standalone_pose_restore", "run_id": run_id,
                "selection_contract_sha256": selection.selection_contract_sha256,
                "selection_contract": contract, "robot_profile": robot.raw,
                "runtime_implementation_sha256": self.implementation_sha256,
                "model_loaded": False,
            })
        return _RestoreContext(artifact_dir, contract, robot.raw, pose)

    def start_rollout(self, selection: InferenceSelection, *, record_capture: bool = True) -> None:
        with self._lock:
            context = self._active_control_context(selection)
            self._require_robot_runtime_settings()
            if self._client_process is not None:
                if self._client_process.poll() is None:
                    raise InferenceStateError("A rollout client is already running")
                self._clear_client_process_state(close_log=True)
                self._release_hardware_locks()
                raise InferenceRuntimeError(
                    "The previous rollout client exited unexpectedly; Restore is required"
                )
            if self._rollout_attempt is not None:
                raise InferenceStateError(
                    "Finalize, review, and commit the previous rollout before starting another"
                )
            if (
                self._restored_selection != selection
                or self._restored_contract_sha256
                != selection.selection_contract_sha256
                or self._hardware_lock_handle is None
                or self._legacy_hardware_lock_handle is None
            ):
                raise InferenceStateError(
                    "Restore the training-derived start pose for this exact checkpoint "
                    "before Start"
                )

            model_id, asset_id = self._selection_parts(selection)
            attempt = None
            if record_capture:
                attempt = self._rollout_manager().begin(
                    selection.project_id, context.asset.task_type_id, model_id, asset_id,
                    selection.selection_contract_sha256, self._expected_server_metadata(context)["canonical_prompt"],
                )
            run_id = attempt.run_id if attempt else "live_" + uuid.uuid4().hex
            expected_contract = self._expected_server_metadata(context)
            expected_contract_path = (attempt.root / "expected_server_metadata.json" if attempt
                else context.runtime_paths.artifact_dir / f"{run_id}_expected_server_metadata.json")
            self._atomic_write_json(expected_contract_path, expected_contract)
            os.chmod(expected_contract_path, 0o444)
            command = self._client_command(
                context,
                expected_contract_path=expected_contract_path,
                capture_dir=attempt.capture_dir if attempt else None,
            )
            environment = self._client_environment(context.runtime_paths)
            log_path = (
                context.runtime_paths.artifact_dir
                / f"rollout_client_{run_id}.log"
            )
            log_handle = log_path.open("ab", buffering=0)
            process: subprocess.Popen[bytes] | None = None
            process_group_id: int | None = None
            self._rollout_attempt = attempt
            self._rollout_finalized = False
            self._rollout_accepted = False
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(self.paths.root),
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
                process_group_id = self._capture_owned_process_group(process)
                self._client_process = process
                self._client_process_group_id = process_group_id
                self._client_log_handle = log_handle
                self._client_log_path = log_path
                self._active_selection = selection
                self._wait_for_client_ready(process, log_path)
            except BaseException:
                if process is not None:
                    if process_group_id is None:
                        self._terminate_uncaptured_leader(process)
                    else:
                        self._terminate_rollout_client(process, process_group_id)
                self._clear_client_process_state(close_log=True)
                self._release_hardware_locks()
                self._reset_rollout_state()
                raise
            self._log(
                f"Rollout client is running for {selection.display_identity}; "
                f"capture staging={attempt.root if attempt else 'disabled (live inference only)'}"
            )

    def stop_rollout(self) -> None:
        with self._lock:
            process = self._client_process
            process_group_id = self._client_process_group_id
            if process is not None:
                if process_group_id is None:
                    raise InferenceRuntimeError(
                        "Adapter-owned rollout client has no captured process-group identity"
                    )
                self._terminate_rollout_client(process, process_group_id)
                self._clear_client_process_state(close_log=True)
                self._log(
                    "Rollout client stopped; "
                    "model server remains loaded"
                )
            else:
                self._clear_client_process_state(close_log=True)
            self._release_hardware_locks()

    def finalize_rollout(self) -> None:
        with self._lock:
            if self._client_process is not None:
                raise InferenceStateError("Stop the rollout client before finalizing")
            if self._rollout_attempt is None:
                raise InferenceStateError("No rollout capture is awaiting finalization")
            self._rollout_manager().finalize(self._rollout_attempt)
            self._rollout_finalized = True
            self._log(f"Rollout capture finalized: {self._rollout_attempt.run_id}")

    def review_rollout(
        self,
        accepted: bool = True,
        score: float | int | None = None,
        note: str = "",
    ) -> bool:
        with self._lock:
            if self._rollout_attempt is None or not self._rollout_finalized:
                raise InferenceStateError("Finalize the rollout before review")
            attempt = self._rollout_attempt
            manager = self._rollout_manager()
            manager.review(attempt, accepted=accepted, score=score, note=note)
            if not accepted:
                destination = manager.commit(attempt)
                self._reset_rollout_state()
                self._log(f"Rejected rollout moved to quarantine: {destination}")
                return False
            self._rollout_accepted = True
            self._log(f"Rollout accepted in review: {attempt.run_id}")
            return True

    def commit_rollout(self) -> None:
        with self._lock:
            if (
                self._rollout_attempt is None
                or not self._rollout_finalized
                or not self._rollout_accepted
            ):
                raise InferenceStateError(
                    "Only a finalized and accepted rollout can be committed"
                )
            destination = self._rollout_manager().commit(self._rollout_attempt)
            self._reset_rollout_state()
            self._log(f"Accepted rollout committed: {destination}")

    def request_takeover(self) -> None:
        self._active_control_unavailable("request_takeover")

    def finish_takeover(self) -> None:
        self._active_control_unavailable("finish_takeover")

    def unload(self) -> None:
        with self._lock:
            # Stop future robot sends and finish the capture writer before removing
            # the policy server it depends on.  A normal Stop leaves that server up;
            # only explicit Unload/Shutdown reaches the code below.
            self.stop_rollout()
            process = self._process
            if process is None:
                self._clear_process_state(close_log=True)
                return
            process_group_id = self._process_group_id
            if process_group_id is None:
                raise InferenceRuntimeError(
                    "Adapter-owned server has no captured process-group identity"
                )
            self._terminate_owned_process(process, process_group_id)
            self._clear_process_state(close_log=True)
            self._log("Adapter-owned PI0.5 server unloaded")

    def shutdown(self) -> None:
        # Deliberately idempotent: GUI close/fault recovery may call this after unload.
        self.unload()

    def _selection_parts(self, selection: InferenceSelection) -> tuple[str, str]:
        if selection.project_id != "logistics":
            raise InferenceStateError(
                "LogisticsPi05RuntimeAdapter only accepts the logistics project"
            )
        if selection.merge_strategy not in ("legacy", "rtc_prefix"):
            raise InferenceStateError(
                "This model-server adapter has no reviewed RTC implementation"
            )
        parts = selection.asset_identity.split("/")
        if len(parts) != 2 or not all(parts):
            raise InferenceStateError(
                "asset_identity must be the exact '<model_id>/<asset_id>' selection"
            )
        from .hard_sft_contract import strategy_for
        if selection.merge_strategy != strategy_for(parts[0]):
            raise InferenceStateError("Checkpoint execution strategy mismatch")
        return parts[0], parts[1]

    def _asset_relative_file(
        self, asset: CheckpointAsset, value: Any, *, label: str
    ) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise InferenceRuntimeError(f"{label} must be a non-empty string")
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise InferenceRuntimeError(f"{label} must be asset-relative")
        asset_root = asset.manifest_path.parent.resolve(strict=True)
        candidate = asset_root / relative
        try:
            candidate.resolve(strict=False).relative_to(asset_root)
        except (OSError, RuntimeError, ValueError) as exc:
            raise InferenceRuntimeError(f"{label} escapes its asset directory") from exc
        self.paths.require_no_symlink_components(candidate)
        return candidate

    @staticmethod
    def _sha256_value(value: Any, *, label: str) -> str:
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise InferenceRuntimeError(f"{label} must be a lowercase SHA-256 digest")
        return value

    def _prepare_runtime_paths(
        self,
        selection: InferenceSelection,
        validated: _ValidatedCheckpoint,
    ) -> _RuntimePaths:
        dependency = validated.runtime_dependency
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = f"pi05_server_{timestamp}_{uuid.uuid4().hex[:8]}"
        run_dir = self.paths.run_dir(selection.project_id, "inference", run_id)
        artifact_dir = (
            self.paths.artifact_root(selection.project_id)
            / "inference_runtime"
            / run_id
        )
        state_dir = self.paths.storage_path(
            Path("state/runtime/sessions") / run_id
        )
        model_id, asset_id = self._selection_parts(selection)
        cache_dir = self.paths.storage_path(
            Path("state/runtime/cache") / selection.project_id / model_id / asset_id
        )
        for directory in (run_dir, artifact_dir, state_dir, cache_dir):
            directory.mkdir(parents=True, exist_ok=False if directory == run_dir else True)
            self.paths.require_no_symlink_components(directory)
        from .logistics_pi05_server import create_pinned_source_snapshot

        source_snapshot = create_pinned_source_snapshot(
            self.paths,
            self.settings.bundle_root,
            dependency.bundle_manifest_sha256,
            state_dir / "source_snapshot",
        )
        launch_contract = self._launch_contract_payload(
            selection,
            validated,
            run_id=run_id,
            source_snapshot=source_snapshot,
        )
        launch_contract_sha256 = canonical_digest(launch_contract)
        launch_contract_file = state_dir / "launch_contract.json"
        self._atomic_write_json(launch_contract_file, launch_contract)
        os.chmod(launch_contract_file, 0o444)
        runtime_paths = _RuntimePaths(
            run_id=run_id,
            run_dir=run_dir,
            artifact_dir=artifact_dir,
            state_dir=state_dir,
            cache_dir=cache_dir,
            ready_file=state_dir / "server_ready.json",
            server_log=artifact_dir / "model_server.log",
            launch_contract_file=launch_contract_file,
            launch_contract_sha256=launch_contract_sha256,
            ready_identity=launch_contract["ready_identity"],
            source_snapshot=source_snapshot,
            runtime_dependency=dependency,
        )
        launch_manifest = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            **self._identity(selection),
            "asset_manifest_sha256": validated.manifest_sha256,
            "model_sha256": validated.model_sha256,
            "norm_sha256": validated.norm_sha256,
            "metadata_sha256": validated.metadata_sha256,
            "binding_registry_sha256": validated.binding_registry_sha256,
            "binding_identity_sha256": canonical_digest(validated.binding_identity),
            "profile_identity_sha256": canonical_digest(validated.profile_identity),
            "launch_contract_sha256": launch_contract_sha256,
            "runtime_settings": {
                "model_python": str(self.settings.model_python),
                "bundle_root": str(self.settings.bundle_root),
                "device": self.settings.device,
                "source_path": str(self.settings.source_path),
            },
            "runtime_dependency": {
                "profile_id": dependency.profile_id,
                "profile_sha256": dependency.profile_sha256,
                "bundle_manifest_sha256": dependency.bundle_manifest_sha256,
                "tokenizer_sha256": dependency.tokenizer_sha256,
                "source_sha256": dict(dependency.source_sha256),
                "python_environment": dependency.python_environment,
                "profile_dependency": dependency.profile_dependency,
                "source_snapshot": source_snapshot,
            },
            "storage": {
                "run_dir": str(run_dir),
                "artifact_dir": str(artifact_dir),
                "state_dir": str(state_dir),
                "cache_dir": str(cache_dir),
                "launch_contract_file": str(launch_contract_file),
            },
            "hardware_accessed": False,
            "active_control_available": False,
        }
        self._atomic_write_json(run_dir / "runtime_launch.json", launch_manifest)
        return runtime_paths

    def _launch_contract_payload(
        self,
        selection: InferenceSelection,
        validated: _ValidatedCheckpoint,
        *,
        run_id: str,
        source_snapshot: Mapping[str, Any],
    ) -> dict[str, Any]:
        dependency = validated.runtime_dependency
        runtime_identity = self._identity(selection)
        from .prompt_overrides import metadata as prompt_metadata
        server_identity = prompt_metadata(validated.server_identity, selection.runtime_prompts)
        conflicts = [
            key for key in set(runtime_identity).intersection(server_identity)
            if runtime_identity[key] != server_identity[key]
        ]
        if conflicts:
            raise InferenceRuntimeError(
                "Parent runtime/server identities conflict: " + ", ".join(conflicts)
            )
        binding_identity = _json_snapshot(
            validated.binding_identity, label="launch binding identity"
        )
        profile_identity = _json_snapshot(
            validated.profile_identity, label="launch profile identity"
        )
        ready_identity = {
            **server_identity,
            **runtime_identity,
            "binding_registry_sha256": validated.binding_registry_sha256,
            "binding_identity_sha256": canonical_digest(binding_identity),
            "profile_identity_sha256": canonical_digest(profile_identity),
            "run_id": run_id,
            "source_snapshot_sha256": source_snapshot["manifest_sha256"],
            "source_snapshot_file_count": source_snapshot["file_count"],
            "bundle_manifest_sha256": source_snapshot[
                "bundle_manifest_sha256"
            ],
            "tokenizer_sha256": dependency.tokenizer_sha256,
            "runtime_dependency_sha256": canonical_digest(
                dependency.profile_dependency
            ),
            "python_implementation": dependency.python_environment[
                "implementation"
            ],
            "python_version": dependency.python_environment["version"],
            "python_distribution_map_sha256": dependency.python_environment[
                "distribution_map_sha256"
            ],
            "python_distribution_count": dependency.python_environment[
                "distribution_count"
            ],
            "transformers_destination_sha256": canonical_digest(
                dependency.python_environment[
                    "transformers_destination_sha256"
                ]
            ),
        }
        return {
            "schema_version": 1,
            "contract_type": "logistics_pi05_parent_validated_launch_v1",
            "ready_identity": ready_identity,
            "selection_contract": _json_snapshot(
                validated.selection_contract, label="launch selection contract"
            ),
            "binding_identity": binding_identity,
            "profile_identity": profile_identity,
            "source_snapshot": _json_snapshot(
                source_snapshot, label="launch source snapshot"
            ),
            "python_environment": _json_snapshot(
                dependency.python_environment,
                label="launch Python environment",
            ),
            "runtime_dependency": _json_snapshot(
                dependency.profile_dependency,
                label="launch runtime profile dependency",
            ),
        }

    def _identity(self, selection: InferenceSelection) -> dict[str, Any]:
        model_id, asset_id = self._selection_parts(selection)
        strategy_id, strategy_digest = self.strategy_fingerprint(
            selection.merge_strategy
        )
        return {
            "project_id": selection.project_id,
            "model_id": model_id,
            "asset_id": asset_id,
            "asset_identity": selection.asset_identity,
            "merge_strategy": selection.merge_strategy,
            "selection_contract_sha256": selection.selection_contract_sha256,
            "runtime_adapter_id": self.adapter_id,
            "runtime_implementation_sha256": self.implementation_sha256,
            "strategy_adapter_id": strategy_id,
            "strategy_implementation_sha256": strategy_digest,
        }

    def _server_command(
        self,
        selection: InferenceSelection,
        validated: _ValidatedCheckpoint,
        runtime_paths: _RuntimePaths,
        *,
        host: str,
        port: int,
    ) -> list[str]:
        identity = self._identity(selection)
        return [
            str(self.settings.model_python),
            "-P",
            "-m",
            "chenjiahui_platform.logistics_pi05_server",
            "--workspace-root",
            str(self.paths.root),
            "--bundle-root",
            str(self.settings.bundle_root),
            "--project-id",
            str(identity["project_id"]),
            "--model-id",
            str(identity["model_id"]),
            "--asset-id",
            str(identity["asset_id"]),
            "--host",
            host,
            "--port",
            str(port),
            "--device",
            self.settings.device,
            "--selection-contract-sha256",
            str(identity["selection_contract_sha256"]),
            "--runtime-adapter-id",
            str(identity["runtime_adapter_id"]),
            "--runtime-implementation-sha256",
            str(identity["runtime_implementation_sha256"]),
            "--strategy-adapter-id",
            str(identity["strategy_adapter_id"]),
            "--strategy-implementation-sha256",
            str(identity["strategy_implementation_sha256"]),
            "--run-id",
            runtime_paths.run_id,
            "--ready-file",
            str(runtime_paths.ready_file),
            "--launch-contract-file",
            str(runtime_paths.launch_contract_file),
            "--launch-contract-sha256",
            runtime_paths.launch_contract_sha256,
        ]

    def _preflight_command(
        self,
        selection: InferenceSelection,
        runtime_paths: _RuntimePaths,
        *,
        host: str,
        port: int,
        result_file: Path,
    ) -> list[str]:
        identity = self._identity(selection)
        command = [
            str(self.settings.model_python),
            "-P",
            "-m",
            "chenjiahui_platform.logistics_pi05_server",
            "--preflight-client",
            "--workspace-root",
            str(self.paths.root),
            "--bundle-root",
            str(self.settings.bundle_root),
            "--host",
            host,
            "--port",
            str(port),
            "--device",
            self.settings.device,
            "--project-id",
            str(identity["project_id"]),
            "--model-id",
            str(identity["model_id"]),
            "--asset-id",
            str(identity["asset_id"]),
            "--selection-contract-sha256",
            str(identity["selection_contract_sha256"]),
            "--runtime-adapter-id",
            str(identity["runtime_adapter_id"]),
            "--runtime-implementation-sha256",
            str(identity["runtime_implementation_sha256"]),
            "--strategy-adapter-id",
            str(identity["strategy_adapter_id"]),
            "--strategy-implementation-sha256",
            str(identity["strategy_implementation_sha256"]),
            "--run-id",
            runtime_paths.run_id,
            "--result-file",
            str(result_file),
            "--launch-contract-file",
            str(runtime_paths.launch_contract_file),
            "--launch-contract-sha256",
            runtime_paths.launch_contract_sha256,
        ]
        return command

    def _server_environment(self, runtime_paths: _RuntimePaths) -> dict[str, str]:
        environment = dict(os.environ)
        environment.pop("PYTHONHOME", None)
        environment.pop("PYTHONUSERBASE", None)
        cache_dir = runtime_paths.cache_dir
        pycache = cache_dir / "pycache"
        hf_home = cache_dir / "huggingface"
        torch_home = cache_dir / "torch"
        openpi_home = cache_dir / "openpi"
        temporary_dir = runtime_paths.state_dir / "tmp"
        auxiliary_caches = {
            "TRITON_CACHE_DIR": cache_dir / "triton",
            "TORCHINDUCTOR_CACHE_DIR": cache_dir / "torchinductor",
            "CUDA_CACHE_PATH": cache_dir / "cuda",
            "NUMBA_CACHE_DIR": cache_dir / "numba",
            "MPLCONFIGDIR": cache_dir / "matplotlib",
            "UV_CACHE_DIR": cache_dir / "uv",
            "WANDB_CACHE_DIR": cache_dir / "wandb",
        }
        xdg_state = runtime_paths.state_dir / "xdg_state"
        xdg_data = runtime_paths.state_dir / "xdg_data"
        xdg_config = runtime_paths.state_dir / "xdg_config"
        for directory in (
            pycache,
            hf_home,
            torch_home,
            openpi_home,
            temporary_dir,
            xdg_state,
            xdg_data,
            xdg_config,
            *auxiliary_caches.values(),
        ):
            directory.mkdir(parents=True, exist_ok=True)
            self.paths.require_no_symlink_components(directory)
        self._seed_openpi_tokenizer(openpi_home, runtime_paths.runtime_dependency)
        environment.update(
            {
                "CHENJIAHUI_ROOT": str(self.paths.root),
                "CHENJIAHUI_RUNTIME_RUN_DIR": str(runtime_paths.run_dir),
                "CHENJIAHUI_RUNTIME_ARTIFACT_DIR": str(runtime_paths.artifact_dir),
                "CHENJIAHUI_RUNTIME_STATE_DIR": str(runtime_paths.state_dir),
                "CHENJIAHUI_RUNTIME_CACHE_DIR": str(cache_dir),
                "XDG_CACHE_HOME": str(cache_dir),
                "HF_HOME": str(hf_home),
                "HUGGINGFACE_HUB_CACHE": str(hf_home / "hub"),
                "TRANSFORMERS_CACHE": str(hf_home / "transformers"),
                "TORCH_HOME": str(torch_home),
                "OPENPI_DATA_HOME": str(openpi_home),
                "TMPDIR": str(temporary_dir),
                "XDG_STATE_HOME": str(xdg_state),
                "XDG_DATA_HOME": str(xdg_data),
                "XDG_CONFIG_HOME": str(xdg_config),
                "WANDB_DIR": str(runtime_paths.artifact_dir),
                "WANDB_MODE": "offline",
                "PYTHONPYCACHEPREFIX": str(pycache),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "PYTHONSAFEPATH": "1",
                "PYTHONPATH": str(self.paths.root / "src"),
                **{name: str(path) for name, path in auxiliary_caches.items()},
            }
        )
        return environment

    def _seed_openpi_tokenizer(
        self, openpi_home: Path, dependency: RuntimeDependency
    ) -> None:
        destination = openpi_home / "big_vision/paligemma_tokenizer.model"
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.paths.require_no_symlink_components(destination.parent)
        if destination.exists():
            if (
                destination.is_symlink()
                or not destination.is_file()
                or _sha256_file(destination) != dependency.tokenizer_sha256
            ):
                raise InferenceRuntimeError(
                    f"Contained OpenPI tokenizer cache is stale: {destination}"
                )
            return

        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".paligemma_tokenizer.", suffix=".tmp", dir=destination.parent
        )
        temporary = Path(temporary_name)
        try:
            with dependency.tokenizer_path.open("rb") as source, os.fdopen(
                descriptor, "wb"
            ) as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            if _sha256_file(temporary) != dependency.tokenizer_sha256:
                raise InferenceRuntimeError(
                    "Contained tokenizer copy failed its pinned SHA-256 check"
                )
            os.chmod(temporary, 0o444)
            try:
                os.replace(temporary, destination)
            except OSError:
                # A concurrent identical model-server setup may have published first.
                if (
                    destination.is_symlink()
                    or not destination.is_file()
                    or _sha256_file(destination)
                    != dependency.tokenizer_sha256
                ):
                    raise
                temporary.unlink(missing_ok=True)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def _wait_until_ready(
        self,
        selection: InferenceSelection,
        runtime_paths: _RuntimePaths,
        process: subprocess.Popen[bytes],
        host: str,
        port: int,
    ) -> None:
        deadline = time.monotonic() + 600.0
        last_error = "ready file has not appeared"
        while time.monotonic() < deadline:
            return_code = process.poll()
            if return_code is not None:
                raise InferenceRuntimeError(
                    f"PI0.5 server exited before ready (exit={return_code}); "
                    f"see {runtime_paths.server_log}"
                )
            if runtime_paths.ready_file.is_file():
                ready = _read_runtime_json(
                    runtime_paths.ready_file, label="PI0.5 server ready file"
                )
                # The server publishes this file atomically.  Once present, malformed
                # JSON or an identity mismatch is fatal rather than a transient retry.
                self._validate_identity_document(
                    ready,
                    selection,
                    process=process,
                    runtime_paths=runtime_paths,
                    host=host,
                    port=port,
                )
                try:
                    self._health_check(host, port)
                    return
                except (HTTPError, URLError, OSError) as exc:
                    last_error = str(exc)
            time.sleep(0.1)
        raise InferenceRuntimeError(
            f"PI0.5 server readiness timed out: {last_error}; "
            f"see {runtime_paths.server_log}"
        )

    def _validate_identity_document(
        self,
        value: Mapping[str, Any],
        selection: InferenceSelection,
        *,
        process: subprocess.Popen[bytes],
        runtime_paths: _RuntimePaths,
        host: str,
        port: int,
    ) -> None:
        expected = {
            "schema_version": 1,
            "status": "ready",
            "preflight_passed": True,
            **runtime_paths.ready_identity,
            "launch_contract_sha256": runtime_paths.launch_contract_sha256,
            "run_id": runtime_paths.run_id,
            "host": host,
            "port": port,
            "pid": process.pid,
        }
        mismatches = [
            key for key, expected_value in expected.items()
            if value.get(key) != expected_value
        ]
        if mismatches:
            raise InferenceRuntimeError(
                "PI0.5 server identity mismatch: " + ", ".join(mismatches)
            )

    @staticmethod
    def _health_check(host: str, port: int) -> None:
        request = Request(
            f"http://{host}:{port}/healthz",
            headers={"Connection": "close"},
            method="GET",
        )
        with urlopen(request, timeout=1.0) as response:
            status = response.getcode()
            response.read(64)
        if status != 200:
            raise InferenceRuntimeError(
                f"PI0.5 loopback health check returned HTTP {status}"
            )

    def _validate_preflight_result(
        self,
        result: Mapping[str, Any],
        selection: InferenceSelection,
        *,
        process: subprocess.Popen[bytes],
        runtime_paths: _RuntimePaths,
        host: str,
        port: int,
    ) -> None:
        identity = {
            "schema_version": 1,
            **runtime_paths.ready_identity,
            "launch_contract_sha256": runtime_paths.launch_contract_sha256,
            "run_id": runtime_paths.run_id,
            "host": host,
            "port": port,
            "pid": process.pid,
        }
        identity_mismatches = [
            key for key, expected in identity.items() if result.get(key) != expected
        ]
        status_ok = result.get("status") == "passed"
        roles = result.get("camera_roles")
        state_shape = result.get("state_shape")
        actions_shape = result.get("actions_shape")
        if (
            identity_mismatches
            or result.get("preflight_passed") is not True
            or result.get("preflight_client_passed") is not True
            or not status_ok
            or roles != list(CAMERA_ROLES)
            or state_shape != [STATE_DIM]
            or actions_shape != [runtime_paths.ready_identity.get('action_horizon', ACTION_HORIZON), ACTION_DIM]
            or result.get("actions_finite") is not True
        ):
            details = identity_mismatches or ["synthetic transport contract"]
            raise InferenceRuntimeError(
                "PI0.5 transport preflight result mismatch: " + ", ".join(details)
            )

    def _require_loaded(
        self, selection: InferenceSelection
    ) -> tuple[subprocess.Popen[bytes], _RuntimePaths, str, int]:
        if (
            self._process is None
            or self._runtime_paths is None
            or self._host is None
            or self._port is None
            or self._loaded_selection != selection
            or self._process.poll() is not None
        ):
            raise InferenceStateError(
                "Exact selected checkpoint is not loaded in an adapter-owned server"
            )
        return self._process, self._runtime_paths, self._host, self._port

    def _active_control_context(
        self, selection: InferenceSelection
    ) -> _ActiveControlContext:
        process, runtime_paths, host, port = self._require_loaded(selection)
        if self._transport_preflight_selection != selection:
            raise InferenceStateError(
                "The exact loaded checkpoint has not passed transport preflight"
            )
        ready = _read_runtime_json(
            runtime_paths.ready_file, label="PI0.5 server ready file"
        )
        self._validate_identity_document(
            ready,
            selection,
            process=process,
            runtime_paths=runtime_paths,
            host=host,
            port=port,
        )
        self._health_check(host, port)

        launch = _read_runtime_json(
            runtime_paths.launch_contract_file,
            label="PI0.5 launch contract",
        )
        sealed_contract = launch.get("selection_contract")
        if not isinstance(sealed_contract, Mapping):
            raise InferenceRuntimeError("Launch contract has no sealed selection contract")
        sealed_contract = _json_snapshot(
            sealed_contract, label="sealed active-control selection contract"
        )
        if (
            canonical_digest(sealed_contract)
            != selection.selection_contract_sha256
        ):
            raise InferenceRuntimeError(
                "Sealed active-control selection contract digest mismatch"
            )

        model_id, asset_id = self._selection_parts(selection)
        asset = load_checkpoint_asset(
            self.paths, selection.project_id, model_id, asset_id
        )
        preview = inference_preview(
            self.registry, selection.project_id, asset, selection.merge_strategy
        )
        current_contract = preview.get("selection_contract")
        capabilities = preview.get("capabilities")
        active_ready = bool(
            preview.get("active_control_ready") is True
            or (
                isinstance(capabilities, Mapping)
                and capabilities.get("active_control_ready") is True
            )
        )
        if (
            not isinstance(current_contract, Mapping)
            or _json_snapshot(
                current_contract, label="current active-control selection contract"
            )
            != sealed_contract
            or preview.get("selection_contract_sha256")
            != selection.selection_contract_sha256
            or preview.get("model_load_ready") is not True
            or preview.get("real_launch_ready") is not True
            or not active_ready
        ):
            blockers = preview.get("real_launch_blockers")
            details = "; ".join(str(item) for item in blockers or ())
            raise InferenceRuntimeError(
                "Exact selection is not approved for active control"
                + (f": {details}" if details else "")
            )
        if canonical_digest(asset.raw) != sealed_contract.get(
            "asset_manifest_sha256"
        ):
            raise InferenceRuntimeError(
                "Checkpoint manifest changed after model-server load"
            )

        binding_identity = launch.get("binding_identity")
        if not isinstance(binding_identity, Mapping):
            raise InferenceRuntimeError("Launch contract has no binding identity")
        robot_profile_id = binding_identity.get("robot_profile_id")
        if not isinstance(robot_profile_id, str) or not robot_profile_id:
            raise InferenceRuntimeError("Binding has no robot profile identity")
        robot_document = self.registry.load_profile("robots", robot_profile_id)
        robot_profile = _json_snapshot(
            robot_document.raw, label="active robot profile"
        )
        if (
            robot_document.digest != sealed_contract.get("robot_profile_sha256")
            or robot_profile.get("profile_id") != robot_profile_id
            or robot_profile.get("execution_ready") is not True
            or robot_profile.get("active_control_ready") is not True
        ):
            raise InferenceRuntimeError(
                "Exact robot profile is not reviewed for active control"
            )
        start_pose = self._parse_start_pose_contract(
            sealed_contract.get("start_pose_contract")
        )
        return _ActiveControlContext(
            process=process,
            runtime_paths=runtime_paths,
            host=host,
            port=port,
            selection_contract=sealed_contract,
            asset=asset,
            robot_profile=robot_profile,
            start_pose=start_pose,
        )

    @staticmethod
    def _parse_start_pose_contract(value: Any) -> _StartPoseContract:
        if not isinstance(value, Mapping):
            raise ConfigError(
                "selection_contract.start_pose_contract is required for active control"
            )
        raw_pose = value.get("pose")
        if not isinstance(raw_pose, list) or len(raw_pose) != STATE_DIM:
            raise ConfigError("start_pose_contract.pose must contain exactly 14 values")
        pose: list[float] = []
        for index, item in enumerate(raw_pose):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ConfigError(
                    f"start_pose_contract.pose[{index}] must be numeric"
                )
            numeric = float(item)
            if not math.isfinite(numeric):
                raise ConfigError(
                    f"start_pose_contract.pose[{index}] must be finite"
                )
            pose.append(numeric)
        restore_steps = value.get("restore_steps", 160)
        if (
            isinstance(restore_steps, bool)
            or not isinstance(restore_steps, int)
            or not 1 <= restore_steps <= 10_000
        ):
            raise ConfigError("start_pose_contract.restore_steps must be in 1..10000")

        def duration(name: str, default: float, *, allow_zero: bool) -> float:
            raw = value.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ConfigError(f"start_pose_contract.{name} must be numeric")
            result = float(raw)
            lower_ok = result >= 0.0 if allow_zero else result > 0.0
            if not math.isfinite(result) or not lower_ok or result > 60.0:
                relation = "0..60" if allow_zero else "(0, 60]"
                raise ConfigError(
                    f"start_pose_contract.{name} must be finite in {relation}"
                )
            return result

        def tolerance(name: str, default: float, maximum: float) -> float:
            raw = value.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ConfigError(f"start_pose_contract.{name} must be numeric")
            if not math.isfinite(float(raw)) or not 0 < float(raw) <= maximum:
                raise ConfigError(f"start_pose_contract.{name} must be in (0, {maximum}]")
            return float(raw)

        return _StartPoseContract(
            pose=tuple(pose),
            restore_steps=restore_steps,
            step_seconds=duration("step_seconds", 0.04, allow_zero=False),
            settle_seconds=duration("settle_seconds", 1.0, allow_zero=True),
            joint_tolerance_rad=tolerance("joint_tolerance_rad", 0.03, 0.1),
            gripper_tolerance_m=tolerance("gripper_tolerance_m", 0.005, 0.01),
        )

    @staticmethod
    def _validate_restore_feedback(output: str, target: _StartPoseContract) -> dict[str, Any]:
        """Check only this invocation's final feedback; exit code alone is insufficient."""
        observed: list[float] = []
        for side in ("left", "right"):
            matches = re.findall(
                rf"^{side}\.final\[:6\]=\[([^\]\r\n]+)\] grip=([^\s]+)\s*$",
                output, flags=re.MULTILINE,
            )
            if len(matches) != 1:
                raise InferenceRuntimeError(f"Restore requires exactly one fresh {side}.final feedback")
            joints, gripper = matches[0]
            try:
                values = [float(x.strip()) for x in joints.split(",")] + [float(gripper)]
            except ValueError as exc:
                raise InferenceRuntimeError("Restore feedback is not numeric") from exc
            if len(values) != 7 or not all(math.isfinite(v) for v in values):
                raise InferenceRuntimeError("Restore feedback must contain finite 7D values per arm")
            observed.extend(values)
        errors = [abs(actual - expected) for actual, expected in zip(observed, target.pose, strict=True)]
        failed = [i for i, error in enumerate(errors)
                  if error > (target.gripper_tolerance_m if i in (6, 13) else target.joint_tolerance_rad)]
        if failed:
            raise InferenceRuntimeError(f"Restore did not reach the approved pose; out-of-tolerance dimensions={failed}")
        return {"passed": True, "target": list(target.pose), "observed": observed,
                "absolute_error": errors, "joint_tolerance_rad": target.joint_tolerance_rad,
                "gripper_tolerance_m": target.gripper_tolerance_m}

    def _require_robot_runtime_settings(self) -> tuple[Path, Path, Path]:
        values = (
            self.settings.robot_python,
            self.settings.robot_runtime_root,
            self.settings.rise_client_path,
        )
        if any(value is None for value in values):
            raise ConfigError(
                "runtime settings must configure robot_python, robot_runtime_root, "
                "and rise_client_path before active control"
            )
        robot_python, robot_runtime_root, rise_client_path = values
        assert robot_python is not None
        assert robot_runtime_root is not None
        assert rise_client_path is not None
        return robot_python, robot_runtime_root, rise_client_path

    def _robot_io_contract(
        self, robot_profile: Mapping[str, Any], *, artifact_dir: Path | None = None, phase: str = "io"
    ) -> tuple[dict[str, str], dict[str, str]]:
        camera_values = robot_profile.get("cameras")
        can_values = robot_profile.get("can_roles")
        if not isinstance(camera_values, Mapping) or not isinstance(can_values, Mapping):
            raise ConfigError("Robot profile requires cameras and can_roles objects")
        cameras: dict[str, str] = {}
        for role in CAMERA_ROLES:
            camera = camera_values.get(role)
            serial = camera.get("serial") if isinstance(camera, Mapping) else None
            if not isinstance(serial, str) or not serial.strip():
                raise ConfigError(f"Robot profile camera {role!r} has no serial")
            cameras[role] = serial
        cans: dict[str, str] = {}
        for side in ("left", "right"):
            name = can_values.get(side)
            if not isinstance(name, str) or not name.strip():
                raise ConfigError(f"Robot profile CAN role {side!r} is missing")
            cans[side] = name
        resolution = resolve_can(self.paths.root, cans)
        if artifact_dir is not None:
            self._atomic_write_json(artifact_dir / f"can_binding_{phase}.json", resolution)
        return cameras, resolution["interfaces"]

    def _run_start_pose_restore(self, context: _ActiveControlContext | _RestoreContext) -> None:
        robot_python, robot_runtime_root, _rise_client_path = (
            self._require_robot_runtime_settings()
        )
        restore_script = robot_runtime_root / RESTORE_SCRIPT_RELATIVE
        if restore_script.is_symlink() or not restore_script.is_file():
            raise ConfigError(f"Piper restore script is unavailable: {restore_script}")
        artifact_dir = context.artifact_dir if isinstance(context, _RestoreContext) else context.runtime_paths.artifact_dir
        cameras, cans = self._robot_io_contract(context.robot_profile, artifact_dir=artifact_dir, phase="restore")
        del cameras
        environment = dict(os.environ)
        environment.pop("PYTHONHOME", None)
        environment.pop("PYTHONUSERBASE", None)
        pose_text = ",".join(f"{value:.10g}" for value in context.start_pose.pose)
        environment.update(
            {
                "OPENPI_PYTHON_BIN": str(robot_python),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(robot_runtime_root),
                "PIPER_LEFT_CAN_NAME": cans["left"],
                "PIPER_RIGHT_CAN_NAME": cans["right"],
                "CAN_BITRATE": "1000000",
                "CAN_SETTLE_TIME_S": "2",
                "AUTO_ACTIVATE_CAN": "false",
                "RESTORE_PRESET": "start_pose",
                "RESTORE_POSE": "",
                "LEFT_RESTORE_POSE": "",
                "RIGHT_RESTORE_POSE": "",
                "START_POSE": pose_text,
                "RESTORE_STEPS": str(context.start_pose.restore_steps),
                "RESTORE_STEP_SECONDS": str(context.start_pose.step_seconds),
                "RESTORE_SETTLE_SECONDS": str(context.start_pose.settle_seconds),
                "FEEDBACK_TIMEOUT_S": "3.0",
                "DISABLE_ARM_ON_EXIT": "false",
                "DRY_RUN": "false",
                "SERIAL_WRITES": "false",
            }
        )
        artifact_dir = context.artifact_dir if isinstance(context, _RestoreContext) else context.runtime_paths.artifact_dir
        log_path = artifact_dir / "restore_start_pose.log"
        with log_path.open("ab", buffering=0) as log_handle:
            log_start = log_handle.tell()
            process = subprocess.Popen(
                ["bash", str(restore_script)],
                cwd=str(robot_runtime_root),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            process_group_id = self._capture_owned_process_group(process)
            timeout = max(
                30.0,
                context.start_pose.restore_steps * context.start_pose.step_seconds
                + context.start_pose.settle_seconds
                + 30.0,
            )
            try:
                return_code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                self._terminate_owned_process(process, process_group_id)
                raise InferenceRuntimeError(
                    f"Training start-pose restore timed out; see {log_path}"
                ) from exc
            if return_code != 0:
                # The leader has exited, but clean up any child retaining the session.
                self._terminate_owned_process(process, process_group_id)
                raise InferenceRuntimeError(
                    f"Training start-pose restore exited {return_code}; see {log_path}"
                )
            if self._process_group_exists(process_group_id):
                self._terminate_owned_process(process, process_group_id)
                raise InferenceRuntimeError(
                    "Start-pose restore left a child process alive"
                )
        # Never accept a successful final line from an earlier attempt in the
        # append-only log. The external script remains a read-only dependency.
        with log_path.open("rb") as handle:
            handle.seek(log_start)
            output = handle.read(2 * 1024 * 1024 + 1)
        if len(output) > 2 * 1024 * 1024:
            raise InferenceRuntimeError("Restore output exceeds validation limit")
        try:
            feedback = self._validate_restore_feedback(output.decode("utf-8"), context.start_pose)
        except UnicodeError as exc:
            raise InferenceRuntimeError("Restore output is not UTF-8") from exc
        self._atomic_write_json(
            artifact_dir / "restore_feedback_verified.json",
            {**feedback, "selection_contract_sha256": canonical_digest(context.selection_contract),
             "verified_at": datetime.now(timezone.utc).isoformat()},
        )

    def _expected_server_metadata(
        self, context: _ActiveControlContext
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "status": "ready",
            **context.runtime_paths.ready_identity,
            "merge_strategy": context.selection_contract["merge_strategy"],
            "preflight_passed": True,
            "transport": "openpi_msgpack_websocket",
            "health_path": "/healthz",
            "launch_contract_sha256": context.runtime_paths.launch_contract_sha256,
            "pid": context.process.pid,
        }

    def _client_command(
        self,
        context: _ActiveControlContext,
        *,
        expected_contract_path: Path,
        capture_dir: Path | None,
    ) -> list[str]:
        robot_python, robot_runtime_root, rise_client_path = (
            self._require_robot_runtime_settings()
        )
        cameras, cans = self._robot_io_contract(context.robot_profile, artifact_dir=context.runtime_paths.artifact_dir, phase="client")
        log_dir = context.runtime_paths.artifact_dir / "rise_client"
        log_dir.mkdir(parents=True, exist_ok=True)
        openpi_client = robot_runtime_root / "vendor/openpi_client_src"
        return [
            str(robot_python),
            "-P",
            "-m",
            "chenjiahui_platform.rise_logistics_client",
            "--rise-client",
            str(rise_client_path),
            "--expected-contract",
            str(expected_contract_path),
            "--",
            "--lerobot-root",
            str(robot_runtime_root),
            "--openpi-client-src",
            str(openpi_client),
            "--server-host",
            context.host,
            "--server-port",
            str(context.port),
            "--expected-checkpoint-step",
            str(context.asset.global_step),
            "--task-prompt",
            self._expected_server_metadata(context)["canonical_prompt"],
            "--head-camera",
            cameras["head"],
            "--left-wrist-camera",
            cameras["left_wrist"],
            "--right-wrist-camera",
            cameras["right_wrist"],
            "--camera-fps",
            "30",
            "--camera-width",
            "640",
            "--camera-height",
            "480",
            "--left-can-name",
            cans["left"],
            "--right-can-name",
            cans["right"],
            "--control-hz",
            "30",
            "--inference-hz",
            "3",
            "--actions-per-inference",
            str(context.runtime_paths.ready_identity.get('action_horizon', ACTION_HORIZON)),
            "--latency-k",
            "8",
            "--min-smooth-steps",
            "8",
            "--buffer-max-chunks",
            "10",
            "--exp-decay-alpha",
            "0.25",
            "--max-joint-speed-rad-s",
            "0",
            "--max-gripper-speed-m-s",
            "0",
            "--max-identical-inference-frames",
            "3",
            "--inference-timeout-s",
            "10",
            "--max-latency-ms",
            "1000",
            "--max-camera-skew-ms",
            "150",
            "--camera-sync-retries",
            "5",
            "--camera-sync-retry-sleep",
            "0.1",
            "--log-dir",
            str(log_dir),
            *(["--rollout-capture-dir", str(capture_dir)] if capture_dir is not None else []),
            "--execute",
            "--no-shadow",
            "--execute-confirm",
            EXECUTE_CONFIRM_TOKEN,
            "--steps",
            "0",
        ]

    def _client_environment(self, runtime_paths: _RuntimePaths) -> dict[str, str]:
        environment = dict(os.environ)
        environment.pop("PYTHONHOME", None)
        environment.pop("PYTHONUSERBASE", None)
        environment.update(
            {
                "CHENJIAHUI_ROOT": str(self.paths.root),
                "CHENJIAHUI_RUNTIME_RUN_DIR": str(runtime_paths.run_dir),
                "CHENJIAHUI_RUNTIME_ARTIFACT_DIR": str(runtime_paths.artifact_dir),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "PYTHONSAFEPATH": "1",
                "PYTHONPATH": str(self.paths.root / "src"),
            }
        )
        return environment

    @staticmethod
    def _read_log_tail(path: Path, maximum: int = 256 * 1024) -> bytes:
        if not path.is_file():
            return b""
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - maximum), os.SEEK_SET)
            return handle.read(maximum)

    def _wait_for_client_ready(
        self, process: subprocess.Popen[bytes], log_path: Path
    ) -> None:
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            tail = self._read_log_tail(log_path)
            if CLIENT_READY_MARKER in tail:
                return
            return_code = process.poll()
            if return_code is not None:
                message = tail.decode("utf-8", errors="replace")[-2000:]
                raise InferenceRuntimeError(
                    f"Rollout client exited before first action chunk (exit={return_code}); "
                    f"see {log_path}\n{message}"
                )
            time.sleep(0.1)
        raise InferenceRuntimeError(
            f"Rollout client did not produce its first action chunk; see {log_path}"
        )

    def _rollout_manager(self) -> Any:
        if self._rollout_staging is None:
            from .rollout_staging import RolloutStaging

            self._rollout_staging = RolloutStaging(self.paths)
        return self._rollout_staging

    def _reset_rollout_state(self) -> None:
        self._rollout_attempt = None
        self._rollout_finalized = False
        self._rollout_accepted = False

    @staticmethod
    def _open_lock_file(path: Path) -> TextIO:
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        return os.fdopen(descriptor, "r+", encoding="utf-8")

    def _acquire_hardware_locks(self) -> None:
        if (
            self._hardware_lock_handle is not None
            and self._legacy_hardware_lock_handle is not None
        ):
            return
        if (
            self._hardware_lock_handle is not None
            or self._legacy_hardware_lock_handle is not None
        ):
            self._release_hardware_locks()
            raise InferenceRuntimeError("Hardware lock ownership was incomplete")
        workspace_lock = self.paths.storage_path(WORKSPACE_HARDWARE_LOCK)
        self.paths.require_no_symlink_components(workspace_lock.parent)
        handles: list[TextIO] = []
        try:
            for path in (workspace_lock, LEGACY_HARDWARE_LOCK):
                handle = self._open_lock_file(path)
                handles.append(handle)
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise HardwareBusyError(
                        f"采集界面或其他程序正在占用机械臂，请先在原界面结束采集并释放设备，再重试回位：{path}"
                    ) from exc
            self._hardware_lock_handle, self._legacy_hardware_lock_handle = handles
        except BaseException:
            for handle in reversed(handles):
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                handle.close()
            raise

    def _release_hardware_locks(self) -> None:
        for attribute in (
            "_legacy_hardware_lock_handle",
            "_hardware_lock_handle",
        ):
            handle = getattr(self, attribute)
            setattr(self, attribute, None)
            if handle is None:
                continue
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()
        self._restored_selection = None
        self._restored_contract_sha256 = None
        self._active_selection = None

    @classmethod
    def _terminate_rollout_client(
        cls,
        process: subprocess.Popen[bytes],
        process_group_id: int,
    ) -> None:
        if process_group_id != process.pid or process.pid <= 1:
            raise InferenceRuntimeError(
                "Refusing to signal an uncaptured rollout client process group"
            )
        process.poll()
        if not cls._process_group_exists(process_group_id):
            if process.poll() is None:
                raise InferenceRuntimeError(
                    "Rollout leader is alive outside its captured process group"
                )
            return
        for sig, timeout in (
            (signal.SIGINT, 30.0),
            (signal.SIGTERM, 5.0),
            (signal.SIGKILL, 2.0),
        ):
            try:
                os.killpg(process_group_id, sig)
            except ProcessLookupError:
                pass
            if cls._wait_for_owned_process_group_exit(
                process, process_group_id, timeout
            ):
                return
        raise InferenceRuntimeError(
            f"Rollout client process group {process_group_id} survived SIGKILL"
        )

    def _clear_client_process_state(self, *, close_log: bool) -> None:
        self._client_process = None
        self._client_process_group_id = None
        if close_log and self._client_log_handle is not None:
            try:
                self._client_log_handle.close()
            finally:
                self._client_log_handle = None
        self._client_log_path = None

    @staticmethod
    def _reserve_loopback_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
            handle.bind((LOOPBACK_HOST, 0))
            host, port = handle.getsockname()
            if host != LOOPBACK_HOST or not isinstance(port, int) or port <= 0:
                raise InferenceRuntimeError("Could not reserve a loopback server port")
            return port

    @staticmethod
    def _capture_owned_process_group(process: subprocess.Popen[bytes]) -> int:
        """Capture the PGID guaranteed by ``start_new_session=True``.

        The leader can exit between ``Popen`` and ``getpgid`` while descendants
        remain.  In that race the new session contract still fixes PGID to the
        leader PID, so retain that value for cleanup instead of losing ownership.
        """

        pid = process.pid
        if not isinstance(pid, int) or pid <= 1:
            raise InferenceRuntimeError("Refusing an invalid process-group leader")
        try:
            actual_group_id = os.getpgid(pid)
        except ProcessLookupError:
            return pid
        if actual_group_id != pid:
            raise InferenceRuntimeError(
                "Spawned process did not enter its requested new session: "
                f"pid={pid} pgid={actual_group_id}"
            )
        return actual_group_id

    @staticmethod
    def _terminate_uncaptured_leader(process: subprocess.Popen[bytes]) -> None:
        """Best-effort cleanup without ever guessing an unverified PGID.

        This path is used only when the ``start_new_session`` invariant could not
        be confirmed.  Signalling the direct ``Popen`` child is safe; signalling
        any process group in that state is not.
        """

        if process.poll() is not None:
            return
        process.kill()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired as exc:
            raise InferenceRuntimeError(
                "Spawned process survived direct cleanup after PGID capture failed"
            ) from exc

    @staticmethod
    def _process_group_exists(process_group_id: int) -> bool:
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            # This should not happen for our own child group, but it proves the
            # group still exists and must never be mistaken for successful cleanup.
            return True
        return True

    @classmethod
    def _wait_for_owned_process_group_exit(
        cls,
        process: subprocess.Popen[bytes],
        process_group_id: int,
        timeout: float,
    ) -> bool:
        """Wait for both leader reaping and disappearance of every PGID member."""

        if process.poll() is None:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # Popen.wait consumed this signal stage's timeout budget.  The
                # leader is still alive, therefore its group cannot be empty.
                return False
        if not cls._process_group_exists(process_group_id):
            return True

        # The leader exited, but a child/grandchild retained the process group.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            process.poll()
            if not cls._process_group_exists(process_group_id):
                return True
            time.sleep(0.05)
        process.poll()
        return not cls._process_group_exists(process_group_id)

    @classmethod
    def _terminate_owned_process(
        cls,
        process: subprocess.Popen[bytes],
        process_group_id: int,
    ) -> None:
        pid = process.pid
        if (
            not isinstance(pid, int)
            or pid <= 1
            or process_group_id != pid
        ):
            raise InferenceRuntimeError(
                "Refusing to signal a process group not captured from our new session"
            )

        process.poll()
        if not cls._process_group_exists(process_group_id):
            if process.poll() is None:
                raise InferenceRuntimeError(
                    "Adapter-owned leader is alive outside its captured process group"
                )
            return

        for sig, timeout in (
            (signal.SIGINT, 5.0),
            (signal.SIGTERM, 5.0),
            (signal.SIGKILL, 2.0),
        ):
            try:
                os.killpg(process_group_id, sig)
            except ProcessLookupError:
                process.poll()
                if not cls._process_group_exists(process_group_id):
                    return
            if cls._wait_for_owned_process_group_exit(
                process, process_group_id, timeout
            ):
                return
        raise InferenceRuntimeError(
            f"Adapter-owned process group {process_group_id} survived SIGKILL"
        )

    def _clear_process_state(self, *, close_log: bool) -> None:
        self._process = None
        self._process_group_id = None
        self._loaded_selection = None
        self._runtime_paths = None
        self._host = None
        self._port = None
        self._transport_preflight_selection = None
        if close_log and self._log_handle is not None:
            try:
                self._log_handle.close()
            finally:
                self._log_handle = None

    @staticmethod
    def _active_control_unavailable(operation: str) -> None:
        raise InferenceStateError(
            f"{operation} is fail-closed: DAgger takeover is not registered for "
            "the Logistics rollout adapter"
        )

    @staticmethod
    def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except Exception:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            raise

    def _log(self, message: str) -> None:
        if self._log_callback is None:
            return
        try:
            self._log_callback(message)
        except Exception:
            # UI logging must never alter model-server lifecycle or safety cleanup.
            pass
