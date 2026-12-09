from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import canonical_digest, read_json_object
from .checkpoint_assets import CHECKPOINT_STATUSES
from .errors import ConfigError
from .paths import WorkspacePaths, validate_identifier, validate_immutable_id


BINDING_SCHEME = "project_asset_allowlist_v1"
REVIEW_STATUSES = {"candidate", "execution_reviewed", "revoked"}
RTC_MODE = "inference_guidance"
EXECUTION_READY_CHECKPOINT_STATUSES = CHECKPOINT_STATUSES - {"import_verified"}


def _reject_unknown(value: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"{label} contains unknown fields: {unknown}")


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    return value.strip()


def _optional_string(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _string(value, label)


def _bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{label} must be true or false")
    return value


def _digest(value: Any, label: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    text = _string(value, label).lower()
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ConfigError(f"{label} must be a lowercase SHA-256 digest")
    return text


@dataclass(frozen=True)
class StrategyApproval:
    adapter_id: str | None
    implementation_sha256: str | None
    execution_reviewed: bool
    mode: str | None = None


@dataclass(frozen=True)
class RuntimeApproval:
    loader_family: str
    adapter_id: str | None
    implementation_sha256: str | None
    full_hash_before_load: bool
    mode_profile_id: str
    mode_profile_sha256: str


@dataclass(frozen=True)
class ContractAttestation:
    execution_reviewed: bool
    state_action_order: tuple[str, ...] | None
    control_type: str | None
    state_units: tuple[str, ...] | None
    action_units: tuple[str, ...] | None


@dataclass(frozen=True)
class InferenceBinding:
    project_id: str
    project_config_sha256: str
    model_id: str
    asset_id: str
    asset_manifest_sha256: str
    model_sha256: str
    norm_sha256: str
    model_family: str
    approved_asset_status: str | None
    policy_profile_id: str
    policy_profile_sha256: str
    robot_profile_id: str
    robot_profile_sha256: str
    rollout_profile_id: str | None
    rollout_profile_sha256: str | None
    dagger_profile_id: str | None
    dagger_profile_sha256: str | None
    review_status: str
    reviewed_at: str | None
    reviewed_by: str | None
    contract_attestation: ContractAttestation
    runtime: RuntimeApproval
    legacy: StrategyApproval
    rtc: StrategyApproval
    rtc_prefix: StrategyApproval | None = None

    @property
    def identity(self) -> str:
        return f"{self.model_id}/{self.asset_id}"


@dataclass(frozen=True)
class InferenceBindingRegistry:
    project_id: str
    source_path: Path
    digest: str
    bindings: tuple[InferenceBinding, ...]

    def get(self, model_id: str, asset_id: str) -> InferenceBinding | None:
        identity = f"{model_id}/{asset_id}"
        return next(
            (binding for binding in self.bindings if binding.identity == identity),
            None,
        )


@dataclass(frozen=True)
class BindingAssessment:
    present: bool
    execution_reviewed: bool
    identity_matches: bool
    asset_status_approved: bool
    profiles_match: bool
    contract_attestation_reviewed: bool
    runtime_matches: bool
    full_hash_reviewed: bool
    strategy_reviewed: bool
    errors: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return all(
            (
                self.present,
                self.execution_reviewed,
                self.identity_matches,
                self.asset_status_approved,
                self.profiles_match,
                self.contract_attestation_reviewed,
                self.runtime_matches,
                self.full_hash_reviewed,
                self.strategy_reviewed,
            )
        )


def assess_inference_binding(
    binding: InferenceBinding | None,
    *,
    project_id: str,
    project_config_sha256: str,
    model_id: str,
    asset_id: str,
    asset_manifest_sha256: str,
    model_sha256: str,
    norm_sha256: str,
    model_family: str,
    asset_status: str,
    state_dim: int,
    action_dim: int,
    policy_profile_id: str,
    policy_profile_sha256: str,
    robot_profile_id: str,
    robot_profile_sha256: str,
    rollout_profile_id: str | None,
    rollout_profile_sha256: str | None,
    dagger_profile_id: str | None,
    dagger_profile_sha256: str | None,
    mode_profile_id: str,
    mode_profile_sha256: str,
    runtime_adapter_id: str,
    runtime_implementation_sha256: str | None,
    strategy_adapter_id: str | None,
    strategy_implementation_sha256: str | None,
    allowed_model_families: tuple[str, ...],
    allowed_loader_families: tuple[str, ...],
    strategy: str,
) -> BindingAssessment:
    """Compare one exact selection with its tracked execution approval.

    This is intentionally pure: it validates approval metadata but does not read
    model bytes.  The registered runtime must still perform the full SHA-256
    verification immediately before loading.
    """

    if strategy not in {"legacy", "rtc", "rtc_prefix"}:
        raise ConfigError(f"Unknown inference strategy: {strategy}")

    def expected_digest(value: str | None) -> bool:
        return bool(
            isinstance(value, str)
            and len(value) == 64
            and all(char in "0123456789abcdef" for char in value)
        )

    if binding is None:
        return BindingAssessment(
            present=False,
            execution_reviewed=False,
            identity_matches=False,
            asset_status_approved=False,
            profiles_match=False,
            contract_attestation_reviewed=False,
            runtime_matches=False,
            full_hash_reviewed=False,
            strategy_reviewed=False,
            errors=("checkpoint has no project execution binding",),
        )

    errors: list[str] = []
    identity_matches = all(
        (
            binding.project_id == project_id,
            binding.model_id == model_id,
            binding.asset_id == asset_id,
            binding.asset_manifest_sha256 == asset_manifest_sha256,
            binding.model_sha256 == model_sha256,
            binding.norm_sha256 == norm_sha256,
            binding.model_family == model_family,
            model_family in allowed_model_families,
        )
    )
    if not identity_matches:
        errors.append("checkpoint execution binding identity or digest is stale")

    asset_status_approved = bool(
        asset_status in EXECUTION_READY_CHECKPOINT_STATUSES
        and binding.approved_asset_status == asset_status
    )
    if not asset_status_approved:
        errors.append(
            "checkpoint immutable lifecycle status is not explicitly approved"
        )

    profiles_match = all(
        (
            binding.project_config_sha256 == project_config_sha256,
            binding.policy_profile_id == policy_profile_id,
            binding.policy_profile_sha256 == policy_profile_sha256,
            binding.robot_profile_id == robot_profile_id,
            binding.robot_profile_sha256 == robot_profile_sha256,
            binding.rollout_profile_id == rollout_profile_id,
            binding.rollout_profile_sha256 == rollout_profile_sha256,
            binding.dagger_profile_id == dagger_profile_id,
            binding.dagger_profile_sha256 == dagger_profile_sha256,
            binding.runtime.mode_profile_id == mode_profile_id,
            binding.runtime.mode_profile_sha256 == mode_profile_sha256,
        )
    )
    if not profiles_match:
        errors.append("checkpoint execution binding project or profile digest is stale")

    contract_attestation = binding.contract_attestation
    contract_attestation_reviewed = bool(
        contract_attestation.execution_reviewed
        and len(contract_attestation.state_action_order or ()) == state_dim
        and len(contract_attestation.state_units or ()) == state_dim
        and len(contract_attestation.action_units or ()) == action_dim
    )
    if not contract_attestation_reviewed:
        errors.append(
            "checkpoint execution contract attestation is unreviewed or dimensionally invalid"
        )

    execution_reviewed = binding.review_status == "execution_reviewed"
    if not execution_reviewed:
        errors.append(
            f"checkpoint execution binding is not reviewed: {binding.review_status}"
        )

    runtime_matches = all(
        (
            binding.runtime.loader_family in allowed_loader_families,
            binding.runtime.adapter_id == runtime_adapter_id,
            expected_digest(runtime_implementation_sha256),
            binding.runtime.implementation_sha256
            == runtime_implementation_sha256,
        )
    )
    if not runtime_matches:
        errors.append("checkpoint runtime adapter binding is missing or incompatible")

    full_hash_reviewed = binding.runtime.full_hash_before_load
    if not full_hash_reviewed:
        errors.append("checkpoint binding does not require full SHA-256 before load")

    selected = getattr(binding, strategy)
    if selected is None:
        selected = StrategyApproval(adapter_id=None, implementation_sha256=None, execution_reviewed=False, mode=None)
    strategy_reviewed = all(
        (
            selected.execution_reviewed,
            strategy_adapter_id is not None,
            selected.adapter_id == strategy_adapter_id,
            expected_digest(strategy_implementation_sha256),
            selected.implementation_sha256
            == strategy_implementation_sha256,
            strategy != "rtc" or selected.mode == RTC_MODE,
        )
    )
    if not strategy_reviewed:
        errors.append(f"{strategy.upper()} execution adapter is not reviewed")

    return BindingAssessment(
        present=True,
        execution_reviewed=execution_reviewed,
        identity_matches=identity_matches,
        asset_status_approved=asset_status_approved,
        profiles_match=profiles_match,
        contract_attestation_reviewed=contract_attestation_reviewed,
        runtime_matches=runtime_matches,
        full_hash_reviewed=full_hash_reviewed,
        strategy_reviewed=strategy_reviewed,
        errors=tuple(errors),
    )


def _strategy(value: Any, label: str, *, rtc: bool) -> StrategyApproval:
    raw = _mapping(value, label)
    allowed = {"adapter_id", "implementation_sha256", "execution_reviewed"}
    if rtc:
        allowed.add("mode")
    _reject_unknown(raw, allowed, label)
    mode = _optional_string(raw.get("mode"), f"{label}.mode") if rtc else None
    if rtc and mode != RTC_MODE:
        raise ConfigError(f"{label}.mode must be {RTC_MODE!r}")
    adapter_id = _optional_string(raw.get("adapter_id"), f"{label}.adapter_id")
    if adapter_id is not None:
        validate_identifier(adapter_id, label=f"{label} adapter ID")
    return StrategyApproval(
        adapter_id=adapter_id,
        implementation_sha256=_digest(
            raw.get("implementation_sha256"),
            f"{label}.implementation_sha256",
            optional=True,
        ),
        execution_reviewed=_bool(
            raw.get("execution_reviewed"), f"{label}.execution_reviewed"
        ),
        mode=mode,
    )


def _runtime(value: Any, label: str) -> RuntimeApproval:
    raw = _mapping(value, label)
    _reject_unknown(
        raw,
        {
            "loader_family",
            "adapter_id",
            "implementation_sha256",
            "full_hash_before_load",
            "mode_profile_id",
            "mode_profile_sha256",
        },
        label,
    )
    mode_profile_id = _string(raw.get("mode_profile_id"), f"{label}.mode_profile_id")
    validate_identifier(mode_profile_id, label="inference mode profile ID")
    loader_family = _string(raw.get("loader_family"), f"{label}.loader_family")
    validate_identifier(loader_family, label="checkpoint loader family")
    adapter_id = _optional_string(raw.get("adapter_id"), f"{label}.adapter_id")
    if adapter_id is not None:
        validate_identifier(adapter_id, label="inference runtime adapter ID")
    return RuntimeApproval(
        loader_family=loader_family,
        adapter_id=adapter_id,
        implementation_sha256=_digest(
            raw.get("implementation_sha256"),
            f"{label}.implementation_sha256",
            optional=True,
        ),
        full_hash_before_load=_bool(
            raw.get("full_hash_before_load"), f"{label}.full_hash_before_load"
        ),
        mode_profile_id=mode_profile_id,
        mode_profile_sha256=_digest(
            raw.get("mode_profile_sha256"), f"{label}.mode_profile_sha256"
        )
        or "",
    )


def _optional_string_tuple(
    value: Any,
    label: str,
    *,
    unique: bool = False,
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{label} must be null or a non-empty string list")
    result = tuple(_string(item, f"{label} item") for item in value)
    if unique and len(set(result)) != len(result):
        raise ConfigError(f"{label} contains duplicates")
    return result


def _contract_attestation(value: Any, label: str) -> ContractAttestation:
    raw = _mapping(value, label)
    _reject_unknown(
        raw,
        {
            "execution_reviewed",
            "state_action_order",
            "control_type",
            "state_units",
            "action_units",
        },
        label,
    )
    reviewed = _bool(raw.get("execution_reviewed"), f"{label}.execution_reviewed")
    state_action_order = _optional_string_tuple(
        raw.get("state_action_order"),
        f"{label}.state_action_order",
        unique=True,
    )
    control_type = _optional_string(raw.get("control_type"), f"{label}.control_type")
    state_units = _optional_string_tuple(
        raw.get("state_units"), f"{label}.state_units"
    )
    action_units = _optional_string_tuple(
        raw.get("action_units"), f"{label}.action_units"
    )
    if reviewed and not all(
        (state_action_order, control_type, state_units, action_units)
    ):
        raise ConfigError(f"{label} reviewed contract cannot contain null fields")
    if reviewed and not (
        len(state_action_order or ())
        == len(state_units or ())
        == len(action_units or ())
    ):
        raise ConfigError(f"{label} order/state/action unit lengths must match")
    return ContractAttestation(
        execution_reviewed=reviewed,
        state_action_order=state_action_order,
        control_type=control_type,
        state_units=state_units,
        action_units=action_units,
    )


def _binding(value: Any, index: int) -> InferenceBinding:
    label = f"inference binding[{index}]"
    raw = _mapping(value, label)
    _reject_unknown(
        raw,
        {
            "project_id",
            "project_config_sha256",
            "model_id",
            "asset_id",
            "asset_manifest_sha256",
            "model_sha256",
            "norm_sha256",
            "model_family",
            "approved_asset_status",
            "policy_profile_id",
            "policy_profile_sha256",
            "robot_profile_id",
            "robot_profile_sha256",
            "rollout_profile_id",
            "rollout_profile_sha256",
            "dagger_profile_id",
            "dagger_profile_sha256",
            "review_status",
            "reviewed_at",
            "reviewed_by",
            "contract_attestation",
            "runtime",
            "legacy",
            "rtc",
            "rtc_prefix",
        },
        label,
    )
    project_id = _string(raw.get("project_id"), f"{label}.project_id")
    model_id = _string(raw.get("model_id"), f"{label}.model_id")
    asset_id = _string(raw.get("asset_id"), f"{label}.asset_id")
    policy_profile_id = _string(
        raw.get("policy_profile_id"), f"{label}.policy_profile_id"
    )
    robot_profile_id = _string(
        raw.get("robot_profile_id"), f"{label}.robot_profile_id"
    )
    rollout_profile_id = _optional_string(
        raw.get("rollout_profile_id"), f"{label}.rollout_profile_id"
    )
    dagger_profile_id = _optional_string(
        raw.get("dagger_profile_id"), f"{label}.dagger_profile_id"
    )
    validate_identifier(project_id, label="binding project ID")
    validate_identifier(model_id, label="binding model ID")
    validate_immutable_id(asset_id, label="binding asset ID")
    validate_identifier(policy_profile_id, label="binding policy profile ID")
    validate_identifier(robot_profile_id, label="binding robot profile ID")
    if rollout_profile_id is not None:
        validate_identifier(rollout_profile_id, label="binding rollout profile ID")
    if dagger_profile_id is not None:
        validate_identifier(dagger_profile_id, label="binding DAgger profile ID")
    review_status = _string(raw.get("review_status"), f"{label}.review_status")
    if review_status not in REVIEW_STATUSES:
        raise ConfigError(
            f"{label}.review_status must be one of {sorted(REVIEW_STATUSES)}"
        )
    reviewed_at = _optional_string(raw.get("reviewed_at"), f"{label}.reviewed_at")
    reviewed_by = _optional_string(raw.get("reviewed_by"), f"{label}.reviewed_by")
    approved_asset_status = _optional_string(
        raw.get("approved_asset_status"), f"{label}.approved_asset_status"
    )
    if (
        approved_asset_status is not None
        and approved_asset_status not in CHECKPOINT_STATUSES
    ):
        raise ConfigError(
            f"{label}.approved_asset_status must be null or one of "
            f"{sorted(CHECKPOINT_STATUSES)}"
        )
    if review_status == "execution_reviewed" and (not reviewed_at or not reviewed_by):
        raise ConfigError(f"{label} execution review requires reviewer and timestamp")
    if (
        review_status == "execution_reviewed"
        and approved_asset_status not in EXECUTION_READY_CHECKPOINT_STATUSES
    ):
        raise ConfigError(
            f"{label} execution review requires one of the execution-ready "
            f"asset statuses {sorted(EXECUTION_READY_CHECKPOINT_STATUSES)}"
        )
    rollout_profile_sha256 = _digest(
        raw.get("rollout_profile_sha256"),
        f"{label}.rollout_profile_sha256",
        optional=True,
    )
    dagger_profile_sha256 = _digest(
        raw.get("dagger_profile_sha256"),
        f"{label}.dagger_profile_sha256",
        optional=True,
    )
    if (rollout_profile_id is None) != (rollout_profile_sha256 is None):
        raise ConfigError(f"{label} rollout profile ID/digest must both be null or set")
    if (dagger_profile_id is None) != (dagger_profile_sha256 is None):
        raise ConfigError(f"{label} DAgger profile ID/digest must both be null or set")
    return InferenceBinding(
        project_id=project_id,
        project_config_sha256=_digest(
            raw.get("project_config_sha256"), f"{label}.project_config_sha256"
        )
        or "",
        model_id=model_id,
        asset_id=asset_id,
        asset_manifest_sha256=_digest(
            raw.get("asset_manifest_sha256"), f"{label}.asset_manifest_sha256"
        )
        or "",
        model_sha256=_digest(raw.get("model_sha256"), f"{label}.model_sha256")
        or "",
        norm_sha256=_digest(raw.get("norm_sha256"), f"{label}.norm_sha256")
        or "",
        model_family=_string(raw.get("model_family"), f"{label}.model_family"),
        approved_asset_status=approved_asset_status,
        policy_profile_id=policy_profile_id,
        policy_profile_sha256=_digest(
            raw.get("policy_profile_sha256"), f"{label}.policy_profile_sha256"
        )
        or "",
        robot_profile_id=robot_profile_id,
        robot_profile_sha256=_digest(
            raw.get("robot_profile_sha256"), f"{label}.robot_profile_sha256"
        )
        or "",
        rollout_profile_id=rollout_profile_id,
        rollout_profile_sha256=rollout_profile_sha256,
        dagger_profile_id=dagger_profile_id,
        dagger_profile_sha256=dagger_profile_sha256,
        review_status=review_status,
        reviewed_at=reviewed_at,
        reviewed_by=reviewed_by,
        contract_attestation=_contract_attestation(
            raw.get("contract_attestation"), f"{label}.contract_attestation"
        ),
        runtime=_runtime(raw.get("runtime"), f"{label}.runtime"),
        legacy=_strategy(raw.get("legacy"), f"{label}.legacy", rtc=False),
        rtc=_strategy(raw.get("rtc"), f"{label}.rtc", rtc=True),
        rtc_prefix=_strategy(raw["rtc_prefix"], f"{label}.rtc_prefix", rtc=False) if "rtc_prefix" in raw else None,
    )


def load_inference_bindings(
    paths: WorkspacePaths,
    project_id: str,
) -> InferenceBindingRegistry:
    validate_identifier(project_id, label="project ID")
    path = paths.inference_bindings_config(project_id)
    raw = read_json_object(paths, path)
    _reject_unknown(
        raw,
        {"schema_version", "project_id", "binding_scheme", "bindings"},
        "inference bindings",
    )
    if raw.get("schema_version") != 1:
        raise ConfigError(f"Unsupported inference bindings schema: {path}")
    if raw.get("project_id") != project_id:
        raise ConfigError(
            "Inference bindings path/project mismatch: "
            f"expected={project_id!r} actual={raw.get('project_id')!r}"
        )
    if raw.get("binding_scheme") != BINDING_SCHEME:
        raise ConfigError(
            f"inference bindings binding_scheme must be {BINDING_SCHEME!r}"
        )
    values = raw.get("bindings")
    if not isinstance(values, list):
        raise ConfigError("inference bindings.bindings must be a list")
    bindings = tuple(_binding(value, index) for index, value in enumerate(values))
    identities: set[str] = set()
    for binding in bindings:
        if binding.project_id != project_id:
            raise ConfigError(
                f"Binding {binding.identity} belongs to {binding.project_id}, not {project_id}"
            )
        if binding.identity in identities:
            raise ConfigError(f"Duplicate inference binding: {binding.identity}")
        identities.add(binding.identity)
    return InferenceBindingRegistry(
        project_id,
        path.resolve(strict=True),
        canonical_digest(raw),
        bindings,
    )
