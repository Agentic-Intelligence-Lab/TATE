from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checkpoint_assets import CheckpointAsset, load_checkpoint_asset, verify_checkpoint_asset
from .config import canonical_digest
from .errors import ConfigError
from .inference_bindings import assess_inference_binding, load_inference_bindings
from .paths import validate_identifier
from .registry import ProfileDocument, ProjectRegistry
from .rtc_protocol import RtcConfig, build_rtc_weights
from .runs import make_run_id


MERGE_STRATEGIES = ("legacy", "rtc", "rtc_prefix")

_START_POSE_POSITIVE_FLOAT_FIELDS = (
    "step_seconds",
    "settle_seconds",
    "joint_tolerance_rad",
    "gripper_tolerance_m",
)


def _checkpoint_start_pose_contract(
    asset_contract: Any,
) -> tuple[dict[str, Any] | None, tuple[str, ...]]:
    """Detach and validate the active-control pose bound to one asset.

    The manifest remains the source of truth. This deliberately does not fall
    back to a project-level pose: a checkpoint without its own complete pose
    contract is not eligible for active control.
    """

    if not isinstance(asset_contract, dict):
        return None, ("checkpoint contract is missing or not an object",)
    raw = asset_contract.get("start_pose_contract")
    if not isinstance(raw, dict):
        return None, (
            "checkpoint start_pose_contract is missing or not an object",
        )

    detached = copy.deepcopy(raw)
    errors: list[str] = []
    pose = detached.get("pose")
    pose_valid = isinstance(pose, list) and len(pose) == 14
    if pose_valid:
        pose_valid = all(
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
            for value in pose
        )
    if not pose_valid:
        errors.append(
            "checkpoint start_pose_contract.pose must contain exactly 14 "
            "finite numeric values"
        )

    for field in ("source", "dataset_identity"):
        value = detached.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(
                f"checkpoint start_pose_contract.{field} must be a non-empty string"
            )

    restore_steps = detached.get("restore_steps")
    if (
        isinstance(restore_steps, bool)
        or not isinstance(restore_steps, int)
        or restore_steps <= 0
    ):
        errors.append(
            "checkpoint start_pose_contract.restore_steps must be a positive integer"
        )

    for field in _START_POSE_POSITIVE_FLOAT_FIELDS:
        value = detached.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            errors.append(
                f"checkpoint start_pose_contract.{field} must be a finite "
                "positive number"
            )

    return detached, tuple(errors)


def list_post_training_methods(registry: ProjectRegistry) -> tuple[ProfileDocument, ...]:
    root = registry.paths.contained("profiles/post_training")
    methods: list[ProfileDocument] = []
    for path in sorted(root.glob("*.json")):
        if path.name.startswith((".", "_")):
            continue
        methods.append(registry.load_profile("post_training", path.stem))
    return tuple(methods)


def inference_preview(
    registry: ProjectRegistry,
    project_id: str,
    asset: CheckpointAsset,
    merge_strategy: str,
) -> dict[str, Any]:
    if merge_strategy not in MERGE_STRATEGIES:
        raise ConfigError(f"Unknown merge strategy: {merge_strategy}")
    if asset.project_id != project_id:
        raise ConfigError(
            "Checkpoint/project mismatch: "
            f"selection={project_id!r} asset={asset.project_id!r}"
        )
    project = registry.get_project(project_id)
    fast_verify = verify_checkpoint_asset(asset, verify_hashes=False)
    blockers = list(fast_verify["errors"])

    inference_profile = registry.load_profile("modes", "inference")
    runtime_profile_id = inference_profile.raw.get("runtime_profile_id")
    runtime_profile = (
        registry.load_profile("inference_runtimes", runtime_profile_id)
        if isinstance(runtime_profile_id, str) and runtime_profile_id
        else None
    )
    rollout_profile = (
        registry.load_profile("modes", "rollout")
        if "rollout" in project.modes
        else None
    )
    dagger_profile = (
        registry.load_profile("modes", "dagger")
        if "dagger" in project.modes
        else None
    )
    robot_profile = registry.load_profile("robots", project.robot_profile)
    policy_profile = registry.load_profile("policies", project.policy_profile)
    binding_registry = (
        load_inference_bindings(registry.paths, project_id)
        if registry.paths.inference_bindings_config(project_id).is_file()
        else None
    )
    binding = (
        binding_registry.get(asset.model_id, asset.asset_id)
        if binding_registry is not None
        else None
    )
    # A checkpoint may select a reviewed horizon profile; the binding pins its digest.
    from .hard_sft_contract import experiment, experiment_task_matches, strategy_for
    if experiment(asset.model_id):
        policy_profile = registry.load_profile('policies',
            f'pi05_h{experiment(asset.model_id)[1]}_30hz')
    asset_contract_raw = asset.raw.get("contract")
    asset_contract = (
        dict(asset_contract_raw) if isinstance(asset_contract_raw, dict) else {}
    )
    start_pose_contract, start_pose_errors = _checkpoint_start_pose_contract(
        asset_contract_raw
    )

    if merge_strategy == "rtc_prefix" and strategy_for(asset.model_id) != "rtc_prefix":
        blockers.append("Clean-prefix RTC requires an explicitly registered RTC-trained model")
    if strategy_for(asset.model_id) == "rtc_prefix" and merge_strategy != "rtc_prefix":
        blockers.append("This RTC-trained model requires its clean-prefix execution strategy")

    project_enabled = bool(project.enabled and project.task.prompt_reviewed)
    if not project_enabled:
        blockers.append("project is disabled or its task prompt is unreviewed")

    project_mode_ready = "inference" in project.modes
    if not project_mode_ready:
        blockers.append("project has not enabled the inference mode")

    start_pose_ready = not start_pose_errors
    if not start_pose_ready:
        blockers.extend(start_pose_errors)

    runtime_adapter_ready = inference_profile.raw.get("adapter_implemented") is True
    if not runtime_adapter_ready:
        blockers.append("real inference adapter is not implemented")

    model_server_adapter_ready = bool(
        runtime_profile is not None
        and runtime_profile.raw.get("model_server_implemented") is True
        and inference_profile.raw.get("model_server_implemented") is True
        and runtime_profile.raw.get("adapter_id")
        == inference_profile.raw.get("adapter_id")
        and runtime_profile.raw.get("implementation_sha256")
        == inference_profile.raw.get("implementation_sha256")
        and inference_profile.raw.get("runtime_profile_sha256")
        == runtime_profile.digest
    )

    active_control_ready = bool(
        runtime_profile is not None
        and runtime_profile.raw.get("active_control_implemented") is True
        and inference_profile.raw.get("active_client_implemented") is True
        and robot_profile.raw.get("active_control_ready") is True
    )
    if not active_control_ready:
        blockers.append("active-control runtime/client/robot contract is not ready")

    normalization = asset.raw.get("normalization")
    normalization = normalization if isinstance(normalization, dict) else {}
    model_contract = policy_profile.raw.get("model_contract")
    model_contract = model_contract if isinstance(model_contract, dict) else {}
    allowed_model_families = tuple(
        item
        for item in model_contract.get("allowed_model_families", ())
        if isinstance(item, str) and item
    )
    allowed_loader_families = tuple(
        item
        for item in model_contract.get("allowed_loader_families", ())
        if isinstance(item, str) and item
    )
    expected_contract = {
        "state_dim": robot_profile.raw.get("state_dim"),
        "action_dim": robot_profile.raw.get("action_dim"),
        "state_action_order": robot_profile.raw.get("state_action_order"),
        "control_type": robot_profile.raw.get("control_type"),
        "action_type": robot_profile.raw.get("action_type"),
        "state_units": robot_profile.raw.get("state_units"),
        "action_units": robot_profile.raw.get("action_units"),
        "action_horizon": policy_profile.raw.get("action_horizon"),
        "control_hz": policy_profile.raw.get("control_hz"),
        "inference_hz": policy_profile.raw.get("inference_hz"),
        "camera_roles": policy_profile.raw.get("required_camera_roles"),
    }
    camera_view_id = policy_profile.raw.get("camera_view_id")
    if camera_view_id is None and project.collection is not None:
        camera_view_id = project.collection.default_training_view_id
    if camera_view_id is not None:
        expected_contract["camera_view_id"] = camera_view_id

    attestation = binding.contract_attestation if binding is not None else None
    if attestation is not None and attestation.execution_reviewed:
        attested_values = {
            "state_action_order": attestation.state_action_order,
            "control_type": attestation.control_type,
            "state_units": attestation.state_units,
            "action_units": attestation.action_units,
        }
        for key, value in attested_values.items():
            if asset_contract.get(key) is None:
                asset_contract[key] = value
            if expected_contract.get(key) is None:
                expected_contract[key] = value

    def contract_values_match(actual: Any, expected: Any) -> bool:
        if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
            return tuple(actual) == tuple(expected)
        return actual == expected

    contract_ready = all(
        expected is not None
        and key in asset_contract
        and contract_values_match(asset_contract.get(key), expected)
        for key, expected in expected_contract.items()
    )
    contract_ready = bool(
        contract_ready
        and model_contract.get("binding_scheme") == "project_asset_allowlist_v1"
        and asset.model_family in allowed_model_families
        and isinstance(normalization.get("id"), str)
        and bool(normalization["id"])
    )
    if not contract_ready:
        blockers.append("checkpoint contract does not match robot/policy profiles")

    policy_ready = bool(
        policy_profile.raw.get("execution_ready") is True and contract_ready
    )
    if not policy_ready:
        blockers.append("policy profile is not execution-ready for this model contract")

    global_lock_ready = bool(
        inference_profile.raw.get("cross_project_lock_ready") is True
        and rollout_profile is not None
        and rollout_profile.raw.get("cross_project_lock_ready") is True
    )
    if not global_lock_ready:
        blockers.append("cross-project active-control lock is not ready")

    rollout_review_ready = bool(
        rollout_profile is not None
        and rollout_profile.raw.get("adapter_implemented") is True
    )
    if not rollout_review_ready:
        blockers.append("rollout capture/review adapter is not implemented")

    dagger_ready = bool(
        dagger_profile is not None
        and dagger_profile.raw.get("adapter_implemented") is True
        and dagger_profile.raw.get("cross_project_lock_ready") is True
    )

    collection_type = None
    if project.collection is not None:
        collection_type = next(
            (
                item
                for item in project.collection.types
                if item.type_id == asset.task_type_id
            ),
            None,
        )
    task_prompt_match = bool(
        (
            collection_type is not None
            and collection_type.prompt_reviewed
            and collection_type.task_prompt == asset.task_prompt
        )
        or (
            project.collection is None
            and project.task.prompt_reviewed
            and project.task.prompt == asset.task_prompt
        )
    )
    if experiment(asset.model_id):
        # New experiments have their own training prompts. Keep the old task
        # prompt unchanged and fail closed if this experiment contract differs.
        task_prompt_match = bool(
            project_id == 'logistics'
            and collection_type is not None
            and collection_type.prompt_reviewed
            and experiment_task_matches(asset)
        )
    if not task_prompt_match:
        blockers.append("checkpoint task prompt has not been reconciled with the project")

    runtime_adapter_id = (
        runtime_profile.raw.get("adapter_id")
        if runtime_profile is not None
        else inference_profile.raw.get("adapter_id")
    )
    runtime_adapter_id = (
        runtime_adapter_id if isinstance(runtime_adapter_id, str) else ""
    )
    runtime_implementation_sha256 = (
        runtime_profile.raw.get("implementation_sha256")
        if runtime_profile is not None
        else inference_profile.raw.get("implementation_sha256")
    )
    runtime_implementation_sha256 = (
        runtime_implementation_sha256
        if isinstance(runtime_implementation_sha256, str)
        else None
    )
    strategy_adapters = inference_profile.raw.get("strategy_adapters")
    strategy_adapters = (
        strategy_adapters if isinstance(strategy_adapters, dict) else {}
    )
    strategy_adapter = strategy_adapters.get(merge_strategy)
    strategy_adapter = (
        strategy_adapter if isinstance(strategy_adapter, dict) else {}
    )
    strategy_adapter_id = strategy_adapter.get("adapter_id")
    strategy_adapter_id = (
        strategy_adapter_id if isinstance(strategy_adapter_id, str) else None
    )
    strategy_implementation_sha256 = strategy_adapter.get(
        "implementation_sha256"
    )
    strategy_implementation_sha256 = (
        strategy_implementation_sha256
        if isinstance(strategy_implementation_sha256, str)
        else None
    )
    runtime_strategies = (
        runtime_profile.raw.get("strategies")
        if runtime_profile is not None
        else None
    )
    runtime_strategies = (
        runtime_strategies if isinstance(runtime_strategies, dict) else {}
    )
    runtime_strategy = runtime_strategies.get(merge_strategy)
    runtime_strategy = runtime_strategy if isinstance(runtime_strategy, dict) else {}
    strategy_profile_matches = bool(
        runtime_strategy.get("adapter_id") == strategy_adapter_id
        and runtime_strategy.get("implementation_sha256")
        == strategy_implementation_sha256
        and (merge_strategy not in ("rtc", "rtc_prefix") or runtime_strategy.get("enabled") is True)
    )
    binding_assessment = assess_inference_binding(
        binding,
        project_id=project_id,
        project_config_sha256=project.digest,
        model_id=asset.model_id,
        asset_id=asset.asset_id,
        asset_manifest_sha256=canonical_digest(asset.raw),
        model_sha256=asset.model_sha256,
        norm_sha256=asset.norm_sha256,
        model_family=asset.model_family,
        asset_status=asset.status,
        state_dim=int(robot_profile.raw.get("state_dim", 0)),
        action_dim=int(robot_profile.raw.get("action_dim", 0)),
        policy_profile_id=policy_profile.profile_id,
        policy_profile_sha256=policy_profile.digest,
        robot_profile_id=robot_profile.profile_id,
        robot_profile_sha256=robot_profile.digest,
        rollout_profile_id=(
            rollout_profile.profile_id if rollout_profile is not None else None
        ),
        rollout_profile_sha256=(
            rollout_profile.digest if rollout_profile is not None else None
        ),
        dagger_profile_id=(
            dagger_profile.profile_id if dagger_profile is not None else None
        ),
        dagger_profile_sha256=(
            dagger_profile.digest if dagger_profile is not None else None
        ),
        mode_profile_id=inference_profile.profile_id,
        mode_profile_sha256=inference_profile.digest,
        runtime_adapter_id=runtime_adapter_id,
        runtime_implementation_sha256=runtime_implementation_sha256,
        strategy_adapter_id=strategy_adapter_id,
        strategy_implementation_sha256=strategy_implementation_sha256,
        allowed_model_families=allowed_model_families,
        allowed_loader_families=allowed_loader_families,
        strategy=merge_strategy,
    )
    blockers.extend(binding_assessment.errors)
    asset_execution_ready = bool(
        binding_assessment.execution_reviewed
        and binding_assessment.identity_matches
        and binding_assessment.asset_status_approved
        and binding_assessment.profiles_match
    )
    runtime_binding_ready = binding_assessment.ready
    if not runtime_binding_ready:
        blockers.append("checkpoint runtime binding is not execution-reviewed")

    full_hash_gate_ready = bool(
        runtime_adapter_ready
        and inference_profile.raw.get("full_hash_before_load") is True
        and binding_assessment.full_hash_reviewed
    )
    if not full_hash_gate_ready:
        blockers.append("runtime adapter has no full checkpoint SHA-256 load gate")

    rtc_guidance_ready = bool(
        merge_strategy != "rtc" or binding_assessment.strategy_reviewed
    )
    if not rtc_guidance_ready:
        blockers.append("RTC model-side guidance adapter is not implemented")

    selected_binding_strategy = None
    if binding is not None:
        selected_binding_strategy = (
            getattr(binding, merge_strategy)
        )
    strategy_identity_ready = bool(
        selected_binding_strategy is not None
        and selected_binding_strategy.adapter_id == strategy_adapter_id
        and selected_binding_strategy.implementation_sha256
        == strategy_implementation_sha256
        and strategy_profile_matches
    )
    model_binding_ready = bool(
        binding is not None
        and binding.runtime.full_hash_before_load
        and binding_assessment.identity_matches
        and binding_assessment.profiles_match
        and binding_assessment.contract_attestation_reviewed
        and binding_assessment.runtime_matches
        and strategy_identity_ready
    )
    model_load_blockers: list[str] = list(fast_verify["errors"])
    if merge_strategy != "rtc" and strategy_for(asset.model_id) != merge_strategy:
        model_load_blockers.append("Model and execution strategy do not match")
    if not project_enabled:
        model_load_blockers.append("project is disabled or its task prompt is unreviewed")
    if asset.metadata_path is None or asset.metadata_sha256 is None:
        model_load_blockers.append("checkpoint metadata identity is not declared")
    if not contract_ready:
        model_load_blockers.append("checkpoint contract does not match robot/policy profiles")
    if not model_server_adapter_ready:
        model_load_blockers.append("Logistics PI0.5 model-server adapter is not implemented")
    if inference_profile.raw.get("full_hash_before_load") is not True:
        model_load_blockers.append("model server does not require full SHA-256 before load")
    if not model_binding_ready:
        model_load_blockers.append(
            "checkpoint model-server binding identity is missing or incompatible"
        )
    if merge_strategy == "rtc" and not strategy_profile_matches:
        model_load_blockers.append("RTC model-side guidance adapter is not implemented")
    model_load_blockers = list(dict.fromkeys(model_load_blockers))
    model_load_ready = not model_load_blockers

    blockers = list(dict.fromkeys(blockers))
    selection_contract = {
        "project_id": project_id,
        "project_sha256": project.digest,
        "asset_identity": asset.identity,
        "asset_manifest_sha256": canonical_digest(asset.raw),
        "binding_registry_sha256": (
            binding_registry.digest if binding_registry is not None else None
        ),
        "robot_profile_sha256": robot_profile.digest,
        "policy_profile_sha256": policy_profile.digest,
        "inference_profile_sha256": inference_profile.digest,
        "runtime_profile_id": (
            runtime_profile.profile_id if runtime_profile is not None else None
        ),
        "runtime_profile_sha256": (
            runtime_profile.digest if runtime_profile is not None else None
        ),
        "rollout_profile_sha256": (
            rollout_profile.digest if rollout_profile is not None else None
        ),
        "dagger_profile_sha256": (
            dagger_profile.digest if dagger_profile is not None else None
        ),
        "start_pose_contract": start_pose_contract,
        "merge_strategy": merge_strategy,
    }
    selection_contract_sha256 = canonical_digest(selection_contract)
    capabilities = {
        "project_enabled": project_enabled,
        "asset_execution_ready": asset_execution_ready,
        "contract_ready": contract_ready,
        "project_mode_ready": project_mode_ready,
        "runtime_adapter_ready": runtime_adapter_ready,
        "model_server_adapter_ready": model_server_adapter_ready,
        "model_load_ready": model_load_ready,
        "model_load_blockers": model_load_blockers,
        "full_hash_gate_ready": full_hash_gate_ready,
        "runtime_binding_ready": runtime_binding_ready,
        "start_pose_ready": start_pose_ready,
        "active_control_ready": active_control_ready,
        "policy_ready": policy_ready,
        "global_lock_ready": global_lock_ready,
        "rollout_review_ready": rollout_review_ready,
        "dagger_ready": dagger_ready,
        "rtc_guidance_ready": rtc_guidance_ready,
        "task_prompt_match": task_prompt_match,
    }
    return {
        "project_id": project_id,
        "asset": asset.raw,
        "asset_identity": asset.identity,
        "merge_strategy": merge_strategy,
        "selection_contract": selection_contract,
        "selection_contract_sha256": selection_contract_sha256,
        "mock_ready": fast_verify["ok"],
        "real_launch_ready": not blockers,
        "real_launch_blockers": blockers,
        "model_load_ready": model_load_ready,
        "model_load_blockers": model_load_blockers,
        "capabilities": capabilities,
        "runtime_contract": {
            "adapter_id": runtime_adapter_id,
            "implementation_sha256": runtime_implementation_sha256,
            "runtime_profile_id": (
                runtime_profile.profile_id if runtime_profile is not None else None
            ),
            "runtime_profile_sha256": (
                runtime_profile.digest if runtime_profile is not None else None
            ),
            "strategy": merge_strategy,
            "strategy_adapter_id": strategy_adapter_id,
            "strategy_implementation_sha256": strategy_implementation_sha256,
        },
        "hardware_accessed": False,
    }


def post_training_preview(
    registry: ProjectRegistry,
    project_id: str,
    method: ProfileDocument,
    asset: CheckpointAsset,
) -> dict[str, Any]:
    registry.get_project(project_id)
    blockers: list[str] = []
    release_root = registry.paths.dataset_releases_root(project_id)
    releases = tuple(
        path.name
        for path in sorted(release_root.iterdir())
        if path.is_dir() and not path.name.startswith((".", "_"))
    ) if release_root.exists() else ()
    if method.raw.get("requires_dataset_release") is True and not releases:
        blockers.append("no immutable dataset release is available")
    if method.raw.get("adapter_implemented") is not True:
        blockers.append("post-training adapter is not implemented")
    return {
        "project_id": project_id,
        "method": method.raw,
        "asset": asset.raw,
        "asset_identity": asset.identity,
        "dataset_releases": releases,
        "planning_ready": True,
        "launch_ready": not blockers,
        "launch_blockers": blockers,
        "hardware_accessed": False,
    }


def _write_plan(path: Path, value: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=False)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    except Exception:
        try:
            path.parent.rmdir()
        except OSError:
            pass
        raise
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    return path


def prepare_inference_mock(
    registry: ProjectRegistry,
    project_id: str,
    model_id: str,
    asset_id: str,
    *,
    merge_strategy: str,
    run_id: str | None = None,
) -> Path:
    validate_identifier(project_id, label="project ID")
    asset = load_checkpoint_asset(registry.paths, project_id, model_id, asset_id)
    preview = inference_preview(registry, project_id, asset, merge_strategy)
    if not preview["mock_ready"]:
        raise ConfigError("checkpoint asset is not ready for a mock run")
    rtc = RtcConfig(enabled=merge_strategy == "rtc")
    rtc_weights = build_rtc_weights(rtc, valid_length=50)
    actual_run_id = run_id or make_run_id()
    run_dir = registry.paths.run_dir(project_id, "inference_mock", actual_run_id)
    manifest = {
        "manifest_schema_version": 1,
        "run_id": actual_run_id,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "mode": "inference_mock",
        "project_id": project_id,
        "asset_identity": asset.identity,
        "asset_manifest": str(asset.manifest_path),
        "asset_manifest_digest": canonical_digest(asset.raw),
        "merge_strategy": merge_strategy,
        "rtc": {
            "enabled": rtc.enabled,
            "delay_steps": rtc.delay_steps,
            "transition_steps": rtc.transition_steps,
            "transition_decay": rtc.transition_decay,
            "guidance_scale": rtc.guidance_scale,
            "max_grad_norm": rtc.max_grad_norm,
            "horizon": rtc.horizon,
            "mask": rtc_weights,
            "model_guidance_executed": False,
        },
        "preview": preview,
        "status": "prepared_mock_only",
        "hardware_accessed": False,
        "robot_commands_sent": False,
    }
    return _write_plan(run_dir / "resolved_config.json", manifest)


def prepare_post_training_plan(
    registry: ProjectRegistry,
    project_id: str,
    method_id: str,
    model_id: str,
    asset_id: str,
    *,
    run_id: str | None = None,
) -> Path:
    method = registry.load_profile("post_training", method_id)
    asset = load_checkpoint_asset(registry.paths, project_id, model_id, asset_id)
    preview = post_training_preview(registry, project_id, method, asset)
    actual_run_id = run_id or make_run_id()
    run_dir = registry.paths.run_dir(project_id, "post_train", actual_run_id)
    manifest = {
        "manifest_schema_version": 1,
        "run_id": actual_run_id,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "mode": "post_train_plan",
        "project_id": project_id,
        "method_id": method_id,
        "method_digest": method.digest,
        "asset_identity": asset.identity,
        "asset_manifest_digest": canonical_digest(asset.raw),
        "preview": preview,
        "status": "planned_not_launched",
        "training_started": False,
        "hardware_accessed": False,
    }
    return _write_plan(run_dir / "plan.json", manifest)
