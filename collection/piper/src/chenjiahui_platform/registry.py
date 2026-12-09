from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ProjectSpec, canonical_digest, read_json_object
from .errors import ConfigError, RegistryError
from .inference_bindings import (
    BINDING_SCHEME,
    assess_inference_binding,
    load_inference_bindings,
)
from .paths import WorkspacePaths, validate_identifier


PROFILE_ID_KEYS = {
    "robots": "profile_id",
    "policies": "profile_id",
    "modes": "mode_id",
    "post_training": "method_id",
    "inference_runtimes": "runtime_id",
}


@dataclass(frozen=True)
class ProfileDocument:
    category: str
    profile_id: str
    source_path: Path
    raw: dict[str, Any]
    digest: str


class ProjectRegistry:
    def __init__(self, paths: WorkspacePaths):
        self.paths = paths

    def load_profile(self, category: str, profile_id: str) -> ProfileDocument:
        if category not in PROFILE_ID_KEYS:
            raise RegistryError(f"Unknown profile category: {category}")
        validate_identifier(profile_id, label=f"{category} profile ID")
        path = self.paths.config_file(category, profile_id)
        if not path.exists():
            raise RegistryError(f"Missing {category} profile {profile_id}: {path}")
        raw = read_json_object(self.paths, path)
        if raw.get("schema_version") != 1:
            raise ConfigError(f"Unsupported profile schema_version: {path}")
        id_key = PROFILE_ID_KEYS[category]
        actual_id = raw.get(id_key)
        if actual_id != profile_id:
            raise ConfigError(
                f"Profile filename/ID mismatch: {path.name} declares {actual_id!r}"
            )
        return ProfileDocument(
            category=category,
            profile_id=profile_id,
            source_path=path.resolve(strict=True),
            raw=raw,
            digest=canonical_digest(raw),
        )

    def list_projects(self, *, include_disabled: bool = True) -> tuple[ProjectSpec, ...]:
        root = self.paths.projects_root()
        if not root.exists():
            return ()
        projects: list[ProjectSpec] = []
        seen: set[str] = set()
        for entry in sorted(root.iterdir(), key=lambda item: item.name):
            if entry.name.startswith(("_", ".")):
                continue
            if entry.is_symlink():
                raise RegistryError(f"Project directory cannot be a symlink: {entry}")
            if not entry.is_dir():
                continue
            config_path = entry / "project.json"
            if not config_path.exists():
                raise RegistryError(f"Project directory has no project.json: {entry}")
            project = ProjectSpec.load(self.paths, config_path)
            if project.project_id != entry.name:
                raise RegistryError(
                    f"Project directory/ID mismatch: directory={entry.name}, "
                    f"project_id={project.project_id}"
                )
            if project.project_id in seen:
                raise RegistryError(f"Duplicate project ID: {project.project_id}")
            seen.add(project.project_id)
            self.validate_project(project)
            if include_disabled or project.enabled:
                projects.append(project)
        return tuple(projects)

    def get_project(self, project_id: str) -> ProjectSpec:
        validate_identifier(project_id, label="project ID")
        path = self.paths.project_config(project_id)
        if not path.exists():
            raise RegistryError(f"Unknown project: {project_id}")
        project = ProjectSpec.load(self.paths, path)
        if project.project_id != project_id:
            raise RegistryError(
                f"Project directory/ID mismatch: requested={project_id}, "
                f"declared={project.project_id}"
            )
        self.validate_project(project)
        return project

    def validate_project(self, project: ProjectSpec) -> None:
        robot = self.load_profile("robots", project.robot_profile)
        policy = self.load_profile("policies", project.policy_profile)
        modes = [self.load_profile("modes", mode_id) for mode_id in project.modes]
        bindings_path = self.paths.inference_bindings_config(project.project_id)
        binding_registry = (
            load_inference_bindings(self.paths, project.project_id)
            if bindings_path.is_file()
            else None
        )
        resource_lock = robot.raw.get("resource_lock")
        if not isinstance(resource_lock, str) or not resource_lock.strip():
            raise ConfigError(
                f"Project {project.project_id} has no global robot resource lock"
            )
        validate_identifier(resource_lock, label="robot resource lock ID")

        if project.collection is not None:
            collect_modes = [mode for mode in modes if mode.profile_id == "human_collect"]
            if not collect_modes:
                raise ConfigError(
                    f"Project {project.project_id} defines collection without human_collect mode"
                )
            if collect_modes[0].raw.get("adapter_id") != project.collection.adapter_id:
                raise ConfigError(
                    f"Collection adapter mismatch for {project.project_id}: "
                    f"project={project.collection.adapter_id}, "
                    f"mode={collect_modes[0].raw.get('adapter_id')}"
                )

            capture_roles = project.collection.capture_camera_roles
            canonical_roles = project.collection.canonical_video_roles
            if len(capture_roles) not in (3, 4):
                raise ConfigError(
                    f"Collection adapter {project.collection.adapter_id} requires exactly "
                    f"three or four capture cameras; got {len(capture_roles)}"
                )
            required_launcher_roles = {"head", "left_wrist", "right_wrist"}
            if not required_launcher_roles.issubset(capture_roles):
                raise ConfigError(
                    "Collection requires head, left_wrist, and right_wrist roles"
                )
            if tuple(capture_roles[:3]) != (
                "head",
                "left_wrist",
                "right_wrist",
            ):
                raise ConfigError(
                    "Collection order must be head, left_wrist, "
                    "right_wrist, optionally followed by one auxiliary role"
                )
            if len(set(capture_roles) - required_launcher_roles) != len(capture_roles) - 3:
                raise ConfigError(
                    "Collection permits at most one additional camera role"
                )
            if project.collection.sidecar_camera_roles:
                raise ConfigError(
                    "Collection schema v2 requires all captured videos in the canonical dataset; "
                    "local-only sidecars are not permitted"
                )
            if tuple(canonical_roles) != tuple(capture_roles):
                raise ConfigError(
                    "canonical_video_roles must preserve the capture order"
                )

        robot_state_dim = robot.raw.get("state_dim")
        robot_action_dim = robot.raw.get("action_dim")
        policy_state_dim = policy.raw.get("state_dim")
        policy_action_dim = policy.raw.get("action_dim")
        for label, value in {
            "robot.state_dim": robot_state_dim,
            "robot.action_dim": robot_action_dim,
            "policy.state_dim": policy_state_dim,
            "policy.action_dim": policy_action_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"{label} must be a positive integer")

        if robot_state_dim != policy_state_dim:
            raise ConfigError(
                f"State dimension mismatch for {project.project_id}: "
                f"robot={robot_state_dim}, policy={policy_state_dim}"
            )
        if robot_action_dim != policy_action_dim:
            raise ConfigError(
                f"Action dimension mismatch for {project.project_id}: "
                f"robot={robot_action_dim}, policy={policy_action_dim}"
            )
        if len(project.task.start_pose) != robot_state_dim:
            raise ConfigError(
                f"Start-pose dimension mismatch for {project.project_id}: "
                f"pose={len(project.task.start_pose)}, robot={robot_state_dim}"
            )

        robot_cameras = robot.raw.get("camera_roles")
        policy_cameras = policy.raw.get("required_camera_roles")
        if not isinstance(robot_cameras, list) or not all(
            isinstance(item, str) for item in robot_cameras
        ):
            raise ConfigError("robot.camera_roles must be a list of strings")
        if not isinstance(policy_cameras, list) or not all(
            isinstance(item, str) for item in policy_cameras
        ):
            raise ConfigError("policy.required_camera_roles must be a list of strings")
        missing = sorted(set(policy_cameras) - set(robot_cameras))
        if missing:
            raise ConfigError(
                f"Policy cameras are unavailable in robot profile for "
                f"{project.project_id}: {missing}"
            )
        if project.collection is not None:
            default_training_roles = list(
                project.collection.get_training_view().camera_roles
            )
            if policy_cameras != default_training_roles:
                raise ConfigError(
                    "policy.required_camera_roles must exactly match the ordered "
                    "default collection training view: "
                    f"policy={policy_cameras} view={default_training_roles}"
                )

        if project.collection is not None:
            missing_collection_cameras = sorted(
                set(project.collection.capture_camera_roles) - set(robot_cameras)
            )
            if missing_collection_cameras:
                raise ConfigError(
                    f"Collection cameras are unavailable in robot profile for "
                    f"{project.project_id}: {missing_collection_cameras}"
                )
            camera_map = robot.raw.get("cameras")
            if not isinstance(camera_map, dict):
                raise ConfigError("robot.cameras must be an object")
            collection_serials: list[str] = []
            for role in project.collection.capture_camera_roles:
                camera = camera_map.get(role)
                if not isinstance(camera, dict):
                    raise ConfigError(f"robot.cameras.{role} must be an object")
                serial = camera.get("serial")
                if not isinstance(serial, str) or not serial.strip():
                    raise ConfigError(f"robot.cameras.{role}.serial must be a string")
                collection_serials.append(serial)
            if len(set(collection_serials)) != len(collection_serials):
                raise ConfigError("Collection camera serials must be unique")
            for view in project.collection.training_views:
                for role in view.camera_roles:
                    camera = camera_map.get(role)
                    if not isinstance(camera, dict) or not (
                        camera.get("training_input") is True
                        or camera.get("available_for_training") is True
                    ):
                        raise ConfigError(
                            f"Training view {view.view_id} uses camera {role} without "
                            "training capability"
                        )

            can_roles = robot.raw.get("can_roles")
            can_usb_addresses = robot.raw.get("can_usb_addresses")
            if not isinstance(can_roles, dict) or not isinstance(
                can_usb_addresses, dict
            ):
                raise ConfigError(
                    "Collection robot profile requires can_roles and can_usb_addresses"
                )
            can_names: list[str] = []
            can_usb_ids: list[str] = []
            for role in ("left", "right"):
                can_name = can_roles.get(role)
                can_usb_id = can_usb_addresses.get(role)
                if not isinstance(can_name, str) or not can_name.strip():
                    raise ConfigError(f"robot.can_roles.{role} must be a string")
                if not isinstance(can_usb_id, str) or not can_usb_id.strip():
                    raise ConfigError(
                        f"robot.can_usb_addresses.{role} must be a string"
                    )
                can_names.append(can_name)
                can_usb_ids.append(can_usb_id)
            if len(set(can_names)) != 2 or len(set(can_usb_ids)) != 2:
                raise ConfigError("Left/right CAN roles and USB identities must be unique")

        for mode in modes:
            requires_policy = mode.raw.get("requires_policy")
            if not isinstance(requires_policy, bool):
                raise ConfigError(f"{mode.profile_id}.requires_policy must be boolean")
            for key in (
                "adapter_implemented",
                "requires_global_hardware_lock",
                "cross_project_lock_ready",
                "allows_project_switch_while_active",
            ):
                if not isinstance(mode.raw.get(key), bool):
                    raise ConfigError(f"{mode.profile_id}.{key} must be boolean")
            hardware_access = mode.raw.get("hardware_access")
            if not isinstance(hardware_access, str) or not hardware_access:
                raise ConfigError(f"{mode.profile_id}.hardware_access must be a string")
            if hardware_access != "none":
                if mode.raw["requires_global_hardware_lock"] is not True:
                    raise ConfigError(
                        f"Hardware mode {mode.profile_id} must require the global hardware lock"
                    )
                if mode.raw["allows_project_switch_while_active"] is not False:
                    raise ConfigError(
                        f"Hardware mode {mode.profile_id} must forbid active project switching"
                    )
            if (
                hardware_access == "passive_capture"
                and mode.raw.get("cross_project_lock_ready") is not True
                and mode.raw.get("cross_project_guard")
                != "process_scan_and_local_mutex"
            ):
                raise ConfigError(
                    f"Passive collection mode {mode.profile_id} must declare its "
                    "cross-project process guard"
                )

        if project.enabled:
            if project.task.prompt_reviewed is not True:
                raise ConfigError(
                    f"Enabled project {project.project_id} has an unreviewed task prompt"
                )
            if project.collection is not None:
                unreviewed_types = [
                    item.type_id
                    for item in project.collection.types
                    if (
                        item.prompt_reviewed is not True
                        or item.protocol_reviewed is not True
                    )
                ]
                if unreviewed_types:
                    raise ConfigError(
                        f"Enabled project {project.project_id} has unreviewed collection "
                        f"type prompts/protocols: {unreviewed_types}"
                    )
            unavailable_cameras = sorted(
                set(robot_cameras) - set((robot.raw.get("cameras") or {}).keys())
            )
            if unavailable_cameras:
                raise ConfigError(
                    f"Enabled project {project.project_id} has undefined camera roles: "
                    f"{unavailable_cameras}"
                )
            incomplete_modes = [
                mode.profile_id for mode in modes if mode.raw.get("adapter_implemented") is not True
            ]
            if incomplete_modes:
                raise ConfigError(
                    f"Enabled project {project.project_id} has unimplemented workflow adapters: "
                    f"{incomplete_modes}"
                )
            uncoordinated_modes = [
                mode.profile_id
                for mode in modes
                if mode.raw.get("hardware_access") not in {"none", "passive_capture"}
                and mode.raw.get("cross_project_lock_ready") is not True
            ]
            if uncoordinated_modes:
                raise ConfigError(
                    f"Enabled project {project.project_id} has no lock coordination with "
                    f"legacy entry points: {uncoordinated_modes}"
                )
            passive_modes = [
                mode
                for mode in modes
                if mode.raw.get("hardware_access") == "passive_capture"
            ]
            active_modes = [
                mode
                for mode in modes
                if mode.raw.get("hardware_access") not in {"none", "passive_capture"}
            ]
            if passive_modes and robot.raw.get("passive_capture_ready") is not True:
                raise ConfigError(
                    f"Enabled project {project.project_id} requires a robot profile "
                    "that is passive_capture_ready"
                )
            if active_modes and robot.raw.get("active_control_ready") is not True:
                raise ConfigError(
                    f"Enabled project {project.project_id} requires a robot profile "
                    "that is active_control_ready"
                )
            if any(mode.raw.get("requires_policy") for mode in modes):
                if policy.raw.get("execution_ready") is not True:
                    raise ConfigError(
                        f"Enabled project {project.project_id} requires a policy profile "
                        "that is not execution_ready"
                    )
                for key in ("action_horizon", "control_hz", "inference_hz"):
                    value = policy.raw.get(key)
                    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                        raise ConfigError(
                            f"Enabled project {project.project_id} has invalid policy.{key}"
                        )
                model_contract = policy.raw.get("model_contract")
                if not isinstance(model_contract, dict):
                    raise ConfigError("Execution-ready policy requires model_contract")
                if model_contract.get("binding_scheme") != BINDING_SCHEME:
                    raise ConfigError(
                        "Execution-ready policy must use per-project asset bindings"
                    )
                compatibility: dict[str, tuple[str, ...]] = {}
                for key in ("allowed_model_families", "allowed_loader_families"):
                    value = model_contract.get(key)
                    if (
                        not isinstance(value, list)
                        or not value
                        or not all(isinstance(item, str) and item for item in value)
                        or len(set(value)) != len(value)
                    ):
                        raise ConfigError(
                            f"Execution-ready policy model_contract.{key} must be "
                            "a non-empty unique string list"
                        )
                    compatibility[key] = tuple(value)

                inference_mode = next(
                    (mode for mode in modes if mode.profile_id == "inference"),
                    None,
                )
                if inference_mode is not None:
                    if inference_mode.raw.get("full_hash_before_load") is not True:
                        raise ConfigError(
                            "Enabled inference mode must require full SHA-256 before load"
                        )
                    from .checkpoint_assets import list_checkpoint_assets

                    if binding_registry is None:
                        raise ConfigError(
                            f"Enabled inference project {project.project_id} has no "
                            "inference_bindings.json"
                        )
                    reviewed_assets: list[str] = []
                    runtime_adapter_id = inference_mode.raw.get("adapter_id")
                    if not isinstance(runtime_adapter_id, str):
                        raise ConfigError("inference.adapter_id must be a string")
                    runtime_implementation_sha256 = inference_mode.raw.get(
                        "implementation_sha256"
                    )
                    strategy_adapters = inference_mode.raw.get("strategy_adapters")
                    strategy_adapters = (
                        strategy_adapters
                        if isinstance(strategy_adapters, dict)
                        else {}
                    )
                    legacy_adapter = strategy_adapters.get("legacy")
                    legacy_adapter = (
                        legacy_adapter if isinstance(legacy_adapter, dict) else {}
                    )
                    rollout_mode = next(
                        (mode for mode in modes if mode.profile_id == "rollout"),
                        None,
                    )
                    dagger_mode = next(
                        (mode for mode in modes if mode.profile_id == "dagger"),
                        None,
                    )
                    for asset in list_checkpoint_assets(
                        self.paths, project.project_id
                    ):
                        binding = binding_registry.get(asset.model_id, asset.asset_id)
                        assessment = assess_inference_binding(
                            binding,
                            project_id=project.project_id,
                            project_config_sha256=project.digest,
                            model_id=asset.model_id,
                            asset_id=asset.asset_id,
                            asset_manifest_sha256=canonical_digest(asset.raw),
                            model_sha256=asset.model_sha256,
                            norm_sha256=asset.norm_sha256,
                            model_family=asset.model_family,
                            asset_status=asset.status,
                            state_dim=int(robot.raw.get("state_dim", 0)),
                            action_dim=int(robot.raw.get("action_dim", 0)),
                            policy_profile_id=policy.profile_id,
                            policy_profile_sha256=policy.digest,
                            robot_profile_id=robot.profile_id,
                            robot_profile_sha256=robot.digest,
                            rollout_profile_id=(
                                rollout_mode.profile_id
                                if rollout_mode is not None
                                else None
                            ),
                            rollout_profile_sha256=(
                                rollout_mode.digest
                                if rollout_mode is not None
                                else None
                            ),
                            dagger_profile_id=(
                                dagger_mode.profile_id
                                if dagger_mode is not None
                                else None
                            ),
                            dagger_profile_sha256=(
                                dagger_mode.digest
                                if dagger_mode is not None
                                else None
                            ),
                            mode_profile_id=inference_mode.profile_id,
                            mode_profile_sha256=inference_mode.digest,
                            runtime_adapter_id=runtime_adapter_id,
                            runtime_implementation_sha256=(
                                runtime_implementation_sha256
                                if isinstance(runtime_implementation_sha256, str)
                                else None
                            ),
                            strategy_adapter_id=(
                                legacy_adapter.get("adapter_id")
                                if isinstance(legacy_adapter.get("adapter_id"), str)
                                else None
                            ),
                            strategy_implementation_sha256=(
                                legacy_adapter.get("implementation_sha256")
                                if isinstance(
                                    legacy_adapter.get("implementation_sha256"), str
                                )
                                else None
                            ),
                            allowed_model_families=compatibility[
                                "allowed_model_families"
                            ],
                            allowed_loader_families=compatibility[
                                "allowed_loader_families"
                            ],
                            strategy="legacy",
                        )
                        if assessment.ready:
                            reviewed_assets.append(asset.identity)
                    if not reviewed_assets:
                        raise ConfigError(
                            f"Enabled inference project {project.project_id} has no "
                            "execution-reviewed Legacy checkpoint binding"
                        )

    def validate_all_profiles(self) -> int:
        count = 0
        for category, id_key in PROFILE_ID_KEYS.items():
            root = self.paths.contained(Path("profiles") / category)
            if not root.is_dir():
                raise RegistryError(f"Missing profile directory: {root}")
            for path in sorted(root.glob("*.json")):
                if path.name.startswith(("_", ".")):
                    continue
                if path.is_symlink():
                    raise RegistryError(f"Profile cannot be a symlink: {path}")
                raw = read_json_object(self.paths, path)
                profile_id = raw.get(id_key)
                if not isinstance(profile_id, str):
                    raise ConfigError(f"Missing {id_key}: {path}")
                validate_identifier(profile_id, label=f"{category} profile ID")
                if path.stem != profile_id:
                    raise ConfigError(
                        f"Profile filename/ID mismatch: {path.name} declares {profile_id}"
                    )
                self.load_profile(category, profile_id)
                count += 1
        return count
