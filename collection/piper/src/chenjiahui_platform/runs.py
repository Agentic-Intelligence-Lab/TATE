from __future__ import annotations

import json
import os
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import canonical_digest
from .errors import ConfigError
from .paths import validate_identifier
from .registry import ProjectRegistry


def make_run_id(now: datetime | None = None) -> str:
    timestamp = (now or datetime.now(timezone.utc)).astimezone().strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_{secrets.token_hex(3)}"


def _write_json_atomic_exclusive(path: Path, value: dict[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def resolve_run_config(
    registry: ProjectRegistry,
    project_id: str,
    mode_id: str,
    *,
    collection_type_id: str | None = None,
) -> dict[str, Any]:
    validate_identifier(project_id, label="project ID")
    validate_identifier(mode_id, label="mode ID")
    project = registry.get_project(project_id)
    if not project.enabled:
        raise ConfigError(f"Project is disabled and cannot prepare runs: {project_id}")
    if mode_id not in project.modes:
        raise ConfigError(f"Mode {mode_id} is not enabled for project {project_id}")

    robot = registry.load_profile("robots", project.robot_profile)
    policy = registry.load_profile("policies", project.policy_profile)
    mode = registry.load_profile("modes", mode_id)
    return resolve_run_config_snapshot(
        registry,
        project,
        robot,
        policy,
        mode,
        collection_type_id=collection_type_id,
    )


def resolve_run_config_snapshot(
    registry: ProjectRegistry,
    project: Any,
    robot: Any,
    policy: Any,
    mode: Any,
    *,
    collection_type_id: str | None = None,
    collection_runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve a manifest from already validated, immutable config documents."""

    project_id = project.project_id
    mode_id = mode.profile_id
    paths = registry.paths

    selected_collection = None
    collection_storage = None
    collection_digest = None
    if mode_id == "human_collect":
        if project.collection is None:
            raise ConfigError(f"Project has no collection configuration: {project_id}")
        if collection_type_id is None:
            raise ConfigError("human_collect runs require an explicit collection type ID")
        selected_type = project.collection.get_type(collection_type_id)
        collection_storage = {
            key: str(value)
            for key, value in paths.collection_layout(
                project_id,
                selected_type.type_id,
                selected_type.capture_contract_id,
                selected_type.stream_id,
            ).items()
        }
        selected_collection = {
            "type_id": selected_type.type_id,
            "display_name": selected_type.display_name,
            "dataset_name": selected_type.dataset_name,
            "capture_contract_id": selected_type.capture_contract_id,
            "stream_id": selected_type.stream_id,
            "task_prompt": selected_type.task_prompt,
            "prompt_reviewed": selected_type.prompt_reviewed,
            "annotation_family": selected_type.annotation_family,
            "protocol_id": selected_type.protocol_id,
            "protocol_reviewed": selected_type.protocol_reviewed,
            "annotation_schema_id": selected_type.annotation_schema_id,
            "failure_schema_id": selected_type.failure_schema_id,
            "success_definition": selected_type.success_definition,
            "capture_view_id": project.collection.capture_view_id,
            "capture_camera_roles": list(project.collection.capture_camera_roles),
            "canonical_video_roles": list(project.collection.canonical_video_roles),
            "default_training_view": {
                "view_id": project.collection.default_training_view_id,
                "camera_roles": list(
                    project.collection.get_training_view().camera_roles
                ),
            },
            "available_training_views": [
                {
                    "view_id": view.view_id,
                    "display_name": view.display_name,
                    "camera_roles": list(view.camera_roles),
                }
                for view in project.collection.training_views
            ],
            "fps": project.collection.fps,
            "camera_width": project.collection.camera_width,
            "camera_height": project.collection.camera_height,
        }
        if collection_runtime is not None:
            selected_collection["capture_runtime"] = collection_runtime
        collection_digest = canonical_digest(selected_collection)

    configuration_digests = {
        "project": project.digest,
        "robot": robot.digest,
        "policy": policy.digest,
        "mode": mode.digest,
    }
    if collection_digest is not None:
        configuration_digests["collection_selection"] = collection_digest

    return {
        "manifest_schema_version": 2,
        "project": project.raw,
        "profiles": {
            "robot": robot.raw,
            "policy": policy.raw,
            "mode": mode.raw,
        },
        "configuration_digests": configuration_digests,
        "storage": {
            "data_root": str(paths.data_root(project_id)),
            "checkpoint_root": str(paths.checkpoint_root(project_id)),
            "run_root": str(paths.run_root(project_id)),
            "artifact_root": str(paths.artifact_root(project_id)),
            "collection": collection_storage,
        },
        "selected_collection": selected_collection,
    }


def prepare_resolved_run(
    registry: ProjectRegistry,
    project_id: str,
    mode_id: str,
    resolved: dict[str, Any],
    *,
    run_id: str | None = None,
    collection_type_id: str | None = None,
) -> Path:
    """Persist a pre-resolved snapshot without re-reading mutable config files."""

    validate_identifier(project_id, label="project ID")
    validate_identifier(mode_id, label="mode ID")
    resolved_project = resolved.get("project")
    resolved_profiles = resolved.get("profiles")
    if not isinstance(resolved_project, dict) or resolved_project.get(
        "project_id"
    ) != project_id:
        raise ConfigError("Resolved manifest project ID does not match target directory")
    if not isinstance(resolved_profiles, dict):
        raise ConfigError("Resolved manifest profiles must be an object")
    resolved_mode = resolved_profiles.get("mode")
    if not isinstance(resolved_mode, dict) or resolved_mode.get("mode_id") != mode_id:
        raise ConfigError("Resolved manifest mode ID does not match target directory")
    actual_run_id = run_id or make_run_id()
    if mode_id == "human_collect":
        if collection_type_id is None:
            raise ConfigError("human_collect runs require an explicit collection type ID")
        selected_collection = resolved.get("selected_collection")
        if not isinstance(selected_collection, dict) or selected_collection.get(
            "type_id"
        ) != collection_type_id:
            raise ConfigError(
                "Resolved collection type does not match the target run directory"
            )
        capture_contract_id = selected_collection.get("capture_contract_id")
        stream_id = selected_collection.get("stream_id")
        if not isinstance(capture_contract_id, str) or not isinstance(stream_id, str):
            raise ConfigError(
                "Resolved collection contract and stream IDs must be strings"
            )
        expected_layout = registry.paths.collection_layout(
            project_id,
            collection_type_id,
            capture_contract_id,
            stream_id,
        )
        storage = resolved.get("storage")
        collection_storage = (
            storage.get("collection") if isinstance(storage, dict) else None
        )
        expected_storage = {
            key: str(value) for key, value in expected_layout.items()
        }
        if collection_storage != expected_storage:
            raise ConfigError(
                "Resolved collection storage does not match the selected type"
            )
        run_dir = registry.paths.collection_run_dir(
            project_id, collection_type_id, actual_run_id
        )
    else:
        run_dir = registry.paths.run_dir(project_id, mode_id, actual_run_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    manifest = {
        **resolved,
        "run_id": actual_run_id,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "status": "prepared",
        "hardware_accessed": False,
    }
    manifest_path = run_dir / "resolved_config.json"
    try:
        _write_json_atomic_exclusive(manifest_path, manifest)
    except Exception:
        try:
            run_dir.rmdir()
        except OSError:
            pass
        raise
    return manifest_path


def prepare_run(
    registry: ProjectRegistry,
    project_id: str,
    mode_id: str,
    *,
    run_id: str | None = None,
    collection_type_id: str | None = None,
) -> Path:
    resolved = resolve_run_config(
        registry,
        project_id,
        mode_id,
        collection_type_id=collection_type_id,
    )
    return prepare_resolved_run(
        registry,
        project_id,
        mode_id,
        resolved,
        run_id=run_id,
        collection_type_id=collection_type_id,
    )
