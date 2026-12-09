from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .paths import WorkspacePaths, validate_identifier


MAX_CONFIG_BYTES = 1024 * 1024
CAPTURE_CONTRACT_ID_RE = re.compile(r"^capture_(c[0-9]{4})$")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonstandard_constant(value: str) -> None:
    raise ConfigError(f"Non-finite JSON number is not allowed: {value}")


def read_json_object(paths: WorkspacePaths, path: Path) -> dict[str, Any]:
    resolved = paths.require_regular_file(path)
    if resolved.stat().st_size > MAX_CONFIG_BYTES:
        raise ConfigError(f"Configuration is larger than {MAX_CONFIG_BYTES} bytes: {resolved}")
    try:
        value = json.loads(
            resolved.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot parse JSON configuration {resolved}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration must contain a JSON object: {resolved}")
    return value


def canonical_digest(value: dict[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    return value


def _reject_unknown_fields(
    value: dict[str, Any],
    allowed: set[str],
    label: str,
) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"{label} contains unknown fields: {unknown}")


def _require_string(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ConfigError(f"{label} must be a non-empty string")
    return value.strip()


def _require_string_list(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{label} must be a non-empty list")
    result = tuple(_require_string(item, f"{label} item") for item in value)
    if len(set(result)) != len(result):
        raise ConfigError(f"{label} contains duplicates")
    return result


def _require_float_list(value: Any, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{label} must be a non-empty numeric list")
    result: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ConfigError(f"{label}[{index}] must be numeric")
        converted = float(item)
        if not math.isfinite(converted):
            raise ConfigError(f"{label}[{index}] must be finite")
        result.append(converted)
    return tuple(result)


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{label} must be true or false")
    return value


def _require_positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True)
class TaskSpec:
    prompt: str
    prompt_reviewed: bool
    annotation_family: str
    start_pose: tuple[float, ...]
    failure_labels: tuple[str, ...]


@dataclass(frozen=True)
class CollectionTypeSpec:
    type_id: str
    display_name: str
    dataset_name: str
    capture_contract_id: str
    stream_id: str
    task_prompt: str
    prompt_reviewed: bool
    annotation_family: str
    protocol_id: str
    protocol_reviewed: bool
    annotation_schema_id: str
    failure_schema_id: str
    success_definition: str
    num_episodes: int | None = None


@dataclass(frozen=True)
class TrainingViewSpec:
    view_id: str
    display_name: str
    camera_roles: tuple[str, ...]


@dataclass(frozen=True)
class CollectionSpec:
    schema_version: int
    adapter_id: str
    default_type_id: str
    types: tuple[CollectionTypeSpec, ...]
    capture_view_id: str
    capture_camera_roles: tuple[str, ...]
    canonical_video_roles: tuple[str, ...]
    default_training_view_id: str
    training_views: tuple[TrainingViewSpec, ...]
    fps: int
    num_episodes: int
    episode_time_s: int
    resume: bool
    camera_width: int
    camera_height: int

    def get_type(self, type_id: str | None = None) -> CollectionTypeSpec:
        selected = type_id or self.default_type_id
        validate_identifier(selected, label="collection type ID")
        for item in self.types:
            if item.type_id == selected:
                return item
        raise ConfigError(f"Unknown collection type: {selected}")

    def episode_limit(self, type_id: str | None = None) -> int:
        override = self.get_type(type_id).num_episodes
        return self.num_episodes if override is None else override

    def get_training_view(self, view_id: str | None = None) -> TrainingViewSpec:
        selected = view_id or self.default_training_view_id
        validate_identifier(selected, label="training view ID")
        for item in self.training_views:
            if item.view_id == selected:
                return item
        raise ConfigError(f"Unknown training view: {selected}")

    @property
    def sidecar_camera_roles(self) -> tuple[str, ...]:
        canonical = set(self.canonical_video_roles)
        return tuple(role for role in self.capture_camera_roles if role not in canonical)


@dataclass(frozen=True)
class ProjectSpec:
    schema_version: int
    project_id: str
    display_name: str
    enabled: bool
    task: TaskSpec
    robot_profile: str
    policy_profile: str
    modes: tuple[str, ...]
    collection: CollectionSpec | None
    source_path: Path
    raw: dict[str, Any]
    digest: str

    @classmethod
    def load(cls, paths: WorkspacePaths, path: Path) -> "ProjectSpec":
        raw = read_json_object(paths, path)
        _reject_unknown_fields(
            raw,
            {
                "schema_version",
                "project_id",
                "display_name",
                "enabled",
                "task",
                "profiles",
                "modes",
                "collection",
                "migration_status",
            },
            "project",
        )
        if raw.get("schema_version") != 2:
            raise ConfigError(f"Unsupported project schema_version in {path}")

        project_id = _require_string(raw.get("project_id"), "project_id")
        validate_identifier(project_id, label="project ID")
        display_name = _require_string(raw.get("display_name"), "display_name")
        enabled = raw.get("enabled")
        if not isinstance(enabled, bool):
            raise ConfigError("enabled must be true or false")

        task_raw = _require_mapping(raw.get("task"), "task")
        _reject_unknown_fields(
            task_raw,
            {
                "prompt",
                "prompt_reviewed",
                "annotation_family",
                "start_pose",
                "failure_labels",
            },
            "task",
        )
        task = TaskSpec(
            prompt=_require_string(task_raw.get("prompt"), "task.prompt"),
            prompt_reviewed=_require_bool(
                task_raw.get("prompt_reviewed", False), "task.prompt_reviewed"
            ),
            annotation_family=_require_string(
                task_raw.get("annotation_family"), "task.annotation_family"
            ),
            start_pose=_require_float_list(task_raw.get("start_pose"), "task.start_pose"),
            failure_labels=_require_string_list(
                task_raw.get("failure_labels"), "task.failure_labels"
            ),
        )

        profiles = _require_mapping(raw.get("profiles"), "profiles")
        _reject_unknown_fields(profiles, {"robot", "policy"}, "profiles")
        robot_profile = _require_string(profiles.get("robot"), "profiles.robot")
        policy_profile = _require_string(profiles.get("policy"), "profiles.policy")
        validate_identifier(robot_profile, label="robot profile ID")
        validate_identifier(policy_profile, label="policy profile ID")

        modes = _require_string_list(raw.get("modes"), "modes")
        for mode in modes:
            validate_identifier(mode, label="mode ID")

        collection: CollectionSpec | None = None
        collection_value = raw.get("collection")
        if "human_collect" in modes or collection_value is not None:
            collection_raw = _require_mapping(collection_value, "collection")
            _reject_unknown_fields(
                collection_raw,
                {
                    "schema_version",
                    "adapter_id",
                    "default_type_id",
                    "types",
                    "capture_view_id",
                    "capture_camera_roles",
                    "canonical_video_roles",
                    "default_training_view_id",
                    "training_views",
                    "fps",
                    "num_episodes",
                    "episode_time_s",
                    "resume",
                    "camera_width",
                    "camera_height",
                },
                "collection",
            )
            if collection_raw.get("schema_version") != 2:
                raise ConfigError("collection.schema_version must be 2")
            adapter_id = _require_string(collection_raw.get("adapter_id"), "collection.adapter_id")
            default_type_id = _require_string(
                collection_raw.get("default_type_id"), "collection.default_type_id"
            )
            validate_identifier(default_type_id, label="default collection type ID")

            types_value = collection_raw.get("types")
            if not isinstance(types_value, list) or not types_value:
                raise ConfigError("collection.types must be a non-empty list")
            collection_types: list[CollectionTypeSpec] = []
            for index, value in enumerate(types_value):
                item = _require_mapping(value, f"collection.types[{index}]")
                _reject_unknown_fields(
                    item,
                    {
                        "type_id",
                        "display_name",
                        "dataset_name",
                        "capture_contract_id",
                        "stream_id",
                        "task_prompt",
                        "prompt_reviewed",
                        "annotation_family",
                        "protocol_id",
                        "protocol_reviewed",
                        "annotation_schema_id",
                        "failure_schema_id",
                        "success_definition",
                        "num_episodes",
                    },
                    f"collection.types[{index}]",
                )
                type_id = _require_string(
                    item.get("type_id"), f"collection.types[{index}].type_id"
                )
                dataset_name = _require_string(
                    item.get("dataset_name"),
                    f"collection.types[{index}].dataset_name",
                )
                capture_contract_id = _require_string(
                    item.get("capture_contract_id"),
                    f"collection.types[{index}].capture_contract_id",
                )
                stream_id = _require_string(
                    item.get("stream_id"), f"collection.types[{index}].stream_id"
                )
                validate_identifier(type_id, label="collection type ID")
                validate_identifier(dataset_name, label="collection dataset name")
                validate_identifier(capture_contract_id, label="capture contract ID")
                validate_identifier(stream_id, label="collection stream ID")
                contract_match = CAPTURE_CONTRACT_ID_RE.fullmatch(
                    capture_contract_id
                )
                if contract_match is None:
                    raise ConfigError(
                        "collection capture_contract_id must use capture_cNNNN"
                    )
                expected_dataset_name = (
                    f"{project_id}_{type_id}_{contract_match.group(1)}"
                )
                if dataset_name != expected_dataset_name:
                    raise ConfigError(
                        "collection dataset_name must be derived from project, type, "
                        "and capture contract: "
                        f"expected {expected_dataset_name!r}, got {dataset_name!r}"
                    )
                collection_types.append(
                    CollectionTypeSpec(
                        type_id=type_id,
                        num_episodes=(
                            _require_positive_int(item["num_episodes"], f"collection.types[{index}].num_episodes")
                            if "num_episodes" in item else None
                        ),
                        display_name=_require_string(
                            item.get("display_name"),
                            f"collection.types[{index}].display_name",
                        ),
                        dataset_name=dataset_name,
                        capture_contract_id=capture_contract_id,
                        stream_id=stream_id,
                        task_prompt=_require_string(
                            item.get("task_prompt"),
                            f"collection.types[{index}].task_prompt",
                        ),
                        prompt_reviewed=_require_bool(
                            item.get("prompt_reviewed", False),
                            f"collection.types[{index}].prompt_reviewed",
                        ),
                        annotation_family=_require_string(
                            item.get("annotation_family"),
                            f"collection.types[{index}].annotation_family",
                        ),
                        protocol_id=_require_string(
                            item.get("protocol_id"),
                            f"collection.types[{index}].protocol_id",
                        ),
                        protocol_reviewed=_require_bool(
                            item.get("protocol_reviewed", False),
                            f"collection.types[{index}].protocol_reviewed",
                        ),
                        annotation_schema_id=_require_string(
                            item.get("annotation_schema_id"),
                            f"collection.types[{index}].annotation_schema_id",
                        ),
                        failure_schema_id=_require_string(
                            item.get("failure_schema_id"),
                            f"collection.types[{index}].failure_schema_id",
                        ),
                        success_definition=_require_string(
                            item.get("success_definition"),
                            f"collection.types[{index}].success_definition",
                        ),
                    )
                )
                for identifier_label, identifier_value in (
                    ("collection protocol ID", collection_types[-1].protocol_id),
                    (
                        "annotation schema ID",
                        collection_types[-1].annotation_schema_id,
                    ),
                    ("failure schema ID", collection_types[-1].failure_schema_id),
                ):
                    validate_identifier(identifier_value, label=identifier_label)

            type_ids = [item.type_id for item in collection_types]
            dataset_names = [item.dataset_name for item in collection_types]
            display_names = [item.display_name for item in collection_types]
            if len(set(type_ids)) != len(type_ids):
                raise ConfigError("collection.types contains duplicate type_id values")
            if len(set(dataset_names)) != len(dataset_names):
                raise ConfigError("collection.types contains duplicate dataset_name values")
            if len(set(display_names)) != len(display_names):
                raise ConfigError("collection.types contains duplicate display_name values")
            if default_type_id not in type_ids:
                raise ConfigError("collection.default_type_id does not name a configured type")

            capture_view_id = _require_string(
                collection_raw.get("capture_view_id"), "collection.capture_view_id"
            )
            default_training_view_id = _require_string(
                collection_raw.get("default_training_view_id"),
                "collection.default_training_view_id",
            )
            validate_identifier(capture_view_id, label="capture view ID")
            validate_identifier(default_training_view_id, label="default training view ID")
            capture_camera_roles = _require_string_list(
                collection_raw.get("capture_camera_roles"),
                "collection.capture_camera_roles",
            )
            canonical_video_roles = _require_string_list(
                collection_raw.get("canonical_video_roles"),
                "collection.canonical_video_roles",
            )
            for role in capture_camera_roles + canonical_video_roles:
                validate_identifier(role, label="camera role")
            if not set(canonical_video_roles).issubset(capture_camera_roles):
                raise ConfigError(
                    "collection.canonical_video_roles must be a subset of capture_camera_roles"
                )

            views_value = collection_raw.get("training_views")
            if not isinstance(views_value, list) or not views_value:
                raise ConfigError("collection.training_views must be a non-empty list")
            training_views: list[TrainingViewSpec] = []
            for index, value in enumerate(views_value):
                item = _require_mapping(value, f"collection.training_views[{index}]")
                _reject_unknown_fields(
                    item,
                    {"view_id", "display_name", "camera_roles"},
                    f"collection.training_views[{index}]",
                )
                view_id = _require_string(
                    item.get("view_id"), f"collection.training_views[{index}].view_id"
                )
                validate_identifier(view_id, label="training view ID")
                camera_roles = _require_string_list(
                    item.get("camera_roles"),
                    f"collection.training_views[{index}].camera_roles",
                )
                for role in camera_roles:
                    validate_identifier(role, label="training camera role")
                if not set(camera_roles).issubset(canonical_video_roles):
                    raise ConfigError(
                        f"Training view {view_id} is not available in canonical video roles"
                    )
                training_views.append(
                    TrainingViewSpec(
                        view_id=view_id,
                        display_name=_require_string(
                            item.get("display_name"),
                            f"collection.training_views[{index}].display_name",
                        ),
                        camera_roles=camera_roles,
                    )
                )

            view_ids = [item.view_id for item in training_views]
            if len(set(view_ids)) != len(view_ids):
                raise ConfigError("collection.training_views contains duplicate view_id values")
            if default_training_view_id not in view_ids:
                raise ConfigError(
                    "collection.default_training_view_id does not name a configured view"
                )

            validate_identifier(adapter_id, label="collection adapter ID")
            collection = CollectionSpec(
                schema_version=2,
                adapter_id=adapter_id,
                default_type_id=default_type_id,
                types=tuple(collection_types),
                capture_view_id=capture_view_id,
                capture_camera_roles=capture_camera_roles,
                canonical_video_roles=canonical_video_roles,
                default_training_view_id=default_training_view_id,
                training_views=tuple(training_views),
                fps=_require_positive_int(collection_raw.get("fps"), "collection.fps"),
                num_episodes=_require_positive_int(
                    collection_raw.get("num_episodes"), "collection.num_episodes"
                ),
                episode_time_s=_require_positive_int(
                    collection_raw.get("episode_time_s"), "collection.episode_time_s"
                ),
                resume=_require_bool(collection_raw.get("resume"), "collection.resume"),
                camera_width=_require_positive_int(
                    collection_raw.get("camera_width"), "collection.camera_width"
                ),
                camera_height=_require_positive_int(
                    collection_raw.get("camera_height"), "collection.camera_height"
                ),
            )

        return cls(
            schema_version=2,
            project_id=project_id,
            display_name=display_name,
            enabled=enabled,
            task=task,
            robot_profile=robot_profile,
            policy_profile=policy_profile,
            modes=modes,
            collection=collection,
            source_path=path.resolve(strict=True),
            raw=raw,
            digest=canonical_digest(raw),
        )
