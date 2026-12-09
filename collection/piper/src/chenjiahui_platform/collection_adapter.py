from __future__ import annotations

from .can_binding import collection_environment
from .collection_three_camera import CORE_ROLES, render_launcher

import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .config import (
    CollectionSpec, CollectionTypeSpec, canonical_digest, MAX_CONFIG_BYTES,
    _reject_duplicate_keys, _reject_nonstandard_constant,
)
from .errors import ConfigError
from .registry import ProjectRegistry
from .runs import prepare_resolved_run, resolve_run_config_snapshot


RISE_COLLECTION_ROOT = Path(
    "/home/ps/Documents/RISE/scripts/piper_backpack/data_collection/"
    "vendor_lerobot_piper/piper_scripts"
)
RISE_COLLECTION_LAUNCHER = RISE_COLLECTION_ROOT / "collect_data_gui_4cam_new.sh"
LEROBOT_PYTHON = Path("/home/ps/miniconda3/envs/lerobot/bin/python")
INTEGRATION_FILES = {
    RISE_COLLECTION_LAUNCHER: "a77c013d510fda1ab3802cc9c7f6b85c1f69db6fa357495e606baa0b428835b7",
    RISE_COLLECTION_ROOT
    / "utils/collect_data_gui_4cam_recovered.py": (
        "8d4644b4249e467d1b9040480ad7413d14a7572a0a4538e813703b32f29afcfc"
    ),
    RISE_COLLECTION_ROOT
    / "can_activate.sh": "0048b22677bfb29018eaf1b4e99c9393fee5e3872bcf518474d7fb74ccab0f35",
}
INTEGRATION_FILES[Path(__file__).with_name("tate_validate_realtime.py")] = "f8faad20d643df33cc6abaf187cfa2bee6c762b8867dda770e664bfb8c25ea07"
THREE_CAMERA_ADAPTER = Path(__file__).with_name("collection_three_camera.py")
THREE_CAMERA_ADAPTER_SHA256 = "bbe051d54f6d1deecb0210fac48136c255576afaaf8a3457b74540f092c4ab6d"


def _three_camera(collection: CollectionSpec) -> bool:
    return tuple(collection.capture_camera_roles) == CORE_ROLES


def _integration_files(collection: CollectionSpec) -> dict[Path, str]:
    files = dict(INTEGRATION_FILES)
    if _three_camera(collection):
        files[THREE_CAMERA_ADAPTER] = THREE_CAMERA_ADAPTER_SHA256
    return files


def _storage_strategy(collection: CollectionSpec) -> str:
    return "canonical_three_camera" if _three_camera(collection) else "canonical_four_camera"


DATASET_ROOT_KEYS = (
    "normal",
    "dagger",
    "normal_failures",
    "dagger_failures",
)
MEDIA_FEATURE_KEY = re.compile(r"^observation\.images\.[A-Za-z0-9_]+$")
CANONICAL_DATA_PATH = (
    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
)
CANONICAL_VIDEO_PATH = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)
CAPTURE_ADAPTER_REVISION = "human_collect_v2_canonical_4cam_r1"
TRUSTED_EXECUTABLE_PATH = (
    "/home/ps/miniconda3/envs/lerobot/bin:/usr/local/sbin:/usr/local/bin:"
    "/usr/sbin:/usr/bin:/sbin:/bin"
)
CAMERA_ROTATIONS = {
    "head": "none",
    "left_wrist": "none",
    "right_wrist": "none",
    "front_view": "none",
}
VIDEO_ENCODING_CONTRACT = {
    "time_base": "1/1000000",
    "codec": "libopenh264",
    "pixel_format": "yuv420p",
    "gop_size": 2,
    "crf": 30,
    "encode_workers": 4,
}
CAN_PREFLIGHT_CONTRACT = {
    "bitrate": 1000000,
    "settle_time_s": 5,
}
SAFE_HOST_ENVIRONMENT = (
    "DBUS_SESSION_BUS_ADDRESS",
    "DISPLAY",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LOGNAME",
    "PATH",
    "SHELL",
    "TERM",
    "USER",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
)


@dataclass(frozen=True)
class CollectionLaunchPlan:
    project: Any
    collection: CollectionSpec
    selected_type: CollectionTypeSpec
    robot: Any
    policy: Any
    mode: Any
    layout: dict[str, Path]
    capture_contract: dict[str, Any]
    capture_contract_digest: str
    source_digests: dict[str, str]
    environment: dict[str, str]


def _launch_confirmation_token(plan: CollectionLaunchPlan) -> str:
    return canonical_digest(
        {
            "project_id": plan.project.project_id,
            "collection_type_id": plan.selected_type.type_id,
            "capture_contract_digest": plan.capture_contract_digest,
            "configuration_digests": plan.source_digests,
        }
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_symlinks(root: Path) -> list[Path]:
    if root.is_symlink():
        return [root]
    if not root.is_dir():
        return []
    symlinks: list[Path] = []
    for current_root, directory_names, file_names in os.walk(root, followlinks=False):
        current = Path(current_root)
        for name in directory_names + file_names:
            candidate = current / name
            if candidate.is_symlink():
                symlinks.append(candidate)
    return symlinks


def _sanitized_python_environment() -> dict[str, str]:
    env = {
        name: os.environ[name]
        for name in SAFE_HOST_ENVIRONMENT
        if name in os.environ
    }
    env.update(
        {
            "PATH": TRUSTED_EXECUTABLE_PATH,
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return env


def _media_feature_keys(
    info: dict[str, Any],
    dtype: str,
    info_path: Path,
) -> tuple[list[str], list[str]]:
    features = info.get("features")
    if features is None:
        return [], []
    if not isinstance(features, dict):
        return [], [f"{info_path}: features must be an object"]

    keys: list[str] = []
    errors: list[str] = []
    for feature_key, descriptor in features.items():
        if not isinstance(descriptor, dict) or descriptor.get("dtype") != dtype:
            continue
        if not MEDIA_FEATURE_KEY.fullmatch(feature_key):
            errors.append(
                f"{info_path}: unsafe {dtype} feature key: {feature_key!r}; "
                "expected observation.images.<identifier>"
            )
            continue
        keys.append(feature_key)
    return keys, errors


def _selection(
    registry: ProjectRegistry,
    project_id: str,
    type_id: str | None,
) -> tuple[Any, CollectionSpec, CollectionTypeSpec, dict[str, Path]]:
    project = registry.get_project(project_id)
    collection = project.collection
    if collection is None:
        raise ConfigError(f"Project has no collection configuration: {project_id}")
    selected_type = collection.get_type(type_id)
    layout = registry.paths.collection_layout(
        project_id,
        selected_type.type_id,
        selected_type.capture_contract_id,
        selected_type.stream_id,
    )
    return project, collection, selected_type, layout


def _capture_contract_payload(
    registry: ProjectRegistry,
    project: Any,
    collection: CollectionSpec,
    selected_type: CollectionTypeSpec,
    *,
    robot_document: Any | None = None,
) -> dict[str, Any]:
    robot = robot_document or registry.load_profile("robots", project.robot_profile)
    cameras = _required_mapping(robot.raw.get("cameras"), "robot.cameras")
    can_roles = _required_mapping(robot.raw.get("can_roles"), "robot.can_roles")
    can_usb = _required_mapping(
        robot.raw.get("can_usb_addresses"), "robot.can_usb_addresses"
    )
    camera_serials = {
        role: _required_mapping(cameras.get(role), f"robot.cameras.{role}").get("serial")
        for role in collection.capture_camera_roles
    }
    robot_capture_contract = {
        "robot_profile_id": robot.profile_id,
        "camera_serials": camera_serials,
        "can_roles": {role: can_roles.get(role) for role in ("left", "right")},
        "can_usb_addresses": {
            role: can_usb.get(role) for role in ("left", "right")
        },
        "resource_lock": robot.raw.get("resource_lock"),
    }
    return {
        "schema_version": 2,
        "project_id": project.project_id,
        "adapter_id": collection.adapter_id,
        "adapter_revision": "human_collect_v2_canonical_3cam_r1" if _three_camera(collection) else CAPTURE_ADAPTER_REVISION,
        "environment_policy": "capture_env_allowlist_v1",
        "dataset_schema_id": "lerobot_canonical_3cam_v1" if _three_camera(collection) else "lerobot_canonical_4cam_v1",
        "collection_type_id": selected_type.type_id,
        "capture_contract_id": selected_type.capture_contract_id,
        "stream_id": selected_type.stream_id,
        "dataset_name": selected_type.dataset_name,
        "task_prompt": selected_type.task_prompt,
        "annotation_family": selected_type.annotation_family,
        "protocol_id": selected_type.protocol_id,
        "annotation_schema_id": selected_type.annotation_schema_id,
        "failure_schema_id": selected_type.failure_schema_id,
        "success_definition": selected_type.success_definition,
        "failure_labels": list(project.task.failure_labels),
        "capture_view_id": collection.capture_view_id,
        "capture_camera_roles": list(collection.capture_camera_roles),
        "canonical_video_roles": list(collection.canonical_video_roles),
        "camera_serials": camera_serials,
        "robot_capture_contract": robot_capture_contract,
        "robot_capture_contract_digest": canonical_digest(robot_capture_contract),
        "camera_rotations": {
            role: CAMERA_ROTATIONS.get(role, "none")
            for role in collection.capture_camera_roles
        },
        "video_encoding": VIDEO_ENCODING_CONTRACT,
        "can_preflight": CAN_PREFLIGHT_CONTRACT,
        "fps": collection.fps,
        "camera_width": collection.camera_width,
        "camera_height": collection.camera_height,
        "episode_time_s": collection.episode_time_s,
        "integration_sha256": {
            str(path): digest for path, digest in _integration_files(collection).items()
        },
    }


def _validate_dataset_camera_roles(
    info: dict[str, Any],
    info_path: Path,
    expected_roles: tuple[str, ...],
    expected_fps: int,
    expected_width: int,
    expected_height: int,
) -> list[str]:
    features = info.get("features")
    if not isinstance(features, dict):
        return [f"{info_path}: features must be an object"]
    expected_keys = [f"observation.images.{role}" for role in expected_roles]
    actual_keys = [
        key
        for key in features
        if isinstance(key, str) and key.startswith("observation.images.")
    ]
    errors: list[str] = []
    if actual_keys != expected_keys:
        errors.append(
            f"{info_path}: canonical camera feature order mismatch; "
            f"expected={expected_keys} actual={actual_keys}"
        )
    expected_shape = [expected_height, expected_width, 3]
    for key in expected_keys:
        descriptor = features.get(key)
        if not isinstance(descriptor, dict):
            errors.append(f"{info_path}: missing video feature descriptor: {key}")
            continue
        if descriptor.get("dtype") != "video":
            errors.append(
                f"{info_path}: {key} must have dtype='video'; "
                f"got {descriptor.get('dtype')!r}"
            )
        if descriptor.get("shape") != expected_shape:
            errors.append(
                f"{info_path}: {key} shape mismatch; "
                f"expected={expected_shape} actual={descriptor.get('shape')!r}"
            )
        if descriptor.get("names") != ["height", "width", "channels"]:
            errors.append(
                f"{info_path}: {key} names must be "
                "['height', 'width', 'channels']"
            )
        video = _normalized_video_metadata(descriptor)
        if not isinstance(video, dict):
            errors.append(f"{info_path}: {key} is missing video metadata")
            continue
        expected_video_values = {
            "width": expected_width,
            "height": expected_height,
            "channels": 3,
            "codec": "h264",
            "pix_fmt": "yuv420p",
            "time_base": "1/1000000",
            "is_depth_map": False,
            "has_audio": False,
        }
        for field, expected in expected_video_values.items():
            if video.get(field) != expected:
                errors.append(
                    f"{info_path}: {key}.video.{field} mismatch; "
                    f"expected={expected!r} actual={video.get(field)!r}"
                )
        nominal_fps = video.get("nominal_fps")
        if (
            isinstance(nominal_fps, bool)
            or not isinstance(nominal_fps, (int, float))
            or min(abs(float(nominal_fps) - expected_fps),
                   abs(float(nominal_fps) - expected_fps * 1000 / 1001)) > 1e-6
        ):
            errors.append(
                f"{info_path}: {key}.video.nominal_fps mismatch; "
                f"expected={expected_fps} actual={nominal_fps!r}"
            )
    if info.get("fps") != expected_fps:
        errors.append(
            f"{info_path}: fps mismatch; expected={expected_fps} "
            f"actual={info.get('fps')!r}"
        )
    timestamp = features.get("timestamp")
    if not isinstance(timestamp, dict) or timestamp.get("dtype") not in {
        "float32",
        "float64",
    }:
        errors.append(f"{info_path}: missing numeric timestamp feature")
    return errors


def _normalized_video_metadata(
    descriptor: dict[str, Any],
) -> dict[str, Any] | None:
    """Read canonical LeRobot metadata or the pinned RISE flattened format."""
    canonical = descriptor.get("video")
    if isinstance(canonical, dict):
        return canonical

    rise_info = descriptor.get("info")
    if not isinstance(rise_info, dict):
        return None
    field_keys = {
        "width": "video.width",
        "height": "video.height",
        "channels": "video.channels",
        "codec": "video.codec",
        "pix_fmt": "video.pix_fmt",
        "time_base": "video.time_base",
        "nominal_fps": "video.nominal_fps",
        "is_depth_map": "video.is_depth_map",
    }
    if not any(key in rise_info for key in field_keys.values()):
        return None
    normalized = {
        field: rise_info.get(source_key)
        for field, source_key in field_keys.items()
    }
    if "has_audio" in rise_info:
        normalized["has_audio"] = rise_info["has_audio"]
    else:
        normalized["has_audio"] = rise_info.get("video.has_audio")
    return normalized


def _read_collection_json(
    registry: ProjectRegistry, project_id: str, type_id: str, path: Path,
) -> dict[str, Any]:
    registry.paths.require_collection_storage_path(project_id, type_id, path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_CONFIG_BYTES:
        raise ConfigError(f"Invalid collection metadata file: {path}")
    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonstandard_constant,
    )
    if not isinstance(value, dict):
        raise ConfigError(f"Collection metadata must be a JSON object: {path}")
    return value


def _validate_dataset_templates(
    registry: ProjectRegistry,
    project_id: str,
    type_id: str,
    dataset_root: Path,
    expected_camera_roles: tuple[str, ...],
    expected_fps: int,
    expected_width: int,
    expected_height: int,
    expected_prompt: str,
) -> list[str]:
    if not dataset_root.exists():
        return []
    if dataset_root.is_symlink() or not dataset_root.is_dir():
        return [f"existing dataset root is not a regular directory: {dataset_root}"]
    info_path = dataset_root / "meta/info.json"
    if not info_path.is_file() or info_path.is_symlink():
        return [f"existing dataset has no regular meta/info.json: {dataset_root}"]
    try:
        info = _read_collection_json(registry, project_id, type_id, info_path)
    except Exception as exc:
        return [f"cannot read existing dataset metadata {info_path}: {exc}"]

    errors: list[str] = []
    if info.get("data_path") != CANONICAL_DATA_PATH:
        errors.append(
            f"{info_path}: data_path must match the canonical capture template"
        )
    if info.get("video_path") != CANONICAL_VIDEO_PATH:
        errors.append(
            f"{info_path}: video_path must match the canonical capture template"
        )
    errors.extend(
        _validate_dataset_camera_roles(
            info,
            info_path,
            expected_camera_roles,
            expected_fps,
            expected_width,
            expected_height,
        )
    )
    default_format_values = {
        "episode_chunk": 0,
        "episode_index": 0,
        "frame_index": 0,
        "video_key": "observation.images.head",
        "image_key": "observation.images.head",
    }
    video_keys, video_errors = _media_feature_keys(info, "video", info_path)
    image_keys, image_errors = _media_feature_keys(info, "image", info_path)
    errors.extend(video_errors)
    errors.extend(image_errors)
    for key in ("data_path", "video_path", "image_path"):
        template = info.get(key)
        if template is None:
            continue
        if not isinstance(template, str) or not template:
            errors.append(f"{info_path}: {key} must be a non-empty relative template")
            continue
        template_path = Path(template)
        if template_path.is_absolute() or ".." in template_path.parts or template.startswith("~"):
            errors.append(f"{info_path}: unsafe {key} template: {template}")
            continue
        media_keys = [None]
        if key == "video_path" and video_keys:
            media_keys = video_keys
        elif key == "image_path" and image_keys:
            media_keys = image_keys
        for media_key in media_keys:
            format_values = dict(default_format_values)
            if media_key is not None:
                format_values["video_key" if key == "video_path" else "image_key"] = media_key
            try:
                rendered = template.format(**format_values)
            except (KeyError, IndexError, ValueError) as exc:
                errors.append(f"{info_path}: cannot render {key} template {template!r}: {exc}")
                break
            rendered_path = Path(rendered)
            if rendered_path.is_absolute() or ".." in rendered_path.parts:
                errors.append(f"{info_path}: rendered {key} escapes dataset: {rendered}")
                continue
            candidate = (dataset_root / rendered_path).resolve(strict=False)
            try:
                candidate.relative_to(dataset_root.resolve(strict=True))
            except ValueError:
                errors.append(f"{info_path}: rendered {key} escapes dataset: {candidate}")
    errors.extend(
        _validate_dataset_task_metadata(
            dataset_root,
            info,
            expected_prompt,
            expected_camera_roles,
        )
    )
    return errors


def _read_jsonl_objects(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    if path.is_symlink() or not path.is_file():
        return [], [f"missing regular JSONL metadata file: {path}"]
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return [], [f"cannot read JSONL metadata {path}: {exc}"]
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
            continue
        if not isinstance(value, dict):
            errors.append(f"{path}:{line_number}: record must be an object")
            continue
        records.append(value)
    return records, errors


def _validate_dataset_task_metadata(
    dataset_root: Path,
    info: dict[str, Any],
    expected_prompt: str,
    expected_camera_roles: tuple[str, ...],
) -> list[str]:
    tasks_path = dataset_root / "meta/tasks.jsonl"
    tasks, errors = _read_jsonl_objects(tasks_path)
    if len(tasks) != 1:
        errors.append(f"{tasks_path}: expected exactly one task record; got {len(tasks)}")
    elif (
        set(tasks[0]) != {"task_index", "task"}
        or type(tasks[0].get("task_index")) is not int
        or tasks[0].get("task_index") != 0
        or tasks[0].get("task") != expected_prompt
    ):
        errors.append(
            f"{tasks_path}: task must exactly match the frozen collection prompt"
        )
    if info.get("total_tasks") != 1:
        errors.append(
            f"{dataset_root}/meta/info.json: total_tasks must equal 1 for a typed stream"
        )

    total_episodes = info.get("total_episodes")
    if not isinstance(total_episodes, int) or isinstance(total_episodes, bool):
        errors.append(f"{dataset_root}/meta/info.json: total_episodes must be an integer")
        return errors
    total_videos = info.get("total_videos")
    expected_total_videos = total_episodes * len(expected_camera_roles)
    if total_videos != expected_total_videos:
        errors.append(
            f"{dataset_root}/meta/info.json: total_videos mismatch; "
            f"expected={expected_total_videos} actual={total_videos!r}"
        )
    if total_episodes == 0:
        return errors

    episodes_path = dataset_root / "meta/episodes.jsonl"
    episodes, episode_errors = _read_jsonl_objects(episodes_path)
    errors.extend(episode_errors)
    if len(episodes) != total_episodes:
        errors.append(
            f"{episodes_path}: episode count mismatch; "
            f"expected={total_episodes} actual={len(episodes)}"
        )
    seen_indices: set[int] = set()
    chunks_size = info.get("chunks_size")
    if not isinstance(chunks_size, int) or isinstance(chunks_size, bool) or chunks_size <= 0:
        errors.append(f"{dataset_root}/meta/info.json: chunks_size must be positive")
        return errors
    expected_video_keys = [
        f"observation.images.{role}" for role in expected_camera_roles
    ]
    for record in episodes:
        episode_index = record.get("episode_index")
        if (
            not isinstance(episode_index, int)
            or isinstance(episode_index, bool)
            or episode_index < 0
            or episode_index in seen_indices
        ):
            errors.append(f"{episodes_path}: invalid or duplicate episode_index")
            continue
        seen_indices.add(episode_index)
        if record.get("tasks") != [expected_prompt]:
            errors.append(
                f"{episodes_path}: episode {episode_index} task does not match prompt"
            )
        episode_chunk = episode_index // chunks_size
        data_relative = CANONICAL_DATA_PATH.format(
            episode_chunk=episode_chunk,
            episode_index=episode_index,
        )
        data_path = dataset_root / data_relative
        if (
            data_path.is_symlink()
            or not data_path.is_file()
            or data_path.stat().st_size <= 0
        ):
            errors.append(
                f"{episodes_path}: episode {episode_index} is missing a regular "
                f"non-empty data file: {data_path}"
            )
        for video_key in expected_video_keys:
            relative = CANONICAL_VIDEO_PATH.format(
                episode_chunk=episode_chunk,
                episode_index=episode_index,
                video_key=video_key,
            )
            video_path = dataset_root / relative
            if (
                video_path.is_symlink()
                or not video_path.is_file()
                or video_path.stat().st_size <= 0
            ):
                errors.append(
                    f"{episodes_path}: episode {episode_index} is missing a regular "
                    f"non-empty video {video_key}: {video_path}"
                )
    return errors


def _legacy_local_only_entries(contract_root: Path) -> list[Path]:
    if not contract_root.is_dir() or contract_root.is_symlink():
        return []
    entries: list[Path] = []
    for current_root, directory_names, file_names in os.walk(
        contract_root, followlinks=False
    ):
        current = Path(current_root)
        for name in directory_names + file_names:
            if "_local_only" in name:
                entries.append(current / name)
    return entries


def _validate_existing_collection_storage_plan(
    registry: ProjectRegistry,
    plan: CollectionLaunchPlan,
) -> list[str]:
    collection = plan.collection
    layout = plan.layout
    errors: list[str] = []
    for label, path in layout.items():
        try:
            registry.paths.require_collection_storage_path(
                plan.project.project_id, plan.selected_type.type_id, path
            )
        except Exception as exc:
            errors.append(f"unsafe {label} path: {exc}")
            continue
        if path.exists() and path.is_symlink():
            errors.append(f"{label} path is a symlink: {path}")
            continue
        for symlink in _find_symlinks(path):
            errors.append(f"{label} tree contains a symlink: {symlink}")
    for key in DATASET_ROOT_KEYS:
        errors.extend(
            _validate_dataset_templates(
                registry,
                plan.project.project_id,
                plan.selected_type.type_id,
                layout[key],
                collection.canonical_video_roles,
                collection.fps,
                collection.camera_width,
                collection.camera_height,
                plan.selected_type.task_prompt,
            )
        )

    contract_root = layout["normal"].parent
    for legacy_entry in _legacy_local_only_entries(contract_root):
        errors.append(
            "legacy local-only sidecar content is incompatible with canonical four-camera "
            f"storage: {legacy_entry}"
        )
    contract_path = contract_root / "capture_contract.json"
    expected_contract = plan.capture_contract
    existing_dataset = any(layout[key].exists() for key in DATASET_ROOT_KEYS)
    if contract_path.exists():
        if contract_path.is_symlink() or not contract_path.is_file():
            errors.append(f"capture contract is not a regular file: {contract_path}")
        else:
            try:
                actual_contract = _read_collection_json(
                    registry, plan.project.project_id, plan.selected_type.type_id, contract_path
                )
            except Exception as exc:
                errors.append(f"cannot read capture contract {contract_path}: {exc}")
            else:
                if actual_contract != expected_contract:
                    errors.append(
                        f"capture contract mismatch at {contract_path}; use a new "
                        "capture_contract_id instead of resuming"
                    )
    elif existing_dataset:
        errors.append(
            f"existing dataset is missing immutable capture contract: {contract_path}"
        )
    return errors


def validate_existing_collection_storage(
    registry: ProjectRegistry,
    project_id: str,
    type_id: str,
) -> list[str]:
    plan = _build_launch_plan(registry, project_id, type_id)
    return _validate_existing_collection_storage_plan(registry, plan)


def _collection_preview_from_plan(
    registry: ProjectRegistry,
    plan: CollectionLaunchPlan,
) -> dict[str, Any]:
    project = plan.project
    collection = plan.collection
    selected_type = plan.selected_type
    layout = plan.layout
    mode = plan.mode
    robot = plan.robot

    blockers: list[str] = []
    if os.environ.get("TATE_ALLOW_HARDWARE") != "1":
        blockers.append("TATE development mode: real collection is disabled (TATE_ALLOW_HARDWARE is not 1)")
    if not project.enabled:
        blockers.append("project is disabled")
    if not project.task.prompt_reviewed:
        blockers.append("project task contract is not reviewed")
    if not selected_type.prompt_reviewed:
        blockers.append(
            f"collection type prompt is not reviewed: {selected_type.type_id}"
        )
    if not selected_type.protocol_reviewed:
        blockers.append(
            f"collection protocol is not reviewed: {selected_type.protocol_id}"
        )
    if mode.raw.get("adapter_implemented") is not True:
        blockers.append("human collection adapter is not implemented")
    if robot.raw.get("passive_capture_ready") is not True:
        blockers.append("robot profile is not passive_capture_ready")

    active_storage = {key: str(value) for key, value in layout.items()}
    contract = plan.capture_contract

    return {
        "project_id": project.project_id,
        "display_name": project.display_name,
        "mode": "human_collect",
        "adapter_id": collection.adapter_id,
        "available_collection_types": [
            {
                "type_id": item.type_id,
                "display_name": item.display_name,
                "prompt_reviewed": item.prompt_reviewed,
                "protocol_id": item.protocol_id,
                "protocol_reviewed": item.protocol_reviewed,
            }
            for item in collection.types
        ],
        "selected_collection_type": {
            "type_id": selected_type.type_id,
            "display_name": selected_type.display_name,
            "capture_contract_id": selected_type.capture_contract_id,
            "stream_id": selected_type.stream_id,
            "annotation_family": selected_type.annotation_family,
            "protocol_id": selected_type.protocol_id,
            "protocol_reviewed": selected_type.protocol_reviewed,
            "annotation_schema_id": selected_type.annotation_schema_id,
            "failure_schema_id": selected_type.failure_schema_id,
            "success_definition": selected_type.success_definition,
        },
        "task_prompt": selected_type.task_prompt,
        "prompt_reviewed": selected_type.prompt_reviewed,
        "dataset_name": selected_type.dataset_name,
        "collection": {
            "fps": collection.fps,
            "num_episodes": collection.episode_limit(selected_type.type_id),
            "episode_time_s": collection.episode_time_s,
            "resume": collection.resume,
            "camera_width": collection.camera_width,
            "camera_height": collection.camera_height,
        },
        "camera_contract": {
            "capture_view_id": collection.capture_view_id,
            "capture_camera_roles": list(collection.capture_camera_roles),
            "canonical_video_roles": list(collection.canonical_video_roles),
            "camera_serials": contract["camera_serials"],
            "storage_strategy": _storage_strategy(collection),
            "default_training_view_id": collection.default_training_view_id,
            "training_views": [
                {
                    "view_id": view.view_id,
                    "display_name": view.display_name,
                    "camera_roles": list(view.camera_roles),
                }
                for view in collection.training_views
            ],
        },
        "storage": active_storage,
        "capture_contract": {
            "path": str(layout["normal"].parent / "capture_contract.json"),
            "digest": plan.capture_contract_digest,
        },
        "launch_confirmation_token": _launch_confirmation_token(plan),
        "integration": {
            "launcher": str(RISE_COLLECTION_LAUNCHER),
            "python": str(LEROBOT_PYTHON),
            "external_files_are_read_only": True,
        },
        "launch_ready": not blockers,
        "launch_blockers": blockers,
    }


def collection_preview(
    registry: ProjectRegistry,
    project_id: str,
    type_id: str | None = None,
) -> dict[str, Any]:
    if type_id is None:
        project = registry.get_project(project_id)
        if project.collection is None:
            raise ConfigError(f"Project has no collection configuration: {project_id}")
        type_id = project.collection.default_type_id
    return _collection_preview_from_plan(
        registry,
        _build_launch_plan(registry, project_id, type_id),
    )


def _static_check_plan(
    registry: ProjectRegistry,
    plan: CollectionLaunchPlan,
) -> dict[str, Any]:
    preview = _collection_preview_from_plan(registry, plan)
    errors = list(preview["launch_blockers"])
    errors.extend(_validate_existing_collection_storage_plan(registry, plan))
    verified_files: list[dict[str, str]] = []

    for path, expected_sha256 in _integration_files(plan.collection).items():
        if path.is_symlink() or not path.is_file():
            errors.append(f"missing or symlinked integration file: {path}")
            continue
        actual_sha256 = _sha256(path)
        if actual_sha256 != expected_sha256:
            errors.append(
                f"integration hash mismatch: {path} expected={expected_sha256} "
                f"actual={actual_sha256}"
            )
        verified_files.append(
            {
                "path": str(path),
                "expected_sha256": expected_sha256,
                "actual_sha256": actual_sha256,
            }
        )

    if _three_camera(plan.collection):
        try:
            render_launcher(RISE_COLLECTION_LAUNCHER.read_text(encoding="utf-8"), RISE_COLLECTION_ROOT)
        except (ConfigError, OSError) as exc:
            errors.append(str(exc))

    try:
        resolved_python = LEROBOT_PYTHON.resolve(strict=True)
        resolved_python.relative_to(Path("/home/ps/miniconda3/envs/lerobot").resolve())
    except (FileNotFoundError, ValueError) as exc:
        errors.append(f"LeRobot Python escapes its pinned environment: {LEROBOT_PYTHON}: {exc}")
    else:
        if not resolved_python.is_file() or not os.access(resolved_python, os.X_OK):
            errors.append(f"LeRobot Python is not executable: {resolved_python}")
        if not plan.environment.get("DISPLAY"):
            errors.append("No DISPLAY is available for the collection GUI")
        probe = subprocess.run(
            [
                str(LEROBOT_PYTHON),
                "-c",
                (
                    "import sys, tkinter; "
                    "root=tkinter.Tk(); root.withdraw(); root.update(); root.destroy(); "
                    "print(sys.version.split()[0])"
                ),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            env=dict(plan.environment),
        )
        if probe.returncode != 0:
            errors.append(f"LeRobot Python/Tk probe failed: {probe.stderr.strip()}")

    return {
        **preview,
        "ok": not errors,
        "errors": errors,
        "configuration_digests": dict(plan.source_digests),
        "verified_integration_files": verified_files,
    }


def static_check_collection(
    registry: ProjectRegistry,
    project_id: str,
    type_id: str,
) -> dict[str, Any]:
    return _static_check_plan(
        registry,
        _build_launch_plan(registry, project_id, type_id),
    )


def _required_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    return value


def _build_collection_environment_from_documents(
    registry: ProjectRegistry,
    project: Any,
    collection: CollectionSpec,
    selected_type: CollectionTypeSpec,
    robot_document: Any,
    layout: dict[str, Path],
) -> dict[str, str]:
    project_id = project.project_id
    robot = robot_document.raw
    cameras = _required_mapping(robot.get("cameras"), "robot.cameras")
    can_roles = _required_mapping(robot.get("can_roles"), "robot.can_roles")
    can_usb = _required_mapping(robot.get("can_usb_addresses"), "robot.can_usb_addresses")

    required_cameras = collection.capture_camera_roles
    missing_cameras = [name for name in required_cameras if name not in cameras]
    if missing_cameras:
        raise ConfigError(f"Robot profile is missing collection cameras: {missing_cameras}")

    serials: dict[str, str] = {}
    for name in required_cameras:
        camera = _required_mapping(cameras[name], f"robot.cameras.{name}")
        serial = camera.get("serial")
        if not isinstance(serial, str) or not serial.isdigit():
            raise ConfigError(f"Invalid camera serial for {name}: {serial!r}")
        serials[name] = serial

    for role in ("left", "right"):
        if not isinstance(can_roles.get(role), str) or not can_roles[role]:
            raise ConfigError(f"Missing CAN role: {role}")
        if not isinstance(can_usb.get(role), str) or not can_usb[role]:
            raise ConfigError(f"Missing CAN USB identity: {role}")

    for path in layout.values():
        registry.paths.require_collection_storage_path(
            project.project_id, selected_type.type_id, path
        )
    launcher_core_roles = {"head", "left_wrist", "right_wrist"}
    launcher_aux_roles = [
        role for role in required_cameras if role not in launcher_core_roles
    ]
    if (
        tuple(required_cameras[:3]) != CORE_ROLES
        or len(launcher_aux_roles) not in (0, 1)
        or len(required_cameras) not in (3, 4)
    ):
        raise ConfigError("Collection requires head, left_wrist, right_wrist, optionally followed by one auxiliary camera")
    if tuple(collection.canonical_video_roles) != tuple(required_cameras):
        raise ConfigError("All captured cameras must be saved in canonical order")
    launcher_aux_role = launcher_aux_roles[0] if launcher_aux_roles else ""
    env = _sanitized_python_environment()
    env.update(
        {
            "CHENJIAHUI_PROJECT_ID": project_id,
            "CHENJIAHUI_COLLECTION_TYPE_ID": selected_type.type_id,
            "CHENJIAHUI_CAPTURE_CONTRACT_ID": selected_type.capture_contract_id,
            "DATASET_NAME": selected_type.dataset_name,
            "DATASET_ROOT": str(layout["normal"]),
            "SINGLE_TASK": selected_type.task_prompt,
            "FPS": str(collection.fps),
            "CAMERA_FPS": str(collection.fps),
            "CAMERA_WIDTH": str(collection.camera_width),
            "CAMERA_HEIGHT": str(collection.camera_height),
            "HEAD_CAMERA_ROTATION": CAMERA_ROTATIONS["head"],
            "LEFT_WRIST_CAMERA_ROTATION": CAMERA_ROTATIONS["left_wrist"],
            "RIGHT_WRIST_CAMERA_ROTATION": CAMERA_ROTATIONS["right_wrist"],
            "AUX_CAMERA_ROTATION": CAMERA_ROTATIONS.get(launcher_aux_role, "none"),
            "VIDEO_TIME_BASE": VIDEO_ENCODING_CONTRACT["time_base"],
            "VIDEO_CODEC": VIDEO_ENCODING_CONTRACT["codec"],
            "VIDEO_PIX_FMT": VIDEO_ENCODING_CONTRACT["pixel_format"],
            "VIDEO_GOP_SIZE": str(VIDEO_ENCODING_CONTRACT["gop_size"]),
            "VIDEO_CRF": str(VIDEO_ENCODING_CONTRACT["crf"]),
            "VIDEO_ENCODE_WORKERS": str(
                VIDEO_ENCODING_CONTRACT["encode_workers"]
            ),
            "NUM_EPISODES": str(collection.episode_limit(selected_type.type_id)),
            "UNLIMITED_EPISODES": "false",
            "EPISODE_TIME_S": str(collection.episode_time_s),
            "RESUME": str(collection.resume).lower(),
            "PYTHON_BIN": str(LEROBOT_PYTHON),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "INCLUDE_AUX_CAMERA": "false" if _three_camera(collection) else "true",
            "LOCAL_ONLY_CAMERA_KEY": "",
            "LOCAL_ONLY_VIDEO_ROOT": "",
            "SFT_SUCCESS_ANNOTATIONS": "true",
            "REFERENCE_DATASET_ROOT": "",
            "VALIDATE_AFTER_RECORD": "true",
            "HEAD_CAMERA_SERIAL": serials["head"],
            "LEFT_WRIST_CAMERA_SERIAL": serials["left_wrist"],
            "RIGHT_WRIST_CAMERA_SERIAL": serials["right_wrist"],
            "AUX_CAMERA_KEY": launcher_aux_role,
            "AUX_CAMERA_SERIAL": serials.get(launcher_aux_role, ""),
            "LEFT_CAN_NAME": can_roles["left"],
            "RIGHT_CAN_NAME": can_roles["right"],
            "LEFT_CAN_USB_ADDRESS": can_usb["left"],
            "RIGHT_CAN_USB_ADDRESS": can_usb["right"],
            "EXPECTED_CAN_INTERFACES": f"{can_roles['left']} {can_roles['right']}",
            "CAN_BITRATE": str(CAN_PREFLIGHT_CONTRACT["bitrate"]),
            "CAN_SETTLE_TIME_S": str(CAN_PREFLIGHT_CONTRACT["settle_time_s"]),
        }
    )
    env, _can_resolution = collection_environment(registry.paths.root, env)
    return {str(key): str(value) for key, value in env.items()}


# Reviewed 2026-10-30: only CAN identity selectors/guards changed in these
# launch dependencies. Existing dataset contracts remain immutable; each new
# run separately records and verifies the CURRENT integration file hashes.
_LEGACY_CAN_INTEGRATION = {
    str(RISE_COLLECTION_LAUNCHER): "afe15489110661b1dabdc57fafde0f598be5630bb78ecf322fae07a4ee0dcb8e",
    str(RISE_COLLECTION_ROOT / "can_activate.sh"): "65034071703f1c57ff33b2eaa81d63c451378c70dddbb953ad684d5a1b536e06",
    str(RISE_COLLECTION_ROOT / "utils/collect_data_gui_4cam_recovered.py"): "8d4644b4249e467d1b9040480ad7413d14a7572a0a4538e813703b32f29afcfc",
}


def _reuse_reviewed_can_contract(current, existing):
    if existing.get("integration_sha256") != _LEGACY_CAN_INTEGRATION:
        return current
    if {k: v for k, v in current.items() if k != "integration_sha256"} != {k: v for k, v in existing.items() if k != "integration_sha256"}:
        return current
    return existing


def _build_launch_plan(
    registry: ProjectRegistry,
    project_id: str,
    type_id: str,
) -> CollectionLaunchPlan:
    project, collection, selected_type, layout = _selection(
        registry, project_id, type_id
    )
    robot = registry.load_profile("robots", project.robot_profile)
    policy = registry.load_profile("policies", project.policy_profile)
    mode = registry.load_profile("modes", "human_collect")
    capture_contract = _capture_contract_payload(
        registry,
        project,
        collection,
        selected_type,
        robot_document=robot,
    )
    existing_contract_path = layout["normal"].parent / "capture_contract.json"
    if existing_contract_path.is_file() and not existing_contract_path.is_symlink():
        existing_contract = _read_collection_json(registry, project.project_id, selected_type.type_id, existing_contract_path)
        capture_contract = _reuse_reviewed_can_contract(capture_contract, existing_contract)
    environment = _build_collection_environment_from_documents(
        registry,
        project,
        collection,
        selected_type,
        robot,
        layout,
    )
    return CollectionLaunchPlan(
        project=project,
        collection=collection,
        selected_type=selected_type,
        robot=robot,
        policy=policy,
        mode=mode,
        layout=layout,
        capture_contract=capture_contract,
        capture_contract_digest=canonical_digest(capture_contract),
        source_digests={
            "project": project.digest,
            "robot": robot.digest,
            "policy": policy.digest,
            "mode": mode.digest,
            "collection_storage": canonical_digest(
                registry.paths.collection_storage_config(project_id)
            ),
        },
        environment=environment,
    )


def _assert_plan_sources_unchanged(
    registry: ProjectRegistry,
    plan: CollectionLaunchPlan,
) -> None:
    current_project = registry.get_project(plan.project.project_id)
    current_digests = {
        "project": current_project.digest,
        "robot": registry.load_profile(
            "robots", current_project.robot_profile
        ).digest,
        "policy": registry.load_profile(
            "policies", current_project.policy_profile
        ).digest,
        "mode": registry.load_profile("modes", "human_collect").digest,
        "collection_storage": canonical_digest(
            registry.paths.collection_storage_config(plan.project.project_id)
        ),
    }
    current_layout = registry.paths.collection_layout(
        plan.project.project_id, plan.selected_type.type_id,
        plan.selected_type.capture_contract_id, plan.selected_type.stream_id,
    )
    if current_layout != plan.layout:
        raise ConfigError("Collection storage changed after the launch plan was frozen")
    if current_digests != plan.source_digests:
        raise ConfigError(
            "Collection configuration changed after the launch plan was frozen; "
            "review the updated preview and try again"
        )


def build_collection_environment(
    registry: ProjectRegistry,
    project_id: str,
    type_id: str,
) -> dict[str, str]:
    return dict(_build_launch_plan(registry, project_id, type_id).environment)


def _find_conflicting_processes() -> list[str]:
    pattern = (
        "collect_data_gui|control_robot.py|piper_start_ms_node|"
        "pi05base_gui.py|pi05_3cam_real_robot_client.py|online_client.py|"
        "right_master_drag_policy_test.py|openpi_piper_.*remote_client.py|"
        "openpi_piper_.*inference.py|move_.*piper.*pose.py|"
        "replay_piper_dataset|can_activate.sh"
    )
    result = subprocess.run(
        ["pgrep", "-af", pattern],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode not in {0, 1}:
        raise ConfigError(f"Could not inspect conflicting processes: {result.stderr.strip()}")
    return [line for line in result.stdout.splitlines() if line.strip()]


def _write_json_exclusive(path: Path, value: dict[str, Any]) -> None:
    _write_json_atomic_exclusive(path, value)


def _write_json_atomic_exclusive(path: Path, value: dict[str, Any]) -> None:
    """Atomically publish a new JSON file without ever replacing an existing one."""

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


def _assert_integration_files_unchanged(collection: CollectionSpec) -> None:
    for path, expected_sha256 in _integration_files(collection).items():
        if path.is_symlink() or not path.is_file():
            raise ConfigError(f"Integration file changed before launch: {path}")
        actual_sha256 = _sha256(path)
        if actual_sha256 != expected_sha256:
            raise ConfigError(
                f"Integration file changed before launch: {path}; "
                f"expected={expected_sha256} actual={actual_sha256}"
            )


def _collection_storage_snapshot(
    registry: ProjectRegistry,
    plan: CollectionLaunchPlan,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for key in DATASET_ROOT_KEYS:
        dataset_root = plan.layout[key]
        item: dict[str, Any] = {"path": str(dataset_root), "exists": dataset_root.exists()}
        info_path = dataset_root / "meta/info.json"
        if info_path.is_file() and not info_path.is_symlink():
            try:
                info = _read_collection_json(
                    registry, plan.project.project_id, plan.selected_type.type_id, info_path
                )
            except Exception as exc:
                item["metadata_error"] = f"{type(exc).__name__}: {exc}"
            else:
                for field in (
                    "total_episodes",
                    "total_frames",
                    "total_videos",
                    "total_tasks",
                ):
                    item[field] = info.get(field)
        snapshot[key] = item
    return snapshot


def _collection_storage_delta(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, dict[str, int]]:
    delta: dict[str, dict[str, int]] = {}
    for key in DATASET_ROOT_KEYS:
        changes: dict[str, int] = {}
        before_item = before.get(key, {})
        after_item = after.get(key, {})
        for field in ("total_episodes", "total_frames", "total_videos"):
            initial = before_item.get(field, 0)
            final = after_item.get(field, 0)
            if type(initial) is int and type(final) is int:
                changes[field] = final - initial
        delta[key] = changes
    return delta


def launch_collection(
    registry: ProjectRegistry,
    project_id: str,
    type_id: str,
    *,
    confirmation: str,
    confirmation_token: str,
) -> int:
    # Development checkout: explicitly opt in only when the robot is free.
    if os.environ.get("TATE_ALLOW_HARDWARE") != "1":
        raise ConfigError(
            "TATE is in development mode; collection is disabled. "
            "When the robot is free, start with TATE_ALLOW_HARDWARE=1."
        )
    expected_confirmation = f"{project_id}/{type_id}"
    if confirmation != expected_confirmation:
        raise ConfigError(
            "Collection launch requires an exact project/type confirmation: "
            f"{expected_confirmation}"
        )
    plan = _build_launch_plan(registry, project_id, type_id)
    expected_token = _launch_confirmation_token(plan)
    if confirmation_token != expected_token:
        raise ConfigError(
            "Collection launch confirmation is stale; review the current preview "
            "and confirm it again"
        )
    check = _static_check_plan(registry, plan)
    if not check["ok"]:
        raise ConfigError("Collection static check failed: " + "; ".join(check["errors"]))

    project = plan.project
    collection = plan.collection
    selected_type = plan.selected_type
    layout = plan.layout
    contract_root = layout["normal"].parent
    registry.paths.require_collection_storage_path(
        project.project_id, selected_type.type_id, contract_root
    )
    for path in layout.values():
        registry.paths.require_collection_storage_path(
            project.project_id, selected_type.type_id, path
        )

    resource_lock = plan.robot.raw["resource_lock"]
    # Share the ORIGINAL inode: a copied workspace-local lock is insufficient.
    lock_path = Path("/home/ps/Documents/chenjiahui/state/locks") / f"{resource_lock}.lock"
    if any(p.is_symlink() for p in (lock_path, *lock_path.parents)) or not lock_path.is_file():
        raise ConfigError("Original global hardware lock is missing or symlinked; refusing hardware access")
    dataset_lock_path = registry.paths.collection_lock_path(
        project_id,
        selected_type.type_id,
        selected_type.capture_contract_id,
        selected_type.stream_id,
    )
    dataset_lock_path.parent.mkdir(parents=True, exist_ok=True)
    registry.paths.require_no_symlink_components(dataset_lock_path)
    with lock_path.open("rb") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConfigError(
                "Another Chenjiahui project currently owns the Piper hardware lock"
            ) from exc

        with dataset_lock_path.open("a+", encoding="utf-8") as dataset_lock_handle:
            try:
                fcntl.flock(
                    dataset_lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                )
            except BlockingIOError as exc:
                raise ConfigError(
                    "The selected collection dataset is already owned by another writer"
                ) from exc

            _assert_plan_sources_unchanged(registry, plan)
            storage_errors = _validate_existing_collection_storage_plan(
                registry, plan
            )
            if storage_errors:
                raise ConfigError(
                    "Collection storage changed after preflight: "
                    + "; ".join(storage_errors)
                )

            conflicts = _find_conflicting_processes()
            if conflicts:
                raise ConfigError(
                    "Existing collection/robot processes were detected; stop them manually "
                    "first: " + " | ".join(conflicts)
                )

            _assert_plan_sources_unchanged(registry, plan)
            live_environment, can_resolution = collection_environment(registry.paths.root, plan.environment)
            collection_runtime = {
                "resolved_can_binding": can_resolution,
                "storage_strategy": _storage_strategy(collection),
                "capture_contract_path": str(
                    contract_root / "capture_contract.json"
                ),
                "capture_contract_digest": plan.capture_contract_digest,
                "camera_serials": plan.capture_contract["camera_serials"],
                "capture_view_id": collection.capture_view_id,
                "capture_camera_roles": list(collection.capture_camera_roles),
                "canonical_video_roles": list(collection.canonical_video_roles),
            }
            resolved = resolve_run_config_snapshot(
                registry,
                project,
                plan.robot,
                plan.policy,
                plan.mode,
                collection_type_id=selected_type.type_id,
                collection_runtime=collection_runtime,
            )
            manifest_path = prepare_resolved_run(
                registry,
                project_id,
                "human_collect",
                resolved,
                collection_type_id=selected_type.type_id,
            )
            run_dir = manifest_path.parent
            launch_record = {
                "resolved_can_binding": can_resolution,
                "schema_version": 2,
                "project_id": project_id,
                "collection_type_id": selected_type.type_id,
                "collection_type_display_name": selected_type.display_name,
                "capture_contract_id": selected_type.capture_contract_id,
                "capture_contract_digest": plan.capture_contract_digest,
                "adapter_id": collection.adapter_id,
                "platform_version": __version__,
                "launcher": str(RISE_COLLECTION_LAUNCHER),
                "verified_integration_files": check.get(
                    "verified_integration_files", []
                ),
                "dataset_name": selected_type.dataset_name,
                "dataset_layout": {
                    key: str(value) for key, value in layout.items()
                },
                "task_prompt": selected_type.task_prompt,
                "annotation_family": selected_type.annotation_family,
                "capture_view_id": collection.capture_view_id,
                "capture_camera_roles": list(collection.capture_camera_roles),
                "canonical_video_roles": list(collection.canonical_video_roles),
                "default_training_view_id": collection.default_training_view_id,
                "camera_serials": plan.capture_contract["camera_serials"],
                "video_encoding": plan.capture_contract["video_encoding"],
                "camera_rotations": plan.capture_contract["camera_rotations"],
                "configuration_digests": dict(plan.source_digests),
                "fps": collection.fps,
                "camera_width": collection.camera_width,
                "camera_height": collection.camera_height,
                "started_at": datetime.now(timezone.utc).astimezone().isoformat(),
            }
            return_code = 1
            error: str | None = None
            phase = "prelaunch"
            launcher_started = False
            storage_before: dict[str, Any] = {}
            storage_after: dict[str, Any] = {}
            postflight_errors: list[str] = []
            snapshot_errors: list[str] = []
            try:
                storage_before = _collection_storage_snapshot(registry, plan)
                _assert_plan_sources_unchanged(registry, plan)
                contract_root.mkdir(parents=True, exist_ok=True)
                registry.paths.require_collection_storage_path(
                    project.project_id, selected_type.type_id, contract_root
                )
                contract_path = contract_root / "capture_contract.json"
                if not contract_path.exists():
                    _write_json_atomic_exclusive(
                        contract_path, plan.capture_contract
                    )
                _write_json_exclusive(
                    run_dir / "collection_launch.json", launch_record
                )
                _assert_plan_sources_unchanged(registry, plan)
                _assert_integration_files_unchanged(collection)
                latest_environment, _ = collection_environment(registry.paths.root, plan.environment)
                if latest_environment != live_environment:
                    raise ConfigError("CAN mapping changed during collection preparation; retry after checking cables")
                launcher = RISE_COLLECTION_LAUNCHER
                if _three_camera(collection):
                    rendered = render_launcher(RISE_COLLECTION_LAUNCHER.read_text(encoding="utf-8"), RISE_COLLECTION_ROOT)
                    # Preserve all timing/alignment checks using named ffprobe JSON fields.
                    import shlex
                    rendered = rendered.replace(
                        '"${SCRIPT_DIR}/utils/validate_realtime_episode.py"',
                        shlex.quote(str(Path(__file__).with_name("tate_validate_realtime.py"))),
                    )
                    launcher = run_dir / "collection_launcher_3cam.sh"
                    with launcher.open("x", encoding="utf-8") as handle:
                        handle.write(rendered)
                    _write_json_exclusive(run_dir / "effective_launcher.json", {
                        "path": str(launcher), "sha256": _sha256(launcher),
                        "adapter_sha256": THREE_CAMERA_ADAPTER_SHA256,
                        "capture_camera_roles": list(collection.capture_camera_roles),
                    })
                phase = "launcher"
                launcher_started = True
                completed = subprocess.run(
                    ["bash", str(launcher)],
                    cwd=registry.paths.root,
                    env=live_environment,
                    check=False,
                )
                return_code = int(completed.returncode)
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                try:
                    storage_after = _collection_storage_snapshot(registry, plan)
                except Exception as exc:
                    snapshot_errors.append(f"{type(exc).__name__}: {exc}")
                try:
                    postflight_errors = _validate_existing_collection_storage_plan(
                        registry, plan
                    )
                except Exception as exc:
                    postflight_errors = [
                        f"postflight validation crashed: {type(exc).__name__}: {exc}"
                    ]
                if launcher_started and return_code == 0 and postflight_errors:
                    return_code = 3
                result = {
                    "finished_at": datetime.now(timezone.utc).astimezone().isoformat(),
                    "phase": phase,
                    "launcher_started": launcher_started,
                    "return_code": return_code,
                    "error": error,
                    "storage_before": storage_before,
                    "storage_after": storage_after,
                    "storage_delta": _collection_storage_delta(
                        storage_before, storage_after
                    ),
                    "storage_snapshot_errors": snapshot_errors,
                    "postflight_validation_errors": postflight_errors,
                    "stdout_stderr": "inherited_terminal",
                }
                _write_json_exclusive(
                    run_dir / "collection_result.json", result
                )
            return return_code
