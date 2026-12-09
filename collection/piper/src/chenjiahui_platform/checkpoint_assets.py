from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import read_json_object
from .errors import ConfigError
from .paths import WorkspacePaths, validate_identifier, validate_immutable_id


CHECKPOINT_STATUSES = {
    "import_verified",
    "offline_validated",
    "evaluated",
    "promoted",
}


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    return value


def _require_positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{label} must be a positive integer")
    return value


def _relative_file(asset_root: Path, value: Any, label: str) -> Path:
    text = _require_string(value, label)
    relative = Path(text)
    if relative.is_absolute() or ".." in relative.parts:
        raise ConfigError(f"{label} must be asset-relative without '..': {text}")
    candidate = asset_root / relative
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(asset_root)
    except ValueError as exc:
        raise ConfigError(f"{label} escapes its asset directory: {text}") from exc
    if candidate.is_symlink():
        raise ConfigError(f"{label} cannot be a symlink: {candidate}")
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CheckpointAsset:
    project_id: str
    model_id: str
    asset_id: str
    display_name: str
    status: str
    model_family: str
    global_step: int
    task_type_id: str
    task_prompt: str
    model_path: Path
    model_sha256: str
    model_bytes: int
    norm_path: Path
    norm_sha256: str
    manifest_path: Path
    raw: dict[str, Any]
    metadata_path: Path | None = None
    metadata_sha256: str | None = None

    @property
    def identity(self) -> str:
        return f"{self.model_id}/{self.asset_id}"

    @property
    def short_digest(self) -> str:
        return self.model_sha256[:12]


def load_checkpoint_asset(
    paths: WorkspacePaths,
    project_id: str,
    model_id: str,
    asset_id: str,
) -> CheckpointAsset:
    validate_identifier(project_id, label="project ID")
    validate_identifier(model_id, label="model ID")
    validate_immutable_id(asset_id, label="model asset ID")
    manifest_path = paths.model_asset_manifest(project_id, model_id, asset_id)
    raw = read_json_object(paths, manifest_path)
    if raw.get("schema_version") != 1:
        raise ConfigError(f"Unsupported checkpoint asset schema: {manifest_path}")
    for key, expected in (
        ("project_id", project_id),
        ("model_id", model_id),
        ("asset_id", asset_id),
    ):
        if raw.get(key) != expected:
            raise ConfigError(
                f"Checkpoint asset path/manifest mismatch for {key}: "
                f"expected={expected!r} actual={raw.get(key)!r}"
            )

    checkpoint = raw.get("checkpoint")
    normalization = raw.get("normalization")
    task = raw.get("task")
    if not isinstance(checkpoint, dict):
        raise ConfigError("checkpoint asset requires a checkpoint object")
    if not isinstance(normalization, dict):
        raise ConfigError("checkpoint asset requires a normalization object")
    if not isinstance(task, dict):
        raise ConfigError("checkpoint asset requires a task object")

    asset_root = manifest_path.parent.resolve(strict=True)
    model_path = _relative_file(
        asset_root, checkpoint.get("model_file"), "checkpoint.model_file"
    )
    norm_path = _relative_file(
        asset_root, normalization.get("file"), "normalization.file"
    )
    metadata_file = checkpoint.get("metadata_file")
    metadata_digest = checkpoint.get("metadata_sha256")
    if (metadata_file is None) != (metadata_digest is None):
        raise ConfigError(
            "checkpoint.metadata_file and checkpoint.metadata_sha256 must be declared together"
        )
    metadata_path = (
        _relative_file(asset_root, metadata_file, "checkpoint.metadata_file")
        if metadata_file is not None
        else None
    )
    model_sha256 = _require_string(
        checkpoint.get("sha256"), "checkpoint.sha256"
    ).lower()
    norm_sha256 = _require_string(
        normalization.get("sha256"), "normalization.sha256"
    ).lower()
    metadata_sha256 = (
        _require_string(metadata_digest, "checkpoint.metadata_sha256").lower()
        if metadata_digest is not None
        else None
    )
    digest_values = [
        ("checkpoint.sha256", model_sha256),
        ("normalization.sha256", norm_sha256),
    ]
    if metadata_sha256 is not None:
        digest_values.append(("checkpoint.metadata_sha256", metadata_sha256))
    for label, value in digest_values:
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ConfigError(f"{label} must be a lowercase SHA-256 digest")

    status = _require_string(raw.get("status"), "status")
    if status not in CHECKPOINT_STATUSES:
        raise ConfigError(
            f"status must be one of {sorted(CHECKPOINT_STATUSES)}: {status!r}"
        )

    return CheckpointAsset(
        project_id=project_id,
        model_id=model_id,
        asset_id=asset_id,
        display_name=_require_string(raw.get("display_name"), "display_name"),
        status=status,
        model_family=_require_string(raw.get("model_family"), "model_family"),
        global_step=_require_positive_int(raw.get("global_step"), "global_step"),
        task_type_id=_require_string(task.get("type_id"), "task.type_id"),
        task_prompt=_require_string(task.get("prompt"), "task.prompt"),
        model_path=model_path,
        model_sha256=model_sha256,
        model_bytes=_require_positive_int(
            checkpoint.get("bytes"), "checkpoint.bytes"
        ),
        norm_path=norm_path,
        norm_sha256=norm_sha256,
        manifest_path=manifest_path,
        raw=raw,
        metadata_path=metadata_path,
        metadata_sha256=metadata_sha256,
    )


def list_checkpoint_assets(
    paths: WorkspacePaths, project_id: str
) -> tuple[CheckpointAsset, ...]:
    validate_identifier(project_id, label="project ID")
    root = paths.checkpoint_root(project_id) / "assets"
    if not root.exists():
        return ()
    paths.require_no_symlink_components(root)
    assets: list[CheckpointAsset] = []
    for model_dir in sorted(root.iterdir(), key=lambda item: item.name):
        if model_dir.name.startswith((".", "_")):
            continue
        if model_dir.is_symlink() or not model_dir.is_dir():
            raise ConfigError(f"Checkpoint model directory is invalid: {model_dir}")
        validate_identifier(model_dir.name, label="model ID")
        for asset_dir in sorted(model_dir.iterdir(), key=lambda item: item.name):
            if asset_dir.name.startswith((".", "_")):
                continue
            if asset_dir.is_symlink() or not asset_dir.is_dir():
                raise ConfigError(f"Checkpoint asset directory is invalid: {asset_dir}")
            validate_immutable_id(asset_dir.name, label="model asset ID")
            manifest = asset_dir / "asset_manifest.json"
            if not manifest.is_file() or manifest.is_symlink():
                raise ConfigError(f"Checkpoint asset has no regular manifest: {asset_dir}")
            assets.append(
                load_checkpoint_asset(
                    paths, project_id, model_dir.name, asset_dir.name
                )
            )
    return tuple(assets)


def verify_checkpoint_asset(
    asset: CheckpointAsset, *, verify_hashes: bool = True
) -> dict[str, Any]:
    errors: list[str] = []
    payloads: list[tuple[str, Path, str]] = [
        ("model", asset.model_path, asset.model_sha256),
        ("norm", asset.norm_path, asset.norm_sha256),
    ]
    if asset.metadata_path is not None and asset.metadata_sha256 is not None:
        payloads.append(("metadata", asset.metadata_path, asset.metadata_sha256))
    for label, path, _expected_sha256 in payloads:
        if not path.is_file() or path.is_symlink():
            errors.append(f"{label} file is missing or not regular: {path}")
    if asset.model_path.is_file() and asset.model_path.stat().st_size != asset.model_bytes:
        errors.append(
            f"model size mismatch: expected={asset.model_bytes} "
            f"actual={asset.model_path.stat().st_size}"
        )
    actual_hashes: dict[str, str] = {}
    if verify_hashes and not errors:
        actual_hashes = {
            label: _sha256(path) for label, path, _expected_sha256 in payloads
        }
        for label, _path, expected_sha256 in payloads:
            if actual_hashes[label] != expected_sha256:
                errors.append(f"{label} SHA-256 mismatch")
    return {
        "ok": not errors,
        "asset": asset.identity,
        "manifest": str(asset.manifest_path),
        "verify_hashes": verify_hashes,
        "actual_hashes": actual_hashes,
        "errors": errors,
    }
