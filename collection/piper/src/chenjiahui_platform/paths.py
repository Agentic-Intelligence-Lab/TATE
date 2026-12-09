from __future__ import annotations

import os
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import BoundaryError


ROOT_MARKER = ".chenjiahui-root"
IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
MUTABLE_ALIAS_IDS = {"best", "current", "default", "latest"}


def validate_identifier(value: str, *, label: str = "identifier") -> str:
    if not isinstance(value, str) or not IDENTIFIER_RE.fullmatch(value):
        raise BoundaryError(
            f"Invalid {label} {value!r}; expected lowercase snake_case, 2-64 characters"
        )
    return value


def validate_run_id(value: str) -> str:
    if not isinstance(value, str) or not RUN_ID_RE.fullmatch(value):
        raise BoundaryError(f"Invalid run ID: {value!r}")
    return value


def validate_immutable_id(value: str, *, label: str) -> str:
    validate_identifier(value, label=label)
    if value in MUTABLE_ALIAS_IDS:
        raise BoundaryError(f"Mutable alias is not a valid {label}: {value!r}")
    return value


@dataclass(frozen=True)
class WorkspacePaths:
    """Derive every mutable path inside one verified workspace root."""

    root: Path

    def __post_init__(self) -> None:
        root = Path(self.root).expanduser().resolve(strict=True)
        marker = root / ROOT_MARKER
        if not root.is_dir() or not marker.is_file() or marker.is_symlink():
            raise BoundaryError(f"Not a marked Chenjiahui workspace: {root}")
        object.__setattr__(self, "root", root)

    @classmethod
    def discover(cls) -> "WorkspacePaths":
        configured = os.environ.get("CHENJIAHUI_ROOT")
        root = Path(configured) if configured else Path(__file__).resolve().parents[2]
        return cls(root)

    def contained(self, relative: str | Path) -> Path:
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise BoundaryError(f"Path must be workspace-relative without '..': {relative}")
        candidate = (self.root / relative_path).resolve(strict=False)
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise BoundaryError(f"Path escapes workspace: {relative}") from exc
        return candidate

    def config_file(self, category: str, identifier: str) -> Path:
        validate_identifier(identifier, label=f"{category} profile ID")
        if category not in {
            "robots",
            "policies",
            "modes",
            "post_training",
            "inference_runtimes",
        }:
            raise BoundaryError(f"Unknown profile category: {category}")
        return self.contained(Path("profiles") / category / f"{identifier}.json")

    def projects_root(self) -> Path:
        return self.contained("projects")

    def project_dir(self, project_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        return self.contained(Path("projects") / project_id)

    def project_config(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def inference_bindings_config(self, project_id: str) -> Path:
        """Tracked execution approvals for exact immutable model assets."""

        return self.project_dir(project_id) / "inference_bindings.json"

    def data_root(self, project_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        return self.storage_path(Path("data") / project_id)

    def collection_datasets_root(self, project_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        return self.storage_path(Path("data") / project_id / "datasets")

    def collection_captures_root(self, project_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        return self.storage_path(Path("data") / project_id / "datasets" / "captures")

    def collection_type_root(self, project_id: str, type_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        validate_identifier(type_id, label="collection type ID")
        mapping = self.collection_storage_config(project_id)
        if type_id not in mapping:
            return self.storage_path(
                Path("data") / project_id / "datasets" / "captures" / type_id
            )
        entry = mapping[type_id]
        sibling = self.root.parent / entry["workspace"]
        if sibling == self.root or not sibling.is_dir():
            raise BoundaryError(f"Collection storage workspace is unavailable: {sibling}")
        candidate = sibling / entry["path"]
        current = self.root.parent
        for part in candidate.relative_to(current).parts:
            current = current / part
            if current.is_symlink():
                raise BoundaryError(f"Collection storage cannot contain symlinks: {current}")
        return candidate

    def collection_storage_config(self, project_id: str) -> dict[str, dict[str, str]]:
        """Optional explicit routing to a named sibling project's dataset directory."""
        config = self.project_dir(project_id) / "collection_storage.json"
        self.require_no_symlink_components(config)
        if not config.exists():
            return {}
        self.require_regular_file(config)
        try:
            raw = json.loads(config.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise BoundaryError(f"Invalid collection storage configuration: {config}") from exc
        if (not isinstance(raw, dict)
                or set(raw) != {"schema_version", "project_id", "types"}
                or raw["schema_version"] != 1 or raw["project_id"] != project_id
                or not isinstance(raw["types"], dict)):
            raise BoundaryError(f"Invalid collection storage configuration: {config}")
        for type_id, entry in raw["types"].items():
            validate_identifier(type_id, label="collection storage type")
            if not isinstance(entry, dict) or set(entry) != {"workspace", "path"}:
                raise BoundaryError("Collection storage requires workspace and path")
            validate_identifier(entry["workspace"], label="sibling workspace")
            if not isinstance(entry["path"], str):
                raise BoundaryError("Collection storage path must be a string")
            path = Path(entry["path"])
            if (path.is_absolute() or ".." in path.parts or len(path.parts) < 2
                    or path.parts[0] != "datasets"):
                raise BoundaryError("Sibling collection storage must be below datasets/<name>")
        return raw["types"]

    def require_collection_storage_path(
        self, project_id: str, type_id: str, path: Path,
    ) -> Path:
        """Validate only the selected collection root; general storage stays confined."""
        root = self.collection_type_root(project_id, type_id)
        candidate = Path(path)
        if not candidate.is_absolute() or ".." in candidate.parts:
            raise BoundaryError(f"Invalid collection storage path: {path}")
        try:
            relative = candidate.relative_to(root)
        except ValueError as exc:
            raise BoundaryError(f"Path escapes selected collection storage: {path}") from exc
        current = root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise BoundaryError(f"Collection storage cannot contain symlinks: {current}")
        return candidate

    def collection_contract_root(
        self,
        project_id: str,
        type_id: str,
        capture_contract_id: str,
    ) -> Path:
        validate_identifier(capture_contract_id, label="capture contract ID")
        return self.require_collection_storage_path(
            project_id, type_id,
            self.collection_type_root(project_id, type_id) / capture_contract_id,
        )

    def collection_dataset_root(
        self,
        project_id: str,
        type_id: str,
        capture_contract_id: str,
        stream_id: str,
    ) -> Path:
        validate_identifier(stream_id, label="collection stream ID")
        return self.require_collection_storage_path(
            project_id, type_id,
            self.collection_contract_root(project_id, type_id, capture_contract_id) / stream_id,
        )

    def collection_layout(
        self,
        project_id: str,
        type_id: str,
        capture_contract_id: str,
        stream_id: str,
    ) -> dict[str, Path]:
        normal = self.collection_dataset_root(
            project_id, type_id, capture_contract_id, stream_id
        )
        base = normal.parent
        layout = {
            "normal": normal,
            "dagger": base / f"{stream_id}_dagger",
            "normal_failures": base / f"{stream_id}_failures",
            "dagger_failures": base / f"{stream_id}_dagger_failures",
            "normal_review_log": base / f"{stream_id}_review_actions.jsonl",
            "dagger_review_log": base / f"{stream_id}_dagger_review_actions.jsonl",
            "normal_quarantine": base / f"{stream_id}_quarantine",
            "dagger_quarantine": base / f"{stream_id}_dagger_quarantine",
        }
        return {
            key: self.require_collection_storage_path(project_id, type_id, value)
            for key, value in layout.items()
        }

    def dataset_releases_root(self, project_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        return self.storage_path(Path("data") / project_id / "datasets" / "releases")

    def dataset_release_root(self, project_id: str, release_id: str) -> Path:
        validate_immutable_id(release_id, label="dataset release ID")
        return self.storage_path(
            self.dataset_releases_root(project_id).relative_to(self.root) / release_id
        )

    def dataset_release_manifest(self, project_id: str, release_id: str) -> Path:
        return self.dataset_release_root(project_id, release_id) / "manifest.json"

    def storage_path(self, relative: str | Path) -> Path:
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise BoundaryError(f"Storage path must be workspace-relative: {relative}")
        lexical = self.root / relative_path
        self.require_no_symlink_components(lexical)
        return self.contained(relative_path)

    def require_no_symlink_components(self, path: Path) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.contained(candidate)
        try:
            relative = candidate.relative_to(self.root)
        except ValueError as exc:
            raise BoundaryError(f"Path escapes workspace: {candidate}") from exc
        current = self.root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise BoundaryError(f"Storage path cannot contain symlinks: {current}")
        return candidate

    def checkpoint_root(self, project_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        return self.storage_path(Path("checkpoints") / project_id)

    def model_asset_root(
        self,
        project_id: str,
        model_id: str,
        asset_id: str,
    ) -> Path:
        validate_identifier(project_id, label="project ID")
        validate_identifier(model_id, label="model ID")
        validate_immutable_id(asset_id, label="model asset ID")
        return self.storage_path(
            Path("checkpoints") / project_id / "assets" / model_id / asset_id
        )

    def model_asset_manifest(
        self,
        project_id: str,
        model_id: str,
        asset_id: str,
    ) -> Path:
        return self.model_asset_root(project_id, model_id, asset_id) / "asset_manifest.json"

    def training_workspace_root(
        self,
        project_id: str,
        model_id: str,
        training_run_id: str,
    ) -> Path:
        validate_identifier(project_id, label="project ID")
        validate_identifier(model_id, label="model ID")
        validate_run_id(training_run_id)
        return self.storage_path(
            Path("checkpoints")
            / project_id
            / "training_runs"
            / model_id
            / training_run_id
        )

    def candidate_manifest_path(
        self,
        project_id: str,
        model_id: str,
        candidate_id: str,
    ) -> Path:
        validate_identifier(project_id, label="project ID")
        validate_identifier(model_id, label="model ID")
        validate_immutable_id(candidate_id, label="candidate ID")
        return self.storage_path(
            Path("artifacts")
            / project_id
            / "candidates"
            / model_id
            / f"{candidate_id}.json"
        )

    def promotion_manifest_path(
        self,
        project_id: str,
        model_id: str,
        promotion_id: str,
    ) -> Path:
        validate_identifier(project_id, label="project ID")
        validate_identifier(model_id, label="model ID")
        validate_immutable_id(promotion_id, label="promotion ID")
        return self.storage_path(
            Path("artifacts")
            / project_id
            / "promotions"
            / model_id
            / f"{promotion_id}.json"
        )

    def run_root(self, project_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        return self.storage_path(Path("runs") / project_id)

    def artifact_root(self, project_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        return self.storage_path(Path("artifacts") / project_id)

    def run_dir(self, project_id: str, mode_id: str, run_id: str) -> Path:
        validate_identifier(project_id, label="project ID")
        validate_identifier(mode_id, label="mode ID")
        validate_run_id(run_id)
        return self.storage_path(Path("runs") / project_id / mode_id / run_id)

    def collection_run_dir(
        self,
        project_id: str,
        type_id: str,
        run_id: str,
    ) -> Path:
        validate_identifier(project_id, label="project ID")
        validate_identifier(type_id, label="collection type ID")
        validate_run_id(run_id)
        return self.storage_path(
            Path("runs") / project_id / "human_collect" / type_id / run_id
        )

    def collection_lock_path(
        self,
        project_id: str,
        type_id: str,
        capture_contract_id: str,
        stream_id: str,
    ) -> Path:
        validate_identifier(project_id, label="project ID")
        validate_identifier(type_id, label="collection type ID")
        validate_identifier(capture_contract_id, label="capture contract ID")
        validate_identifier(stream_id, label="collection stream ID")
        return self.storage_path(
            Path("state")
            / "locks"
            / "datasets"
            / project_id
            / type_id
            / capture_contract_id
            / f"{stream_id}.lock"
        )

    def require_regular_file(self, path: Path) -> Path:
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise BoundaryError(f"File escapes workspace: {path}") from exc
        if path.is_symlink() or not resolved.is_file():
            raise BoundaryError(f"Configuration must be a regular non-symlink file: {path}")
        return resolved
