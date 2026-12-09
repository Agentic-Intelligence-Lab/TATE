from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import secrets
import stat
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .errors import BoundaryError, ConfigError
from .paths import (
    WorkspacePaths,
    validate_identifier,
    validate_immutable_id,
    validate_run_id,
)


_CONTRACT_FILE = "contract.json"
_FINALIZED_FILE = "finalized.json"
_REVIEW_FILE = "review.json"
_CAPTURE_DIR = "capture"
_CAPTURE_MANIFEST = "capture_manifest.json"
_MAX_JSON_BYTES = 4 * 1024 * 1024


class RolloutStagingError(ConfigError):
    """A rollout cannot advance without weakening its file contract."""


@dataclass(frozen=True)
class RolloutAttempt:
    project_id: str
    task_type_id: str
    model_id: str
    asset_id: str
    run_id: str
    root: Path
    capture_dir: Path
    contract_path: Path
    contract_sha256: str


class RolloutStaging:
    """Contained file lifecycle for one externally written RISE rollout capture."""

    def __init__(self, paths: WorkspacePaths | str | Path) -> None:
        self.paths = paths if isinstance(paths, WorkspacePaths) else WorkspacePaths(Path(paths))

    def begin(
        self,
        project_id: str,
        task_type_id: str,
        model_id: str,
        asset_id: str,
        selection_contract_sha256: str,
        prompt: str,
        *,
        run_id: str | None = None,
    ) -> RolloutAttempt:
        """Create a unique staging directory and seal its exact selection identity."""

        validate_identifier(project_id, label="project ID")
        validate_identifier(task_type_id, label="task type ID")
        validate_identifier(model_id, label="model ID")
        validate_immutable_id(asset_id, label="model asset ID")
        selection_digest = _digest(selection_contract_sha256, "selection contract SHA-256")
        if not isinstance(prompt, str) or not prompt.strip():
            raise RolloutStagingError("Rollout prompt must be a non-empty string")

        staging_root = self.paths.storage_path("state/runtime/rollouts/staging")
        _ensure_directory(self.paths, staging_root)

        attempts = 1 if run_id is not None else 32
        for _ in range(attempts):
            actual_run_id = run_id or _make_run_id()
            validate_run_id(actual_run_id)
            root = self.paths.storage_path(
                Path("state/runtime/rollouts/staging") / actual_run_id
            )
            try:
                root.mkdir(mode=0o700, exist_ok=False)
            except FileExistsError:
                if run_id is not None:
                    raise
                continue
            break
        else:  # pragma: no cover - random collisions are not practically reachable
            raise FileExistsError("Could not allocate a unique rollout staging run ID")

        capture_dir = root / _CAPTURE_DIR
        contract_path = root / _CONTRACT_FILE
        try:
            self.paths.require_no_symlink_components(root)
            contract = {
                "schema_version": 1,
                "kind": "rollout_staging_contract",
                "status": "prepared",
                "project_id": project_id,
                "task_type_id": task_type_id,
                "model_id": model_id,
                "asset_id": asset_id,
                "run_id": actual_run_id,
                "selection_contract_sha256": selection_digest,
                "prompt": prompt,
                "capture_dir": _CAPTURE_DIR,
                "capture_manifest": f"{_CAPTURE_DIR}/{_CAPTURE_MANIFEST}",
                "expected_source_type": "policy_rollout",
                "created_at": _now(),
            }
            encoded = _json_bytes(contract)
            _atomic_write_exclusive(contract_path, encoded, mode=0o444)
        except BaseException:
            try:
                root.rmdir()
            except OSError:
                pass
            raise

        return RolloutAttempt(
            project_id=project_id,
            task_type_id=task_type_id,
            model_id=model_id,
            asset_id=asset_id,
            run_id=actual_run_id,
            root=root,
            capture_dir=capture_dir,
            contract_path=contract_path,
            contract_sha256=hashlib.sha256(encoded).hexdigest(),
        )

    def finalize(self, attempt: RolloutAttempt) -> Path:
        """Validate a closed RISE capture and persist an immutable validation receipt."""

        self._validate_attempt(attempt)
        _reject_symlinks_and_special_files(attempt.capture_dir)
        manifest_path = attempt.capture_dir / _CAPTURE_MANIFEST
        manifest, manifest_bytes = _read_json_object(
            self.paths, manifest_path, label="RISE rollout capture manifest"
        )
        capture = _validate_capture_manifest(manifest)
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        finalized_path = attempt.root / _FINALIZED_FILE
        stable = {
            "schema_version": 1,
            "kind": "rollout_staging_finalize",
            "status": "finalized",
            **_identity(attempt),
            "contract_sha256": attempt.contract_sha256,
            "capture_manifest": f"{_CAPTURE_DIR}/{_CAPTURE_MANIFEST}",
            "capture_manifest_sha256": manifest_sha256,
            "source_type": capture["source_type"],
            "source_status": capture["status"],
            "sent_steps": capture["sent_steps"],
            "written_steps": capture["written_steps"],
            "camera_frame_counts": capture["camera_frame_counts"],
        }
        if os.path.lexists(finalized_path):
            existing, _ = _read_json_object(
                self.paths, finalized_path, label="rollout finalize receipt"
            )
            if {key: existing.get(key) for key in stable} != stable:
                raise RolloutStagingError(
                    "Existing rollout finalize receipt does not match the capture"
                )
            return finalized_path

        receipt = {**stable, "finalized_at": _now()}
        _atomic_write_exclusive(finalized_path, _json_bytes(receipt), mode=0o444)
        return finalized_path

    def review(
        self,
        attempt: RolloutAttempt,
        accepted: bool,
        score: float | int | None = None,
        note: str = "",
    ) -> None:
        """Atomically seal one human review without moving the capture yet."""

        if type(accepted) is not bool:
            raise RolloutStagingError("Rollout review accepted must be a boolean")
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise RolloutStagingError("Rollout review score must be a finite number")
            if not math.isfinite(float(score)):
                raise RolloutStagingError("Rollout review score must be a finite number")
        if not isinstance(note, str):
            raise RolloutStagingError("Rollout review note must be a string")

        finalized = self._validate_finalized(attempt)
        review_path = attempt.root / _REVIEW_FILE
        review = {
            "schema_version": 1,
            "kind": "rollout_review",
            "status": "accepted" if accepted else "rejected",
            **_identity(attempt),
            "contract_sha256": attempt.contract_sha256,
            "capture_manifest_sha256": finalized["capture_manifest_sha256"],
            "accepted": accepted,
            "score": score,
            "note": note,
            "reviewed_at": _now(),
        }
        _atomic_write_exclusive(review_path, _json_bytes(review), mode=0o444)

    def commit(self, attempt: RolloutAttempt) -> Path:
        """Atomically route a reviewed attempt to accepted storage or quarantine."""

        finalized = self._validate_finalized(attempt)
        review_path = attempt.root / _REVIEW_FILE
        review, _ = _read_json_object(
            self.paths, review_path, label="rollout review"
        )
        self._validate_review(attempt, finalized, review)
        accepted = review["accepted"]

        common_root = self.paths.storage_path(
            Path("data") / attempt.project_id / "rollouts"
        )
        relative_destination = Path("data") / attempt.project_id / "rollouts"
        if not accepted:
            relative_destination /= "quarantine"
        relative_destination /= (
            Path(attempt.task_type_id) / attempt.asset_id / attempt.run_id
        )
        destination = self.paths.storage_path(relative_destination)
        _ensure_directory(self.paths, common_root)
        _ensure_directory(self.paths, destination.parent)

        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        directory_flags |= getattr(os, "O_NOFOLLOW", 0)
        lock_descriptor = os.open(common_root, directory_flags)
        try:
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX)
            self._validate_attempt(attempt)
            self._validate_finalized(attempt)
            _reject_symlinks_and_special_files(attempt.root)
            if os.path.lexists(destination):
                raise FileExistsError(f"Rollout destination already exists: {destination}")
            try:
                os.rename(attempt.root, destination)
            except OSError as exc:
                raise RolloutStagingError(
                    "Rollout commit requires an atomic same-filesystem directory move"
                ) from exc
            _fsync_directory(destination.parent)
            _fsync_directory(attempt.root.parent)
        finally:
            fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
            os.close(lock_descriptor)
        return destination

    def _validate_attempt(self, attempt: RolloutAttempt) -> dict[str, Any]:
        if not isinstance(attempt, RolloutAttempt):
            raise RolloutStagingError("Expected a RolloutAttempt")
        validate_identifier(attempt.project_id, label="project ID")
        validate_identifier(attempt.task_type_id, label="task type ID")
        validate_identifier(attempt.model_id, label="model ID")
        validate_immutable_id(attempt.asset_id, label="model asset ID")
        validate_run_id(attempt.run_id)
        _digest(attempt.contract_sha256, "rollout contract SHA-256")

        expected_root = self.paths.storage_path(
            Path("state/runtime/rollouts/staging") / attempt.run_id
        )
        if attempt.root != expected_root:
            raise BoundaryError("Rollout attempt root does not match its staging identity")
        if attempt.capture_dir != expected_root / _CAPTURE_DIR:
            raise BoundaryError("Rollout capture directory does not match staging root")
        if attempt.contract_path != expected_root / _CONTRACT_FILE:
            raise BoundaryError("Rollout contract path does not match staging root")
        self.paths.require_no_symlink_components(expected_root)
        root_stat = expected_root.lstat()
        if not stat.S_ISDIR(root_stat.st_mode):
            raise BoundaryError(f"Rollout staging root is not a directory: {expected_root}")

        contract, contract_bytes = _read_json_object(
            self.paths, attempt.contract_path, label="rollout staging contract"
        )
        if hashlib.sha256(contract_bytes).hexdigest() != attempt.contract_sha256:
            raise RolloutStagingError("Sealed rollout staging contract changed")
        contract_mode = attempt.contract_path.lstat().st_mode
        if contract_mode & 0o222:
            raise RolloutStagingError("Sealed rollout staging contract is writable")
        expected = {
            "schema_version": 1,
            "kind": "rollout_staging_contract",
            "status": "prepared",
            **_identity(attempt),
            "capture_dir": _CAPTURE_DIR,
            "capture_manifest": f"{_CAPTURE_DIR}/{_CAPTURE_MANIFEST}",
            "expected_source_type": "policy_rollout",
        }
        if {key: contract.get(key) for key in expected} != expected:
            raise RolloutStagingError(
                "Sealed rollout staging contract identity does not match the attempt"
            )
        _digest(contract.get("selection_contract_sha256"), "selection contract SHA-256")
        if not isinstance(contract.get("prompt"), str) or not contract["prompt"].strip():
            raise RolloutStagingError("Sealed rollout staging contract has no prompt")
        return contract

    def _validate_finalized(self, attempt: RolloutAttempt) -> dict[str, Any]:
        self._validate_attempt(attempt)
        _reject_symlinks_and_special_files(attempt.capture_dir)
        manifest, manifest_bytes = _read_json_object(
            self.paths,
            attempt.capture_dir / _CAPTURE_MANIFEST,
            label="RISE rollout capture manifest",
        )
        capture = _validate_capture_manifest(manifest)
        finalized, _ = _read_json_object(
            self.paths,
            attempt.root / _FINALIZED_FILE,
            label="rollout finalize receipt",
        )
        expected = {
            "schema_version": 1,
            "kind": "rollout_staging_finalize",
            "status": "finalized",
            **_identity(attempt),
            "contract_sha256": attempt.contract_sha256,
            "capture_manifest": f"{_CAPTURE_DIR}/{_CAPTURE_MANIFEST}",
            "capture_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "source_type": capture["source_type"],
            "source_status": capture["status"],
            "sent_steps": capture["sent_steps"],
            "written_steps": capture["written_steps"],
            "camera_frame_counts": capture["camera_frame_counts"],
        }
        if {key: finalized.get(key) for key in expected} != expected:
            raise RolloutStagingError(
                "Rollout capture changed after finalization or receipt is invalid"
            )
        return finalized

    @staticmethod
    def _validate_review(
        attempt: RolloutAttempt,
        finalized: Mapping[str, Any],
        review: Mapping[str, Any],
    ) -> None:
        accepted = review.get("accepted")
        if type(accepted) is not bool:
            raise RolloutStagingError("Rollout review has no boolean decision")
        score = review.get("score")
        if score is not None and (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            raise RolloutStagingError("Rollout review has an invalid score")
        expected = {
            "schema_version": 1,
            "kind": "rollout_review",
            "status": "accepted" if accepted else "rejected",
            **_identity(attempt),
            "contract_sha256": attempt.contract_sha256,
            "capture_manifest_sha256": finalized["capture_manifest_sha256"],
            "accepted": accepted,
        }
        if {key: review.get(key) for key in expected} != expected:
            raise RolloutStagingError("Rollout review identity does not match the attempt")
        if not isinstance(review.get("note"), str):
            raise RolloutStagingError("Rollout review note is invalid")


def _identity(attempt: RolloutAttempt) -> dict[str, str]:
    return {
        "project_id": attempt.project_id,
        "task_type_id": attempt.task_type_id,
        "model_id": attempt.model_id,
        "asset_id": attempt.asset_id,
        "run_id": attempt.run_id,
    }


def _validate_capture_manifest(raw: Mapping[str, Any]) -> dict[str, Any]:
    if raw.get("source_type") != "policy_rollout":
        raise RolloutStagingError("RISE capture source_type must be policy_rollout")
    if raw.get("status") != "pending_annotation":
        raise RolloutStagingError(
            "RISE rollout capture must close with status pending_annotation"
        )
    for key in ("policy_prompt", "policy_checkpoint"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise RolloutStagingError(f"RISE rollout capture {key} must be non-empty")
    checkpoint_step_raw = raw.get("checkpoint_step")
    if (
        isinstance(checkpoint_step_raw, int)
        and not isinstance(checkpoint_step_raw, bool)
    ):
        checkpoint_step = checkpoint_step_raw
    elif (
        isinstance(checkpoint_step_raw, str)
        and checkpoint_step_raw.isdigit()
        and str(int(checkpoint_step_raw)) == checkpoint_step_raw
    ):
        checkpoint_step = int(checkpoint_step_raw)
    else:
        raise RolloutStagingError(
            "RISE rollout capture checkpoint_step must be an integer or canonical "
            "decimal integer string"
        )
    if checkpoint_step < 0:
        raise RolloutStagingError("RISE rollout capture checkpoint_step cannot be negative")
    capture_version = raw.get("capture_version")
    if isinstance(capture_version, bool) or not isinstance(capture_version, (str, int)):
        raise RolloutStagingError("RISE rollout capture capture_version is invalid")
    if isinstance(capture_version, str) and not capture_version.strip():
        raise RolloutStagingError("RISE rollout capture capture_version is empty")
    for key in ("target_control_fps", "target_inference_fps", "target_camera_fps"):
        value = raw.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value <= 0
        ):
            raise RolloutStagingError(f"RISE rollout capture {key} must be positive")

    sent_steps = raw.get("sent_steps")
    written_steps = raw.get("written_steps")
    for key, value in (("sent_steps", sent_steps), ("written_steps", written_steps)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RolloutStagingError(f"RISE rollout capture {key} must be > 0")
    if sent_steps != written_steps:
        raise RolloutStagingError(
            "RISE rollout capture sent_steps must equal written_steps"
        )
    if raw.get("writer_error") is not None:
        raise RolloutStagingError("RISE rollout capture reports writer_error")

    camera_counts = raw.get("camera_frame_counts")
    if not isinstance(camera_counts, dict) or not camera_counts:
        raise RolloutStagingError(
            "RISE rollout capture camera_frame_counts must be a non-empty object"
        )
    for role, count in camera_counts.items():
        if not isinstance(role, str) or not role:
            raise RolloutStagingError("RISE rollout capture has an invalid camera role")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise RolloutStagingError(
                f"RISE rollout capture camera count for {role!r} must be > 0"
            )
    normalized = dict(raw)
    normalized["checkpoint_step"] = checkpoint_step
    return normalized


def _read_json_object(
    paths: WorkspacePaths,
    path: Path,
    *,
    label: str,
) -> tuple[dict[str, Any], bytes]:
    paths.require_no_symlink_components(path)
    try:
        before = path.lstat()
    except FileNotFoundError as exc:
        raise RolloutStagingError(f"Missing {label}: {path}") from exc
    if not stat.S_ISREG(before.st_mode):
        raise BoundaryError(f"{label} must be a regular non-symlink file: {path}")

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
            raise RolloutStagingError(f"{label} changed while it was opened")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, min(65536, _MAX_JSON_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > _MAX_JSON_BYTES:
                raise RolloutStagingError(f"{label} exceeds {_MAX_JSON_BYTES} bytes")
        after = os.fstat(descriptor)
        if (
            (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        ):
            raise RolloutStagingError(f"{label} changed while it was read")
    finally:
        os.close(descriptor)
    payload = b"".join(chunks)
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RolloutStagingError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise RolloutStagingError(f"{label} must contain a JSON object")
    return value, payload


def _reject_symlinks_and_special_files(root: Path) -> None:
    try:
        root_stat = root.lstat()
    except FileNotFoundError as exc:
        raise RolloutStagingError(f"Missing rollout directory: {root}") from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise BoundaryError(f"Rollout path must be a non-symlink directory: {root}")
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                entry_stat = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(entry_stat.st_mode):
                    raise BoundaryError(f"Rollout tree cannot contain symlinks: {entry.path}")
                if stat.S_ISDIR(entry_stat.st_mode):
                    pending.append(Path(entry.path))
                elif not stat.S_ISREG(entry_stat.st_mode):
                    raise BoundaryError(
                        f"Rollout tree cannot contain special files: {entry.path}"
                    )


def _ensure_directory(paths: WorkspacePaths, path: Path) -> None:
    paths.require_no_symlink_components(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths.require_no_symlink_components(path)
    path_stat = path.lstat()
    if not stat.S_ISDIR(path_stat.st_mode):
        raise BoundaryError(f"Expected a contained directory: {path}")


def _atomic_write_exclusive(path: Path, data: bytes, *, mode: int) -> None:
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary = Path(name)
        try:
            offset = 0
            while offset < len(data):
                offset += os.write(descriptor, data[offset:])
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.link(temporary, path)
        os.chmod(path, mode)
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise RolloutStagingError("Rollout JSON contract is not serializable") from exc
    return (rendered + "\n").encode("utf-8")


def _digest(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RolloutStagingError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _make_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"rollout_{timestamp}_{secrets.token_hex(4)}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
