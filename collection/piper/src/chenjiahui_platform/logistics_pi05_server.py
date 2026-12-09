from __future__ import annotations

"""Configuration-bound Logistics PI0.5 policy server.

The contract inspection path in this module is deliberately standard-library
only.  Torch, NumPy and the external OpenPI bundle are imported only by the
explicit serve/validate/preflight entry points.
"""

import argparse
import contextlib
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import os
import pickletools
from pathlib import Path
from pathlib import PurePosixPath
import platform
import re
import shutil
import stat
import sys
import tempfile
import time
from typing import Any, Mapping
import zipfile

from .checkpoint_assets import (
    CheckpointAsset,
    load_checkpoint_asset,
    verify_checkpoint_asset,
)
from .config import canonical_digest, read_json_object
from .errors import ConfigError
from .inference_bindings import InferenceBinding, load_inference_bindings
from .paths import WorkspacePaths, validate_identifier, validate_run_id
from .registry import ProjectRegistry
from .workflow_plans import inference_preview
from .hard_sft_contract import norm_for, prompt_for, strategy_for, rtc_prefix_for, DYNAMIC_SCHEMES, allowed_prompts
from .hard_sft_contract import (experiment, perception_for, repack_for, NORM_ID, NORM_SHA,
                                GLOBAL_PROMPT, FLIP_PROMPT, PLACE_PROMPT)


BASE_CONFIG_NAME = "piper_backpack_towel_v1_sft"
EXPECTED_MODEL_FAMILY = "pi05_base"
EXPECTED_MODEL_ACTION_DIM = 32
PHYSICAL_STATE_DIM = 14
PHYSICAL_ACTION_DIM = 14
ACTION_HORIZON = 50
CONTROL_HZ = 30
INFERENCE_HZ = 3
CAMERA_ROLES = ("head", "left_wrist", "right_wrist")
CAMERA_REPACK: dict[str, Any] = {
    "images": {
        "top_head": "observation.images.head",
        "hand_left": "observation.images.left_wrist",
        "hand_right": "observation.images.right_wrist",
    },
    "state": "observation.state",
    "actions": "action",
}
DEFAULT_BUNDLE_ROOT = Path("/home/ps/rise_pi05_inference_bundle")
MAX_METADATA_BYTES = 1024 * 1024
MAX_PICKLE_BYTES = 512 * 1024
MAX_LAUNCH_CONTRACT_BYTES = 256 * 1024
MAX_BUNDLE_MANIFEST_BYTES = 1024 * 1024
SOURCE_SNAPSHOT_MANIFEST = "SOURCE_SNAPSHOT.json"
BUNDLE_SOURCE_SCOPES = (
    (
        "code/policy_offline_and_value/src/openpi_value/",
        "openpi_value/",
    ),
    (
        "code/policy_offline_and_value/packages/openpi-client/src/openpi_client/",
        "openpi_client/",
    ),
)
REQUIRED_SNAPSHOT_FILES = {
    "openpi_value/__init__.py",
    "openpi_value/training/config.py",
    "openpi_value/policies/policy_config.py",
    "openpi_value/serving/websocket_policy_server.py",
    "openpi_client/__init__.py",
    "openpi_client/websocket_client_policy.py",
}
TRANSFORMERS_DESTINATION_FILES = (
    "transformers/models/gemma/configuration_gemma.py",
    "transformers/models/gemma/modeling_gemma.py",
    "transformers/models/paligemma/modeling_paligemma.py",
    "transformers/models/siglip/check.py",
    "transformers/models/siglip/modeling_siglip.py",
)
_MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  \./([^\x00\r\n]+)$")
PROFILE_IDENTITY_KEYS = (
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


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{label} must be an object")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    return value.strip()


def _digest(value: Any, label: str) -> str:
    text = _string(value, label).lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ConfigError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_file(asset: CheckpointAsset, value: Any, label: str) -> Path:
    relative = Path(_string(value, label))
    if relative.is_absolute() or ".." in relative.parts:
        raise ConfigError(f"{label} must be asset-relative without '..'")
    root = asset.manifest_path.parent.resolve(strict=True)
    lexical = root / relative
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ConfigError(f"{label} cannot contain symlinks: {current}")
    resolved = lexical.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ConfigError(f"{label} escapes the checkpoint asset") from exc
    if not resolved.is_file():
        raise ConfigError(f"{label} is not a regular file: {resolved}")
    return resolved


class _Mark:
    pass


_MARK = _Mark()


@dataclasses.dataclass(frozen=True)
class _OpaqueGlobal:
    name: str


def _pop_mark(stack: list[Any]) -> list[Any]:
    for index in range(len(stack) - 1, -1, -1):
        if stack[index] is _MARK:
            values = stack[index + 1 :]
            del stack[index:]
            return values
    raise ConfigError("checkpoint metadata pickle has an unmatched MARK")


def _decode_safe_pickle(payload: bytes) -> dict[str, Any]:
    """Evaluate a tiny data-only pickle subset without importing pickle globals.

    PyTorch metadata contains one ``flax.nnx...Nothing`` object.  It is retained
    as an opaque label; no constructor, reducer, or state hook is executed.
    Any executable pickle opcode is rejected.
    """

    stack: list[Any] = []
    memo: dict[int, Any] = {}
    result: Any = None
    try:
        operations = pickletools.genops(payload)
        for opcode, argument, _position in operations:
            name = opcode.name
            if name in {"PROTO", "FRAME"}:
                continue
            if name == "MARK":
                stack.append(_MARK)
            elif name == "EMPTY_DICT":
                stack.append({})
            elif name == "EMPTY_LIST":
                stack.append([])
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name in {
                "BINUNICODE",
                "SHORT_BINUNICODE",
                "BINUNICODE8",
                "UNICODE",
                "BINBYTES",
                "SHORT_BINBYTES",
                "BINBYTES8",
            }:
                stack.append(argument)
            elif name in {"BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "INT"}:
                stack.append(argument)
            elif name in {"BINFLOAT", "FLOAT"}:
                stack.append(float(argument))
            elif name == "NONE":
                stack.append(None)
            elif name == "NEWTRUE":
                stack.append(True)
            elif name == "NEWFALSE":
                stack.append(False)
            elif name in {"BINPUT", "LONG_BINPUT", "PUT"}:
                if not stack:
                    raise ConfigError("checkpoint metadata memo write has an empty stack")
                memo[int(argument)] = stack[-1]
            elif name == "MEMOIZE":
                if not stack:
                    raise ConfigError("checkpoint metadata memo write has an empty stack")
                memo[len(memo)] = stack[-1]
            elif name in {"BINGET", "LONG_BINGET", "GET"}:
                stack.append(memo[int(argument)])
            elif name == "SETITEM":
                value = stack.pop()
                key = stack.pop()
                target = stack[-1]
                if not isinstance(target, dict):
                    raise ConfigError("checkpoint metadata SETITEM target is not a dict")
                target[key] = value
            elif name == "SETITEMS":
                values = _pop_mark(stack)
                if len(values) % 2:
                    raise ConfigError("checkpoint metadata SETITEMS has an odd item count")
                target = stack[-1]
                if not isinstance(target, dict):
                    raise ConfigError("checkpoint metadata SETITEMS target is not a dict")
                for index in range(0, len(values), 2):
                    target[values[index]] = values[index + 1]
            elif name == "APPEND":
                value = stack.pop()
                target = stack[-1]
                if not isinstance(target, list):
                    raise ConfigError("checkpoint metadata APPEND target is not a list")
                target.append(value)
            elif name == "APPENDS":
                values = _pop_mark(stack)
                target = stack[-1]
                if not isinstance(target, list):
                    raise ConfigError("checkpoint metadata APPENDS target is not a list")
                target.extend(values)
            elif name == "DICT":
                values = _pop_mark(stack)
                if len(values) % 2:
                    raise ConfigError("checkpoint metadata DICT has an odd item count")
                stack.append(dict(zip(values[::2], values[1::2], strict=True)))
            elif name == "LIST":
                stack.append(_pop_mark(stack))
            elif name == "TUPLE":
                stack.append(tuple(_pop_mark(stack)))
            elif name == "TUPLE1":
                stack.append((stack.pop(),))
            elif name == "TUPLE2":
                second, first = stack.pop(), stack.pop()
                stack.append((first, second))
            elif name == "TUPLE3":
                third, second, first = stack.pop(), stack.pop(), stack.pop()
                stack.append((first, second, third))
            elif name == "GLOBAL":
                stack.append(_OpaqueGlobal(str(argument)))
            elif name == "STACK_GLOBAL":
                global_name = stack.pop()
                module_name = stack.pop()
                stack.append(_OpaqueGlobal(f"{module_name} {global_name}"))
            elif name == "NEWOBJ":
                arguments = stack.pop()
                constructor = stack.pop()
                if not isinstance(constructor, _OpaqueGlobal) or arguments != ():
                    raise ConfigError("checkpoint metadata contains a non-data NEWOBJ")
                stack.append(_OpaqueGlobal(constructor.name))
            elif name == "POP":
                stack.pop()
            elif name == "POP_MARK":
                _pop_mark(stack)
            elif name == "DUP":
                stack.append(stack[-1])
            elif name == "STOP":
                if len(stack) != 1:
                    raise ConfigError("checkpoint metadata pickle has an invalid final stack")
                result = stack.pop()
                break
            else:
                raise ConfigError(f"checkpoint metadata uses forbidden pickle opcode: {name}")
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"cannot safely decode checkpoint metadata: {exc}") from exc
    if not isinstance(result, dict):
        raise ConfigError("checkpoint metadata must decode to an object")
    return result


def read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    """Read a Torch ZIP metadata file without importing Torch or unpickling."""

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ConfigError(f"checkpoint metadata is not a regular file: {path}")
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ConfigError(f"checkpoint metadata is unexpectedly large: {path}")
    try:
        with zipfile.ZipFile(path) as archive:
            members = [item for item in archive.infolist() if item.filename.endswith("/data.pkl")]
            if len(members) != 1:
                raise ConfigError("checkpoint metadata must contain exactly one */data.pkl")
            member = members[0]
            member_path = Path(member.filename)
            if member.flag_bits & 0x1 or member_path.is_absolute() or ".." in member_path.parts:
                raise ConfigError("checkpoint metadata has an unsafe ZIP member")
            if member.file_size > MAX_PICKLE_BYTES:
                raise ConfigError("checkpoint metadata pickle is unexpectedly large")
            payload = archive.read(member)
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise ConfigError(f"cannot read checkpoint metadata {path}: {exc}") from exc
    return _decode_safe_pickle(payload)


@dataclasses.dataclass(frozen=True)
class Pi05ServerContract:
    project_id: str
    model_id: str
    asset_id: str
    asset_manifest_sha256: str
    model_family: str
    model_sha256: str
    metadata_sha256: str
    norm_asset_id: str
    norm_sha256: str
    training_config_name: str
    training_config_sha256: str
    prompt: str
    camera_roles: tuple[str, ...]
    camera_repack: Mapping[str, Any]
    physical_state_dim: int
    physical_action_dim: int
    model_action_dim: int
    action_horizon: int
    control_hz: int
    inference_hz: int
    global_step: int
    checkpoint_dir: Path
    model_path: Path
    metadata_path: Path
    norm_path: Path
    contract_sha256: str
    discrete_state_input: bool = False
    experiment_scheme: str = 'legacy'
    perception: Mapping[str, Any] | None = None
    runtime_prompts: tuple[str, ...] = ()

    @property
    def inference_prompts(self):
        from .prompt_overrides import resolve
        return resolve(self.model_id, self.prompt, self.runtime_prompts)

    @property
    def inference_prompt(self):
        return self.inference_prompts[0]

    @property
    def asset_identity(self) -> str:
        return f"{self.model_id}/{self.asset_id}"

    def identity_metadata(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "model_id": self.model_id,
            "asset_id": self.asset_id,
            "asset_identity": self.asset_identity,
            "asset_manifest_sha256": self.asset_manifest_sha256,
            "model_family": self.model_family,
            "model_sha256": self.model_sha256,
            "metadata_sha256": self.metadata_sha256,
            "norm_asset_id": self.norm_asset_id,
            "norm_sha256": self.norm_sha256,
            "base_config_name": BASE_CONFIG_NAME,
            "training_config_name": self.training_config_name,
            "training_config_sha256": self.training_config_sha256,
            "contract_sha256": self.contract_sha256,
        }

    def server_metadata(self) -> dict[str, Any]:
        from .prompt_overrides import metadata
        return metadata(self.training_server_metadata(), self.runtime_prompts)

    def training_server_metadata(self) -> dict[str, Any]:
        return {
            **self.identity_metadata(),
            "canonical_prompt": self.prompt,
            "prompt_policy": "causal_shipping_label_stage" if self.experiment_scheme in DYNAMIC_SCHEMES else "forced_canonical",
            "camera_roles": list(self.camera_roles),
            "camera_order": list(self.camera_roles),
            "camera_repack": self.camera_repack,
            "physical_state_dim": self.physical_state_dim,
            "physical_action_dim": self.physical_action_dim,
            "model_action_dim": self.model_action_dim,
            "action_horizon": self.action_horizon,
            "model_action_horizon": self.action_horizon,
            "action_type": "absolute",
            "control_type": "joint",
            "continuous_state_input": not self.discrete_state_input,
            "control_hz": self.control_hz,
            "inference_hz": self.inference_hz,
            "global_step": self.global_step,
            "loader_family": "openpi_pytorch",
            **({'experiment_scheme': self.experiment_scheme, 'discrete_state_input': True,
                'perception': self.perception, 'rtc_prefix': rtc_prefix_for(self.experiment_scheme)} if self.experiment_scheme != 'legacy' else {}),
        }


def _contract_payload(
    asset: CheckpointAsset,
    *,
    metadata_sha256: str,
    norm_asset_id: str,
    training_config_name: str,
    training_config_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "project_id": asset.project_id,
        "model_id": asset.model_id,
        "asset_id": asset.asset_id,
        "asset_manifest_sha256": canonical_digest(asset.raw),
        "model_family": asset.model_family,
        "model_sha256": asset.model_sha256,
        "metadata_sha256": metadata_sha256,
        "norm_asset_id": norm_asset_id,
        "norm_sha256": asset.norm_sha256,
        "base_config_name": BASE_CONFIG_NAME,
        "training_config_name": training_config_name,
        "training_config_sha256": training_config_sha256,
        "prompt": asset.task_prompt,
        "camera_roles": list(CAMERA_ROLES),
        "camera_repack": CAMERA_REPACK,
        "physical_state_dim": PHYSICAL_STATE_DIM,
        "physical_action_dim": PHYSICAL_ACTION_DIM,
        "model_action_dim": EXPECTED_MODEL_ACTION_DIM,
        "action_horizon": ACTION_HORIZON,
        "control_hz": CONTROL_HZ,
        "inference_hz": INFERENCE_HZ,
        "action_type": "absolute",
        "continuous_state_input": True,
        "global_step": asset.global_step,
    }


def validate_server_contract(
    asset: CheckpointAsset,
    metadata: Mapping[str, Any],
    training_config: Mapping[str, Any],
) -> Pi05ServerContract:
    """Validate the exact manifest/metadata/training triple for one asset."""

    checkpoint = _mapping(asset.raw.get("checkpoint"), "checkpoint")
    normalization = _mapping(asset.raw.get("normalization"), "normalization")
    contract = _mapping(asset.raw.get("contract"), "contract")
    variant = experiment(asset.model_id)
    scheme, horizon, config_name = variant or ('legacy', ACTION_HORIZON, None)
    discrete = variant is not None
    expected_norm_id, expected_norm_sha = norm_for(scheme)
    if variant:
        if (contract.get('experiment_scheme') != scheme or asset.norm_sha256 != expected_norm_sha
                or asset.raw.get('perception') != perception_for(scheme)):
            raise ConfigError('c0002 experiment/norm/perception identity mismatch')
    lineage = _mapping(asset.raw.get("lineage"), "lineage")
    lineage_config = _mapping(lineage.get("training_config"), "lineage.training_config")

    metadata_path = _asset_file(asset, checkpoint.get("metadata_file"), "checkpoint.metadata_file")
    metadata_sha256 = _digest(checkpoint.get("metadata_sha256"), "checkpoint.metadata_sha256")
    if _sha256(metadata_path) != metadata_sha256:
        raise ConfigError("checkpoint metadata SHA-256 mismatch")
    decoded_metadata = read_checkpoint_metadata(metadata_path)
    if dict(metadata) != decoded_metadata:
        raise ConfigError("provided checkpoint metadata does not match the hashed metadata file")
    training_config_path = _asset_file(
        asset, lineage_config.get("file"), "lineage.training_config.file"
    )
    training_config_sha256 = _digest(
        lineage_config.get("sha256"), "lineage.training_config.sha256"
    )
    if _sha256(training_config_path) != training_config_sha256:
        raise ConfigError("training config SHA-256 mismatch")
    try:
        decoded_training_config = json.loads(training_config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot parse hashed training config: {exc}") from exc
    if (
        not isinstance(decoded_training_config, dict)
        or dict(training_config) != decoded_training_config
    ):
        raise ConfigError("provided training config does not match the hashed training config file")

    metadata_config = _mapping(metadata.get("config"), "metadata.config")
    model_config = _mapping(metadata_config.get("model"), "metadata.config.model")
    data_config = _mapping(metadata_config.get("data"), "metadata.config.data")
    assets_config = _mapping(data_config.get("assets"), "metadata.config.data.assets")
    repack_group = _mapping(
        data_config.get("repack_transforms"), "metadata.config.data.repack_transforms"
    )
    repack_inputs = repack_group.get("inputs")
    if not isinstance(repack_inputs, list) or len(repack_inputs) != 1:
        raise ConfigError("checkpoint metadata must contain exactly one repack input")
    repack = _mapping(repack_inputs[0], "metadata.config.data.repack_transforms.inputs[0]")
    metadata_repack = _mapping(repack.get("structure"), "checkpoint camera repack")

    expected_training_name = _string(lineage.get("training_run_id"), "lineage.training_run_id")
    norm_asset_id = _string(normalization.get("id"), "normalization.id")
    expected_norm_path = (
        asset.manifest_path.parent / "assets" / norm_asset_id / "norm_stats.json"
    )
    checks: tuple[tuple[bool, str], ...] = (
        (asset.model_family == EXPECTED_MODEL_FAMILY, "model family must be pi05_base"),
        (
            lineage.get("base_model") == EXPECTED_MODEL_FAMILY,
            "lineage base model must be pi05_base",
        ),
        (
            metadata_config.get("name") == expected_training_name,
            "checkpoint training config name does not match lineage training_run_id",
        ),
        (
            training_config.get("experiment") == expected_training_name,
            "training config experiment does not match checkpoint config name",
        ),
        (metadata.get("global_step") == asset.global_step, "checkpoint global step mismatch"),
        (model_config.get("pi05") is True, "checkpoint model is not PI0.5"),
        (
            model_config.get("apply_blur_visual_aug") is False,
            "checkpoint metadata visual augmentation contract is stale",
        ),
        (
            model_config.get("discrete_state_input") is discrete,
            "checkpoint requires discrete state tokens" if discrete else "checkpoint requires continuous state input",
        ),
        (
            model_config.get("action_dim") == EXPECTED_MODEL_ACTION_DIM,
            "checkpoint model action dimension must be 32",
        ),
        (
            model_config.get("action_horizon") == horizon,
            "checkpoint model action horizon mismatch",
        ),
        (
            data_config.get("default_prompt") == (None if variant else asset.task_prompt),
            "checkpoint metadata prompt does not match asset prompt",
        ),
        (
            training_config.get("task_prompt") == asset.task_prompt,
            "training config prompt does not match asset prompt",
        ),
        (
            assets_config.get("asset_id") == norm_asset_id,
            "checkpoint metadata norm asset does not match manifest",
        ),
        (
            lineage.get("dataset_identity") == norm_asset_id,
            "lineage dataset identity does not match norm asset",
        ),
        (
            asset.norm_path == expected_norm_path,
            "normalization file does not match the selected norm asset directory",
        ),
        (
            metadata_repack == ({**CAMERA_REPACK, 'prompt':'task'} if variant else CAMERA_REPACK),
            "checkpoint camera repack does not match the Logistics three-camera contract",
        ),
        (
            data_config.get("use_delta_joint_actions") is False,
            "checkpoint metadata action representation is not absolute",
        ),
        (
            training_config.get("action_representation") == "absolute_joint_actions",
            "training config action representation is not absolute",
        ),
        (training_config.get("model") == "pi0.5 Base", "training config model is not PI0.5 Base"),
        (
            training_config.get("blur_augmentation") is False,
            "training config visual augmentation contract is stale",
        ),
        (
            training_config.get("continuous_state_input") is (not discrete),
            "training config state-token contract mismatch",
        ),
        (
            training_config.get("action_horizon") == horizon,
            "training config action horizon mismatch",
        ),
        (
            tuple(training_config.get("cameras", ())) == CAMERA_ROLES,
            "training config camera order does not match Logistics",
        ),
        (contract.get("state_dim") == PHYSICAL_STATE_DIM, "physical state dimension must be 14"),
        (
            contract.get("action_dim") == PHYSICAL_ACTION_DIM,
            "physical action dimension must be 14",
        ),
        (contract.get("action_type") == "absolute", "manifest actions must be absolute"),
        (contract.get("action_horizon") == horizon, "manifest horizon mismatch"),
        (contract.get("control_hz") == CONTROL_HZ, "manifest control rate must be 30 Hz"),
        (contract.get("inference_hz") == INFERENCE_HZ, "manifest inference rate must be 3 Hz"),
        (
            tuple(contract.get("camera_roles", ())) == CAMERA_ROLES,
            "manifest camera order does not match Logistics",
        ),
    )
    failures = [message for passed, message in checks if not passed]
    if variant and (expected_training_name != config_name or norm_asset_id != expected_norm_id
            or model_config.get('max_token_len') != 200
            or asset.task_prompt != prompt_for(scheme)):
        failures.append('c0002 training identity/token budget/prompt mismatch')
    trained_rtc = model_config.get('training_rtc') or {}
    if rtc_prefix_for(scheme) is not None:
        if trained_rtc != dict(enabled=True, d_min=0, d_max=8, distribution='uniform', probabilities=None):
            failures.append('RTC checkpoint training prefix configuration mismatch')
        if contract.get('rtc_prefix') != rtc_prefix_for(scheme):
            failures.append('RTC deployment prefix contract mismatch')
    elif trained_rtc.get('enabled', False):
        failures.append('RTC-trained checkpoint cannot be registered as ordinary SFT')
    if failures:
        raise ConfigError("PI0.5 server contract mismatch: " + "; ".join(failures))

    payload = _contract_payload(
        asset,
        metadata_sha256=metadata_sha256,
        norm_asset_id=norm_asset_id,
        training_config_name=expected_training_name,
        training_config_sha256=training_config_sha256,
    )
    if variant:
        payload.update(action_horizon=horizon, continuous_state_input=False,
                       experiment_scheme=scheme, perception=perception_for(scheme))
    return Pi05ServerContract(
        project_id=asset.project_id,
        model_id=asset.model_id,
        asset_id=asset.asset_id,
        asset_manifest_sha256=payload["asset_manifest_sha256"],
        model_family=asset.model_family,
        model_sha256=asset.model_sha256,
        metadata_sha256=metadata_sha256,
        norm_asset_id=norm_asset_id,
        norm_sha256=asset.norm_sha256,
        training_config_name=expected_training_name,
        training_config_sha256=training_config_sha256,
        prompt=asset.task_prompt,
        camera_roles=CAMERA_ROLES,
        camera_repack=CAMERA_REPACK,
        physical_state_dim=PHYSICAL_STATE_DIM,
        physical_action_dim=PHYSICAL_ACTION_DIM,
        model_action_dim=EXPECTED_MODEL_ACTION_DIM,
        action_horizon=horizon,
        control_hz=CONTROL_HZ,
        inference_hz=INFERENCE_HZ,
        global_step=asset.global_step,
        checkpoint_dir=asset.manifest_path.parent,
        model_path=asset.model_path,
        metadata_path=metadata_path,
        norm_path=asset.norm_path,
        contract_sha256=canonical_digest(payload),
        discrete_state_input=discrete,
        experiment_scheme=scheme,
        perception=perception_for(scheme),
    )


def load_server_contract(
    paths: WorkspacePaths,
    project_id: str,
    model_id: str,
    asset_id: str,
) -> Pi05ServerContract:
    asset = load_checkpoint_asset(paths, project_id, model_id, asset_id)
    checkpoint = _mapping(asset.raw.get("checkpoint"), "checkpoint")
    lineage = _mapping(asset.raw.get("lineage"), "lineage")
    lineage_config = _mapping(lineage.get("training_config"), "lineage.training_config")
    metadata_path = _asset_file(asset, checkpoint.get("metadata_file"), "checkpoint.metadata_file")
    training_config_path = _asset_file(
        asset, lineage_config.get("file"), "lineage.training_config.file"
    )
    metadata = read_checkpoint_metadata(metadata_path)
    training_config = read_json_object(paths, training_config_path)
    return validate_server_contract(asset, metadata, training_config)


@dataclasses.dataclass(frozen=True)
class BundleSourceRecord:
    source_relative: str
    snapshot_relative: str
    sha256: str


def _regular_file_without_symlinks(root: Path, relative: PurePosixPath, label: str) -> Path:
    """Resolve one file while rejecting a symlink at every path component."""

    resolved_root = root.resolve(strict=True)
    current = resolved_root
    for part in relative.parts:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except OSError as exc:
            raise ConfigError(f"{label} is missing: {current}") from exc
        if stat.S_ISLNK(mode):
            raise ConfigError(f"{label} cannot contain symlinks: {current}")
    try:
        resolved = current.resolve(strict=True)
        resolved.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigError(f"{label} escapes its root: {relative}") from exc
    if not resolved.is_file():
        raise ConfigError(f"{label} is not a regular file: {resolved}")
    return resolved


def parse_pinned_bundle_sources(
    bundle_root: Path,
    expected_manifest_sha256: str,
) -> tuple[BundleSourceRecord, ...]:
    """Parse the authenticated GNU SHA manifest and select both import package trees."""

    expected_manifest_sha256 = _digest(
        expected_manifest_sha256, "bundle manifest SHA-256"
    )
    root = Path(bundle_root).expanduser().resolve(strict=True)
    manifest = _regular_file_without_symlinks(
        root, PurePosixPath("MANIFEST.sha256"), "bundle manifest"
    )
    if manifest.stat().st_size > MAX_BUNDLE_MANIFEST_BYTES:
        raise ConfigError("bundle manifest is unexpectedly large")
    payload = manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_manifest_sha256:
        raise ConfigError("Pinned PI0.5 bundle manifest SHA-256 mismatch")
    try:
        text = payload.decode("utf-8")
    except UnicodeError as exc:
        raise ConfigError("bundle manifest must be UTF-8") from exc

    declared: set[str] = set()
    selected: dict[str, BundleSourceRecord] = {}
    lines = text.splitlines()
    if not lines:
        raise ConfigError("bundle manifest is empty")
    for line_number, line in enumerate(lines, start=1):
        match = _MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise ConfigError(f"malformed bundle manifest line {line_number}")
        digest, relative_text = match.groups()
        relative = PurePosixPath(relative_text)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or "\\" in relative_text
        ):
            raise ConfigError(f"unsafe bundle manifest path on line {line_number}")
        if relative_text in declared:
            raise ConfigError(f"duplicate bundle manifest path: {relative_text}")
        declared.add(relative_text)

        source_scope = next(
            (
                (source_prefix, snapshot_prefix)
                for source_prefix, snapshot_prefix in BUNDLE_SOURCE_SCOPES
                if relative_text.startswith(source_prefix)
            ),
            None,
        )
        if source_scope is None:
            continue
        source_prefix, snapshot_prefix = source_scope
        snapshot_relative = snapshot_prefix + relative_text[len(source_prefix) :]
        snapshot_path = PurePosixPath(snapshot_relative)
        if (
            not snapshot_path.parts
            or snapshot_path.suffix == ".pyc"
            or "__pycache__" in snapshot_path.parts
        ):
            continue
        if snapshot_relative in selected:
            raise ConfigError(
                f"bundle source paths collide in snapshot: {snapshot_relative}"
            )
        source = _regular_file_without_symlinks(
            root, relative, "manifest-listed bundle source"
        )
        if _sha256(source) != digest:
            raise ConfigError(
                f"Pinned PI0.5 bundle source SHA-256 mismatch: {relative_text}"
            )
        selected[snapshot_relative] = BundleSourceRecord(
            source_relative=relative_text,
            snapshot_relative=snapshot_relative,
            sha256=digest,
        )

    missing = sorted(REQUIRED_SNAPSHOT_FILES - set(selected))
    if missing:
        raise ConfigError(
            "bundle manifest is missing required runtime package files: "
            + ", ".join(missing)
        )
    return tuple(selected[key] for key in sorted(selected))


def _copy_and_hash(source: Path, target: Path, expected_sha256: str) -> int:
    """Copy one already-resolved source and detect mutation during the copy."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(source, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ConfigError(f"bundle source is not regular: {source}")
        digest = hashlib.sha256()
        target.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(descriptor, "rb", closefd=False) as input_handle, target.open(
            "xb"
        ) as output_handle:
            while True:
                chunk = input_handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                output_handle.write(chunk)
            output_handle.flush()
            os.fsync(output_handle.fileno())
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if identity_before != identity_after or digest.hexdigest() != expected_sha256:
        raise ConfigError(f"bundle source changed while sealing snapshot: {source}")
    os.chmod(target, 0o444)
    return before.st_size


def create_pinned_source_snapshot(
    paths: WorkspacePaths,
    bundle_root: Path,
    expected_manifest_sha256: str,
    destination: Path,
) -> dict[str, Any]:
    """Atomically publish a per-run, read-only source-only import snapshot."""

    records = parse_pinned_bundle_sources(bundle_root, expected_manifest_sha256)
    destination = _contained_output(paths, destination, "source snapshot")
    paths.require_no_symlink_components(destination.parent)
    if destination.exists() or destination.is_symlink():
        raise ConfigError(f"source snapshot destination already exists: {destination}")
    temporary = Path(
        tempfile.mkdtemp(prefix=".source_snapshot.", dir=destination.parent)
    )
    try:
        files: list[dict[str, Any]] = []
        bundle = Path(bundle_root).expanduser().resolve(strict=True)
        python_root = temporary / "python"
        for record in records:
            source = _regular_file_without_symlinks(
                bundle,
                PurePosixPath(record.source_relative),
                "manifest-listed bundle source",
            )
            target = python_root.joinpath(*PurePosixPath(record.snapshot_relative).parts)
            size = _copy_and_hash(source, target, record.sha256)
            files.append(
                {
                    "path": record.snapshot_relative,
                    "sha256": record.sha256,
                    "bytes": size,
                }
            )
        snapshot_manifest = {
            "schema_version": 1,
            "bundle_manifest_sha256": expected_manifest_sha256,
            "files": files,
        }
        manifest_path = temporary / SOURCE_SNAPSHOT_MANIFEST
        _atomic_json(manifest_path, snapshot_manifest)
        os.chmod(manifest_path, 0o444)
        for directory in sorted(
            (item for item in temporary.rglob("*") if item.is_dir()),
            key=lambda item: len(item.parts),
            reverse=True,
        ):
            os.chmod(directory, 0o555)
        # macOS requires the source directory itself to remain owner-writable
        # for rename(2).  Its contents are already sealed; publish the directory
        # atomically and immediately make the published root read-only.
        os.chmod(temporary, 0o755)
        os.replace(temporary, destination)
        os.chmod(destination, 0o555)
        return {
            "schema_version": 1,
            "root": str(destination),
            "manifest_sha256": canonical_digest(snapshot_manifest),
            "bundle_manifest_sha256": expected_manifest_sha256,
            "file_count": len(files),
        }
    except BaseException:
        if temporary.exists():
            for directory in sorted(
                (item for item in temporary.rglob("*") if item.is_dir()),
                key=lambda item: len(item.parts),
            ):
                with contextlib.suppress(OSError):
                    os.chmod(directory, 0o755)
            with contextlib.suppress(OSError):
                os.chmod(temporary, 0o755)
            shutil.rmtree(temporary)
        raise


def verify_pinned_source_snapshot(
    paths: WorkspacePaths,
    identity: Mapping[str, Any],
) -> Path:
    """Re-hash one sealed snapshot and return its sole allowed Python root."""

    expected_fields = {
        "schema_version",
        "root",
        "manifest_sha256",
        "bundle_manifest_sha256",
        "file_count",
    }
    if set(identity) != expected_fields or identity.get("schema_version") != 1:
        raise ConfigError("source snapshot identity fields/schema mismatch")
    root_value = identity.get("root")
    if not isinstance(root_value, str) or not root_value:
        raise ConfigError("source snapshot root must be a non-empty path")
    root = _contained_output(paths, Path(root_value), "source snapshot root")
    paths.require_no_symlink_components(root)
    if root.is_symlink() or not root.is_dir() or root.stat().st_mode & 0o222:
        raise ConfigError("source snapshot root must be a read-only regular directory")
    manifest_path = root / SOURCE_SNAPSHOT_MANIFEST
    paths.require_no_symlink_components(manifest_path)
    if (
        manifest_path.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.stat().st_mode & 0o222
    ):
        raise ConfigError("source snapshot manifest must be a read-only regular file")
    manifest = read_json_object(paths, manifest_path)
    if set(manifest) != {"schema_version", "bundle_manifest_sha256", "files"}:
        raise ConfigError("source snapshot manifest has unexpected fields")
    if (
        manifest.get("schema_version") != 1
        or canonical_digest(manifest) != identity.get("manifest_sha256")
        or manifest.get("bundle_manifest_sha256")
        != identity.get("bundle_manifest_sha256")
    ):
        raise ConfigError("source snapshot manifest identity mismatch")
    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or len(raw_files) != identity.get("file_count"):
        raise ConfigError("source snapshot file count mismatch")

    expected: dict[str, tuple[str, int]] = {}
    for index, raw in enumerate(raw_files):
        if not isinstance(raw, Mapping) or set(raw) != {"path", "sha256", "bytes"}:
            raise ConfigError(f"source snapshot file record {index} is malformed")
        path_value = raw.get("path")
        if not isinstance(path_value, str):
            raise ConfigError(f"source snapshot file path {index} is not a string")
        relative = PurePosixPath(path_value)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or "\\" in path_value
            or path_value in expected
        ):
            raise ConfigError(f"unsafe/duplicate source snapshot path: {path_value}")
        digest = _digest(raw.get("sha256"), f"source snapshot {path_value} SHA-256")
        size = raw.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ConfigError(f"source snapshot {path_value} bytes must be nonnegative")
        expected[path_value] = (digest, size)
        file_path = _regular_file_without_symlinks(
            root / "python", relative, "source snapshot file"
        )
        if file_path.stat().st_mode & 0o222:
            raise ConfigError(f"source snapshot file must be read-only: {path_value}")
        if file_path.stat().st_size != size or _sha256(file_path) != digest:
            raise ConfigError(f"source snapshot file identity mismatch: {path_value}")

    actual: set[str] = set()
    for candidate in root.rglob("*"):
        if candidate.is_symlink():
            raise ConfigError(f"source snapshot contains a symlink: {candidate}")
        if candidate.is_dir() and candidate.stat().st_mode & 0o222:
            raise ConfigError(
                f"source snapshot directory must be read-only: {candidate}"
            )
        if candidate.is_file() and candidate != manifest_path:
            try:
                relative = candidate.relative_to(root / "python").as_posix()
            except ValueError as exc:
                raise ConfigError(f"source snapshot has an extra file: {candidate}") from exc
            actual.add(relative)
    if actual != set(expected):
        raise ConfigError(
            "source snapshot exact file set mismatch: "
            f"missing={sorted(set(expected) - actual)} extra={sorted(actual - set(expected))}"
        )
    if not REQUIRED_SNAPSHOT_FILES.issubset(expected):
        raise ConfigError("source snapshot is missing required package entry points")
    return (root / "python").resolve(strict=True)


def _normalized_distribution_map() -> dict[str, str]:
    distributions: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        version = distribution.version
        if not isinstance(name, str) or not name.strip() or not version:
            raise ConfigError("installed Python distribution has no stable name/version")
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        if normalized in distributions:
            raise ConfigError(f"duplicate installed Python distribution: {normalized}")
        distributions[normalized] = str(version)
    return dict(sorted(distributions.items()))


def validate_python_environment_profile(value: Any) -> dict[str, Any]:
    expected_fields = {
        "implementation",
        "version",
        "distribution_map_sha256",
        "distribution_count",
        "transformers_destination_sha256",
    }
    raw = _mapping(value, "python_environment")
    if set(raw) != expected_fields:
        raise ConfigError("python_environment has unexpected/missing fields")
    implementation = _string(raw.get("implementation"), "python_environment.implementation")
    version = _string(raw.get("version"), "python_environment.version")
    distribution_digest = _digest(
        raw.get("distribution_map_sha256"),
        "python_environment.distribution_map_sha256",
    )
    distribution_count = raw.get("distribution_count")
    if (
        not isinstance(distribution_count, int)
        or isinstance(distribution_count, bool)
        or distribution_count < 1
    ):
        raise ConfigError("python_environment.distribution_count must be positive")
    transformers = _mapping(
        raw.get("transformers_destination_sha256"),
        "python_environment.transformers_destination_sha256",
    )
    if set(transformers) != set(TRANSFORMERS_DESTINATION_FILES):
        raise ConfigError("python_environment Transformers destination set is incomplete")
    return {
        "implementation": implementation,
        "version": version,
        "distribution_map_sha256": distribution_digest,
        "distribution_count": distribution_count,
        "transformers_destination_sha256": {
            path: _digest(digest, f"python_environment {path}")
            for path, digest in sorted(transformers.items())
        },
    }


def verify_python_environment(expected: Mapping[str, Any]) -> dict[str, Any]:
    expected = validate_python_environment_profile(expected)
    implementation = platform.python_implementation()
    version = platform.python_version()
    distributions = _normalized_distribution_map()
    distribution_digest = canonical_digest(distributions)
    if (
        implementation != expected["implementation"]
        or version != expected["version"]
        or len(distributions) != expected["distribution_count"]
        or distribution_digest != expected["distribution_map_sha256"]
    ):
        raise ConfigError("Python implementation/version/distribution identity mismatch")
    try:
        transformers_distribution = importlib.metadata.distribution("transformers")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ConfigError("Transformers distribution is missing") from exc
    distribution_root = Path(transformers_distribution.locate_file("")).resolve(strict=True)
    for relative_text, expected_digest in expected[
        "transformers_destination_sha256"
    ].items():
        target = _regular_file_without_symlinks(
            distribution_root,
            PurePosixPath(relative_text),
            "Transformers destination file",
        )
        if _sha256(target) != expected_digest:
            raise ConfigError(
                f"Transformers destination SHA-256 mismatch: {relative_text}"
            )
    return {
        "python_implementation": implementation,
        "python_version": version,
        "python_distribution_map_sha256": distribution_digest,
        "python_distribution_count": len(distributions),
        "transformers_destination_sha256": canonical_digest(
            expected["transformers_destination_sha256"]
        ),
    }


def verify_pinned_tokenizer(
    paths: WorkspacePaths, runtime_dependency: Mapping[str, Any]
) -> str:
    expected = _digest(
        runtime_dependency.get("tokenizer_sha256"),
        "runtime dependency tokenizer SHA-256",
    )
    openpi_home = os.environ.get("OPENPI_DATA_HOME")
    if not isinstance(openpi_home, str) or not openpi_home:
        raise ConfigError("OPENPI_DATA_HOME is required for pinned tokenizer validation")
    root = _contained_output(paths, Path(openpi_home), "OpenPI data home")
    tokenizer = root / "big_vision/paligemma_tokenizer.model"
    paths.require_no_symlink_components(tokenizer)
    if (
        tokenizer.is_symlink()
        or not tokenizer.is_file()
        or _sha256(tokenizer) != expected
    ):
        raise ConfigError("contained OpenPI tokenizer SHA-256 mismatch")
    return expected


def activate_pinned_source_snapshot(python_root: Path) -> None:
    """Remove every competing OpenPI provider and activate only the sealed snapshot."""

    if any(
        name == "openpi_value"
        or name.startswith("openpi_value.")
        or name == "openpi_client"
        or name.startswith("openpi_client.")
        for name in sys.modules
    ):
        raise ConfigError("OpenPI modules were imported before dependency verification")
    cleaned: list[str] = []
    for entry in sys.path:
        if not entry:
            continue
        candidate = Path(entry)
        try:
            provides_openpi = candidate.is_dir() and (
                (candidate / "openpi_value").exists()
                or (candidate / "openpi_client").exists()
            )
        except OSError:
            provides_openpi = True
        if not provides_openpi:
            cleaned.append(entry)
    sys.path[:] = [str(python_root), *cleaned]
    importlib.invalidate_caches()


def assert_pinned_openpi_import_origins(python_root: Path) -> None:
    root = python_root.resolve(strict=True)
    checked = 0
    for name, module in tuple(sys.modules.items()):
        if not (
            name == "openpi_value"
            or name.startswith("openpi_value.")
            or name == "openpi_client"
            or name.startswith("openpi_client.")
        ):
            continue
        origin = getattr(module, "__file__", None)
        if isinstance(origin, str):
            origins = (origin,)
        else:
            namespace_paths = getattr(module, "__path__", None)
            try:
                origins = tuple(namespace_paths) if namespace_paths is not None else ()
            except TypeError:
                origins = ()
            if not origins or not all(isinstance(path, str) for path in origins):
                raise ConfigError(f"OpenPI module has no file/namespace origin: {name}")
        for module_origin in origins:
            try:
                Path(module_origin).resolve(strict=True).relative_to(root)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ConfigError(
                    f"OpenPI module escaped sealed source snapshot: {name}"
                ) from exc
        checked += 1
    if checked == 0:
        raise ConfigError("no OpenPI modules were imported from the sealed snapshot")


def _prepare_external_bundle(source_snapshot_python_root: Path) -> Path:
    python_root = Path(source_snapshot_python_root).resolve(strict=True)
    for package in ("openpi_value", "openpi_client"):
        if not (python_root / package / "__init__.py").is_file():
            raise ConfigError(f"sealed source snapshot is missing package {package}")
    activate_pinned_source_snapshot(python_root)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return python_root


def build_openpi_config(
    contract: Pi05ServerContract,
    source_snapshot_python_root: Path,
) -> Any:
    """Rebuild the exact Logistics config from the audited OpenPI base."""

    _prepare_external_bundle(source_snapshot_python_root)
    from openpi_value import transforms  # type: ignore[import-not-found]
    from openpi_value.training import config as config_module  # type: ignore[import-not-found]

    base = config_module.get_config(BASE_CONFIG_NAME)
    model = dataclasses.replace(
        base.model,
        pi05=True,
        action_dim=contract.model_action_dim,
        action_horizon=contract.action_horizon,
        discrete_state_input=contract.discrete_state_input,
        apply_blur_visual_aug=False,
    )
    assets = dataclasses.replace(
        base.data.assets,
        assets_dir=str(contract.checkpoint_dir / "assets"),
        asset_id=contract.norm_asset_id,
    )
    repack = transforms.Group(
        inputs=[transforms.RepackTransform(repack_for(contract.experiment_scheme, CAMERA_REPACK))],
    )
    data = dataclasses.replace(
        base.data,
        repo_id=None,
        assets=assets,
        default_prompt=None if contract.experiment_scheme in DYNAMIC_SCHEMES else contract.inference_prompt,
        use_delta_joint_actions=False,
        repack_transforms=repack,
    )
    config = dataclasses.replace(
        base,
        name=contract.training_config_name,
        project_name="chenjiahui-logistics",
        exp_name=contract.asset_id,
        model=model,
        data=data,
        pytorch_weight_path=str(contract.model_path),
        assets_base_dir=str(contract.checkpoint_dir / "assets"),
        checkpoint_base_dir=str(contract.checkpoint_dir),
        policy_metadata=contract.server_metadata(),
    )
    audit_built_openpi_config(config, contract)
    return config


def audit_built_openpi_config(config: Any, contract: Pi05ServerContract) -> None:
    try:
        repack = config.data.repack_transforms.inputs[0].structure
        values = {
            "name": config.name,
            "project_name": config.project_name,
            "repo_id": config.data.repo_id,
            "prompt": config.data.default_prompt,
            "norm_asset": config.data.assets.asset_id,
            "norm_root": config.data.assets.assets_dir,
            "weight_path": config.pytorch_weight_path,
            "checkpoint_root": config.checkpoint_base_dir,
            "pi05": config.model.pi05,
            "continuous": not config.model.discrete_state_input,
            "model_dim": config.model.action_dim,
            "horizon": config.model.action_horizon,
            "absolute": not config.data.use_delta_joint_actions,
            "repack": repack,
        }
    except (AttributeError, IndexError, TypeError) as exc:
        raise ConfigError(f"rebuilt OpenPI config has an incompatible API: {exc}") from exc
    expected = {
        "name": contract.training_config_name,
        "project_name": "chenjiahui-logistics",
        "repo_id": None,
        "prompt": None if contract.experiment_scheme in DYNAMIC_SCHEMES else contract.inference_prompt,
        "norm_asset": contract.norm_asset_id,
        "norm_root": str(contract.checkpoint_dir / "assets"),
        "weight_path": str(contract.model_path),
        "checkpoint_root": str(contract.checkpoint_dir),
        "pi05": True,
        "continuous": not contract.discrete_state_input,
        "model_dim": contract.model_action_dim,
        "horizon": contract.action_horizon,
        "absolute": True,
        "repack": repack_for(contract.experiment_scheme, CAMERA_REPACK),
    }
    mismatches = [key for key in expected if values[key] != expected[key]]
    if mismatches:
        raise ConfigError(f"rebuilt OpenPI config is stale for fields: {mismatches}")
    forbidden = {
        "prompt": "Pack the backpack.",
        "norm_asset": "piper_backpack_towel_v1",
    }
    retained = [key for key, value in forbidden.items() if values[key] == value]
    if retained or "backpack" in str(values["weight_path"]).lower():
        raise ConfigError("rebuilt OpenPI config retained a backpack prompt/asset/checkpoint")


def _synthetic_raw_observation(contract: Pi05ServerContract) -> dict[str, Any]:
    import numpy as np

    return {
        "state": np.linspace(
            -0.05, 0.05, contract.physical_state_dim, dtype=np.float32
        ),
        "images": {
            role: np.full((480, 640, 3), fill, dtype=np.uint8)
            for role, fill in zip(
                contract.camera_roles,
                (127, 96, 160),
                strict=True,
            )
        },
        "prompt": contract.inference_prompt,
    }


def run_transport_preflight(
    policy: Any,
    contract: Pi05ServerContract,
    *,
    attempts: int = 2,
) -> dict[str, Any]:
    """Warm real camera resolution and verify a hardware-free Hx14 inference."""

    import numpy as np

    if attempts < 1:
        raise ConfigError("preflight attempts must be positive")
    durations: list[float] = []
    expected_shape = (contract.action_horizon, contract.physical_action_dim)
    prefix_policy = None
    if strategy_for(contract.model_id) == "rtc_prefix":
        from .rtc_prefix import PrefixPolicy
        prefix_policy = getattr(policy, "_cjh_prefix_policy", None) or PrefixPolicy(policy)
        policy._cjh_prefix_policy = prefix_policy
    for attempt in range(attempts):
        started = time.perf_counter()
        if prefix_policy is not None:
            d = 0 if attempt == 0 else 8
            prefix = np.tile(np.linspace(-.02,.02,14,dtype=np.float32),(d,1))
            result = prefix_policy.infer(_synthetic_raw_observation(contract),
                dict(request_id=attempt,generation=attempt,length=d,actions=prefix.tolist()))
            if d: np.testing.assert_allclose(result["actions"][:d],prefix,atol=1e-6,rtol=0)
        else:
            result = policy.infer(_synthetic_raw_observation(contract))
        durations.append((time.perf_counter() - started) * 1000.0)
        if not isinstance(result, Mapping):
            raise RuntimeError("synthetic inference did not return an object")
        actions = np.asarray(result.get("actions"), dtype=np.float32)
        if actions.shape != expected_shape:
            raise RuntimeError(
                f"synthetic inference returned {actions.shape}, expected {expected_shape}"
            )
        if not np.isfinite(actions).all():
            raise RuntimeError("synthetic inference returned NaN or Inf actions")
    return {
        "preflight_passed": True,
        "attempts": attempts,
        "action_shape": list(expected_shape),
        "infer_ms": durations,
        **contract.identity_metadata(),
    }


class LogisticsPi05TransportPolicy:
    def __init__(
        self,
        policy: Any,
        contract: Pi05ServerContract,
        *,
        actions_per_inference: int | None = None,
    ) -> None:
        if actions_per_inference is None:
            actions_per_inference = contract.action_horizon
        if not 1 <= actions_per_inference <= contract.action_horizon:
            raise ConfigError(f"actions_per_inference must be 1..{contract.action_horizon}")
        self._policy = policy
        self._contract = contract
        self._actions_per_inference = actions_per_inference
        self._prefix_policy = None
        if strategy_for(contract.model_id) == "rtc_prefix":
            from .rtc_prefix import PrefixPolicy
            self._prefix_policy = getattr(policy, "_cjh_prefix_policy", None) or PrefixPolicy(policy)
            policy._cjh_prefix_policy = self._prefix_policy

    def infer(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        import numpy as np

        state_value = observation.get("active_state", observation.get("state"))
        state = np.asarray(state_value, dtype=np.float32)
        if state.shape != (self._contract.physical_state_dim,) or not np.isfinite(state).all():
            raise ValueError(
                f"state must be finite shape ({self._contract.physical_state_dim},), "
                f"got {state.shape}"
            )
        images = observation.get("images")
        if not isinstance(images, Mapping):
            raise TypeError("images must be an object keyed by camera role")
        if tuple(images.keys()) != self._contract.camera_roles:
            missing = [role for role in self._contract.camera_roles if role not in images]
            extra = [role for role in images if role not in self._contract.camera_roles]
            if missing or extra:
                raise ValueError(f"camera contract mismatch missing={missing} extra={extra}")
            raise ValueError(
                f"camera order mismatch expected={self._contract.camera_roles} "
                f"actual={tuple(images.keys())}"
            )
        policy_input: dict[str, Any] = {
            "state": np.array(state, copy=True),
            "images": {},
            "prompt": self._contract.inference_prompt,
        }
        if self._contract.perception:
            tag = observation.get('logistics_perception')
            if not isinstance(tag, dict) or tag.get('contract') != self._contract.perception:
                raise ValueError('Missing or mismatched processed head-frame contract')
            prompt = tag.get('prompt')
            allowed = self._contract.inference_prompts
            if prompt not in allowed or observation.get('prompt') != prompt:
                raise ValueError('Perception phase/prompt mismatch')
            policy_input['prompt'] = prompt
        for role in self._contract.camera_roles:
            image = np.asarray(images[role])
            if image.ndim != 3:
                raise ValueError(f"{role} image must be rank 3, got {image.shape}")
            if image.shape[-1] != 3:
                if image.shape[0] == 3:
                    image = np.moveaxis(image, 0, -1)
                else:
                    raise ValueError(
                        f"{role} image must have three channels, got {image.shape}"
                    )
            if np.issubdtype(image.dtype, np.floating) and not np.isfinite(image).all():
                raise ValueError(f"{role} image contains NaN or Inf")
            if image.shape[-1] != 3:
                raise ValueError(f"{role} image must have three channels, got {image.shape}")
            if np.issubdtype(image.dtype, np.floating):
                maximum = float(np.nanmax(image))
                image = np.clip(image, 0.0, 1.0 if maximum <= 1.5 else 255.0)
                if maximum <= 1.5:
                    image = image * 255.0
            policy_input["images"][role] = np.ascontiguousarray(
                image, dtype=np.uint8
            )
        requested = int(observation.get("actions_per_inference", self._actions_per_inference))
        if not 1 <= requested <= self._contract.action_horizon:
            raise ValueError(f"actions_per_inference must be 1..{self._contract.action_horizon}")
        if self._prefix_policy is not None:
            result = self._prefix_policy.infer(policy_input, observation.get("rtc_prefix_request"))
        else:
            if "rtc_prefix_request" in observation:
                raise ValueError("RTC prefix supplied to an ordinary SFT model")
            result = dict(self._policy.infer(policy_input))
        actions = np.asarray(result.get("actions"), dtype=np.float32)
        expected = (self._contract.action_horizon, self._contract.physical_action_dim)
        if actions.shape != expected or not np.isfinite(actions).all():
            raise RuntimeError(
                f"policy actions must be finite shape {expected}, got {actions.shape}"
            )
        result["actions"] = np.array(actions[:requested], copy=True)
        result["model_action_shape"] = expected
        return result


@dataclasses.dataclass(frozen=True)
class LaunchIdentity:
    selection_contract_sha256: str
    runtime_adapter_id: str
    runtime_implementation_sha256: str
    strategy_adapter_id: str
    strategy_implementation_sha256: str
    run_id: str

    def metadata(self) -> dict[str, str]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class FixedLaunchContract:
    """Parent-sealed identity that a model child may attest, never reinterpret."""

    sha256: str
    ready_identity: Mapping[str, Any]
    selection_contract: Mapping[str, Any]
    binding_identity: Mapping[str, Any]
    profile_identity: Mapping[str, Any]
    source_snapshot: Mapping[str, Any]
    python_environment: Mapping[str, Any]
    runtime_dependency: Mapping[str, Any]


def _binding_identity(binding: InferenceBinding) -> dict[str, Any]:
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
    missing = [key for key in PROFILE_IDENTITY_KEYS if key not in selection_contract]
    if missing:
        raise ConfigError(
            "sealed selection contract is missing profile identities: "
            + ", ".join(missing)
        )
    return {key: selection_contract[key] for key in PROFILE_IDENTITY_KEYS}


def _launch_metadata(
    contract: Pi05ServerContract,
    launch: LaunchIdentity,
    fixed: FixedLaunchContract | None = None,
) -> dict[str, Any]:
    identity = (
        dict(fixed.ready_identity)
        if fixed is not None
        else {**contract.server_metadata(), **launch.metadata()}
    )
    return {
        "schema_version": 1,
        "status": "ready",
        **identity,
        **launch.metadata(),
        "merge_strategy": strategy_for(contract.model_id),
        "preflight_passed": True,
        "transport": "openpi_msgpack_websocket",
        "health_path": "/healthz",
        **(
            {"launch_contract_sha256": fixed.sha256}
            if fixed is not None
            else {}
        ),
    }


def _contained_output(paths: WorkspacePaths, output: Path, label: str) -> Path:
    candidate = Path(output)
    if not candidate.is_absolute():
        candidate = paths.contained(candidate)
    candidate = candidate.resolve(strict=False)
    try:
        candidate.relative_to(paths.root)
    except ValueError as exc:
        raise ConfigError(f"{label} must stay inside the workspace: {candidate}") from exc
    paths.require_no_symlink_components(candidate.parent)
    return candidate


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _revalidate_workspace_against_fixed(
    paths: WorkspacePaths,
    contract: Pi05ServerContract,
    launch: LaunchIdentity,
    *,
    ready_identity: Mapping[str, Any],
    selection_contract: Mapping[str, Any],
    binding_identity: Mapping[str, Any],
    runtime_dependency: Mapping[str, Any],
) -> None:
    bindings = load_inference_bindings(paths, contract.project_id)
    binding = bindings.get(contract.model_id, contract.asset_id)
    if (
        bindings.digest != ready_identity.get("binding_registry_sha256")
        or binding is None
        or _binding_identity(binding) != binding_identity
    ):
        raise ConfigError("current inference binding differs from sealed launch contract")
    registry = ProjectRegistry(paths)
    runtime_profile_id = selection_contract.get("runtime_profile_id")
    if not isinstance(runtime_profile_id, str):
        raise ConfigError("sealed selection has no runtime profile ID")
    validate_identifier(runtime_profile_id, label="runtime profile ID")
    runtime_profile = read_json_object(
        paths,
        paths.contained(
            Path("profiles/inference_runtimes") / f"{runtime_profile_id}.json"
        ),
    )
    current_dependency = runtime_profile.get("dependency")
    if (
        canonical_digest(runtime_profile)
        != selection_contract.get("runtime_profile_sha256")
        or not isinstance(current_dependency, Mapping)
        or dict(current_dependency) != runtime_dependency
    ):
        raise ConfigError(
            "current runtime profile/dependency differs from sealed launch contract"
        )
    asset = load_checkpoint_asset(
        paths, contract.project_id, contract.model_id, contract.asset_id
    )
    preview = inference_preview(registry, contract.project_id, asset, strategy_for(contract.model_id))
    runtime_contract = preview.get("runtime_contract")
    runtime_contract = runtime_contract if isinstance(runtime_contract, Mapping) else {}
    current_selection_contract = preview.get("selection_contract")
    expected_runtime = {
        "adapter_id": launch.runtime_adapter_id,
        "implementation_sha256": launch.runtime_implementation_sha256,
        "strategy": strategy_for(contract.model_id),
        "strategy_adapter_id": launch.strategy_adapter_id,
        "strategy_implementation_sha256": launch.strategy_implementation_sha256,
    }
    if (
        preview.get("model_load_ready") is not True
        or preview.get("selection_contract_sha256")
        != launch.selection_contract_sha256
        or not isinstance(current_selection_contract, Mapping)
        or dict(current_selection_contract) != selection_contract
        or any(
            runtime_contract.get(key) != expected
            for key, expected in expected_runtime.items()
        )
    ):
        raise ConfigError(
            "current project/profile selection differs from sealed launch contract"
        )


def load_fixed_launch_contract(
    paths: WorkspacePaths,
    path: Path,
    expected_sha256: str,
    contract: Pi05ServerContract,
    launch: LaunchIdentity,
    *,
    revalidate_workspace: bool = True,
) -> FixedLaunchContract:
    """Load and verify the parent's post-full-hash launch attestation.

    The SHA is supplied directly in the process argument vector, while the file is
    atomically published read-only in a unique runtime directory.  All comparisons
    below are against that fixed object; no ready expectation is derived from a later
    mutable checkpoint manifest.
    """

    expected_sha256 = _digest(expected_sha256, "launch contract SHA-256")
    candidate = _contained_output(paths, path, "launch contract file")
    paths.require_no_symlink_components(candidate)
    if candidate.is_symlink() or not candidate.is_file():
        raise ConfigError(f"launch contract is not a regular file: {candidate}")
    stat = candidate.stat()
    if stat.st_size > MAX_LAUNCH_CONTRACT_BYTES:
        raise ConfigError("launch contract is unexpectedly large")
    if stat.st_mode & 0o222:
        raise ConfigError("launch contract must be published read-only")
    raw = read_json_object(paths, candidate)
    if canonical_digest(raw) != expected_sha256:
        raise ConfigError("launch contract SHA-256 mismatch")
    expected_fields = {
        "schema_version",
        "contract_type",
        "ready_identity",
        "selection_contract",
        "binding_identity",
        "profile_identity",
        "source_snapshot",
        "python_environment",
        "runtime_dependency",
    }
    if set(raw) != expected_fields:
        raise ConfigError(
            "launch contract has unexpected fields: "
            + repr(sorted(set(raw).symmetric_difference(expected_fields)))
        )
    if (
        raw.get("schema_version") != 1
        or raw.get("contract_type")
        != "logistics_pi05_parent_validated_launch_v1"
    ):
        raise ConfigError("launch contract schema/type mismatch")
    ready_identity = dict(_mapping(raw.get("ready_identity"), "ready_identity"))
    selection_contract = dict(
        _mapping(raw.get("selection_contract"), "selection_contract")
    )
    binding_identity = dict(
        _mapping(raw.get("binding_identity"), "binding_identity")
    )
    profile_identity = dict(
        _mapping(raw.get("profile_identity"), "profile_identity")
    )
    source_snapshot = dict(
        _mapping(raw.get("source_snapshot"), "source_snapshot")
    )
    python_environment = validate_python_environment_profile(
        raw.get("python_environment")
    )
    runtime_dependency = dict(
        _mapping(raw.get("runtime_dependency"), "runtime_dependency")
    )

    expected_launch = {
        **launch.metadata(),
        "project_id": contract.project_id,
        "model_id": contract.model_id,
        "asset_id": contract.asset_id,
        "asset_identity": contract.asset_identity,
        "merge_strategy": strategy_for(contract.model_id),
        "binding_identity_sha256": canonical_digest(binding_identity),
        "profile_identity_sha256": canonical_digest(profile_identity),
    }
    launch_mismatches = [
        key for key, expected in expected_launch.items()
        if ready_identity.get(key) != expected
    ]
    contract = dataclasses.replace(contract, runtime_prompts=tuple(ready_identity.get("runtime_prompts", ())))
    contract_metadata = contract.server_metadata()
    contract_mismatches = [
        key for key, expected in contract_metadata.items()
        if ready_identity.get(key) != expected
    ]
    if launch_mismatches or contract_mismatches:
        raise ConfigError(
            "launch contract does not match child arguments/current checkpoint: "
            + ", ".join(dict.fromkeys(launch_mismatches + contract_mismatches))
        )
    dependency_identity = {
        "source_snapshot_sha256": source_snapshot.get("manifest_sha256"),
        "source_snapshot_file_count": source_snapshot.get("file_count"),
        "bundle_manifest_sha256": source_snapshot.get("bundle_manifest_sha256"),
        "tokenizer_sha256": runtime_dependency.get("tokenizer_sha256"),
        "runtime_dependency_sha256": canonical_digest(runtime_dependency),
        "python_implementation": python_environment["implementation"],
        "python_version": python_environment["version"],
        "python_distribution_map_sha256": python_environment[
            "distribution_map_sha256"
        ],
        "python_distribution_count": python_environment["distribution_count"],
        "transformers_destination_sha256": canonical_digest(
            python_environment["transformers_destination_sha256"]
        ),
    }
    dependency_mismatches = [
        key for key, expected in dependency_identity.items()
        if ready_identity.get(key) != expected
    ]
    if dependency_mismatches:
        raise ConfigError(
            "launch dependency identity mismatch: "
            + ", ".join(dependency_mismatches)
        )
    if (
        runtime_dependency.get("bundle_manifest_sha256")
        != source_snapshot.get("bundle_manifest_sha256")
        or runtime_dependency.get("python_environment") != python_environment
        or _digest(
            runtime_dependency.get("tokenizer_sha256"),
            "runtime dependency tokenizer SHA-256",
        )
        != ready_identity.get("tokenizer_sha256")
    ):
        raise ConfigError("sealed runtime dependency components disagree")
    # Recompute the same source closure in the child.  The launch file may state a
    # digest, but the process that will import Torch/OpenPI must independently prove
    # that its local adapter/server bytes produce that digest.
    from .inference_runtime import _source_fingerprint

    if (
        _source_fingerprint(launch.runtime_adapter_id)
        != launch.runtime_implementation_sha256
        or _source_fingerprint(launch.strategy_adapter_id)
        != launch.strategy_implementation_sha256
    ):
        raise ConfigError("child runtime/strategy implementation fingerprint mismatch")
    if (
        canonical_digest(selection_contract)
        != launch.selection_contract_sha256
        or _profile_identity(selection_contract) != profile_identity
        or selection_contract.get("project_id") != contract.project_id
        or selection_contract.get("asset_identity") != contract.asset_identity
        or selection_contract.get("asset_manifest_sha256")
        != contract.asset_manifest_sha256
        or selection_contract.get("merge_strategy") != strategy_for(contract.model_id)
        or selection_contract.get("binding_registry_sha256")
        != ready_identity.get("binding_registry_sha256")
    ):
        raise ConfigError("sealed selection/profile contract identity mismatch")

    if revalidate_workspace:
        _revalidate_workspace_against_fixed(
            paths,
            contract,
            launch,
            ready_identity=ready_identity,
            selection_contract=selection_contract,
            binding_identity=binding_identity,
            runtime_dependency=runtime_dependency,
        )

    return FixedLaunchContract(
        sha256=expected_sha256,
        ready_identity=ready_identity,
        selection_contract=selection_contract,
        binding_identity=binding_identity,
        profile_identity=profile_identity,
        source_snapshot=source_snapshot,
        python_environment=python_environment,
        runtime_dependency=runtime_dependency,
    )


def _verify_fixed_checkpoint_bytes(
    paths: WorkspacePaths,
    contract: Pi05ServerContract,
    launch: LaunchIdentity,
    fixed: FixedLaunchContract,
) -> Pi05ServerContract:
    """Re-hash the exact parent-selected payloads immediately before model load."""

    asset = load_checkpoint_asset(
        paths, contract.project_id, contract.model_id, contract.asset_id
    )
    verification = verify_checkpoint_asset(asset, verify_hashes=True)
    actual_hashes = verification.get("actual_hashes")
    actual_hashes = actual_hashes if isinstance(actual_hashes, Mapping) else {}
    expected_hashes = {
        "model": fixed.ready_identity.get("model_sha256"),
        "norm": fixed.ready_identity.get("norm_sha256"),
        "metadata": fixed.ready_identity.get("metadata_sha256"),
    }
    if (
        not verification["ok"]
        or any(actual_hashes.get(key) != value for key, value in expected_hashes.items())
    ):
        errors = "; ".join(str(item) for item in verification.get("errors", ()))
        raise ConfigError(
            "checkpoint bytes differ from sealed launch contract"
            + (f": {errors}" if errors else "")
        )
    # Reparse the manifest/metadata/training triple after the expensive hashes and
    # compare it again to the same in-memory fixed identity.
    reloaded = load_server_contract(
        paths, contract.project_id, contract.model_id, contract.asset_id
    )
    reloaded = dataclasses.replace(reloaded, runtime_prompts=tuple(fixed.ready_identity.get("runtime_prompts", ())))
    metadata_mismatches = [
        key for key, expected in reloaded.server_metadata().items()
        if fixed.ready_identity.get(key) != expected
    ]
    if metadata_mismatches:
        raise ConfigError(
            "checkpoint identity changed after child full hashing: "
            + ", ".join(metadata_mismatches)
        )
    _revalidate_workspace_against_fixed(
        paths,
        reloaded,
        launch,
        ready_identity=fixed.ready_identity,
        selection_contract=fixed.selection_contract,
        binding_identity=fixed.binding_identity,
        runtime_dependency=fixed.runtime_dependency,
    )
    return reloaded


def serve(
    contract: Pi05ServerContract,
    launch: LaunchIdentity,
    *,
    source_snapshot_python_root: Path,
    host: str,
    port: int,
    device: str,
    ready_file: Path,
    validate_only: bool = False,
    fixed_launch_contract: FixedLaunchContract | None = None,
) -> dict[str, Any] | None:
    """Load, warm and either validate or serve.  No robot APIs are imported."""

    if fixed_launch_contract is None:
        raise ConfigError("model loading requires a parent-sealed launch contract")
    paths = WorkspacePaths(contract.checkpoint_dir.parents[4])
    contract = _verify_fixed_checkpoint_bytes(
        paths, contract, launch, fixed_launch_contract
    )
    expected_snapshot_root = source_snapshot_python_root.resolve(strict=True)

    def reverify_snapshot() -> None:
        actual_root = verify_pinned_source_snapshot(
            paths, fixed_launch_contract.source_snapshot
        )
        if actual_root != expected_snapshot_root:
            raise ConfigError("source snapshot root changed during model load")

    # Keep the last byte verification adjacent to imports/model construction.  The
    # checkpoint rehash above can take minutes and must not open a mutation window.
    reverify_snapshot()
    verify_pinned_tokenizer(paths, fixed_launch_contract.runtime_dependency)
    config = build_openpi_config(contract, source_snapshot_python_root)
    reverify_snapshot()
    verify_pinned_tokenizer(paths, fixed_launch_contract.runtime_dependency)
    assert_pinned_openpi_import_origins(source_snapshot_python_root)
    from openpi_value.policies import policy_config  # type: ignore[import-not-found]

    policy = policy_config.create_trained_policy(
        config,
        contract.checkpoint_dir,
        default_prompt=None if contract.experiment_scheme in DYNAMIC_SCHEMES else contract.inference_prompt,
        pytorch_device=device,
    )
    reverify_snapshot()
    assert_pinned_openpi_import_origins(source_snapshot_python_root)
    preflight = run_transport_preflight(policy, contract)
    reverify_snapshot()
    assert_pinned_openpi_import_origins(source_snapshot_python_root)
    metadata = {
        **_launch_metadata(contract, launch, fixed_launch_contract),
        "pid": os.getpid(),
    }
    ready = {**metadata, **preflight, "host": host, "port": port}
    if validate_only:
        ready["server_state"] = "validate_only_complete"
        _atomic_json(ready_file, ready)
        return ready

    transport = LogisticsPi05TransportPolicy(policy, contract)
    from openpi_value.serving import websocket_policy_server  # type: ignore[import-not-found]

    reverify_snapshot()
    assert_pinned_openpi_import_origins(source_snapshot_python_root)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=transport,
        host=host,
        port=port,
        metadata=metadata,
    )
    ready["server_state"] = "preflight_passed_ready_to_bind"
    _atomic_json(ready_file, ready)
    server.serve_forever()
    return None


def run_preflight_client(
    contract: Pi05ServerContract,
    launch: LaunchIdentity,
    *,
    source_snapshot_python_root: Path,
    host: str,
    port: int,
    result_file: Path,
    fixed_launch_contract: FixedLaunchContract | None = None,
) -> dict[str, Any]:
    if fixed_launch_contract is None:
        raise ConfigError("transport preflight requires a parent-sealed launch contract")
    paths = WorkspacePaths(contract.checkpoint_dir.parents[4])
    expected_snapshot_root = source_snapshot_python_root.resolve(strict=True)

    def reverify_snapshot() -> None:
        actual_root = verify_pinned_source_snapshot(
            paths, fixed_launch_contract.source_snapshot
        )
        if actual_root != expected_snapshot_root:
            raise ConfigError("source snapshot root changed during transport preflight")

    reverify_snapshot()
    verify_pinned_tokenizer(paths, fixed_launch_contract.runtime_dependency)
    _prepare_external_bundle(source_snapshot_python_root)
    import numpy as np
    from openpi_client import websocket_client_policy  # type: ignore[import-not-found]

    reverify_snapshot()
    assert_pinned_openpi_import_origins(source_snapshot_python_root)

    client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
    actual_metadata = client.get_server_metadata()
    expected_metadata = _launch_metadata(contract, launch, fixed_launch_contract)
    mismatches = [
        key for key, expected in expected_metadata.items() if actual_metadata.get(key) != expected
    ]
    if mismatches:
        raise RuntimeError(f"server metadata identity mismatch: {mismatches}")
    images = {
        role: np.full((480, 640, 3), fill, dtype=np.uint8)
        for role, fill in zip(contract.camera_roles, (127, 96, 160), strict=True)
    }
    response = client.infer(
        {
            "state": np.linspace(
                -0.05, 0.05, contract.physical_state_dim, dtype=np.float32
            ),
            "images": images,
            "actions_per_inference": contract.action_horizon,
            'prompt': contract.inference_prompt,
            **({'rtc_prefix_request': dict(request_id=0,generation=0,length=8,actions=np.zeros((8,14),dtype=np.float32).tolist())}
               if strategy_for(contract.model_id) == 'rtc_prefix' else {}),
            **({'logistics_perception': {'contract': contract.perception, 'prompt': contract.inference_prompt}}
               if contract.perception else {}),
        }
    )
    reverify_snapshot()
    assert_pinned_openpi_import_origins(source_snapshot_python_root)
    actions = np.asarray(response.get("actions"), dtype=np.float32)
    expected_shape = (contract.action_horizon, contract.physical_action_dim)
    if actions.shape != expected_shape or not np.isfinite(actions).all():
        raise RuntimeError(f"server preflight actions must be finite shape {expected_shape}")
    if strategy_for(contract.model_id) == "rtc_prefix":
        np.testing.assert_allclose(actions[:8], np.zeros((8,14)), atol=1e-6, rtol=0)
        if response.get("rtc_prefix") != dict(request_id=0,generation=0,length=8):
            raise RuntimeError("RTC transport acknowledgement mismatch")
    result = {
        **expected_metadata,
        "status": "passed",
        "preflight_passed": True,
        "preflight_client_passed": True,
        "state_shape": [contract.physical_state_dim],
        "actions_shape": list(expected_shape),
        "actions_finite": True,
        "host": host,
        "port": port,
        "pid": actual_metadata.get("pid"),
    }
    _atomic_json(result_file, result)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve one immutable Logistics PI0.5 asset")
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--project", "--project-id", dest="project_id", required=True)
    parser.add_argument("--model", "--model-id", dest="model_id", required=True)
    parser.add_argument("--asset", "--asset-id", dest="asset_id", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bundle-root", type=Path, default=DEFAULT_BUNDLE_ROOT)
    parser.add_argument("--selection-contract-sha256")
    parser.add_argument("--runtime-adapter-id")
    parser.add_argument("--runtime-implementation-sha256")
    parser.add_argument("--strategy-adapter-id")
    parser.add_argument("--strategy-implementation-sha256")
    parser.add_argument("--run-id")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--result-file", type=Path)
    parser.add_argument("--launch-contract-file", type=Path)
    parser.add_argument("--launch-contract-sha256")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--contract-only", action="store_true")
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--preflight-client", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if not args.contract_only and not args.preflight_client and args.ready_file is None:
        parser.error("--ready-file is required for serve and --validate-only")
    if args.preflight_client and args.result_file is None:
        parser.error("--result-file is required with --preflight-client")
    if not args.contract_only:
        required_runtime = (
            "selection_contract_sha256",
            "runtime_adapter_id",
            "runtime_implementation_sha256",
            "strategy_adapter_id",
            "strategy_implementation_sha256",
            "run_id",
            "launch_contract_file",
            "launch_contract_sha256",
        )
        missing = [name.replace("_", "-") for name in required_runtime if not getattr(args, name)]
        if missing:
            parser.error("runtime modes require: " + ", ".join(f"--{name}" for name in missing))
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    paths = WorkspacePaths(args.workspace_root)
    validate_identifier(args.project_id, label="project ID")
    validate_identifier(args.model_id, label="model ID")
    contract = load_server_contract(paths, args.project_id, args.model_id, args.asset_id)
    if args.contract_only:
        print(json.dumps(contract.server_metadata(), ensure_ascii=False, sort_keys=True))
        return 0
    validate_run_id(args.run_id)
    launch = LaunchIdentity(
        selection_contract_sha256=_digest(
            args.selection_contract_sha256, "selection contract SHA-256"
        ),
        runtime_adapter_id=validate_identifier(
            args.runtime_adapter_id, label="runtime adapter ID"
        ),
        runtime_implementation_sha256=_digest(
            args.runtime_implementation_sha256, "runtime implementation SHA-256"
        ),
        strategy_adapter_id=validate_identifier(
            args.strategy_adapter_id, label="strategy adapter ID"
        ),
        strategy_implementation_sha256=_digest(
            args.strategy_implementation_sha256, "strategy implementation SHA-256"
        ),
        run_id=args.run_id,
    )
    launch_contract_file = _contained_output(
        paths, args.launch_contract_file, "launch contract file"
    )
    fixed_launch_contract = load_fixed_launch_contract(
        paths,
        launch_contract_file,
        args.launch_contract_sha256,
        contract,
        launch,
    )
    contract = dataclasses.replace(contract, runtime_prompts=tuple(fixed_launch_contract.ready_identity.get("runtime_prompts", ())))
    tokenizer_sha256 = verify_pinned_tokenizer(
        paths, fixed_launch_contract.runtime_dependency
    )
    if fixed_launch_contract.ready_identity.get("tokenizer_sha256") != tokenizer_sha256:
        raise ConfigError("child tokenizer ready identity mismatch")
    source_snapshot_python_root = verify_pinned_source_snapshot(
        paths, fixed_launch_contract.source_snapshot
    )
    environment_identity = verify_python_environment(
        fixed_launch_contract.python_environment
    )
    environment_mismatches = [
        key for key, expected in environment_identity.items()
        if fixed_launch_contract.ready_identity.get(key) != expected
    ]
    if environment_mismatches:
        raise ConfigError(
            "child Python environment ready identity mismatch: "
            + ", ".join(environment_mismatches)
        )
    activate_pinned_source_snapshot(source_snapshot_python_root)
    if args.preflight_client:
        result_file = _contained_output(paths, args.result_file, "preflight result file")
        result = run_preflight_client(
            contract,
            launch,
            source_snapshot_python_root=source_snapshot_python_root,
            host=args.host,
            port=args.port,
            result_file=result_file,
            fixed_launch_contract=fixed_launch_contract,
        )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    ready_file = _contained_output(paths, args.ready_file, "server ready file")
    result = serve(
        contract,
        launch,
        source_snapshot_python_root=source_snapshot_python_root,
        host=args.host,
        port=args.port,
        device=args.device,
        ready_file=ready_file,
        validate_only=args.validate_only,
        fixed_launch_contract=fixed_launch_contract,
    )
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
