from __future__ import annotations

"""Contract-bound bootstrap for the existing RISE three-camera Piper client.

Importing this module is deliberately standard-library only.  The external RISE
client (and, consequently, NumPy and its deployment helpers) is loaded only from
``main`` after the expected server contract has been validated.  ``--static-check``
parses the RISE source with :mod:`ast` and never imports or executes it.
"""

import argparse
import ast
import copy
import contextlib
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import sys
from .hard_sft_contract import experiment, perception_for, strategy_for, rtc_prefix_for
from types import ModuleType
from typing import Any, Mapping, Sequence


MAX_CONTRACT_BYTES = 1024 * 1024
MAX_RISE_SOURCE_BYTES = 4 * 1024 * 1024
DEFAULT_RISE_CLIENT = Path(
    "/home/ps/Documents/RISE/deploy/pi05base_piper_3cam/examples/piper/"
    "pi05_3cam_real_robot_client.py"
)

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

_FIXED_SERVER_VALUES: dict[str, Any] = {
    "schema_version": 1,
    "status": "ready",
    "project_id": "logistics",
    "model_family": "pi05_base",
    "base_config_name": "piper_backpack_towel_v1_sft",
    "prompt_policy": "forced_canonical",
    "camera_roles": list(CAMERA_ROLES),
    "camera_order": list(CAMERA_ROLES),
    "camera_repack": CAMERA_REPACK,
    "physical_state_dim": 14,
    "physical_action_dim": 14,
    "model_action_dim": 32,
    "action_horizon": 50,
    "model_action_horizon": 50,
    "action_type": "absolute",
    "control_type": "joint",
    "continuous_state_input": True,
    "control_hz": 30,
    "inference_hz": 3,
    "loader_family": "openpi_pytorch",
    "merge_strategy": "legacy",
    "preflight_passed": True,
    "transport": "openpi_msgpack_websocket",
}

_NONEMPTY_STRING_KEYS = (
    "model_id",
    "asset_id",
    "asset_identity",
    "norm_asset_id",
    "training_config_name",
    "canonical_prompt",
)

_DIGEST_KEYS = (
    "asset_manifest_sha256",
    "model_sha256",
    "metadata_sha256",
    "norm_sha256",
    "training_config_sha256",
    "contract_sha256",
    "selection_contract_sha256",
    "runtime_implementation_sha256",
    "strategy_implementation_sha256",
    "source_snapshot_sha256",
    "bundle_manifest_sha256",
    "tokenizer_sha256",
    "runtime_dependency_sha256",
    "python_distribution_map_sha256",
    "transformers_destination_sha256",
)

_RISE_REQUIRED_SYMBOLS = {
    "main",
    "validate_server_contract",
    "MockPolicyClient",
    "DEFAULT_PROMPT",
    "EXPECTED_CONFIG_NAME",
    "EXPECTED_ASSET_ID",
    "SUPPORTED_CHECKPOINT_STEPS",
    "ACTION_DIM",
    "ACTION_CHUNK_SIZE",
    "TRAINING_FPS",
    "PROVEN_CONTROL_HZ",
    "OFFICIAL_INFERENCE_HZ",
    "EXECUTE_CONFIRM_TOKEN",
}


class RiseLogisticsContractError(RuntimeError):
    """The expected or live policy-server identity is not exact."""


def _canonical_digest(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _regular_absolute_file(
    value: Path | str,
    *,
    label: str,
    max_bytes: int,
) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise RiseLogisticsContractError(f"{label} must be an absolute path")
    try:
        info = path.lstat()
    except OSError as exc:
        raise RiseLogisticsContractError(f"{label} is unavailable: {path}") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RiseLogisticsContractError(
            f"{label} must be a non-symlink regular file: {path}"
        )
    if info.st_size <= 0 or info.st_size > max_bytes:
        raise RiseLogisticsContractError(
            f"{label} size must be 1..{max_bytes} bytes, got {info.st_size}"
        )
    return path.resolve(strict=True)


def _is_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_expected_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and detach one exact Logistics server-metadata document."""

    if not isinstance(value, Mapping):
        raise RiseLogisticsContractError("expected contract must be a JSON object")
    try:
        contract = json.loads(
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise RiseLogisticsContractError(
            "expected contract must contain finite JSON values"
        ) from exc
    if not isinstance(contract, dict):
        raise RiseLogisticsContractError("expected contract must be a JSON object")

    missing = sorted(
        (set(_FIXED_SERVER_VALUES) | set(_NONEMPTY_STRING_KEYS) | set(_DIGEST_KEYS))
        - set(contract)
    )
    if missing:
        raise RiseLogisticsContractError(
            "expected contract is missing required server metadata: "
            + ", ".join(missing)
        )

    fixed_values = dict(_FIXED_SERVER_VALUES)
    variant = experiment(contract.get('model_id'))
    if variant:
        scheme, horizon, name = variant
        fixed_values.update(action_horizon=horizon, model_action_horizon=horizon,
            merge_strategy=strategy_for(contract.get("model_id")),
            continuous_state_input=False,
            prompt_policy='causal_shipping_label_stage' if scheme in ('stage_prompt', 'soft_c0003_stage15_bidir_h20', 'soft_c0003_499_stage15_bidir_h20') else 'forced_canonical')
        if (contract.get('experiment_scheme') != scheme or contract.get('training_config_name') != name
                or contract.get('perception') != perception_for(scheme)
                or contract.get('discrete_state_input') is not True
                or contract.get('rtc_prefix') != rtc_prefix_for(scheme)):
            raise RiseLogisticsContractError('c0002 experiment metadata mismatch')
    mismatches = [
        key
        for key, expected in fixed_values.items()
        if contract.get(key) != expected
    ]
    if mismatches:
        raise RiseLogisticsContractError(
            "expected contract has incompatible Logistics values: "
            + ", ".join(mismatches)
        )

    invalid_strings = [
        key
        for key in _NONEMPTY_STRING_KEYS
        if not isinstance(contract.get(key), str) or not contract[key].strip()
    ]
    if invalid_strings:
        raise RiseLogisticsContractError(
            "expected contract requires non-empty strings: "
            + ", ".join(invalid_strings)
        )
    invalid_digests = [key for key in _DIGEST_KEYS if not _is_digest(contract.get(key))]
    if invalid_digests:
        raise RiseLogisticsContractError(
            "expected contract requires lowercase SHA-256 values: "
            + ", ".join(invalid_digests)
        )

    if contract["asset_identity"] != (
        f"{contract['model_id']}/{contract['asset_id']}"
    ):
        raise RiseLogisticsContractError(
            "expected contract asset_identity must equal model_id/asset_id"
        )
    global_step = contract.get("global_step")
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step <= 0:
        raise RiseLogisticsContractError(
            "expected contract global_step must be a positive integer"
        )
    for key in ("runtime_adapter_id", "strategy_adapter_id", "run_id"):
        if not isinstance(contract.get(key), str) or not contract[key].strip():
            raise RiseLogisticsContractError(
                f"expected contract {key} must be a non-empty string"
            )
    if contract.get("front_camera_allowed") not in (None, False):
        raise RiseLogisticsContractError(
            "expected contract must not allow a front camera"
        )
    return contract


def load_expected_contract(path: Path | str) -> dict[str, Any]:
    contract_path = _regular_absolute_file(
        path,
        label="expected contract",
        max_bytes=MAX_CONTRACT_BYTES,
    )
    try:
        raw = contract_path.read_text(encoding="utf-8")
        value = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RiseLogisticsContractError(
            f"expected contract is not valid UTF-8 JSON: {contract_path}"
        ) from exc
    return validate_expected_contract(value)


def _require_arg(args: Any, name: str, expected: Any) -> None:
    if not hasattr(args, name):
        raise RiseLogisticsContractError(
            f"RISE client arguments are missing contract field {name}"
        )
    actual = getattr(args, name)
    if isinstance(expected, float):
        try:
            matches = abs(float(actual) - expected) <= 1e-9
        except (TypeError, ValueError):
            matches = False
    else:
        matches = actual == expected
    if not matches:
        raise RiseLogisticsContractError(
            f"RISE client argument mismatch for {name}: "
            f"expected={expected!r} actual={actual!r}"
        )


def validate_server_metadata(
    metadata: Mapping[str, Any],
    expected_contract: Mapping[str, Any],
    args: Any | None = None,
) -> None:
    """Require every expected JSON field and the exact client-side rates/prompt."""

    expected = validate_expected_contract(expected_contract)
    if not isinstance(metadata, Mapping):
        raise RiseLogisticsContractError("policy server metadata must be an object")
    mismatches = [
        key for key, value in expected.items() if key not in metadata or metadata[key] != value
    ]
    if mismatches:
        raise RiseLogisticsContractError(
            "Logistics policy server metadata mismatch: " + ", ".join(mismatches)
        )
    if metadata.get("front_camera_allowed") not in (None, False):
        raise RiseLogisticsContractError(
            "Logistics policy server unexpectedly allows a front camera"
        )
    if args is None:
        return

    _require_arg(args, "task_prompt", expected["canonical_prompt"])
    _require_arg(args, "expected_checkpoint_step", str(expected["global_step"]))
    _require_arg(args, "actions_per_inference", expected['action_horizon'])
    _require_arg(args, "control_hz", 30.0)
    _require_arg(args, "inference_hz", 3.0)
    _require_arg(args, "camera_fps", 30)


def inspect_rise_client(path: Path | str) -> dict[str, Any]:
    """AST-only compatibility check; no RISE code is imported or executed."""

    source_path = _regular_absolute_file(
        path,
        label="RISE client",
        max_bytes=MAX_RISE_SOURCE_BYTES,
    )
    try:
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(source_path))
    except (OSError, UnicodeError, SyntaxError) as exc:
        raise RiseLogisticsContractError(
            f"RISE client cannot be parsed safely: {source_path}"
        ) from exc

    symbols: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
    missing = sorted(_RISE_REQUIRED_SYMBOLS - symbols)
    if missing:
        raise RiseLogisticsContractError(
            "RISE client is missing required adapter symbols: " + ", ".join(missing)
        )
    return {
        "path": str(source_path),
        "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "required_symbols": sorted(_RISE_REQUIRED_SYMBOLS),
    }


def _load_rise_client(path: Path | str) -> ModuleType:
    source_path = _regular_absolute_file(
        path,
        label="RISE client",
        max_bytes=MAX_RISE_SOURCE_BYTES,
    )
    module_name = "_chenjiahui_external_rise_pi05_3cam_client"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise RiseLogisticsContractError(
            f"cannot construct an import spec for RISE client: {source_path}"
        )
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(module_name)
    sys.modules[module_name] = module
    # The reviewed RISE client intentionally imports its sibling
    # ``rollout_capture.py`` as a top-level module.  Loading by file spec does not
    # provide that directory automatically (especially under ``python -P``), so
    # expose only the exact client directory for the duration of module import.
    client_directory = str(source_path.parent)
    sys.path.insert(0, client_directory)
    try:
        spec.loader.exec_module(module)
    except Exception:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
        raise
    finally:
        if sys.path and sys.path[0] == client_directory:
            sys.path.pop(0)
        else:
            try:
                sys.path.remove(client_directory)
            except ValueError:
                pass
    return module


def _install_logistics_contract(
    rise_client: ModuleType,
    expected_contract: Mapping[str, Any],
) -> None:
    expected = validate_expected_contract(expected_contract)
    missing = sorted(
        name for name in _RISE_REQUIRED_SYMBOLS if not hasattr(rise_client, name)
    )
    if missing:
        raise RiseLogisticsContractError(
            "loaded RISE client is missing required adapter symbols: "
            + ", ".join(missing)
        )

    replacements = {
        "DEFAULT_PROMPT": expected["canonical_prompt"],
        "EXPECTED_CONFIG_NAME": expected["training_config_name"],
        "EXPECTED_ASSET_ID": expected["asset_id"],
        "SUPPORTED_CHECKPOINT_STEPS": (str(expected["global_step"]),),
        "ACTION_DIM": 14,
        "ACTION_CHUNK_SIZE": expected['action_horizon'],
        "TRAINING_FPS": 30,
        "PROVEN_CONTROL_HZ": 30.0,
        "OFFICIAL_INFERENCE_HZ": 3.0,
        "EXECUTE_CONFIRM_TOKEN": "EXECUTE_LOGISTICS_PI05",
    }
    for name, value in replacements.items():
        setattr(rise_client, name, value)

    def logistics_validator(metadata: Mapping[str, Any], args: Any) -> None:
        validate_server_metadata(metadata, expected, args)

    def mock_server_metadata(_self: Any) -> dict[str, Any]:
        return copy.deepcopy(expected)

    rise_client.validate_server_contract = logistics_validator
    rise_client.MockPolicyClient.get_server_metadata = mock_server_metadata


def _parse_bootstrap_args(
    argv: Sequence[str] | None,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Load the existing RISE PI0.5 3-camera client under an exact "
            "Logistics server contract."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--rise-client", type=Path, default=DEFAULT_RISE_CLIENT)
    parser.add_argument("--expected-contract", type=Path, required=True)
    bootstrap, forwarded = parser.parse_known_args(argv)
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    return bootstrap, forwarded


def main(argv: Sequence[str] | None = None) -> int:
    bootstrap, forwarded = _parse_bootstrap_args(argv)
    expected = load_expected_contract(bootstrap.expected_contract)

    if "--static-check" in forwarded:
        source = inspect_rise_client(bootstrap.rise_client)
        print(
            json.dumps(
                {
                    "status": "static_check_passed",
                    "hardware_imported": False,
                    "rise_client": source,
                    "expected_contract_sha256": _canonical_digest(expected),
                    "project_id": expected["project_id"],
                    "asset_identity": expected["asset_identity"],
                    "camera_roles": expected["camera_roles"],
                    "state_shape": [14],
                    "action_shape": [expected['action_horizon'], 14],
                    "control_hz": 30,
                    "inference_hz": 3,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0

    rise_client = _load_rise_client(bootstrap.rise_client)
    _install_logistics_contract(rise_client, expected)
    rise_main = getattr(rise_client, "main", None)
    if not callable(rise_main):
        raise RiseLogisticsContractError("RISE client main is not callable")
    with contextlib.ExitStack() as stack:
        if expected.get('perception'):
            from .hard_sft_perception import install_perception
            stack.enter_context(install_perception(rise_client, expected))
        if expected.get('rtc_prefix'):
            from .rtc_prefix import install_client
            stack.enter_context(install_client(rise_client))
        rise_main(list(forwarded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
