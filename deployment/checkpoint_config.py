"""Resolve the state-token contract without changing legacy checkpoints."""
from __future__ import annotations

import json
from pathlib import Path


STATE_INPUT_MODES = ("auto", "on", "off")


def config_fingerprint(root: Path) -> tuple:
    return tuple((name, p.stat().st_size, p.stat().st_mtime_ns)
                 for name in ("inference_config.json", "policy_input_config.json", "metadata.pt")
                 if (p := root / name).is_file())


def read_model_config(root: Path) -> tuple[dict, str]:
    # Portable sidecar for weights copied out of the complete training snapshot.
    sidecar = root / "inference_config.json"
    if sidecar.is_file():
        value = json.loads(sidecar.read_text())
        source = str(sidecar)
    elif (root / "policy_input_config.json").is_file():
        from training.arx_eef_checkpoint_config import checkpoint_state_input
        path = root / "policy_input_config.json"
        value = {"pi05": json.loads(path.read_text()).get("model") == "pi05",
                 "discrete_state_input": checkpoint_state_input(root)}
        source = str(path)
    elif (root / "metadata.pt").is_file():
        import torch

        value = torch.load(root / "metadata.pt", map_location="cpu", weights_only=False)["config"]["model"]
        source = str(root / "metadata.pt")
    else:
        return {}, "legacy default (no saved model configuration)"
    if not isinstance(value, dict):
        raise ValueError(f"invalid checkpoint model configuration: {source}")
    if value.get("pi05", True) is not True:
        raise ValueError("this deployment requires a Pi0.5 checkpoint")
    if type(value.get("discrete_state_input")) is not bool:
        raise ValueError(f"discrete_state_input must be boolean in {source}")
    length = value.get("max_token_len")
    if length is not None and (type(length) is not int or length < 1):
        raise ValueError(f"max_token_len must be a positive integer in {source}")
    return value, source


def resolve_state_input(root: Path, mode: str = "auto") -> dict:
    if mode not in STATE_INPUT_MODES:
        raise ValueError("state input mode must be auto, on or off")
    saved, source = read_model_config(root)
    enabled = saved.get("discrete_state_input", False)
    if mode != "auto":
        requested = mode == "on"
        if saved and requested != enabled:
            raise ValueError("selected state input conflicts with saved checkpoint configuration; use auto")
        enabled = requested
        if not saved:
            source = f"explicit {mode} selection"
    return {"discrete_state_input": enabled, "source": source,
            "max_token_len": saved.get("max_token_len")}
