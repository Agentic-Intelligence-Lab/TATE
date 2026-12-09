#!/usr/bin/env python3
"""PyTorch training entry point for ARX dual-arm EEF Pi0/Pi0.5 models."""

# OpenPI and this repository are added to sys.path before project imports.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_openpi_root() -> Path:
    """Find OpenPI when training code and its virtualenv live in different trees."""
    candidates = []
    configured = os.environ.get("TATE_OPENPI_ROOT")
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend((REPO_ROOT / "thirdparty" / "openpi", Path.cwd()))
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "scripts" / "train_pytorch.py").is_file() and (candidate / "src" / "openpi").is_dir():
            return candidate
    looked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not find an OpenPI checkout containing scripts/train_pytorch.py. "
        f"Looked in: {looked}. Set TATE_OPENPI_ROOT explicitly."
    )


OPENPI_ROOT = _resolve_openpi_root()
for path in (REPO_ROOT, OPENPI_ROOT, OPENPI_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from training.arx_eef_config import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_REPO_ID,
    DEFAULT_TRAIN_EPOCHS,
    build_config,
    dataset_home_from_root,
    train_steps_for_dataset,
)
from training.arx_eef_policy import ACTION_DIM
from training.arx_eef_checkpoint_config import checkpoint_state_input, install_checkpoint_input_config


DEFAULT_PI05_WEIGHT_PATH = str(REPO_ROOT / "models" / "pi05_base")


def dataset_action_mask(dataset_root: str | Path) -> list[bool]:
    """Read the dataset-level 16-D loss mask written by our cotrain exporter."""
    info_path = Path(dataset_root).expanduser() / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    mask = (info.get("tate_eef") or info.get("arx_eef") or {}).get("default_action_mask")
    if mask is None:
        return [True] * ACTION_DIM
    if not isinstance(mask, list) or len(mask) != ACTION_DIM:
        raise ValueError(f"invalid arx_eef.default_action_mask in {info_path}")
    if not any(mask):
        raise ValueError(f"action mask in {info_path} masks every action dimension")
    return [bool(value) for value in mask]


def _patch_pytorch_action_loss(loss_action_dim: int, action_mask: list[bool]) -> None:
    if loss_action_dim <= 0:
        raise ValueError("loss action dimension must be positive")

    from openpi.models_pytorch import pi0_pytorch

    original_forward = pi0_pytorch.PI0Pytorch.forward
    if getattr(original_forward, "_arx_eef_loss_patched", False):
        return

    def forward_with_masked_loss(self, observation, actions, noise=None, time=None):
        losses = original_forward(self, observation, actions, noise=noise, time=time)
        if losses.shape[-1] < loss_action_dim:
            raise ValueError(f"model returned only {losses.shape[-1]} action losses")
        losses = losses[..., :loss_action_dim]
        import torch
        active = torch.as_tensor(action_mask[:loss_action_dim], dtype=losses.dtype, device=losses.device)
        active_count = active.sum()
        if active_count <= 0:
            raise ValueError("action mask has no active dimensions")
        # OpenPI's outer loop calls mean().  Rescale so it remains the mean
        # over active dimensions rather than being diluted by masked entries.
        return losses * active * (loss_action_dim / active_count)

    forward_with_masked_loss._arx_eef_loss_patched = True
    pi0_pytorch.PI0Pytorch.forward = forward_with_masked_loss


def _load_openpi_pytorch_trainer():
    """Load OpenPI's training loop by absolute path.

    ``scripts`` is a generic top-level module name.  Loading it this way avoids
    collisions with a repository-local namespace package when TATE and OpenPI
    are intentionally checked out in different directories.
    """
    module_path = OPENPI_ROOT / "scripts" / "train_pytorch.py"
    spec = importlib.util.spec_from_file_location("_tate_openpi_train_pytorch", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load OpenPI PyTorch trainer from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--assets-base-dir", default=None)
    parser.add_argument("--checkpoint-base-dir", default=None)
    parser.add_argument("--exp-name", default="arx_eef_pi05_pytorch")
    parser.add_argument("--model", choices=["pi0", "pi05"], default="pi05")
    parser.add_argument("--discrete-state-input", action=argparse.BooleanOptionalAction, default=False,
                        help="Pi0.5: tokenize normalized robot state into the prompt (default: disabled).")
    parser.add_argument("--pytorch-weight-path", default=DEFAULT_PI05_WEIGHT_PATH)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--real-sampling-ratio", type=float, default=None,
                        help="Expected real-frame fraction in [0,1]; omitted keeps original sampling.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reshuffle-each-pass", action=argparse.BooleanOptionalAction, default=False,
                        help="Use seeded non-replacement shuffling on every internal loader pass, including DDP.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_TRAIN_EPOCHS,
        help=(
            "Dataset passes used to derive --num-train-steps when that option is omitted "
            f"(default: {DEFAULT_TRAIN_EPOCHS})."
        ),
    )
    parser.add_argument(
        "--num-train-steps",
        type=int,
        default=None,
        help="Explicit optimizer-step count; overrides --epochs.",
    )
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--state-dropout-probability",
        type=float,
        default=0.0,
        help=(
            "Training-only probability of replacing the full normalized 16-D "
            "robot state with zeros; inference always receives the true state."
        ),
    )
    parser.add_argument("--loss-action-dim", type=int, default=ACTION_DIM)
    parser.add_argument(
        "--action-mask",
        nargs=ACTION_DIM,
        type=int,
        default=None,
        metavar="MASK",
        help="Optional 16-value 0/1 loss-mask override; defaults to dataset metadata.",
    )
    args = parser.parse_args()

    if args.real_sampling_ratio is not None and not 0 <= args.real_sampling_ratio <= 1:
        raise ValueError("--real-sampling-ratio must be in [0, 1]")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.num_train_steps is not None and args.num_train_steps <= 0:
        raise ValueError("--num-train-steps must be positive")
    if not 0.0 <= args.state_dropout_probability <= 1.0:
        raise ValueError("--state-dropout-probability must be in [0, 1]")
    if args.loss_action_dim > ACTION_DIM:
        raise ValueError(f"--loss-action-dim cannot exceed ARX EEF action dimension {ACTION_DIM}")
    if args.loss_action_dim > 32:
        raise ValueError("--loss-action-dim cannot exceed the model action dimension 32")
    if args.action_mask is not None and any(value not in (0, 1) for value in args.action_mask):
        raise ValueError("--action-mask values must be 0 or 1")

    weight_path = Path(args.pytorch_weight_path).expanduser()
    if not (weight_path / "model.safetensors").is_file():
        raise FileNotFoundError(f"missing model.safetensors under {weight_path}")
    num_train_steps = args.num_train_steps
    if num_train_steps is None:
        num_train_steps = train_steps_for_dataset(
            args.dataset_root,
            args.batch_size,
            epochs=args.epochs,
        )

    os.environ["HF_LEROBOT_HOME"] = str(dataset_home_from_root(args.dataset_root, args.repo_id))
    config = build_config(
        repo_id=args.repo_id,
        exp_name=args.exp_name,
        model=args.model,
        low_mem=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_train_steps=num_train_steps,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        assets_base_dir=args.assets_base_dir,
        checkpoint_base_dir=args.checkpoint_base_dir,
        pytorch_weight_path=str(weight_path),
        wandb_enabled=args.wandb,
        overwrite=args.overwrite,
        resume=args.resume,
        state_dropout_probability=args.state_dropout_probability,
        discrete_state_input=args.discrete_state_input,
    )

    config = dataclasses.replace(config, seed=args.seed)
    if args.resume and args.model == "pi05" and config.checkpoint_dir.is_dir():
        saved_steps = [p for p in config.checkpoint_dir.iterdir() if p.is_dir() and p.name.isdigit()]
        if saved_steps:
            checkpoint_state_input(max(saved_steps, key=lambda p: int(p.name)), args.discrete_state_input)
    openpi_train_pytorch = _load_openpi_pytorch_trainer()
    install_checkpoint_input_config(openpi_train_pytorch)

    openpi_train_pytorch.init_logging()
    action_mask = [bool(value) for value in args.action_mask] if args.action_mask is not None else dataset_action_mask(args.dataset_root)
    if args.loss_action_dim != ACTION_DIM and not all(action_mask[args.loss_action_dim:]):
        raise ValueError("--loss-action-dim cannot hide masked dimensions; use the 16-D default")
    print(f"ARX EEF action loss mask: {[int(value) for value in action_mask]}")
    print(f"ARX EEF training state dropout probability: {args.state_dropout_probability:.3f}")
    print(f"ARX Pi0.5 discrete state input: {args.discrete_state_input}")
    if args.real_sampling_ratio is not None:
        from training.domain_sampling import install_domain_sampling

        install_domain_sampling(args.real_sampling_ratio, seed=args.seed)
        print(f"ARX sampling: real={args.real_sampling_ratio:.6f}, "
              f"ego={1 - args.real_sampling_ratio:.6f}, seed={args.seed}, "
              f"steps={num_train_steps} (with replacement)")
    elif args.reshuffle_each_pass:
        from training.epoch_sampling import install_epoch_sampling

        install_epoch_sampling(seed=args.seed)
        print(f"ARX sampling: reshuffle_each_pass=True, seed={args.seed}, replacement=False")
    _patch_pytorch_action_loss(args.loss_action_dim, action_mask)
    openpi_train_pytorch.train_loop(config)


if __name__ == "__main__":
    main()
