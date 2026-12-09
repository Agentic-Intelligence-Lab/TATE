#!/usr/bin/env bash
# Pi0.5 full finetuning with proprioceptive state tokens. No embedded API keys.
set -euo pipefail

export TATE_ROOT=${TATE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
export OPENPI_ROOT=${OPENPI_ROOT:-$TATE_ROOT/thirdparty/openpi}
export PY=${PY:-$OPENPI_ROOT/.venv/bin/python}
export TATE_OPENPI_ROOT="$OPENPI_ROOT"
export DATASET=${DATASET:-cola_1103_e0r20}
export DATASET_ROOT=${DATASET_ROOT:-$TATE_ROOT/outputs/lerobot/local/$DATASET}
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-$(dirname "$(dirname "$DATASET_ROOT")")}
export ASSETS=${ASSETS:-$TATE_ROOT/outputs/openpi_assets/1103}
export CHECKPOINTS=${CHECKPOINTS:-$TATE_ROOT/outputs/openpi_checkpoints/1103}
export WEIGHTS=${WEIGHTS:?Set WEIGHTS to the PyTorch pi05_base directory}

PER_GPU_BS=${PER_GPU_BS:-32}
NUM_EPOCHS=${NUM_EPOCHS:-10}
EXP_NAME=${EXP_NAME:-${DATASET}_state_ep${NUM_EPOCHS}}
export WANDB_PROJECT=${WANDB_PROJECT:-lifego}
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=${WANDB_DIR:-$TATE_ROOT/wandb}

cd "$TATE_ROOT"
command -v ffmpeg >/dev/null || { echo 'ERROR: install ffmpeg before training'; exit 1; }
"$PY" -c 'import importlib, importlib.util; importlib.import_module("torchcodec.decoders" if importlib.util.find_spec("torchcodec") else "av")'
test -f "$DATASET_ROOT/meta/info.json"
test -f "$WEIGHTS/model.safetensors"
GPU_COUNT=$("$PY" -c 'import torch; print(torch.cuda.device_count())')
if (( GPU_COUNT < 1 )); then
  echo 'ERROR: no CUDA GPU detected'; exit 1
fi
GLOBAL_BS=$((GPU_COUNT * PER_GPU_BS))
mkdir -p "$ASSETS" "$CHECKPOINTS" "$WANDB_DIR"
echo "dataset=$DATASET experiment=$EXP_NAME GPUs=$GPU_COUNT per_gpu_bs=$PER_GPU_BS global_bs=$GLOBAL_BS epochs=$NUM_EPOCHS discrete_state_input=True"

# State tokens do not change the physical state/action statistics.
if [[ ! -f "$ASSETS/arx_eef/local/$DATASET/norm_stats.json" ]]; then
  CUDA_VISIBLE_DEVICES='' "$PY" training/compute_arx_eef_norm_stats.py \
    --repo-id "local/$DATASET" --dataset-root "$DATASET_ROOT" \
    --assets-base-dir "$ASSETS" --model pi05 --full-finetune \
    --batch-size 8 --num-workers 2
fi

"$OPENPI_ROOT/.venv/bin/torchrun" --standalone --nnodes=1 --nproc_per_node="$GPU_COUNT" \
  training/train_arx_eef_pytorch.py \
  --repo-id "local/$DATASET" --dataset-root "$DATASET_ROOT" \
  --model pi05 --discrete-state-input \
  --pytorch-weight-path "$WEIGHTS" --assets-base-dir "$ASSETS" \
  --checkpoint-base-dir "$CHECKPOINTS" --batch-size "$GLOBAL_BS" \
  --num-workers 4 --epochs "$NUM_EPOCHS" --log-interval 10 \
  --exp-name "$EXP_NAME" --wandb
