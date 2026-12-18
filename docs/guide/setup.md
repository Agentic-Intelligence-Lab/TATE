# Environment and model weights

[English](setup.md) · [简体中文](setup-zh.md) · [TATE](../../README.md)

From the repository root on Linux x86_64 with Python 3.11, Git, FFmpeg with shared libraries and a CUDA-capable GPU, run the following commands. Training also requires uv.

```bash
bash setup_environment.sh processing
source .venv/bin/activate
```

For the default text detector, download its weights with the WiLoR environment. Skip this step for manual boxes or HSV.

```bash
.venv-wilor/bin/huggingface-cli download IDEA-Research/grounding-dino-tiny \
  --revision a2bb814dd30d776dcf7e30523b00659f4f141c71 \
  --include '*.json' '*.txt' '*.safetensors' --local-dir models/grounding-dino-tiny
```

`processing` creates the core environment `.venv` and the reconstruction environment `.venv-wilor`. Run the task CLI in the core environment. It invokes WiLoR automatically. Existing WiLoR installations need `transformers==4.53.2` for text detection. Run `bash setup_environment.sh training` on a training host to install OpenPI. Omit the argument to install both stacks.

Place WiLoR-mini and MANO assets in `models/wilor_mini/pretrained_models/` (detector.pt, wilor_final.ckpt, MANO_RIGHT.pkl and mano_mean_params.npz). Put OpenPI-compatible PyTorch π0.5 weights in `models/pi05_base/` for training.

[Next · Prepare recordings and configure the task](data.md)
