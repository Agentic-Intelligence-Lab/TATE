# 配置环境与模型权重

[English](setup.md) · [简体中文](setup-zh.md) · [TATE](../../README-zh.md)

在配有 CUDA GPU 的 Linux x86_64 主机上，准备好 Python 3.11、Git 和带共享库的 FFmpeg。训练还需要 uv。在仓库根目录执行以下命令。

```bash
bash setup_environment.sh processing
source .venv/bin/activate
```

默认任务使用文本检测。下载检测器权重时使用 WiLoR 环境。手工框和 HSV 模式可跳过这一步。

```bash
.venv-wilor/bin/huggingface-cli download IDEA-Research/grounding-dino-tiny \
  --revision a2bb814dd30d776dcf7e30523b00659f4f141c71 \
  --include '*.json' '*.txt' '*.safetensors' --local-dir models/grounding-dino-tiny
```

`processing` 创建核心环境 `.venv` 和手部重建环境 `.venv-wilor`。常规命令使用核心环境，任务脚本自动调用 WiLoR。复用已有 WiLoR 环境时，文本检测需要 `transformers==4.53.2`。训练主机运行 `bash setup_environment.sh training` 安装 OpenPI。省略参数可一次安装两套工具。

将 WiLoR-mini 和 MANO 所需的 `detector.pt`、`wilor_final.ckpt`、`MANO_RIGHT.pkl` 和 `mano_mean_params.npz` 放在 `models/wilor_mini/pretrained_models/` 下。训练时，将兼容 OpenPI 的 PyTorch π0.5 权重放在 `models/pi05_base/` 下。

[下一步：准备数据与任务配置](data-zh.md)
