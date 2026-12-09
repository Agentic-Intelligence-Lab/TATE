#!/usr/bin/env bash
# Install the TATE processing stack and, optionally, the policy-training stack.
set -euo pipefail
cd "$(dirname "$0")"
install_wilor() {
python -c 'import sys; assert sys.version_info[:2] == (3, 11) and sys.prefix != sys.base_prefix, "Activate a dedicated Python 3.11 venv"'
python -m pip install setuptools wheel numpy==2.4.6 scipy==1.17.1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-build-isolation chumpy==0.70
# MANO pickles import chumpy. Adapt its two legacy imports for Python 3.11 and NumPy.
python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path

root = Path(distribution("chumpy").locate_file("chumpy"))
for filename, old, new in (
    ("ch.py", "inspect.getargspec", "inspect.getfullargspec"),
    ("__init__.py", "from numpy import bool, int, float, complex, object, unicode, str, nan, inf",
     "from numpy import nan, inf"),
):
    path = root / filename
    text = path.read_text()
    if old in text:
        path.write_text(text.replace(old, new))
import chumpy
PY
python -m pip install smplx==0.1.28 timm==1.0.29 einops==0.8.2 ultralytics==8.4.153 \
  opencv-python==5.0.0.93 huggingface_hub==0.36.2 transformers==4.53.2 scikit-image==0.26.0 roma==1.6.1 \
  projectaria-tools==1.7.1 python-box==7.4.1 ImageIO==2.37.4 PyYAML==6.0.3 tqdm==4.70.1 matplotlib==3.11.2
python -m pip install --no-deps 'git+https://github.com/warmshao/WiLoR-mini.git@ebec42f94c389070cdd7dda6fd1bf0b4a659c960'
python -m preprocess.reconstruct_wilor --help
}

mode=${1:-all}
# Backward-compatible entry from scripts/install_wilor.sh for an active venv.
if [[ "$mode" == existing-wilor ]]; then
  install_wilor
  exit 0
fi
case "$mode" in all|processing|training) ;; *) echo "Usage: bash setup_environment.sh [all|processing|training]" >&2; exit 2;; esac
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo 'Requires Linux x86_64' >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo 'Install FFmpeg with its shared libraries first' >&2; exit 1; }
if [[ "$mode" != training ]]; then
  python3.11 -m venv .venv
  .venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements-linux-py311.lock
  python3.11 -m venv .venv-wilor
  (source .venv-wilor/bin/activate && install_wilor)
fi
if [[ "$mode" != processing ]]; then
  command -v uv >/dev/null || { echo 'Install uv for OpenPI training' >&2; exit 1; }
  pin=215abfb217dbac7d5f1273282331b9b1866c0479
  export GIT_LFS_SKIP_SMUDGE=1
  if [[ ! -d thirdparty/openpi ]]; then
    git clone --no-checkout https://github.com/Physical-Intelligence/openpi.git thirdparty/openpi
    git -C thirdparty/openpi checkout --detach "$pin"
  fi
  cd thirdparty/openpi
  [[ "$(git rev-parse HEAD)" == "$pin" ]] || { echo "Expected OpenPI commit $pin in $PWD" >&2; exit 1; }
  git submodule update --init --recursive
  uv sync --frozen --python 3.11
  uv pip install --python .venv/bin/python torchcodec==0.5.0
  site=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  cp -R src/openpi/models_pytorch/transformers_replace/. "$site/transformers/"
  .venv/bin/python -c 'from torchcodec.decoders import VideoDecoder'
fi
