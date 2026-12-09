#!/usr/bin/env bash
# Install the TATE processing stack and, optionally, the policy-training stack.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-all}
case "$mode" in all|processing|training) ;; *) echo "Usage: bash setup_environment.sh [all|processing|training]" >&2; exit 2;; esac
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo 'Requires Linux x86_64' >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo 'Install FFmpeg with its shared libraries first' >&2; exit 1; }
if [[ "$mode" != training ]]; then
  python3.11 -m venv .venv
  .venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements-linux-py311.lock
  python3.11 -m venv .venv-wilor
  (source .venv-wilor/bin/activate && bash scripts/install_wilor.sh)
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
