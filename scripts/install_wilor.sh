#!/usr/bin/env bash
# Linux x86_64 / CUDA 12.1, in a dedicated Python 3.11 virtual environment.
set -euo pipefail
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
  opencv-python==5.0.0.93 huggingface_hub==0.36.2 scikit-image==0.26.0 roma==1.6.1 \
  projectaria-tools==1.7.1 python-box==7.4.1 ImageIO==2.37.4 PyYAML==6.0.3 tqdm==4.70.1 matplotlib==3.11.2
python -m pip install --no-deps 'git+https://github.com/warmshao/WiLoR-mini.git@ebec42f94c389070cdd7dda6fd1bf0b4a659c960'
python -m preprocess.reconstruct_wilor --help
