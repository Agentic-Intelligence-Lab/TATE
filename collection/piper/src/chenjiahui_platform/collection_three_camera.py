"""Three-camera adapter for the pinned, read-only RISE collection launcher.

Reuse its encoder, passive collector, CAN preflight and review implementation.
Render only the camera selection and script location; never edit the dependency.
The exact upstream digest and single-occurrence replacements fail closed on drift.
"""
from __future__ import annotations

import hashlib
import shlex
from pathlib import Path

from .errors import ConfigError

UPSTREAM_SHA256 = "a77c013d510fda1ab3802cc9c7f6b85c1f69db6fa357495e606baa0b428835b7"
CORE_ROLES = ("head", "left_wrist", "right_wrist")


def render_launcher(source: str, script_dir: Path) -> str:
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != UPSTREAM_SHA256:
        raise ConfigError("Three-camera launcher dependency changed; review it before use")

    def replace_once(old: str, new: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise ConfigError("Three-camera launcher template no longer matches: " + old)
        source = source.replace(old, new, 1)

    replace_once(
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'SCRIPT_DIR=' + shlex.quote(str(script_dir)),
    )
    replace_once('validate_serial "AUX_CAMERA_SERIAL" "${AUX_CAMERA_SERIAL}"\n', '')
    replace_once('validate_rotation "AUX_CAMERA_ROTATION" "${AUX_CAMERA_ROTATION}"\n', '')
    replace_once('    "${RIGHT_WRIST_CAMERA_SERIAL}" \\\n    "${AUX_CAMERA_SERIAL}"; do',
                 '    "${RIGHT_WRIST_CAMERA_SERIAL}"; do')
    replace_once('    os.environ["AUX_CAMERA_KEY"]: make_camera("AUX_CAMERA_SERIAL", "AUX_CAMERA_ROTATION"),\n', '')
    replace_once('echo "${AUX_CAMERA_KEY}=${AUX_CAMERA_SERIAL} rotation=${AUX_CAMERA_ROTATION}"\n', '')
    replace_once('echo "camera_keys=head,left_wrist,right_wrist,${AUX_CAMERA_KEY}"',
                 'echo "camera_keys=head,left_wrist,right_wrist"')
    source = source.replace("4-camera", "3-camera").replace("4 Cameras", "3 Cameras")
    return source
