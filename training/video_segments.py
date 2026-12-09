"""Exact-frame video clips used when packaging training episodes."""

import os
import subprocess
from pathlib import Path

import cv2


def video_frame_count(path: str | Path) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    capture.release()
    return count


def materialize_video_segment(
    source: str | Path,
    destination: str | Path,
    *,
    start_frame: int,
    frame_count: int,
) -> Path:
    """Encode an exact frame interval, atomically, and reuse a valid cached clip."""

    source = Path(source)
    destination = Path(destination)
    if start_frame < 0 or frame_count <= 0:
        raise ValueError(
            f"invalid video segment start/count: {start_frame}/{frame_count}"
        )
    if destination.is_file():
        try:
            if video_frame_count(destination) == frame_count:
                return destination
        except RuntimeError:
            pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vf",
        f"trim=start_frame={start_frame}:end_frame={start_frame + frame_count},setpts=PTS-STARTPTS",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        subprocess.run(command, check=True)
        actual = video_frame_count(temporary)
        if actual != frame_count:
            raise RuntimeError(
                f"trimmed video has {actual} frames, expected {frame_count}: {source}"
            )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination
