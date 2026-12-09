"""Continuous HEAD publishing and per-evaluation video recording, off the control loop."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np


class HeadPublisher:
    def __init__(self, rig, directory):
        self.rig, self.directory = rig, Path(directory)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name="head-preview-30fps")

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.thread.start()

    def stop(self):
        self.done.set()
        self.thread.join(timeout=3)

    def run(self):
        stamp = None
        while not self.done.is_set():
            try:
                frame = self.rig.frame("head")
                if frame is not None and isinstance(frame.bgr, np.ndarray) and frame.received_ns != stamp:
                    ok, jpg = cv2.imencode(".jpg", frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        temporary = self.directory / f".head.capture.{os.getpid()}.tmp"
                        temporary.write_bytes(jpg.tobytes())
                        os.replace(temporary, self.directory / "head.capture.jpg")
                        stamp = frame.received_ns
            except Exception:
                # Preview/recording failures must not alter robot control.
                pass
            self.done.wait(1 / 30)


class EvaluationVideo:
    def __init__(self, frame_source, root=None, fps=30):
        self.frame_source = frame_source
        self.root = Path(root or os.environ.get("TATE_EVAL_ROOT", "/home/qijun/TATE_eval"))
        self.fps = fps
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.info = {"recording": False, "path": None, "error": None}

    def snapshot(self):
        with self.lock:
            return dict(self.info)

    def start(self, checkpoint):
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError("an evaluation video is already recording")
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        directory = self.root / now.strftime("%Y-%m-%d") / Path(checkpoint).name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (now.strftime("%H%M%S_%f") + "_" + uuid.uuid4().hex[:8] + "_head.mp4")
        partial = path.with_suffix(".partial.mp4")
        writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (640, 480))
        if not writer.isOpened():
            writer.release()
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"cannot open evaluation video: {partial}")
        self.done = threading.Event()
        with self.lock:
            self.info = {"recording": True, "path": str(path), "error": None,
                         "checkpoint": str(checkpoint), "started_at": now.isoformat(),
                         "frames": 0, "missing_frames": 0, "fps": self.fps}
        self.thread = threading.Thread(target=self.run, args=(writer, partial, path), daemon=True, name="eval-head-video")
        self.thread.start()
        return str(path)

    def stop(self):
        self.done.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                with self.lock:
                    self.info["error"] = "video finalization timed out"
        return self.snapshot()

    def run(self, writer, partial, path):
        started = time.monotonic()
        frames = missing = 0
        error = None
        try:
            while not self.done.is_set():
                source = self.frame_source("head")
                image = None
                if source is not None and 0 <= time.time_ns() - source[1] <= 500_000_000:
                    image = cv2.imdecode(np.frombuffer(source[0], dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    missing += 1
                    image = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(image, "HEAD unavailable", (24, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                elif image.shape[:2] != (480, 640):
                    image = cv2.resize(image, (640, 480))
                writer.write(image)
                frames += 1
                with self.lock:
                    self.info.update(frames=frames, missing_frames=missing)
                self.done.wait(max(0, started + frames / self.fps - time.monotonic()))
        except Exception as exc:
            error = str(exc)
        finally:
            writer.release()
            try:
                if frames:
                    os.replace(partial, path)
                else:
                    partial.unlink(missing_ok=True)
                    error = error or "no video frames recorded"
                with self.lock:
                    self.info.update(recording=False, error=error, frames=frames,
                                     missing_frames=missing, duration_s=time.monotonic() - started,
                                     ended_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
                    metadata = dict(self.info)
                path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
            except Exception as exc:
                with self.lock:
                    self.info.update(recording=False, error=str(exc))
