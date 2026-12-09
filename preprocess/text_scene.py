"""Batch text-guided first-frame localization; model weights stay on the local host."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from evaluation.scene_features import target_relative_scene


def describe(frame, boxes, output):
    centers, sizes = [], []
    preview = frame.copy()
    for name, color in (("object", (0, 220, 0)), ("target", (255, 180, 0))):
        xyxy = np.asarray(boxes[name], dtype=float)
        if xyxy.shape != (4,) or not np.isfinite(xyxy).all():
            raise ValueError(f"Invalid {name} box: {xyxy}")
        lo = np.clip(xyxy[:2], 0, [frame.shape[1], frame.shape[0]])
        hi = np.clip(xyxy[2:], 0, [frame.shape[1], frame.shape[0]])
        if np.any(hi <= lo):
            raise ValueError(f"Empty {name} box: {xyxy}")
        center = (lo+hi)/2
        centers.append(center)
        sizes.append(hi-lo)
        cv2.rectangle(preview, tuple(lo.astype(int)), tuple(hi.astype(int)), color, 2)
        cv2.circle(preview, tuple(center.astype(int)), 4, color, -1)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), preview):
        raise OSError(output)
    return target_relative_scene(*centers, [0, 0, *sizes[1]]).tolist()


def make_detector(path, threshold):
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path, local_files_only=True).to(device).eval()

    def detect(img, phrase):
        inputs = processor(images=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
                           text=phrase.strip().lower().rstrip(".") + ".", return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        found = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, target_sizes=[img.shape[:2]])[0]
        if len(found["scores"]) == 0:
            raise ValueError(f"No detection for {phrase!r}; supply an override box")
        return found["boxes"][found["scores"].argmax()].cpu().tolist()
    return detect


def detect_jobs(request):
    detect = None
    results = []
    for job in request["jobs"]:
        cap = cv2.VideoCapture(job["video"])
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError(f"Cannot read {job['video']}")
        boxes = dict(job.get("boxes", {}))
        for key in ("object", "target"):
            if key not in boxes:
                if not request.get("model"):
                    raise ValueError(f"{job['video']}: missing manual box for {key}")
                if detect is None:
                    detect = make_detector(request["model"], request["threshold"])
                try:
                    boxes[key] = detect(frame, job[key])
                except ValueError as error:
                    raise ValueError(f"{job['video']}: {error}") from error
            corners = np.asarray(boxes[key], dtype=float)
            if corners.shape != (4,):
                raise ValueError(f"{job['video']}: expected xyxy for {key}")
            boxes[key] = np.clip(corners, 0, [frame.shape[1], frame.shape[0]] * 2).tolist()
        feature = describe(frame, boxes, Path(job["preview"]))
        results.append(dict(boxes=boxes, centers={key: np.mean(np.reshape(box, (2, 2)), axis=0).tolist()
                                                 for key, box in boxes.items()}, scene=feature))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    args.result.write_text(json.dumps(detect_jobs(json.loads(args.request.read_text())), indent=2))
