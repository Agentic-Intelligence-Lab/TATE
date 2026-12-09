"""Extract a per-arm scene descriptor from the first frame of an episode."""
from pathlib import Path

import cv2
import numpy as np

from evaluation.scene_features import target_relative_scene


def region(hsv, rule):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for bounds in rule["hsv"]:
        limits = np.asarray(bounds)
        if (limits.shape != (2, 3) or not np.issubdtype(limits.dtype, np.integer)
                or np.any(limits < 0) or np.any(limits > [179, 255, 255])
                or np.any(limits[0] > limits[1])):
            raise ValueError(f"Invalid OpenCV HSV interval: {bounds}")
        mask |= cv2.inRange(hsv, *limits.astype(np.uint8))
    if "roi" in rule:
        x, y, w, h = rule["roi"]
        if min(x, y) < 0 or min(w, h) < 1 or x+w > mask.shape[1] or y+h > mask.shape[0]:
            raise ValueError("ROI must lie inside the image (pixel xywh)")
        cropped = np.zeros_like(mask)
        cropped[y:y+h, x:x+w] = mask[y:y+h, x:x+w]
        mask = cropped
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError("No foreground; inspect HSV intervals and ROI")
    index = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[index, cv2.CC_STAT_AREA] < rule.get("min_pixels", 1):
        raise ValueError("Largest component is below min_pixels")
    return centers[index], stats[index, :4], labels == index


def measure(video, rules, preview):
    cap = cv2.VideoCapture(str(video))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"Cannot read first RGB frame from {video}")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    try:
        obj, _, obj_mask = region(hsv, rules["object"])
        tgt, box, tgt_mask = region(hsv, rules["target"])
    except ValueError as error:
        raise ValueError(f"{video}: {error}") from error
    overlay = frame.copy()
    overlay[obj_mask] = (0, 255, 0)
    overlay[tgt_mask] = (255, 180, 0)
    overlay = cv2.addWeighted(frame, .5, overlay, .5, 0)
    x, y, w, h = map(int, box)
    cv2.rectangle(overlay, (x, y), (x+w-1, y+h-1), (255, 180, 0), 2)
    for point in (obj, tgt):
        cv2.circle(overlay, tuple(np.rint(point).astype(int)), 4, (255, 255, 255), -1)
    Path(preview).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(preview), overlay):
        raise OSError(f"Cannot write {preview}")
    return target_relative_scene(obj, tgt, box).tolist()
