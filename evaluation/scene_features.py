"""Image geometry shared by ego and target-robot distribution evaluation."""
import numpy as np


def target_relative_scene(object_uv, target_uv, target_bbox):
    """Normalize by the target box in THIS episode's image, in BOTH domains.

    target_bbox is [x, y, width, height]. No fixed pixel denominator and no
    box borrowed from another episode or camera is used.
    """
    obj = np.asarray(object_uv, dtype=float)
    target = np.asarray(target_uv, dtype=float)
    box = np.asarray(target_bbox, dtype=float)
    if obj.shape != (2,) or target.shape != (2,) or box.shape != (4,):
        raise ValueError('Expected object/target 2D points and xywh target box')
    if not all(np.isfinite(x).all() for x in (obj, target, box)) or np.any(box[2:] <= 0):
        raise ValueError('Finite landmarks and positive target width/height required')
    return (obj - target) / box[2:]
