import unittest

import numpy as np

from evaluation.scene_features import target_relative_scene
from preprocess.task_scene import region


class TaskSceneTest(unittest.TestCase):
    def test_largest_component_inside_roi_and_wrapped_hue(self):
        hsv = np.zeros((60, 80, 3), np.uint8)
        hsv[0:20, :20] = [1, 200, 200]  # larger distractor outside workspace
        hsv[30:40, 20:25] = [1, 200, 200]
        hsv[30:40, 25:30] = [178, 200, 200]
        hsv[40:50, 40:60] = [110, 200, 200]
        obj, _, _ = region(hsv, dict(hsv=[[[0, 100, 50], [10, 255, 255]],
                                           [[170, 100, 50], [179, 255, 255]]],
                                     roi=[0, 20, 80, 40]))
        tgt, box, _ = region(hsv, dict(hsv=[[[95, 100, 50], [130, 255, 255]]]))
        np.testing.assert_allclose(target_relative_scene(obj, tgt, box), [-1.25, -1])

    def test_missing_landmark(self):
        with self.assertRaisesRegex(ValueError, "No foreground"):
            region(np.zeros((12, 12, 3), np.uint8),
                   dict(hsv=[[[100, 90, 60], [125, 255, 255]]]))
