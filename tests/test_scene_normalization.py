import unittest
import numpy as np
from evaluation.scene_features import target_relative_scene


class SceneNormalizationTests(unittest.TestCase):
    def test_camera_translation_and_scale_invariance_for_both_domains(self):
        ego = target_relative_scene([140, 70], [60, 90], [20, 70, 80, 40])
        real = target_relative_scene([310, 160], [150, 200], [70, 160, 160, 80])
        np.testing.assert_array_equal(ego, [1., -.5])
        np.testing.assert_array_equal(real, ego)
        self.assertFalse(np.allclose(ego, (np.array([140,70])-np.array([60,90]))/100))

    def test_width_and_height_are_separate_and_episode_specific(self):
        a = target_relative_scene([20, 40], [0, 0], [0, 0, 10, 80])
        b = target_relative_scene([20, 40], [0, 0], [0, 0, 20, 40])
        np.testing.assert_array_equal(a, [2., .5])
        np.testing.assert_array_equal(b, [1., 1.])

    def test_rejects_invalid_geometry(self):
        for box in [[0,0,0,10], [0,0,10,-1], [0,0,np.nan,10]]:
            with self.assertRaises(ValueError):
                target_relative_scene([1,2], [3,4], box)


if __name__ == '__main__':
    unittest.main()
