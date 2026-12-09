"""Numerical and counterexample tests for distribution evaluation."""
import unittest
import numpy as np
from evaluation.distribution import (
    mixture_rbf, mmd2_from_grams, kernel_triplets, bootstrap_scores,
    balanced_reference, arm_features, scene_scaler, scale_scenes,
)


class DistributionMMDTests(unittest.TestCase):
    def test_against_scalar_rbf_and_unequal_sample_sizes(self):
        x = np.array([[0., 1.], [2., 3.]])
        y = np.array([[1., 2.], [4., 3.], [6., 7.]])
        def scalar(a, b):
            return sum(np.exp(-np.sum((a-b)**2)/(2*s*s)) for s in [.5, 1, 2])/3
        xx = mixture_rbf(x, x); yy = mixture_rbf(y, y); xy = mixture_rbf(x, y)
        expected = sum(scalar(a,b) for a in x for b in x)/4 + sum(scalar(a,b) for a in y for b in y)/9 - 2*sum(scalar(a,b) for a in x for b in y)/6
        self.assertAlmostEqual(mmd2_from_grams(xx, yy, xy), expected, places=14)
        self.assertAlmostEqual(mmd2_from_grams(xx, xx, xx), 0.)
        self.assertAlmostEqual(mmd2_from_grams(yy, xx, xy.T), expected)
        self.assertAlmostEqual(mmd2_from_grams(xx[::-1, ::-1], yy, xy[::-1]), expected)

    def test_joint_detects_wrong_scene_assignment_with_identical_marginals(self):
        v = np.linspace(-2, 2, 100)[:, None]
        source = dict(scene=v, pose=v, action=v)
        target = dict(scene=v, pose=-v, action=-v)
        grams = kernel_triplets(source, target)
        self.assertLess(mmd2_from_grams(*grams['action']), 1e-12)
        self.assertLess(mmd2_from_grams(*grams['scene']), 1e-12)
        self.assertGreater(mmd2_from_grams(*grams['joint']), .05)
        self.assertGreaterEqual(np.linalg.eigvalsh(grams['joint'][0]).min(), -1e-10)

    def test_distribution_detects_mean_collapse(self):
        x = np.r_[np.full((40,1), -2.), np.full((40,1), 2.)]
        y = np.zeros_like(x)
        self.assertEqual(float(x.mean()), float(y.mean()))
        self.assertGreater(mmd2_from_grams(mixture_rbf(x,x), mixture_rbf(y,y), mixture_rbf(x,y)), .1)

    def test_paired_resampling_preserves_identical_sets(self):
        x = np.arange(20)[:, None]/10
        k = mixture_rbf(x, x)
        self.assertLess(np.max(np.abs(bootstrap_scores((k,k,k), True, repeats=50))), 1e-12)
        stats = balanced_reference((k,k,k), repeats=20)
        self.assertEqual(stats['n_per_set'], 10)
        self.assertGreater(stats['real_real']['mean'], 0)

    def test_timing_not_erased_by_phase_sampling(self):
        p = np.zeros((2,81,3)); r = np.tile(np.eye(3), (2,81,1,1))
        grip = np.ones((2,51)); duration = np.array([[1.,1.,1.,1.], [2.,2.,2.,2.]])
        features = arm_features(p,r,duration,grip)
        np.testing.assert_array_equal(features['pose'][0],features['pose'][1])
        self.assertGreater(np.linalg.norm(features['action'][0]-features['action'][1]), 0)

    def test_constant_scene_and_bad_inputs(self):
        x = np.ones((20,2)); scaler = scene_scaler(x)
        self.assertTrue(np.isfinite(scale_scenes(x,scaler)).all())
        with self.assertRaises(ValueError): mixture_rbf(x,x,[0])
        with self.assertRaises(ValueError): mixture_rbf(x,[[np.nan, 0.]])
        with self.assertRaises(ValueError): mmd2_from_grams(np.eye(2),np.eye(3),np.ones((2,2)))


if __name__ == '__main__':
    unittest.main()
