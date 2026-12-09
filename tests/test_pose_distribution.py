import unittest
import numpy as np
from evaluation.pose_distribution import phase_pose_features,pose_kernel_triplets
from evaluation.distribution import arm_features,mmd2_from_grams


class PoseDistributionTests(unittest.TestCase):
    def test_exact_compatibility_with_previously_reported_pose_features(self):
        rng=np.random.default_rng(42)
        p=rng.normal(size=(4,81,3))*.05
        r=np.tile(np.eye(3),(4,81,1,1))
        old=arm_features(p,r,np.ones((4,4)),np.ones((4,51)))['pose']
        np.testing.assert_array_equal(phase_pose_features(p,r),old)

    def test_two_blocks_have_equal_weights_and_fixed_position_scale(self):
        p=np.zeros((2,81,3));p[1,:,0]=.05
        r=np.tile(np.eye(3),(2,81,1,1))
        f=phase_pose_features(p,r)
        self.assertEqual(f.shape,(2,252))
        self.assertAlmostEqual(float(np.sum((f[0]-f[1])**2)),.5)

    def test_scene_does_not_enter_pose_score(self):
        x=np.arange(10)[:,None]/10
        a=pose_kernel_triplets(x,x,np.zeros((10,2)),np.ones((10,2))*5)
        self.assertAlmostEqual(mmd2_from_grams(*a['pose']),0.)
        self.assertGreater(mmd2_from_grams(*a['scene_pose_joint']),.1)
        self.assertEqual(set(pose_kernel_triplets(x,x)),{'pose'})

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            phase_pose_features(np.zeros((1,10,3)),np.zeros((1,10,3,3)))
        with self.assertRaises(ValueError):
            pose_kernel_triplets(np.ones((2,3)),np.ones((2,3)),np.ones((2,2)))


if __name__=='__main__':unittest.main()
