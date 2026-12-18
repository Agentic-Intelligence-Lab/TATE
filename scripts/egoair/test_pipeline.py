import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.egoair.geometry import camera_poses
from scripts.egoair.extract import eef_sidecar


class TestEgoAir(unittest.TestCase):
    def test_camera_lever_arm_and_slerp(self):
        t = np.array([0,2000])
        rot = Rotation.from_euler('z',[[0],[90]],degrees=True)
        pose = np.c_[[[0,0,0],[1,0,0]],rot.as_quat()]
        ext = np.eye(4)
        ext[0,3] = .1
        c = camera_poses(t,pose,np.ones(2,bool),np.array([-1,1000,2001]),ext)
        self.assertTrue(np.isnan(c[[0,2]]).all())
        np.testing.assert_allclose(c[1,:3,3],[.5+.1/np.sqrt(2),.1/np.sqrt(2),0])
        np.testing.assert_allclose(c[1,:3,:3],Rotation.from_euler('z',45,degrees=True).as_matrix())

    def test_tracking_loss(self):
        t = np.arange(11)*2000
        pose = np.tile([0,0,0,0,0,0,1],(11,1))
        c = camera_poses(t,pose,(t==0)|(t==20000),np.array([10000]),np.eye(4))
        self.assertTrue(np.isnan(c).all())

    def test_fixed_reference(self):
        cameras = np.tile(np.eye(4), (3, 1, 1))
        cameras[:, 0, 3] = [np.nan, 1, 2]
        hands = np.tile(np.eye(4), (3, 2, 1, 1))
        hands[:, 1, 0, 3] = 3
        result = dict(timestamp_us=np.array([100, 20100, 40100]), frame_index=np.arange(3),
                      T_world_camera=cameras, T_world_hand=hands,
                      valid=np.array([[False, False], [False, True], [False, True]]),
                      grasp=np.zeros((3, 2), dtype=int))
        frames = eef_sidecar(result)["frames"]
        self.assertNotIn("hand_r", frames[0])
        self.assertAlmostEqual(frames[-1]["timestamp_s"], .04)
        for frame in frames[1:]:
            self.assertEqual(frame["hand_r"]["tcp_pose_eef_frame"][0][3], 2)


if __name__ == "__main__":
    unittest.main()
