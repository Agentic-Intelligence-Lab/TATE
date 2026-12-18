import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.egoair.geometry import camera_poses
from scripts.egoair.experiment import balance, bowl_window, fit, phase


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

    def test_balance(self):
        g = {k:list(k+str(i) for i in range(n)) for k,n in zip('abcd',[10,38,19,15])}
        a = balance(g,1218)
        self.assertEqual(a,balance({k:v[::-1] for k,v in g.items()},1218))
        self.assertTrue(all(len(set(v))==10 for v in a.values()))

    def test_phase_and_bowl(self):
        t = np.arange(70)/10
        state = np.repeat([0,1,0,1,0,1,0],10)
        valid = np.ones(len(t),bool)
        win = bowl_window(t,state,valid)
        pose = np.tile([0,0,0,0,0,0,1],(len(t),1))
        _,_,grid = phase(t[win],pose[win],state[win],valid[win],3)
        np.testing.assert_allclose(grid[::20],[1,2,3,4,5.9])
        valid[34:39] = False
        with self.assertRaises(ValueError):
            phase(t[win],pose[win],state[win],valid[win],3)

    def test_unpaired(self):
        rng = np.random.default_rng(1218)
        p = rng.normal(size=(8,10,3))
        r = Rotation.random(80,random_state=rng).as_matrix().reshape(8,10,3,3)
        (a,b),_ = fit(p,r,p[:6]+1,r[:6])
        np.testing.assert_allclose(a.mean(0),p[:6].mean(0)+1,atol=1e-8)
        np.testing.assert_allclose(np.linalg.det(b),1,atol=1e-8)


if __name__=='__main__':
    unittest.main()
