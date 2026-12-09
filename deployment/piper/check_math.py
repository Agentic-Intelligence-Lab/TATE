"""Offline regression checks for local-Z TCP translation. No SDK/model imports."""
import numpy as np
from scipy.spatial.transform import Rotation
from common import read_config,CANONICAL_LEFT
from eef import pose_vector,controller_pose,decode_target

def main():
    config=read_config()
    for rpy in ([0,0,0],[0,np.pi/2,0],[.4,-.9,1.3]):
        measured=np.r_[[.25,.1,.22],rpy]
        tcp=pose_vector(measured,.1,config)
        expected=measured[:3]+Rotation.from_euler('xyz',rpy).apply([0,0,.145])
        np.testing.assert_allclose(tcp[:3],expected,atol=1e-12)
        sdk=controller_pose(tcp,config)
        np.testing.assert_allclose(np.array(sdk[:3])*1e-6,measured[:3],atol=5.1e-7)
        restored=Rotation.from_euler('xyz',np.deg2rad(np.array(sdk[3:])*1e-3))
        assert (restored.inv()*Rotation.from_euler('xyz',rpy)).magnitude()<2e-5
        decoded=decode_target(np.r_[CANONICAL_LEFT,tcp],tcp,config,.5)
        assert decoded['cartesian_sdk']==sdk
        # Holding/commanding this TCP repeatedly must not add offset again.
        again=pose_vector(np.r_[np.array(sdk[:3])*1e-6,restored.as_euler('xyz')],.1,config)
        np.testing.assert_allclose(again[:3],tcp[:3],atol=3e-6)
        invalid=np.r_[CANONICAL_LEFT,tcp];invalid[8]=2.0
        try:decode_target(invalid,tcp,config,.5)
        except ValueError:pass
        else:raise AssertionError('Outside-workspace target accepted')
    print('PASS: identity/rotated local-Z offset, inverse, hold, workspace guard (no hardware)')
if __name__=='__main__':main()
