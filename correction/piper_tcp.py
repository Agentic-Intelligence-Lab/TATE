"""Piper recorded flange -> measured grasp-center TCP (same orientation axes)."""
import numpy as np

OFFSET_M = 0.145


def tool_config():
    transform=np.eye(4);transform[2,3]=OFFSET_M
    return dict(schema='tate.piper_tool_transform',version=1,
                source_reference_point='recorded_flange',target_reference_point='grasp_center_tcp',
                expressed_in='recorded_flange_local_axes',coordinate_frame='piper_right_base',
                T_tcp_in_recorded_eef=transform.tolist(),translation_m=[0.,0.,OFFSET_M],
                rotation='identity; retain recorded Piper orientation axes',
                measurement_source='User measured flange-to-grasp-center distance: 145 mm',
                convention='T_base_tcp = T_base_recorded_eef @ T_tcp_in_recorded_eef')


def flange_to_tcp(pose_xyzw, *, inverse=False):
    """Translate along each pose's local +z; inverse returns the flange pose."""
    pose=np.asarray(pose_xyzw,dtype=np.float64)
    if pose.ndim<1 or pose.shape[-1]!=7 or not np.isfinite(pose).all():
        raise ValueError('Expected finite [...,7] xyz + xyzw poses')
    q=pose[...,3:]
    if not np.allclose(np.linalg.norm(q,axis=-1),1.,atol=1e-7,rtol=0):
        raise ValueError('Expected unit quaternions')
    x,y,z,w=np.moveaxis(q,-1,0)
    # Third column of R(q), so the offset rotates with the flange.
    local_z=np.stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],axis=-1)
    out=pose.copy()
    out[...,:3]+=(-1 if inverse else 1)*OFFSET_M*local_z
    return out


def validate_tool_transform():
    """Independent known-axis and homogeneous-matrix checks, including inverse."""
    s=np.sqrt(.5)
    poses=np.array([[1,2,3,0,0,0,1],[1,2,3,0,s,0,s],[1,2,3,s,0,0,s],[1,2,3,0,1,0,0]],float)
    expected=np.array([[0,0,.145],[.145,0,0],[0,-.145,0],[0,0,-.145]])
    actual=flange_to_tcp(poses)
    np.testing.assert_allclose(actual[:,:3]-poses[:,:3],expected,atol=1e-14)
    np.testing.assert_array_equal(actual[:,3:],poses[:,3:])
    np.testing.assert_allclose(flange_to_tcp(actual,inverse=True),poses,atol=1e-14)
    rng=np.random.default_rng(145);q=rng.normal(size=(1000,4));q/=np.linalg.norm(q,axis=1)[:,None]
    poses=np.c_[rng.normal(size=(1000,3)),q];actual=flange_to_tcp(poses)
    # Independently rotate t using q * [t,0] * conjugate(q).
    v=np.broadcast_to([0.,0.,.145],(1000,3));u=q[:,:3];w=q[:,3:]
    rotated=2*np.sum(u*v,axis=1)[:,None]*u+(w*w-np.sum(u*u,axis=1)[:,None])*v+2*w*np.cross(u,v)
    np.testing.assert_allclose(actual[:,:3],poses[:,:3]+rotated,atol=1e-14)
    np.testing.assert_allclose(flange_to_tcp(actual,inverse=True),poses,atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(actual[:,:3]-poses[:,:3],axis=1),.145,atol=1e-14)
    return dict(status='passed',known_axis_cases=4,random_quaternion_cases=1000,
                inverse_verified=True,orientation_unchanged=True,offset_m=OFFSET_M)
