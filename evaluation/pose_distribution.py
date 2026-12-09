"""Pose-only MMD: 21 phase points, position and orientation equally weighted."""
import numpy as np
from evaluation.distribution import mixture_rbf


def phase_pose_features(p, r, position_scale_m=.05, rotation_scale_rad=np.pi/6):
    """Return one 252-dimensional feature per arm/episode; no time or gripper.

    Input is the existing event-based phase grid. Rotation matrices preserve
    the original chordal-distance convention. For two arms, concatenate both
    returned arrays and divide by sqrt(2) before computing kernels.
    """
    p, r = np.asarray(p, float), np.asarray(r, float)
    if p.ndim != 3 or p.shape[-1] != 3 or r.shape != (*p.shape[:2],3,3) or p.shape[1]<21:
        raise ValueError('Expected positions N,T,3 and rotations N,T,3,3 with at least 21 nodes')
    if not np.isfinite(p).all() or not np.isfinite(r).all() or position_scale_m<=0 or rotation_scale_rad<=0:
        raise ValueError('Finite trajectories and positive physical scales required')
    n = len(p)
    nodes = np.rint(np.linspace(0,p.shape[1]-1,21)).astype(int)
    xyz = p[:,nodes].reshape(n,-1)/(position_scale_m*np.sqrt(21))
    rot = r[:,nodes].reshape(n,-1)/(rotation_scale_rad*np.sqrt(42))
    return np.concatenate([xyz,rot],axis=1)/np.sqrt(2)


def pose_kernel_triplets(source_pose, target_pose, source_scene=None, target_scene=None):
    """Pose MMD and optional scene x pose joint MMD, separately named.

    Scene matrices, if provided, must already use the frozen shared scaler.
    No native-time/action feature is accepted or used here.
    """
    pose = (mixture_rbf(source_pose,source_pose),mixture_rbf(target_pose,target_pose),mixture_rbf(source_pose,target_pose))
    result = dict(pose=pose)
    if (source_scene is None)!=(target_scene is None):
        raise ValueError('Both scene matrices must be supplied together')
    if source_scene is not None:
        if len(source_scene)!=len(source_pose) or len(target_scene)!=len(target_pose):
            raise ValueError('Scene and pose rows must correspond to the same episodes')
        scene=(mixture_rbf(source_scene,source_scene),mixture_rbf(target_scene,target_scene),mixture_rbf(source_scene,target_scene))
        result['scene_pose_joint']=tuple(s*p for s,p in zip(scene,pose))
    return result
