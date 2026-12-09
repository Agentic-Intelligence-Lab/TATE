"""Exact training semantics: metres, extrinsic xyz radians, quaternion xyzw."""
import numpy as np
from scipy.spatial.transform import Rotation

class QuaternionContinuity:
    """Choose one quaternion branch per stream without changing its rotation."""
    def __init__(self, reference=None):
        self.previous=None
        self.sign_corrections=0
        self.reference=None
        if reference is not None:
            reference=np.asarray(reference,float)
            if reference.shape!=(4,) or not np.isfinite(reference).all():
                raise ValueError('Invalid training quaternion reference')
            norm=float(np.linalg.norm(reference))
            if norm>1e-8:self.reference=reference/norm

    def apply(self, quaternion):
        q=np.asarray(quaternion,float).copy()
        if q.shape!=(4,) or not np.isfinite(q).all():
            raise ValueError('Invalid measured quaternion')
        norm=float(np.linalg.norm(q))
        if norm<1e-8:raise ValueError('Zero measured quaternion')
        q/=norm
        anchor=self.previous if self.previous is not None else self.reference
        # Use this checkpoint's training branch initially, then temporal continuity.
        # A positive-w fallback is used only on the first sample, never every frame.
        flip=float(np.dot(q,anchor))<0 if anchor is not None else q[3]<0
        if flip:
            q=-q;self.sign_corrections+=1
        self.previous=q.copy()
        return q

def pose_vector(xyzrpy, width, config):
    p = np.asarray(xyzrpy,dtype=float)
    if p.shape!=(6,) or not np.isfinite(p).all() or not np.isfinite(width):
        raise ValueError('Invalid measured end pose or gripper')
    rotation = Rotation.from_euler('xyz',p[3:])
    tcp_xyz = p[:3] + rotation.apply(config['tcp_offset_m'])
    return np.r_[tcp_xyz, rotation.as_quat(),
                 float(width < config['gripper_feedback_closed_below_m'])]

def controller_pose(tcp, config):
    """Invert local TCP translation using this pose's orientation, not world Z."""
    p = np.asarray(tcp, float)
    rotation = Rotation.from_quat(p[3:7])
    xyz = p[:3] - rotation.apply(config['tcp_offset_m'])
    rpy = rotation.as_euler('xyz')
    return np.rint(np.r_[xyz*1e6, np.rad2deg(rpy)*1000]).astype(np.int64).tolist()

def error(target, current):
    a,b=np.asarray(target,float),np.asarray(current,float)
    if a.shape==(16,) and b.shape==(16,):
        pairs=[error(a[:8],b[:8]),error(a[8:],b[8:])]
        return max(x[0] for x in pairs),max(x[1] for x in pairs)
    return float(np.linalg.norm(a[:3]-b[:3])), float(np.rad2deg((Rotation.from_quat(b[3:7]).inv()*Rotation.from_quat(a[3:7])).magnitude()))

def decode_target(action, current, config, threshold):
    a=np.asarray(action,float)
    if a.shape!=(16,) or not np.isfinite(a).all():
        raise ValueError('Policy action must be 16 finite EEF values')
    # The masked left half is intentionally ignored; it is NEVER sent to a robot.
    target=a[8:].copy()
    norm=float(np.linalg.norm(target[3:7]))
    if not 0.7 <= norm <= 1.3:
        raise ValueError(f'Invalid predicted quaternion norm: {norm:.6f}; allowed [0.7, 1.3], xyzw={target[3:7].tolist()}. Check checkpoint state-input mode and training pose contract; motion blocked.')
    target[3:7]/=norm
    if not 0<=threshold<=1:
        raise ValueError('Gripper threshold must be in [0,1]')
    controller_xyz = np.array(controller_pose(target, config)[:3])*1e-6
    current_controller_xyz = np.array(controller_pose(current, config)[:3])*1e-6
    step_limit=config['limits'].get('max_step_m')
    angle_limit=config['limits'].get('max_step_deg')
    if step_limit is not None and np.linalg.norm(controller_xyz-current_controller_xyz)>step_limit:
        raise ValueError('Controller end-frame translation exceeds step limit after TCP conversion')
    for i,axis in enumerate('xyz'):
        low,high=config['workspace_m'][axis]
        # Z is the predicted TCP height in the right-base frame. X/Y retain
        # their controller end-frame envelope; never subtract tool offset for Z.
        value=target[i] if axis=='z' else controller_xyz[i]
        reference='TCP' if axis=='z' else 'Controller end-frame'
        if not low<=value<=high:
            raise ValueError(f'{reference} {axis}={value:.4f} m is outside workspace [{low:.3f}, {high:.3f}]')
    distance,angle=error(target,current)
    if ((step_limit is not None and distance>step_limit)
        or (angle_limit is not None and angle>angle_limit)):
        raise ValueError(f'EEF jump exceeds limits: {distance:.4f} m / {angle:.2f} deg')
    # Tracking error and Z workspace are at TCP. X/Y workspace and optional
    # converted-step guards refer to the controller end frame.
    # Controller commands refer to the unshifted measured end frame.
    # SDK EndPoseCtrl uses 0.001 mm and 0.001 degrees, NOT radians or joint angles.
    sdk=controller_pose(target, config)
    closed=bool(target[7]>threshold)
    close_width=config['gripper_closed_m']
    if config.get('_side')=='left':
        percent=float(config.get('left_gripper_close_percent',100))
        if not np.isfinite(percent) or not 0<=percent<=100:
            raise ValueError('Left gripper closure must be between 0 and 100%')
        close_width=config['gripper_open_m']+(close_width-config['gripper_open_m'])*percent/100
    width=close_width if closed else config['gripper_open_m']
    return {'eef':target.tolist(), 'cartesian_sdk':sdk, 'gripper_m':float(width), 'gripper_closed':closed}
