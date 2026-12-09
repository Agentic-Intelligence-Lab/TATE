"""Event-based phase sampling shared by TATE fitting and paper evaluation."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from evaluation.events import extract_events, event_health


def packed(tr, side, expected):
    arm = tr.sides[side]
    events = extract_events(tr, side)
    if not event_health(events, expected)['valid']:
        raise ValueError(f'{tr.episode_id}: unexpected or ambiguous {side} gripper transitions')
    t = tr.timestamps_s
    valid = np.flatnonzero(arm.valid)
    if len(valid) < 2:
        raise ValueError(f"{tr.episode_id}: need at least two valid {side} frames")
    knots = t[[valid[0], *[e.frame_index for e in events], valid[-1]]]
    if not np.all(np.diff(knots)>0):
        raise ValueError(f'{tr.episode_id}: phase anchors must be strictly increasing')
    anchors = np.arange(len(knots))
    grid = np.linspace(0, len(knots)-1, 20*(len(knots)-1)+1)
    phase = np.interp(t, knots, anchors)
    gridt = np.interp(grid, anchors, knots)
    p = np.column_stack([np.interp(gridt, t[valid], arm.position[valid,k]) for k in range(3)])
    r = Slerp(t[valid], Rotation.from_quat(arm.quaternion_xyzw[valid]))(gridt).as_matrix()
    return dict(trajectory=tr, events=events, grid=grid, phase=phase, gridt=gridt, p=p, r=r)
