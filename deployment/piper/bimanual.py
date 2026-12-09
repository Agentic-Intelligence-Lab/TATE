"""Two Piper controllers with separate local-base TCP state and shared cameras."""
import copy
import json
from pathlib import Path
import numpy as np
from hardware import Hardware
from eef import decode_target
from common import CANONICAL_LEFT


def side_config(config,side):
    result=copy.deepcopy(config);result['_side']=side
    result['tcp_offset_m']=config.get('tcp_offset_by_side',{}).get(side,config['tcp_offset_m'])
    if side in config.get('workspace_by_side',{}):
        result['workspace_m']=copy.deepcopy(config['workspace_by_side'][side])
    elif side=='left':
        low,high=result['workspace_m']['y'];result['workspace_m']['y']=[-high,-low]
    return result


def decode_pair(action,current,config,threshold):
    a=np.asarray(action,float);state=np.asarray(current,float)
    if a.shape!=(16,) or state.shape!=(16,):raise ValueError('Bimanual state/action must be 16D')
    targets={}
    for side,offset in (('left',0),('right',8)):
        try:
            targets[side]=decode_target(np.r_[CANONICAL_LEFT,a[offset:offset+8]],state[offset:offset+8],
                                        side_config(config,side),threshold)
        except ValueError as exc:raise ValueError(f'{side} target: {exc}') from exc
    return {'eef':targets['left']['eef']+targets['right']['eef'],
            'cartesian_sdk':{s:t['cartesian_sdk'] for s,t in targets.items()},
            'gripper_m':{s:t['gripper_m'] for s,t in targets.items()},
            'gripper_closed':{s:t['gripper_closed'] for s,t in targets.items()},'arms':targets}


class BimanualHardware:
    def __init__(self,config):
        self.config=config
        self.right=Hardware(side_config(config,'right'));self.left=Hardware(side_config(config,'left'))
        self.controllers={'left':self.left,'right':self.right}
        # Only the right adapter instance owns the shared lock and cameras.
        self.mu=self.right.mu;self.latest=self.right.latest
        self.last_status_code=None;self.last_feedback_time=0
    def open(self):
        roles=json.loads(Path(self.config['can_mapping']).read_text())['roles']
        if roles['left']==roles['right']:raise RuntimeError('Left/right CAN serials must be distinct')
        self.right.open()
        try:self.left._open_arm()
        except Exception as exc:raise RuntimeError(f'Left-arm connection failed: {exc}') from exc
        if self.left.interface==self.right.interface:raise RuntimeError('Both arms resolved to the same CAN interface')
        self.interface={s:h.interface for s,h in self.controllers.items()}
    def images(self,head_only):return self.right.images(head_only)
    def ensure_enabled(self,active,emit):
        # Validate both streams before enabling either; no targets until both pass.
        for side,h in self.controllers.items():
            if not active():return False
            try:h.check_enable_ready()
            except Exception as exc:raise RuntimeError(f'{side}: {exc}') from exc
        for h in self.controllers.values():
            if not h.ensure_enabled(active,emit):return False
        if not active():return False
        for h in self.controllers.values():
            h.check_enable_ready();h.preflight_send()
        return True
    def observe(self,*,allow_target_rejected=False):
        state={}
        for side,h in self.controllers.items():
            try:state[side]=h.observe(allow_target_rejected=allow_target_rejected)
            except Exception as exc:raise type(exc)(f'{side}: {exc}') from exc
        self.last_status_code=4 if any(h.last_status_code==4 for h in self.controllers.values()) else 0
        self.last_feedback_time=min(h.last_feedback_time for h in self.controllers.values())
        return np.r_[state['left'],state['right']]
    def send(self,target):
        # All software guards and readiness checks precede both writes.
        for side,h in self.controllers.items():
            try:h.preflight_send()
            except Exception as exc:raise RuntimeError(f'{side}: {exc}') from exc
        try:
            for side,h in self.controllers.items():h.send(target['arms'][side])
        except Exception:
            try:self.hold()
            except Exception:pass
            raise
    def send_gripper(self,target):
        self.observe()
        for side,h in self.controllers.items():
            try:h.preflight_send()
            except Exception as exc:raise RuntimeError(f'{side}: {exc}') from exc
        try:
            for side,h in self.controllers.items():h.send_gripper(target['arms'][side])
        except Exception:
            try:self.hold()
            except Exception:pass
            raise
    def hold(self):
        failures=[]
        for side,h in self.controllers.items():
            try:h.hold()
            except Exception as exc:failures.append(f'{side}: {exc}')
        if failures:raise RuntimeError('Bimanual hold failed: '+'; '.join(failures))
    def close(self):
        try:self.left.close()
        finally:self.right.close()
