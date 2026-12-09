"""Cartesian sending with streaming policy execution and blocking reference restore."""
import time
import itertools
from eef import error
from recovery import TargetRejected
from target_diagnostics import safe_snapshot
from controller_recovery import recover_rejection

_target_ids=itertools.count(1)

def execute_target(hardware,target,config,active,emit,on_send,*,streaming=False,allow_rejection=False,apply_gripper=True,governor=None,gripper_wait=None):
    if not active():return False
    target_id=next(_target_ids)
    before=safe_snapshot(hardware,target)
    if allow_rejection:
        hardware.observe(allow_target_rejected=True)
        if hardware.last_status_code==4:
            return recover_rejection(hardware,target,config,active,emit,on_send,target_id,'already_present_before_send')
    transitions=[]
    def diagnose(reason):
        emit('target_diagnostic',target_id=target_id,reason=reason,sent_wall_time_s=sent_wall,
             elapsed_s=time.monotonic()-sent_mono,before=before,after=safe_snapshot(hardware,target),
             status_transitions=transitions,
             note='Cached asynchronous feedback; fresh timestamps do not prove acknowledgement of this target. Captured before rejection hold.')
    emit('command_target',target_id=target_id,tcp=target['eef'],controller_sdk=target['cartesian_sdk'],gripper_m=target['gripper_m'])
    sent_wall=time.time();sent_mono=time.monotonic()
    on_send();hardware.send(target)
    deadline=time.monotonic()+config['limits']['tracking_timeout_s']
    held_since=None;last_report=0
    while True:
        if not active():return False
        observed=hardware.observe(allow_target_rejected=allow_rejection)
        if hardware.last_feedback_time<=sent_wall:
            if time.monotonic()>deadline:
                diagnose('feedback_timeout')
                raise RuntimeError('No fresh feedback after Cartesian command')
            time.sleep(.002);continue
        controllers=getattr(hardware,'controllers',{'right':hardware})
        codes={side:h.last_status_code for side,h in controllers.items()}
        if not transitions or transitions[-1]['codes']!=codes:
            transitions.append({'elapsed_s':time.monotonic()-sent_mono,'codes':codes})
        if hardware.last_status_code==4:
            if time.monotonic()-sent_mono>=config['limits'].get('target_rejection_settle_s',.15):
                diagnose('controller_0x04')
                return recover_rejection(hardware,target,config,active,emit,on_send,target_id,'reported_after_send')
            time.sleep(.01);continue
        position,angle=error(target['eef'],observed)
        emit('tracking',eef=observed.tolist(),target=target['eef'],position_error_m=position,
             rotation_error_deg=angle,execution_mode='streaming' if streaming else 'arrival')
        if streaming:
            if governor is not None:
                severity=max((position-governor['lag_soft_m'])/(governor['lag_hold_m']-governor['lag_soft_m']),
                             (angle-governor['lag_soft_deg'])/(governor['lag_hold_deg']-governor['lag_soft_deg']))
                scale=max(0.,min(1.,1-severity));now=time.monotonic()
                if now-last_report>=.25:
                    emit('tracking_governor',progress_scale=scale,lead_m=position,lead_deg=angle)
                    last_report=now
                if scale<=governor['stall_progress_scale']:
                    held_since=held_since or now
                    if now-held_since>governor['stall_timeout_s']:
                        diagnose('tracking_stalled')
                        raise RuntimeError('Tracking lag did not recover while waiting to advance to the next target')
                else:held_since=None
                if now-sent_mono>governor['goal_timeout_s']:
                    diagnose('tracking_goal_timeout')
                    raise RuntimeError('Tracking-governed target timed out')
                # Send the original pose once. Only delay subsequent targets;
                # there is no pose interpolation, blending or velocity shaping.
                if scale==0 or now-sent_mono < 1/(governor['fps']*max(scale,.05)):
                    time.sleep(.005);continue
            if apply_gripper:
                if gripper_wait is not None:return gripper_wait.send(target,active)
                hardware.send_gripper(target)
            return True
        if (position<=config['limits']['position_tolerance_m']
            and angle<=config['limits']['rotation_tolerance_deg']
            and time.monotonic()-sent_mono>=config['limits'].get('target_rejection_settle_s',.15)):
            if apply_gripper:
                if gripper_wait is not None:return gripper_wait.send(target,active)
                hardware.send_gripper(target)
            return True
        if time.monotonic()>deadline:
            diagnose('tracking_timeout')
            raise RuntimeError('EEF tracking timeout; further actions stopped')
        time.sleep(.05)
