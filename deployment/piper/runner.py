"""Observable right-arm EEF tracking state machine; hardware opens only on Prepare."""
import base64
import io
import json
from pathlib import Path
import queue
import sys
import threading
import time
from urllib.request import Request,urlopen
import numpy as np
from PIL import Image
from common import ROOT,read_config,CANONICAL_LEFT
from eef import decode_target,error
from cartesian_execution import execute_target
from execution_options import validate_options
from inference_recording import InferenceRecording
from gripper_wait import GripperWait
from bimanual import BimanualHardware,decode_pair
from hardware import Hardware
from recovery import TargetRejected,ReplanRequired,RecoveryExhausted,RetryBudget,execute_chunk,prepare_candidate

_event_lock=threading.Lock()

def event(kind,**values):
    with _event_lock:print(json.dumps({'event':kind,'monotonic_ns':time.monotonic_ns(),'wall_time_s':time.time(),**values},allow_nan=False),flush=True)

def main():
    config=read_config();raw=json.loads(sys.argv[1]);arm_mode=raw.pop('arm_mode','single');
    if arm_mode not in ('single','bimanual'):raise ValueError('Invalid arm mode')
    if arm_mode=='bimanual':
        config=dict(config,active_sides=['left','right'],frame='piper_local_arm_bases',pose_semantics='TCP in each arm local base, local end-frame offset')
    record_enabled=raw.pop('record_video',False);record_directory=raw.pop('record_directory',None)
    if type(record_enabled) is not bool:raise ValueError('Save inference video must be ON or OFF')
    raw.setdefault('speed_percent',config['limits']['speed_percent'])
    options=validate_options(raw)
    config=dict(config,limits=dict(config['limits'],speed_percent=options['speed_percent']),ik_mode=options['ik_mode'],joint_filter=options['joint_filter'],left_gripper_close_percent=options['left_gripper_close_percent'])
    if record_directory:
        resolved=Path(record_directory)/'resolved_config.json'
        if resolved.is_file():
            snapshot=json.loads(resolved.read_text());snapshot['contract']=config;snapshot['arm_mode']=arm_mode
            resolved.write_text(json.dumps(snapshot,indent=2)+'\n')
    commands=queue.Queue();alive={'at':time.monotonic()}
    def reader():
        for line in sys.stdin:
            try:
                value=json.loads(line)
                if value.get('action')=='heartbeat':alive['at']=time.monotonic()
                else:commands.put(value.get('action'))
            except Exception:commands.put('stop')
        commands.put('stop')
    threading.Thread(target=reader,daemon=True).start()
    hardware=BimanualHardware(config) if arm_mode=='bimanual' else Hardware(config);
    from local_ik import LocalIK
    local_ik=LocalIK(hardware,config,event) if options['ik_mode']=='local' else None
    gripper_wait=GripperWait(hardware,options['gripper_wait'],event)
    moved=False;mode='preparing';reference=None;start_at=None;stopping=False;needs_enable=False
    def recording_frame():
        with hardware.mu:
            value=hardware.latest.get('head')
            return (value[0].copy(),value[1]) if value is not None else None
    recorder=InferenceRecording(recording_frame,record_directory,config['checkpoint'],event) if record_enabled else None
    retry=RetryBudget(config['limits'].get('max_reinferences_after_rejection',5))
    preview=ROOT/'state/previews';preview.mkdir(parents=True,exist_ok=True)
    def decode_policy(action,observed,solve=True):
        target=decode_pair(action,observed,config,options['threshold']) if arm_mode=='bimanual' else decode_target(action,observed,config,options['threshold'])
        if local_ik and solve:return local_ik.decode(target,lambda:(control() or (not stopping and mode!='paused')))
        return target
    def infer():
        images=hardware.images(options['head_only']);pose=hardware.observe(allow_target_rejected=True);encoded={}
        for role,image in images.items():
            buffer=io.BytesIO();Image.fromarray(image).save(buffer,format='JPEG',quality=85)
            data=buffer.getvalue();encoded[role]=base64.b64encode(data).decode()
            temporary=preview/f'{role}.tmp';temporary.write_bytes(data);temporary.replace(preview/f'{role}.jpg')
        payload={'state':pose.tolist() if arm_mode=='bimanual' else CANONICAL_LEFT+pose.tolist(),'image_mask':[True,not options['head_only'],not options['head_only']],
                 'images':encoded,'prompt':options['prompt']}
        req=Request(f"http://127.0.0.1:{config['policy_port']}/infer",data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        # Never block the motion watchdog on a slow policy request.
        result=queue.Queue();inference_started=time.monotonic()
        def request_policy():
            try:
                with urlopen(req,timeout=config['limits'].get('max_policy_latency_s',5)+1) as response:result.put((True,json.load(response)))
            except Exception as exc:result.put((False,exc))
        threading.Thread(target=request_policy,daemon=True).start()
        while True:
            control()
            if stopping:raise InterruptedError('Session stopped during inference')
            try:ok,value=result.get(timeout=.005);break
            except queue.Empty:continue
        if not ok:raise value
        if time.monotonic()-inference_started>config['limits'].get('max_policy_latency_s',5):
            raise RuntimeError('Policy latency exceeds 5-second watchdog')
        actions=np.asarray(value['actions'],float)
        if actions.shape!=(50,16) or not np.isfinite(actions).all():raise ValueError('Invalid policy action chunk')
        # Keep the actual model input and raw first prediction for diagnosis.
        # No normalization or quaternion projection is applied to this record.
        event('prediction',inference_latency_s=time.monotonic()-inference_started,measured_tcp=pose.tolist(),first_action=actions[0].tolist(),
              quaternion_norm=float(np.linalg.norm(actions[0,11:15])))
        return pose,actions
    def control():
        nonlocal mode,stopping,reference,start_at,needs_enable
        if time.monotonic()-alive['at']>config['limits']['heartbeat_timeout_s']:
            stopping=True;event('watchdog',message='Browser heartbeat expired');return
        while True:
            try:command=commands.get_nowait()
            except queue.Empty:break
            if command=='stop':
                stopping=True
                if recorder:recorder.request_stop()
            elif command=='pause' and mode in ('running','restoring'):
                if moved:hardware.hold()
                mode='paused';event('paused')
            elif command=='run' and mode in ('prepared','paused'):
                needs_enable=True
                if local_ik:
                    local_ik.previous.clear();local_ik.mode_ready=False
                if recorder:recorder.start()
                mode='running';start_at=start_at or time.monotonic();event('running')
            elif command=='capture_reference' and arm_mode=='single' and mode in ('prepared','paused'):
                reference=hardware.observe().copy();(ROOT/'state/reference_pose.json').write_text(json.dumps(reference.tolist()))
                event('reference',eef=reference.tolist())
            elif command=='restore' and arm_mode=='single' and mode in ('prepared','paused'):
                if reference is None:raise ValueError('Capture a session reference EEF pose first')
                mode='restoring';start_at=start_at or time.monotonic();event('restoring')
        if start_at and time.monotonic()-start_at>config['limits']['max_session_s']:
            stopping=True;event('watchdog',message='Session time limit reached')
    def sending():
        nonlocal moved
        moved=True
    def track(target):
        def active():
            control()
            return not stopping and mode in ('running','restoring')
        if local_ik:
            if 'local_ik' not in target:raise RuntimeError('Reference restore is not available in local IK mode')
            return local_ik.execute(target,active,sending,gripper_wait)
        governor=None
        if mode=='running' and config.get('tracking_governor',{}).get('enabled'):
            governor=dict(config['tracking_governor'],fps=options['fps'])
        return execute_target(hardware,target,config,active,event,sending,
            streaming=mode=='running' and config.get('execution_mode')=='arx_streaming',
            allow_rejection=mode=='running',governor=governor,
            gripper_wait=gripper_wait if mode=='running' else None)
    try:
        hardware.open()
        def preparing_active():
            control()
            return not stopping
        if local_ik and not local_ik.setup(preparing_active):return
        prepared=prepare_candidate(infer,
            decode_policy,
            preparing_active,event,config['limits'].get('max_reinferences_after_rejection',5))
        if prepared is None:return
        observed,index,first=prepared
        mode='prepared';event('prepared',eef=observed.tolist(),first_target=first,
                              candidate_index=index,interface=hardware.interface)
        while not stopping:
            control()
            if stopping:break
            if mode in ('prepared','paused'):
                time.sleep(.05);continue
            if mode=='running' and needs_enable:
                def enable_active():
                    control()
                    return not stopping and mode=='running'
                if not hardware.ensure_enabled(enable_active,event):continue
                needs_enable=False
            if mode=='restoring':
                from scipy.spatial.transform import Rotation,Slerp
                current=hardware.observe();distance,angle=error(reference,current)
                steps=max(1,int(np.ceil(max(distance/((config['limits'].get('max_step_m') or .025)*.5),angle/((config['limits'].get('max_step_deg') or 12.)*.5)))))
                rotations=Slerp([0,1],Rotation.from_quat([current[3:7],reference[3:7]]))
                for fraction in np.linspace(0,1,steps+1)[1:]:
                    value=np.r_[CANONICAL_LEFT,(1-fraction)*current[:3]+fraction*reference[:3],rotations(fraction).as_quat(),reference[7]]
                    target=decode_target(value,hardware.observe(),config,options['threshold']);track(target)
                    if stopping or mode!='restoring':break
                if mode=='restoring':mode='paused';event('paused',message='Reference EEF reached')
                continue
            _,actions=infer();control()
            if stopping or mode!='running':continue
            def active():
                control()
                return not stopping and mode=='running'
            def pace(begun):
                while time.monotonic()-begun<1/options['fps']:
                    if not active():break
                    time.sleep(.01)
            def decode(action):
                return decode_policy(action,hardware.observe(allow_target_rejected=True))
            try:
                if local_ik:
                    reached=local_ik.execute_batch(actions,options['steps'],
                        lambda action:decode_policy(action,hardware.observe(allow_target_rejected=True),solve=False),
                        active,sending,gripper_wait,options['fps'])
                else:
                    reached=execute_chunk(actions,options['steps'],decode,track,active,pace,event)
            except ReplanRequired:
                # Even partial progress must not reset the consecutive recovery budget.
                try:attempt=retry.finish_chunk(0)
                except RecoveryExhausted as exc:
                    raise RecoveryExhausted(f'Controller recovery exceeded {retry.maximum} consecutive replans; session stopped') from exc
                event('reinference',attempt=attempt,maximum=retry.maximum,
                      reason='controller_recovered_discard_chunk',
                      message=f'Controller recovered; fresh inference {attempt}/{retry.maximum}')
                continue
            if reached is None:continue
            attempt=retry.finish_chunk(reached)
            if attempt is not None:
                event('reinference',attempt=attempt,maximum=retry.maximum,
                      message=f'All candidates rejected or blocked; fresh inference {attempt}/{retry.maximum}')
    except BaseException as exc:
        event('fault',message=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if recorder:recorder.request_stop()
        if moved:
            try:hardware.hold();event('hold',message='Sent measured-pose Cartesian hold request; controller acceptance not verified')
            except Exception as exc:event('hold_failed',message=str(exc))
        hardware.close()
        if recorder:recorder.stop()
        event('closed')

if __name__=='__main__':main()
