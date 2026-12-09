"""Explicit UI right-arm joint-zero operation. Never changes the gripper."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
import socket
import struct
import sys
import threading
import time
from common import read_config

class ResetCancelled(Exception):
    pass

def event(kind,**values):
    print(json.dumps({'event':kind,**values}),flush=True)

def read_arm(arm):
    msg=arm.GetArmJointMsgs();status=arm.GetArmStatus()
    for label,value in (('joint',msg),('status',status)):
        if value.Hz<=0 or not 0<=time.time()-value.time_stamp<.3:
            raise RuntimeError(label+' feedback stale')
    code=status.arm_status.arm_status;code=int(getattr(code,'value',code))
    if code not in (0,4):raise RuntimeError('Controller fault '+str(code))
    return [int(getattr(msg.joint_state,f'joint_{i}')) for i in range(1,7)],code

def zero_speed(maximum,initial):
    # Keep 10% until the last 20% of the move (at most the last 10 degrees).
    terminal=max(1.,min(10000.,float(initial)*.2))
    fraction=max(0.,min(1.,float(maximum)/terminal))
    blend=fraction*fraction*(3-2*fraction)
    return round(5+5*blend)

def return_zero(arm,check,emit=event):
    moved=False
    try:
        deadline=time.monotonic()+4
        while True:
            check()
            try:joints,code=read_arm(arm);break
            except RuntimeError:
                if time.monotonic()>deadline:raise
                time.sleep(.05)
        emit('reset_started',joint_deg=[v*.001 for v in joints])
        low=arm.GetArmLowSpdInfoMsgs()
        if not all(getattr(low,f'motor_{i}').foc_status.driver_enable_status for i in range(1,7)):
            check();arm.EnableArm(7);deadline=time.monotonic()+3
            while True:
                check();low=arm.GetArmLowSpdInfoMsgs()
                if all(getattr(low,f'motor_{i}').foc_status.driver_enable_status for i in range(1,7)):break
                if time.monotonic()>deadline:raise RuntimeError('Right arm did not enable')
                time.sleep(.05)
        initial=max(max(abs(v) for v in joints),1);start=time.monotonic()
        settled=0;last_log=0;last_speed=None
        while True:
            check();joints,code=read_arm(arm);maximum=max(abs(v) for v in joints)
            settled=settled+1 if maximum<=573 and code==0 else 0
            if settled>=10:
                emit('reset_done',joint_deg=[v*.001 for v in joints],max_error_deg=maximum*.001)
                return
            if time.monotonic()-start>30:raise TimeoutError('Right zero timed out')
            if code==4 and time.monotonic()-start>2:raise RuntimeError('Controller still reports target rejection')
            speed=zero_speed(maximum,initial)
            if speed!=last_speed:
                check();arm.MotionCtrl_2(0x01,0x01,speed,0x00);last_speed=speed
            check();moved=True;arm.JointCtrl(0,0,0,0,0,0)
            if time.monotonic()-last_log>.5:
                emit('reset_progress',joint_deg=[round(v*.001,3) for v in joints],speed_percent=speed,
                     max_error_deg=maximum*.001);last_log=time.monotonic()
            time.sleep(.05)
    except BaseException:
        if moved:
            try:
                joints,_=read_arm(arm);arm.JointCtrl(*joints)
                emit('hold',message='Sent measured-joint hold request; acceptance not verified')
            except Exception as exc:emit('hold_failed',message=str(exc))
        raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm-mode',choices=('single','bimanual'),default='single');args=parser.parse_args()
    sides=('left','right') if args.arm_mode=='bimanual' else ('right',)
    config=read_config();stopped=threading.Event();alive={'at':time.monotonic()}
    def reader():
        for line in sys.stdin:
            try:command=json.loads(line).get('action')
            except Exception:stopped.set();continue
            if command=='heartbeat':alive['at']=time.monotonic()
            elif command=='stop':stopped.set()
        stopped.set()
    threading.Thread(target=reader,daemon=True).start()
    signal.signal(signal.SIGTERM,lambda *_:stopped.set())
    signal.signal(signal.SIGINT,lambda *_:stopped.set())
    def check():
        if stopped.is_set():raise ResetCancelled('Reset stopped by operator or closed console')
        if time.monotonic()-alive['at']>config['limits']['heartbeat_timeout_s']:
            raise ResetCancelled('Reset stopped: browser heartbeat expired')
    arms={}
    try:
        check();mapping=json.loads(Path(config['can_mapping']).read_text())
        if mapping.get('enabled') is not True or mapping.get('hostname')!=socket.gethostname():
            raise RuntimeError('Invalid host CAN identity mapping')
        interfaces={}
        for side in sides:
            serial=mapping['roles'][side];found=[]
            for interface in Path('/sys/class/net').glob('can*'):
                device=(interface/'device').resolve()
                for parent in (device,*device.parents):
                    if (parent/'idVendor').is_file():
                        if (parent/'serial').read_text().strip()==serial:found.append(interface.name)
                        break
            if len(found)!=1:raise RuntimeError(f'{side} CAN identity absent or ambiguous')
            interfaces[side]=found[0]
        if len(set(interfaces.values()))!=len(sides):raise RuntimeError('Arms must use distinct CAN interfaces')
        for side,interface in interfaces.items():
            if not int((Path('/sys/class/net')/interface/'flags').read_text().strip(),16)&1:
                raise RuntimeError(f'{side} CAN interface {interface} is DOWN. Start this mapped interface at 1000000 bps before Reset; no robot movement was requested')
        lock_path=Path(config['hardware_lock'])
        if not lock_path.is_file() or any(p.is_symlink() for p in (lock_path,*lock_path.parents)):
            raise RuntimeError('Original hardware lock missing or symlinked')
        with lock_path.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for side in sides:
                with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as bus:
                    bus.bind((interfaces[side],));bus.settimeout(.1);end=time.monotonic()+.5
                    while time.monotonic()<end:
                        check()
                        try:data=bus.recv(16)
                        except socket.timeout:continue
                        except OSError as exc:
                            raise RuntimeError(f'{side} CAN interface {interfaces[side]} receive failed: {exc}; check interface/power before Reset') from exc
                        key=struct.unpack('=I',data[:4])[0]&0x1fffffff
                        if key in (0x155,0x156,0x157,0x165,0x166,0x167,0x175,0x176,0x177):
                            raise RuntimeError(f'{side}: external joint commands present; stop teleoperation first')
            from piper_sdk import C_PiperInterface_V2
            try:
                for side in sides:
                    check();arm=C_PiperInterface_V2(interfaces[side]);arms[side]=arm;arm.ConnectPort(piper_init=False)
                # Both feedback streams must pass before either return motion.
                deadline=time.monotonic()+4
                while True:
                    check()
                    try:
                        for side,arm in arms.items():read_arm(arm)
                        break
                    except RuntimeError:
                        if time.monotonic()>deadline:raise
                        time.sleep(.05)
                for side,arm in arms.items():
                    check();low=arm.GetArmLowSpdInfoMsgs()
                    if not all(getattr(low,f'motor_{i}').foc_status.driver_enable_status for i in range(1,7)):
                        arm.EnableArm(7);deadline=time.monotonic()+3
                        while True:
                            check();low=arm.GetArmLowSpdInfoMsgs()
                            if all(getattr(low,f'motor_{i}').foc_status.driver_enable_status for i in range(1,7)):break
                            if time.monotonic()>deadline:raise RuntimeError(f'{side} arm did not enable')
                            time.sleep(.05)
                errors=[];workers=[]
                def reset_side(side,arm):
                    def report(kind,**data):event('reset_arm_done' if kind=='reset_done' else kind,side=side,**data)
                    try:return_zero(arm,check,report)
                    except BaseException as exc:errors.append(exc);stopped.set()
                for side,arm in arms.items():
                    worker=threading.Thread(target=reset_side,args=(side,arm));worker.start();workers.append(worker)
                for worker in workers:worker.join()
                if errors:
                    failure=next((e for e in errors if not isinstance(e,ResetCancelled)),errors[0])
                    raise failure
                final={side:[v*.001 for v in read_arm(arm)[0]] for side,arm in arms.items()}
                event('reset_done',sides=list(sides),joint_deg_by_side=final,max_error_deg=max(abs(v) for q in final.values() for v in q))
            finally:
                for arm in arms.values():
                    try:arm.DisconnectPort()
                    except Exception:pass
    except ResetCancelled as exc:event('reset_stopped',message=str(exc))
    except Exception as exc:
        event('fault',message=f'Reset failed: {type(exc).__name__}: {exc}')
        raise
    finally:event('closed')

if __name__=='__main__':main()
