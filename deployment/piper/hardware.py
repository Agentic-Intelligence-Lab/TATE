"""Piper Cartesian adapter; explicit Run enables motors, never auto resets."""
from pathlib import Path
import fcntl
import json
import socket
import time
import threading
import struct
import numpy as np
from eef import pose_vector,controller_pose,QuaternionContinuity
from common import norm_path
from recovery import TargetRejected

class Hardware:
    def __init__(self, config):
        self.config=config;self.side=config.get("_side","right")
        stats=json.loads(norm_path(config).read_text())['norm_stats']['state']
        mean=np.asarray(stats['mean'],float)
        if mean.shape!=(16,):raise ValueError('Expected 16D training state statistics')
        offset=3 if self.side=='left' else 11
        self.quaternion_reference=mean[offset:offset+4].copy()
        self.quaternion_continuity=QuaternionContinuity(self.quaternion_reference)
        self.lock=None; self.arm=None; self.pipelines={}; self.latest={}
        self.last_status_code=None;self.last_feedback_time=0
        self.closing=threading.Event(); self.threads=[]; self.mu=threading.Lock();self.bus=None;self.rx={};self.external_joint_at=0
        self.external_joint_info={}

    def open(self):
        lock=Path(self.config['hardware_lock'])
        if not lock.is_file() or any(p.is_symlink() for p in (lock,*lock.parents)):
            raise RuntimeError('Original shared hardware lock is missing or symlinked')
        self.lock=lock.open('rb')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Respect unrelated camera users; never terminate them or reset USB.
        from camera_conflicts import owners
        conflicts=owners(self.config)
        if conflicts:raise RuntimeError('Target camera is occupied; use Prepare or Start Live Preview to review and confirm termination: '+str([x['pid'] for x in conflicts]))
        self._open_arm()
        import pyrealsense2 as rs
        for role,serial in self.config['cameras'].items():
            pipeline=rs.pipeline(); settings=rs.config()
            settings.enable_device(serial)
            settings.enable_stream(rs.stream.color,640,480,rs.format.rgb8,30)
            # Register only a successfully started pipeline. No hardware_reset.
            pipeline.start(settings)
            self.pipelines[role]=pipeline
            worker=threading.Thread(target=self._camera,args=(role,pipeline),daemon=True)
            worker.start();self.threads.append(worker)
        end=time.monotonic()+8
        while True:
            try:self.images(False);break
            except RuntimeError:
                if time.monotonic()>end:raise
                time.sleep(.05)

    def _open_arm(self):
        self.quaternion_continuity=QuaternionContinuity(self.quaternion_reference)
        mapping=json.loads(Path(self.config['can_mapping']).read_text())
        if mapping.get('enabled') is not True or mapping.get('hostname')!=socket.gethostname():
            raise RuntimeError('Invalid host CAN identity mapping')
        identity=mapping['roles'][self.side]; found=[]
        for interface in Path('/sys/class/net').glob('can*'):
            device=(interface/'device').resolve()
            for parent in (device,*device.parents):
                if (parent/'idVendor').is_file():
                    if (parent/'serial').read_text().strip()==identity:
                        found.append(interface.name)
                    break
        if len(found)!=1:
            raise RuntimeError('Right-arm USB CAN identity is absent or ambiguous')
        interface=Path('/sys/class/net')/found[0]
        if not int((interface/'flags').read_text().strip(),16)&1:
            raise RuntimeError(
                f'Right-arm CAN interface {found[0]} is DOWN. Start this interface at 1000000 bps '
                'with the operator tooling before Prepare Session; no automatic CAN reset is performed.')
        from piper_sdk import C_PiperInterface_V2
        self.arm=C_PiperInterface_V2(found[0])
        self.arm.ConnectPort(piper_init=False)
        self.interface=found[0]
        # SDK and passive monitor use different sockets. Default SocketCAN echo
        # makes our JointCtrl look like another controller to the monitor.
        # Disable echo ONLY on this SDK sender, not on the interface or monitor;
        # other local processes and physical master commands remain detectable.
        sender=getattr(self.arm.GetCanBus().bus,'socket',None)
        if sender is None:raise RuntimeError('SDK sender has no SocketCAN socket; cannot distinguish our own joint commands')
        sender.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_LOOPBACK,0)
        if sender.getsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_LOOPBACK)!=0:
            raise RuntimeError('Failed to disable echo on own SDK sending socket')
        print(json.dumps({'event':'can_command_source_ready','side':self.side,'interface':self.interface,
                          'own_tx_loopback':False,'external_command_detection':True}),flush=True)
        self.bus=socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
        self.bus.bind((self.interface,));self.bus.settimeout(.1)
        worker=threading.Thread(target=self._can_feedback,daemon=True);worker.start();self.threads.append(worker)
        end=time.monotonic()+4
        while True:
            try: self.observe(allow_target_rejected=True); break
            except RuntimeError:
                if time.monotonic()>end:raise
                time.sleep(.05)

    def _camera(self,role,pipeline):
        while not self.closing.is_set():
            try:
                frame=pipeline.wait_for_frames(500).get_color_frame()
                if frame:
                    value=np.asanyarray(frame.get_data()).copy()
                    with self.mu:self.latest[role]=(value,time.monotonic())
            except RuntimeError:
                if self.closing.wait(.05):return

    def _can_feedback(self):
        while not self.closing.is_set():
            try:data,_,flags,_=self.bus.recvmsg(16)
            except socket.timeout:continue
            except OSError:return
            identifier=struct.unpack('=I',data[:4])[0]&0x1fffffff
            now=time.monotonic()
            with self.mu:
                self.rx[identifier]=now
                if identifier in (0x155,0x156,0x157,0x165,0x166,0x167,0x175,0x176,0x177):
                    self.external_joint_at=now
                    self.external_joint_info={'can_id':hex(identifier),
                        'source':'other_local_process' if flags & socket.MSG_DONTROUTE else 'CAN_bus'}

    def check_external_control(self):
        with self.mu:
            age=time.monotonic()-self.external_joint_at
            detail=dict(self.external_joint_info)
        if age<1:
            raise RuntimeError(f'{self.side} arm on {self.interface}: external joint command '
                               f'{detail.get("can_id","unknown")} from {detail.get("source","unknown")} '
                               f'({age:.3f}s ago). Stop control of this arm before policy execution')

    def images(self,head_only):
        now=time.monotonic();images={}
        with self.mu:
            for role in self.config['cameras']:
                if head_only and role!='head':
                    images[role]=np.zeros((480,640,3),np.uint8);continue
                value=self.latest.get(role)
                if not value or now-value[1]>self.config['limits']['camera_max_age_s']:
                    raise RuntimeError(f'{role} camera is missing or stale')
                images[role]=value[0].copy()
        return images

    def observe(self, *, allow_target_rejected=False):
        with self.mu:
            if any(time.monotonic()-self.rx.get(key,0)>self.config['limits']['feedback_max_age_s']
                   for key in (0x2a1,0x2a2,0x2a3,0x2a4,0x2a8)):
                raise RuntimeError('Incomplete or stale right-arm CAN pose/status/gripper frames')
        pose=self.arm.GetArmEndPoseMsgs(); grip=self.arm.GetArmGripperMsgs();status=self.arm.GetArmStatus()
        age=self.config['limits']['feedback_max_age_s']
        for label,msg in (('EEF',pose),('gripper',grip),('status',status)):
            timestamp=float(getattr(msg,'time_stamp',0))
            if getattr(msg,'Hz',0)<=0 or timestamp<=0 or not 0<=time.time()-timestamp<=age:
                raise RuntimeError(f'Right-arm {label} feedback is stale; check CAN power/wiring')
        arm_status=status.arm_status.arm_status
        self.last_status_code=int(getattr(arm_status,'value',arm_status))
        self.last_feedback_time=min(float(msg.time_stamp) for msg in (pose,grip,status))
        if self.last_status_code==4:
            if not allow_target_rejected:
                raise TargetRejected('Piper rejected Cartesian target: TARGET_POS_EXCEEDS_LIMIT (0x04)')
        elif self.last_status_code!=0:
            raise RuntimeError(f'Piper reports arm fault: {status.arm_status.arm_status}')
        e=pose.end_pose
        xyz=[e.X_axis*1e-6,e.Y_axis*1e-6,e.Z_axis*1e-6]
        rpy=np.deg2rad(np.array([e.RX_axis,e.RY_axis,e.RZ_axis])*1e-3)
        width=float(grip.gripper_state.grippers_angle)*1e-6
        value=pose_vector(np.r_[xyz,rpy],width,self.config)
        value[3:7]=self.quaternion_continuity.apply(value[3:7])
        return value

    def check_enable_ready(self):
        self.observe(allow_target_rejected=True)
        self.check_external_control()

    def ensure_enabled(self,active,emit):
        """Called only by explicit Run/resume, before any Cartesian target."""
        deadline=time.monotonic()+5;last_request=0;announced=False
        while active():
            self.check_enable_ready()
            low=self.arm.GetArmLowSpdInfoMsgs()
            timestamp=float(getattr(low,'time_stamp',0))
            fresh=getattr(low,'Hz',0)>0 and 0<=time.time()-timestamp<=self.config['limits']['feedback_max_age_s']
            with self.mu:
                fresh=fresh and all(time.monotonic()-self.rx.get(0x260+i,0)<=self.config['limits']['feedback_max_age_s'] for i in range(1,7))
            missing=[i for i in range(1,7) if not getattr(low,f'motor_{i}').foc_status.driver_enable_status]
            if fresh and not missing:
                emit('arm_enabled',side=self.side,motors=6)
                return True
            if time.monotonic()>=deadline:
                raise RuntimeError(f'{self.side} arm enable timed out; disabled motors={missing}, fresh_motor_feedback={fresh}. Check power, emergency stop and controller status')
            if fresh and time.monotonic()-last_request>=.1:
                if not active():return False
                self.check_enable_ready()
                if not announced:
                    emit('arm_enabling',side=self.side,motors=missing);announced=True
                self.arm.EnableArm(7)
                last_request=time.monotonic()
            time.sleep(.02)
        return False

    def preflight_send(self):
        self.check_external_control()
        low=self.arm.GetArmLowSpdInfoMsgs()
        if not all(getattr(low,f'motor_{i}').foc_status.driver_enable_status for i in range(1,7)):
            raise RuntimeError(f'{self.side} arm lost enable during execution; session stopped. Prepare and Run again to enable before motion')
    def send(self,target):
        self.preflight_send()
        if self.config.get('ik_mode')=='local':
            if 'joint_sdk' not in target:raise RuntimeError('Local IK requires a validated joint target')
            self.arm.MotionCtrl_2(0x01,0x01,self.config['limits']['speed_percent'],0x00)
            self.arm.JointCtrl(*target['joint_sdk'])
            return
        self.arm.MotionCtrl_2(0x01,0x00,self.config['limits']['speed_percent'],0x00)
        self.arm.EndPoseCtrl(*target['cartesian_sdk'])

    def send_gripper(self,target):
        # A rejected Cartesian target must not trigger its gripper action.
        self.observe()
        self.check_external_control()
        self.arm.GripperCtrl(round(target['gripper_m']*1e6),self.config['gripper_effort'],0x01,0)

    def hold(self):
        if self.config.get('ik_mode')=='local':
            self.preflight_send()
            self.observe(allow_target_rejected=True)
            msg=self.arm.GetArmJointMsgs()
            if msg.Hz<=0 or not 0<=time.time()-msg.time_stamp<=self.config['limits']['feedback_max_age_s']:
                raise RuntimeError('Stale joint feedback; cannot request measured-joint hold')
            values=[int(getattr(msg.joint_state,f'joint_{i}')) for i in range(1,7)]
            self.arm.MotionCtrl_2(0x01,0x01,self.config['limits']['speed_percent'],0x00)
            self.arm.JointCtrl(*values)
            return
        # Cancel the outstanding Cartesian target with the measured current pose.
        # observe() returns TCP; convert back even when holding current pose.
        target=controller_pose(self.observe(allow_target_rejected=True),self.config)
        self.arm.EndPoseCtrl(*target)

    def close(self):
        self.closing.set()
        for pipeline in self.pipelines.values():
            try:pipeline.stop()
            except Exception:pass
        for t in self.threads:t.join(timeout=1)
        if self.bus:self.bus.close();self.bus=None
        if self.arm is not None:
            # SDK disconnect only. Never call an adapter's safe_disconnect/home.
            self.arm.DisconnectPort()
        if self.lock:self.lock.close();self.lock=None
