"""Read cached SDK/CAN feedback for logs only; never sends robot commands."""
import math
import time
from eef import pose_vector, error

def finite(value):
    value=float(value)
    return value if math.isfinite(value) else None

def snapshot(hardware,target):
    result={}
    controllers=getattr(hardware,'controllers',{hardware.side:hardware} if hasattr(hardware,'side') else {})
    for side,h in controllers.items():
        value={'side':side,'interface':getattr(h,'interface',None),'errors':{}}
        result[side]=value
        def read(label,operation):
            try:operation()
            except Exception as exc:value['errors'][label]=str(exc)
        def timing(label,msg):
            timestamp=finite(getattr(msg,'time_stamp',0))
            value.setdefault('feedback',{})[label]={'wall_time_s':timestamp,
                'age_s':finite(time.time()-timestamp) if timestamp else None,
                'hz':finite(getattr(msg,'Hz',0))}
        def status():
            msg=h.arm.GetArmStatus();s=msg.arm_status;timing('status',msg)
            value['status']={}
            for name in ('ctrl_mode','arm_status','mode_feed','teach_status','motion_status','trajectory_num','err_code'):
                field=getattr(s,name,None)
                value['status'][name]=None if field is None else {'code':int(field),'text':str(field)}
            flags=getattr(s,'err_status',None)
            value['joint_angle_limit']=[getattr(flags,f'joint_{i}_angle_limit',None) for i in range(1,7)]
            value['joint_communication_error']=[getattr(flags,f'communication_status_joint_{i}',None) for i in range(1,7)]
        def joints():
            msg=h.arm.GetArmJointMsgs();timing('joints',msg)
            value['joint_deg']=[finite(getattr(msg.joint_state,f'joint_{i}')*.001) for i in range(1,7)]
        def motors():
            msg=h.arm.GetArmLowSpdInfoMsgs();timing('motors',msg)
            fields=('driver_enable_status','voltage_too_low','motor_overheating','driver_overcurrent',
                    'driver_overheating','collision_status','driver_error_status','stall_status')
            value['motors']={str(i):{name:getattr(getattr(msg,f'motor_{i}').foc_status,name,None) for name in fields} for i in range(1,7)}
        def pose():
            msg=h.arm.GetArmEndPoseMsgs();timing('pose',msg);e=msg.end_pose
            xyz=[getattr(e,name)*1e-6 for name in ('X_axis','Y_axis','Z_axis')]
            rpy=[getattr(e,name)*.001 for name in ('RX_axis','RY_axis','RZ_axis')]
            value['controller_pose_m_deg']=xyz+rpy
            grip=h.arm.GetArmGripperMsgs();timing('gripper',grip)
            width=grip.gripper_state.grippers_angle*1e-6;value['gripper_width_m']=finite(width)
            tcp=pose_vector(xyz+[math.radians(x) for x in rpy],width,h.config)
            value['measured_tcp']=tcp.tolist()
            goal=target.get('arms',{}).get(side,target)
            value['target_tcp']=goal['eef'];value['target_controller_sdk']=goal['cartesian_sdk']
            sdk=goal['cartesian_sdk'];value['target_controller_m_deg']=[x*1e-6 for x in sdk[:3]]+[x*.001 for x in sdk[3:]]
            distance,angle=error(goal['eef'],tcp)
            value['tcp_error_mm']=distance*1000;value['rotation_error_deg']=angle
        for label,operation in (('status',status),('joints',joints),('motors',motors),('pose',pose)):read(label,operation)
        with h.mu:
            now=time.monotonic()
            value['can_age_s']={hex(k):finite(now-h.rx[k]) if k in h.rx else None
                for k in (0x2a1,0x2a2,0x2a3,0x2a4,0x2a5,0x2a6,0x2a7,0x2a8,*range(0x261,0x267))}
    return result

def safe_snapshot(hardware,target):
    try:return snapshot(hardware,target)
    except Exception as exc:return {'diagnostic_error':str(exc)}
