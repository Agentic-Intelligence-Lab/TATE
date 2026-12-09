"""Shared field-specific session validation, without hardware/model imports."""
import math

FIELDS=('prompt','head_only','fps','steps','threshold')
OPTIONAL_FIELDS=('speed_percent','gripper_wait','ik_mode','joint_filter','left_gripper_close_percent')

def validate_options(raw):
    if not isinstance(raw,dict):raise ValueError('Session settings must be an object')
    if not set(FIELDS)<=set(raw) or set(raw)-set(FIELDS)-set(OPTIONAL_FIELDS):
        missing=[k for k in FIELDS if k not in raw]
        raise ValueError('Missing session settings: '+', '.join(missing) if missing else 'Unexpected session settings')
    result=dict(raw)
    result.setdefault('speed_percent',10)
    result.setdefault('gripper_wait',False)
    result.setdefault('ik_mode','controller')
    result.setdefault('joint_filter',True)
    result.setdefault('left_gripper_close_percent',100)
    if type(result['joint_filter']) is not bool:raise ValueError('Adaptive joint filter must be ON or OFF')
    if result['ik_mode'] not in ('controller','local'):raise ValueError('IK mode must be controller or local')
    if type(result['speed_percent']) is not int or not 1<=result['speed_percent']<=100:
        raise ValueError('Motion speed (%) must be an integer between 1 and 100')
    if type(result['gripper_wait']) is not bool:
        raise ValueError('Gripper wait must be ON or OFF')
    prompt=result['prompt']
    if not isinstance(prompt,str) or not 1<=len(prompt.strip())<=1000:
        raise ValueError('Prompt must contain 1–1000 non-blank characters')
    if type(result['head_only']) is not bool:raise ValueError('Head-only input must be ON or OFF')
    for key,label,low,high in (('left_gripper_close_percent','Left gripper closure (%)',0,100),('fps','Action pacing (Hz)',1,50),('threshold','Gripper close threshold',0,1)):
        value=result[key]
        try:number=float(value)
        except (TypeError,ValueError):number=float('nan')
        if isinstance(value,bool) or not math.isfinite(number) or not low<=number<=high:
            raise ValueError(f'{label} must be between {low} and {high}; received {value!r}')
        result[key]=number
    if type(result['steps']) is not int or not 1<=result['steps']<=50:
        raise ValueError(f'Steps per inference must be an integer between 1 and 50; received {result["steps"]!r}')
    result['prompt']=prompt.strip()
    return result
