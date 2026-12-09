"""Host-local CAN role resolution; sysfs reads only, no CAN activation/transmission."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import socket
from datetime import datetime, timezone
from .errors import ConfigError

BINDING_PATH = Path('state/hardware_setup/can_binding.json')
ROLES = ('left', 'right')

def load_binding(root: Path):
    root = Path(root).resolve()
    path = root / BINDING_PATH
    for part in (path, *path.parents):
        if part == root: break
        if part.is_symlink(): raise ConfigError('CAN binding path must not contain symlinks')
    if not path.exists(): return None
    raw = path.read_bytes()
    if len(raw) > 32768: raise ConfigError('CAN binding is too large')
    try: value = json.loads(raw)
    except (ValueError, UnicodeError) as e: raise ConfigError('Invalid CAN binding JSON') from e
    if isinstance(value, dict) and 'system_mapping_path' in value:
        if value['system_mapping_path'] != '/etc/piper/can-map.json':
            raise ConfigError('Unsupported system CAN mapping path')
        path = Path(value['system_mapping_path'])
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ConfigError('System CAN mapping must not contain symlinks')
        try:
            raw = path.read_bytes()
            if len(raw) > 32768: raise ConfigError('System CAN mapping is too large')
            value = json.loads(raw)
        except (OSError, ValueError, UnicodeError) as e:
            raise ConfigError('System CAN mapping is unavailable or invalid') from e
    if not isinstance(value, dict) or value.get('schema_version') != 1 or value.get('enabled') is not True:
        raise ConfigError('CAN binding must be explicitly enabled with schema_version=1')
    if value.get('hostname') != socket.gethostname():
        raise ConfigError('CAN binding belongs to a different host')
    roles = value.get('roles')
    if not isinstance(roles, dict) or set(roles) != set(ROLES):
        raise ConfigError('CAN binding requires exactly left and right identities')
    if any(not isinstance(s,str) or not re.fullmatch(r'[0-9A-Fa-f]{24}',s) for s in roles.values()):
        raise ConfigError('CAN binding contains an invalid adapter serial')
    if roles['left'] == roles['right']: raise ConfigError('Left and right CAN identities must differ')
    return {'document': value, 'sha256': hashlib.sha256(raw).hexdigest(), 'path':str(path if path.is_absolute() and path == Path('/etc/piper/can-map.json') else BINDING_PATH)}

def inventory(net_root=Path('/sys/class/net')):
    devices = []
    for p in sorted(Path(net_root).glob('can*')):
        if not re.fullmatch(r'can[0-9]+',p.name): continue
        device = (p/'device').resolve()
        for parent in (device, *device.parents):
            if (parent/'idVendor').exists():
                try:
                    serial = (parent/'serial').read_text().strip()
                    state = (p/'operstate').read_text().strip()
                    vendor = (parent/'idVendor').read_text().strip()
                    product = (parent/'idProduct').read_text().strip()
                except OSError: break
                devices.append({'interface':p.name,'serial':serial,'usb_path':parent.name,
                    'usb_interface':device.name,'state':state,'vendor':vendor,'product':product})
                break
    return devices

def resolve_can(root: Path, fallback: dict, *, devices=None):
    binding = load_binding(root)
    if binding is None:
        return {'mode':'profile_default','interfaces':dict(fallback),'binding':None}
    devices = inventory() if devices is None else devices
    selected = {}
    for role, serial in binding['document']['roles'].items():
        matches = [d for d in devices if d.get('serial') == serial]
        if len(matches) != 1:
            raise ConfigError(f'CAN {role}: expected exactly one adapter {serial}, found {len(matches)}; no fallback to can0/can1')
        d = matches[0]
        if (d.get('vendor'),d.get('product')) != ('1d50','606f'):
            raise ConfigError('CAN adapter type does not match the confirmed candleLight device')
        if not re.fullmatch(r'can[0-9]+',d.get('interface','')):
            raise ConfigError('Invalid resolved CAN interface')
        selected[role] = dict(d)
    if selected['left']['interface'] == selected['right']['interface']:
        raise ConfigError('Left and right resolved to the same CAN interface')
    return {'mode':'host_usb_serial','interfaces':{r:selected[r]['interface'] for r in ROLES},
            'devices':selected,'binding':binding,'resolved_at':datetime.now(timezone.utc).isoformat(),
            'hardware_activated':False,'can_frames_sent':0}

def collection_environment(root, environment):
    env = dict(environment)
    result = resolve_can(root, {'left':env['LEFT_CAN_NAME'],'right':env['RIGHT_CAN_NAME']})
    if result['mode']=='host_usb_serial':
        for side in ROLES:
            env[side.upper()+'_CAN_NAME']=result['interfaces'][side]
            env[side.upper()+'_CAN_USB_ADDRESS']=result['devices'][side]['serial']
        env['EXPECTED_CAN_INTERFACES']=' '.join(result['interfaces'][s] for s in ROLES)
    return env, result
