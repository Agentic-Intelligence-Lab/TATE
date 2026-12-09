"""Disk-only contract checks. Importing this module never touches hardware."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
CANONICAL_LEFT = [0, 0, 0, 0, 0, 0, 1, 0]

def read_config():
    config = json.loads((ROOT/'config.json').read_text())
    if (config['active_sides'] != ['right'] or config['frame'] != 'piper_right_base'
            or config['rotation'] != 'quaternion_xyzw' or config['action_dim'] != 16
            or config['pose_semantics'] != 'TCP in Piper right base, local end-frame offset'
            or config.get('tcp_offset_m') != [0, 0, 0.145]):
        raise ValueError('This checkpoint requires the reviewed right-only Piper controller EEF contract')
    return config

def checkpoint_root(config):
    # The operator-configured checkpoint may live outside the deployment tree.
    return Path(config['checkpoint']).expanduser().resolve() if Path(config['checkpoint']).is_absolute() else local_path(config['checkpoint'])

def norm_path(config):
    root = checkpoint_root(config)
    if (root/'norm_stats.json').is_file():
        return root/'norm_stats.json'
    if config['asset_id'] != 'auto':
        return root/'assets'/config['asset_id']/'norm_stats.json'
    found = list((root/'assets').glob('**/norm_stats.json'))
    if len(found) != 1:
        raise ValueError(f'Expected exactly one assets/**/norm_stats.json, found {len(found)}')
    return found[0]

def selected_checkpoint(config,value):
    if not isinstance(value,str) or not value.strip():raise ValueError('Checkpoint directory is required')
    root=Path(value.strip()).expanduser()
    if not root.is_absolute():raise ValueError('Use an absolute checkpoint path on this Piper host')
    root=root.resolve()
    if not root.is_dir() or not (root/'model.safetensors').is_file():
        raise ValueError('Checkpoint directory must contain model.safetensors')
    candidate=dict(config,checkpoint=str(root),asset_id='auto')
    norm=norm_path(candidate)
    if not norm.is_file():raise ValueError('Checkpoint normalization file is missing')
    return candidate

def local_path(relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Expected deployment-relative path')
    target = ROOT/p
    if any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError('Deployment paths cannot contain symbolic links')
    return target

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()

def checkpoint_status(config, *, full=False):
    root = checkpoint_root(config)
    model = root/'model.safetensors'
    try:
        norm = norm_path(config)
    except ValueError as exc:
        return {'checkpoint':str(root), 'ready':False, 'error':str(exc)}
    result = {'checkpoint':str(root), 'ready':False, 'model_present':model.is_file(),
              'norm_present':norm.is_file(), 'tokenizer_present':local_path(config['tokenizer']).is_file()}
    try:
        with model.open('rb') as stream:
            length = int.from_bytes(stream.read(8),'little')
            if not 2 <= length <= 16000000:
                raise ValueError('Invalid safetensors header')
            header = json.loads(stream.read(length))
        ends = [v['data_offsets'][1] for k,v in header.items() if k!='__metadata__']
        result['model_complete'] = bool(ends) and model.stat().st_size == 8+length+max(ends)
        manifest = json.loads((root/'asset_manifest.json').read_text())
        result['provenance_present'] = manifest['contract']=={'name':config['name'], 'frame':config['frame'], 'tcp_offset_m':config['tcp_offset_m'], 'action_dim':config['action_dim']}
        if full:
            for path,key in ((model,'model_sha256'),(norm,'norm_sha256')):
                if sha256(path)!=manifest[key]:
                    raise ValueError(f'Asset hash mismatch: {path.name}')
            result['full_hash_verified'] = True
        result['ready'] = all(result.get(k) for k in ('model_complete','norm_present','tokenizer_present','provenance_present'))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        result['error']=str(exc)
    return result
