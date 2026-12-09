"""Resolve and cross-check the checkpoint's saved state-token contract."""
from __future__ import annotations
import json
from pathlib import Path

STATE_INPUT_MODES=('auto','on','off')
CONFIG_FILES=('metadata.pt','inference_config.json','policy_input_config.json')

def config_fingerprint(root: Path) -> tuple:
    return tuple((name,p.stat().st_size,p.stat().st_mtime_ns)
                 for name in CONFIG_FILES if (p:=root/name).is_file())

def load_metadata_model(path):
    import torch
    from flax.nnx.filterlib import Nothing
    # The training config contains this Flax filter type. No unrestricted pickle.
    with torch.serialization.safe_globals([Nothing]):
        return torch.load(path,map_location='cpu',weights_only=True)['config']['model']

def validate(value,source):
    if not isinstance(value,dict):raise ValueError(f'Invalid model configuration: {source}')
    if value.get('pi05',True) is not True or value.get('model','pi05')!='pi05':
        raise ValueError('This deployment requires a Pi0.5 checkpoint')
    if type(value.get('discrete_state_input')) is not bool:
        raise ValueError(f'discrete_state_input must be boolean in {source}')
    length=value.get('max_token_len')
    if length is not None and (type(length) is not int or length<1):
        raise ValueError(f'max_token_len must be a positive integer in {source}')
    if value.get('action_dim',32)!=32 or value.get('action_horizon',50)!=50:
        raise ValueError(f'Expected internal action_dim=32 and action_horizon=50: {source}')
    return value

def read_model_config(root: Path) -> tuple[dict,str]:
    saved={};sources=[]
    for name in CONFIG_FILES:
        path=root/name
        if not path.is_file():continue
        value=load_metadata_model(path) if name=='metadata.pt' else json.loads(path.read_text())
        if name=='policy_input_config.json' and value.get('schema')!='tate.arx_eef.policy_inputs.v1':
            raise ValueError(f'Unrecognized policy input schema: {path}')
        validate(value,path)
        for key in ('discrete_state_input','max_token_len','action_dim','action_horizon'):
            if value.get(key) is None:continue
            if key in saved and saved[key]!=value[key]:
                raise ValueError(f'Conflicting {key} between checkpoint configurations: {path}')
            saved[key]=value[key]
        sources.append(str(path))
    return saved,' + '.join(sources) if sources else 'legacy default (no saved model configuration)'

def resolve_state_input(root: Path, mode: str='auto') -> dict:
    if mode not in STATE_INPUT_MODES:raise ValueError('State input mode must be auto, on or off')
    saved,source=read_model_config(root);enabled=saved.get('discrete_state_input',False)
    if mode!='auto':
        requested=mode=='on'
        if saved and requested!=enabled:
            raise ValueError('Selected state input conflicts with saved checkpoint configuration; use auto')
        enabled=requested
        if not saved:source=f'explicit {mode} selection'
    return {'discrete_state_input':enabled,'source':source,'max_token_len':saved.get('max_token_len')}
