"""Register operator-supplied weights and normalization; disk only, no inference/hardware."""
import json
import math
from common import read_config,checkpoint_root,norm_path,sha256,checkpoint_status

def register(config):
    root=checkpoint_root(config);norm=norm_path(config)
    initial=checkpoint_status(config)
    if not initial.get('model_complete'):raise ValueError('Checkpoint weights are incomplete or malformed')
    stats=json.loads(norm.read_text())['norm_stats']
    for key in ('state','actions'):
        for name in ('mean','std','q01','q99'):
            values=stats[key][name]
            if len(values)!=16 or not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in values):
                raise ValueError(f'{key}.{name} must contain 16 finite values')
    manifest={'contract':{k:config[k] for k in ('name','frame','tcp_offset_m','action_dim')},
              'model_sha256':sha256(root/'model.safetensors'),'norm_sha256':sha256(norm)}
    path=root/'asset_manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n')
    status=checkpoint_status(config,full=True)
    if not status['ready']:raise RuntimeError(f'Checkpoint registration failed: {status}')
    return status

def main():
    print(json.dumps(register(read_config()),indent=2))
if __name__=='__main__':main()
