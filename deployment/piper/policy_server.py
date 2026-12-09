"""Model-only HTTP worker. No Piper SDK or camera access."""
import argparse
import base64
import dataclasses
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import sys
from checkpoint_config import resolve_state_input
from common import ROOT,read_config,local_path,checkpoint_status,checkpoint_root,norm_path

def main():
    args=argparse.ArgumentParser();args.add_argument('--device',default='cuda:0');args.add_argument('--state-input',choices=('auto','on','off'),default=None);args=args.parse_args()
    config=read_config()
    if not (checkpoint_root(config)/'asset_manifest.json').is_file():
        from register_checkpoint import register
        print('Registering operator-selected checkpoint assets',flush=True)
        register(config)
    checked=checkpoint_status(config,full=True)
    if not checked['ready'] or not checked.get('full_hash_verified'):
        raise RuntimeError(f'Checkpoint is not ready: {checked}')
    snapshot=ROOT/'runtime/tate_training'
    for path in reversed([ROOT/'runtime/site-packages',snapshot,snapshot/'thirdparty/openpi/src',
                          snapshot/'thirdparty/openpi/packages/openpi-client/src']):
        sys.path.insert(0,str(path))
    os.environ['OPENPI_DATA_HOME']=str(ROOT/'runtime/cache/openpi')
    import numpy as np
    from PIL import Image
    from openpi.policies import policy_config
    from openpi.shared import normalize
    from training.arx_eef_config import build_config
    norm=norm_path(config)
    asset_id=config['asset_id']
    if asset_id=='auto':
        asset_id=('local/'+checkpoint_root(config).name) if norm.parent==checkpoint_root(config) else str(norm.parent.relative_to(checkpoint_root(config)/'assets'))
    training=build_config(repo_id=asset_id,exp_name=config['name'],model='pi05',
        low_mem=False,batch_size=1,num_train_steps=1,num_workers=0,wandb_enabled=False)
    state_config=resolve_state_input(checkpoint_root(config),args.state_input or config.get('state_input','on'))
    model_options={'pytorch_compile_mode':None,'discrete_state_input':state_config['discrete_state_input']}
    if state_config['max_token_len'] is not None:model_options['max_token_len']=state_config['max_token_len']
    training=dataclasses.replace(training,model=dataclasses.replace(training.model,**model_options))
    print('STATE_INPUT_CONFIG '+json.dumps(state_config),flush=True)
    root=checkpoint_root(config)
    policy=policy_config.create_trained_policy(training,root,default_prompt=config['prompt'],
        norm_stats=normalize.load(norm.parent),
        sample_kwargs={'num_steps':10},pytorch_device=args.device)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,value):
            data=json.dumps(value,allow_nan=False).encode();self.send_response(code)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if self.path=='/healthz':self.reply(200,{'ok':True,'contract':config['name'],'action_dim':16,'horizon':50,'state_input':state_config})
            else:self.reply(404,{'error':'Not found'})
        def do_POST(self):
            if self.path not in ('/infer','/smoke'):self.reply(404,{'error':'Not found'});return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<=length<=6000000:raise ValueError('Invalid request size')
                raw=json.loads(self.rfile.read(length)) if length else {}
                if self.path=='/smoke':
                    state=np.array([0,0,0,0,0,0,1,0,.25,.15,.2,0,0,0,1,0],np.float32)
                    images={k:np.zeros((480,640,3),np.uint8) for k in ('head','left','right')};mask=[True]*3
                else:
                    state=np.asarray(raw['state'],np.float32);mask=raw['image_mask'];images={}
                    if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Expected 16 finite EEF state values')
                    if mask not in ([True,True,True],[True,False,False]):raise ValueError('Invalid image mask')
                    for role in ('head','left','right'):
                        encoded=base64.b64decode(raw['images'][role],validate=True)
                        with Image.open(io.BytesIO(encoded)) as frame:
                            if frame.size!=(640,480):raise ValueError('Expected 640x480 RGB')
                            images[role]=np.asarray(frame.convert('RGB'),np.uint8)
                prompt=raw.get('prompt',config['prompt'])
                if not isinstance(prompt,str) or not 1<=len(prompt.strip())<=1000:raise ValueError('Invalid prompt')
                inputs={'images':dict(zip(('cam_high','cam_left_wrist','cam_right_wrist'),images.values())),
                        'state':state,'image_mask':np.asarray(mask,bool),'prompt':prompt.strip()}
                result=policy.infer(inputs);actions=np.asarray(result['actions'],np.float32)
                if actions.shape!=(50,16) or not np.isfinite(actions).all():raise RuntimeError('Invalid EEF action output')
                self.reply(200,{'actions':actions.tolist(),'timing':result.get('policy_timing',{})})
            except Exception as exc:self.reply(400,{'error':str(exc)})
        def log_message(self,*args):pass
    print('POLICY_READY',flush=True)
    HTTPServer(('127.0.0.1',config['policy_port']),Handler).serve_forever()

if __name__=='__main__':main()
