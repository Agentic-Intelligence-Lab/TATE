"""Independent loopback console. Merely starting it opens no robot or cameras."""
import argparse
import hashlib
import re
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
from urllib.request import Request,urlopen
from urllib.parse import urlsplit
from common import ROOT,read_config,checkpoint_status,checkpoint_root,selected_checkpoint
from execution_options import validate_options

def checkpoint_test_directory(config):
    """Group new evaluation artifacts by checkpoint, without moving old records."""
    checkpoint=checkpoint_root(config)
    name=re.sub(r'[^\w.\-]+','_',checkpoint.name).strip('.') or 'checkpoint'
    bucket=ROOT/'runs'/name
    identity=bucket/'checkpoint.json'
    if bucket.exists():
        try:same=json.loads(identity.read_text()).get('checkpoint')==str(checkpoint)
        except (OSError,ValueError):same=False
        if not same:
            # Different checkpoint paths often have the same step number/name.
            suffix=hashlib.sha256(str(checkpoint).encode()).hexdigest()[:10]
            bucket=ROOT/'runs'/(name+'__'+suffix)
    bucket.mkdir(parents=True,exist_ok=True)
    identity=bucket/'checkpoint.json'
    if identity.exists():
        if json.loads(identity.read_text()).get('checkpoint')!=str(checkpoint):
            raise ValueError('Checkpoint recording-folder identity mismatch')
    else:
        identity.write_text(json.dumps({'checkpoint':str(checkpoint)},indent=2)+'\n')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run=bucket/stamp;run.mkdir()
    return run

class Manager:
    def __init__(self):
        self.camera_challenge=None;self.arm_mode="single";self.recording_status={};self.run_directory=None;self.tracking_governor_status={};self.preview=None;self.preview_detail={};self.config=read_config();self.policy=None;self.runner=None;self.runner_kind=None;self.phase='idle';self.worker=False
        self.logs=deque(maxlen=400);self.detail={};self.mu=threading.RLock()
        self.policy_ready=False;self.state_input=None;self.command_mu=threading.Lock()
        (ROOT/'runs').mkdir(exist_ok=True);self.log=None

    def message(self,text):
        with self.mu:
            text=str(text).strip();self.logs.append(text)
            if self.log:self.log.write(text+'\n');self.log.flush()

    def monitor(self,process,kind):
        for line in process.stdout:
            self.message(line)
            with self.mu:
                if kind=='preview':
                    try:preview_event=json.loads(line)
                    except ValueError:continue
                    if self.preview is process:self.preview_detail=preview_event
                if kind=='policy' and line.strip()=='POLICY_READY':self.policy_ready=True;self.worker=False
                if kind in ('runner','reset'):
                    try:event=json.loads(line)
                    except ValueError:continue
                    name=event.get('event')
                    if isinstance(name,str) and name.startswith('recording_'):
                        self.recording_status=dict(event,recording=name=='recording_started')
                    if name=='tracking_governor':self.tracking_governor_status=event
                    if name in ('reset_started','reset_progress') and self.phase!='stopping':self.phase='resetting'
                    if name in ('reset_done','reset_stopped'):self.phase='idle'
                    if name in ('prepared','running','paused','restoring','fault'):
                        self.phase=name
                    if name=='hold_failed' and self.detail.get('event')=='fault':
                        # A cleanup failure must not hide the original execution fault.
                        self.detail['hold_error']=event.get('message')
                    elif name in ('prepared','tracking','reference','fault','hold_failed','watchdog','reset_started','reset_progress','reset_done','reset_stopped','tracking_governor'):
                        self.detail=event
                    if name=='closed' and self.phase!='fault':self.phase='idle'
        code=process.wait()
        with self.mu:
            if kind=='policy':
                self.policy_ready=False
                self.worker=False
            elif kind in ('runner','reset') and self.phase!='fault':self.phase='idle' if code==0 else 'fault'
        self.message(f'{kind} exited: {code}')

    def spawn(self,args,kind):
        env=dict(os.environ)
        for key in ('PYTHONHOME','LD_PRELOAD','LD_LIBRARY_PATH'):env.pop(key,None)
        env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(ROOT),
            OPENPI_DATA_HOME=str(ROOT/'runtime/cache/openpi'))
        process=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,bufsize=1)
        threading.Thread(target=self.monitor,args=(process,kind),daemon=True).start()
        return process

    def stop_preview(self):
        if self.preview is not None and self.preview.poll() is None:
            self.preview.stdin.write(json.dumps({'action':'stop'})+'\n');self.preview.stdin.flush()
            try:self.preview.wait(timeout=8)
            except subprocess.TimeoutExpired:
                raise ValueError('Camera preview is still closing; wait before preparing or resetting')
        self.preview=None;self.preview_detail={}

    def action(self,name,body):
        with self.command_mu:
            with self.mu:
                active=self.runner is not None and self.runner.poll() is None
                if name in ('camera_conflicts','terminate_camera_owners'):
                    if active:raise ValueError('Stop the hardware session before resolving camera conflicts')
                    exclude=[os.getpid()]+[p.pid for p in (self.preview,self.policy,self.runner) if p is not None and p.poll() is None]
                    command=[self.config['robot_python'],str(ROOT/'camera_conflicts.py')]
                    if name=='camera_conflicts':
                        result=subprocess.run(command+['--exclude',*map(str,exclude)],capture_output=True,text=True,timeout=12)
                        if result.returncode:raise ValueError(result.stderr[-1500:])
                        info=json.loads(result.stdout);nonce=secrets.token_urlsafe(24)
                        self.camera_challenge={'nonce':nonce,'expires':time.monotonic()+90,'owners':info['owners']}
                        return dict(info,confirmation=nonce)
                    challenge=self.camera_challenge
                    if not challenge or body.get('confirmation')!=challenge['nonce'] or time.monotonic()>challenge['expires']:
                        raise ValueError('Confirmation expired; inspect camera owners again')
                    self.camera_challenge=None
                    result=subprocess.run(command+['--terminate'],input=json.dumps(challenge['owners']),capture_output=True,text=True,timeout=15)
                    if result.returncode:raise ValueError(result.stderr[-1500:])
                    info=json.loads(result.stdout);self.message('User-confirmed camera owners terminated: '+str(info['terminated']))
                    return info
                elif name=='preview_start':
                    if active:raise ValueError('Stop the hardware session before starting independent preview')
                    if self.preview is not None and self.preview.poll() is None:return
                    self.preview_detail={}
                    self.preview=self.spawn([self.config['robot_python'],str(ROOT/'camera_preview.py')],'preview')
                elif name=='preview_stop':
                    self.stop_preview()
                elif name=='load':
                    if active or self.worker:raise ValueError('A session or model operation is already active')
                    requested=body.get('checkpoint_path',self.config.get('checkpoint'))
                    mode=body.get('state_input',self.config.get('state_input','on'))
                    if self.policy and self.policy.poll() is None:
                        if (requested and Path(requested).expanduser().resolve()!=checkpoint_root(self.config)) or mode!=self.state_input:
                            raise ValueError('Unload the current model before changing checkpoint or state-input mode')
                        if self.policy_ready:return
                        raise ValueError('Policy is still loading')
                    # Preserve current disk settings (workspace, recording, etc.)
                    # when selecting a model. The server cache may predate edits.
                    latest=read_config()
                    if requested and requested!=latest.get('checkpoint'):
                        candidate=selected_checkpoint(latest,requested)
                        temporary=ROOT/'config.json.tmp';temporary.write_text(json.dumps(candidate,indent=2)+'\n')
                        temporary.replace(ROOT/'config.json');latest=candidate
                    self.config=latest
                    if mode not in ('on','off'):raise ValueError('State input must be on or off')
                    self.state_input=mode
                    self.worker=True
                    try:
                        self.policy=self.spawn([self.config['model_python'],str(ROOT/'policy_server.py'),'--state-input',mode],'policy')
                    except Exception:
                        self.worker=False
                        raise
                    self.message('Loading the reviewed EEF checkpoint; no hardware access')
                elif name=='unload':
                    if active:raise ValueError('Stop the hardware session before unloading')
                    if self.policy and self.policy.poll() is None:self.policy.terminate()
                elif name=='smoke':
                    if active or self.worker or not self.policy_ready:raise ValueError('Load model first; stop any hardware session')
                    self.worker=True
                    def smoke():
                        try:
                            req=Request(f"http://127.0.0.1:{self.config['policy_port']}/smoke",data=b'{}',headers={'Content-Type':'application/json'})
                            with urlopen(req,timeout=90) as r:result=json.load(r)
                            self.message('Synthetic EEF inference finished; shape='+str([len(result['actions']),len(result['actions'][0])]))
                        except Exception as exc:self.message('Synthetic inference failed: '+str(exc))
                        finally:
                            with self.mu:self.worker=False
                    threading.Thread(target=smoke,daemon=True).start()
                elif name=='prepare':
                    if active or self.worker or not self.policy_ready:raise ValueError('Load the model and finish the previous session first')
                    latest=read_config()
                    if checkpoint_root(latest)!=checkpoint_root(self.config):
                        raise ValueError('Checkpoint changed on disk; unload and reload before preparing')
                    self.config=latest
                    options=validate_options(dict({k:body.get(k) for k in ('prompt','head_only','fps','steps','threshold')},
                        speed_percent=body.get('speed_percent',self.config.get('limits',{}).get('speed_percent',20)),
                        gripper_wait=body.get('gripper_wait',False),ik_mode=body.get('ik_mode','controller'),
                        joint_filter=body.get('joint_filter',True),
                        left_gripper_close_percent=body.get('left_gripper_close_percent',100)))
                    arm_mode=body.get('arm_mode','single')
                    if arm_mode not in ('single','bimanual'):raise ValueError('Arm mode must be single or bimanual')
                    record_video=body.get('record_video',self.config.get('record_video_default',True))
                    if type(record_video) is not bool:raise ValueError('Save head video must be ON or OFF')
                    self.stop_preview()
                    run=checkpoint_test_directory(self.config)
                    options.update(record_video=record_video,record_directory=str(run),arm_mode=arm_mode)
                    self.run_directory=str(run);self.recording_status={'recording':False,'enabled':record_video,'directory':str(run)}
                    (run/'resolved_config.json').write_text(json.dumps({'contract':self.config,'options':options,'loaded_state_input':self.state_input},indent=2)+'\n')
                    if self.log:self.log.close()
                    self.log=(run/'session.log').open('x');self.phase='preparing';self.detail={};self.tracking_governor_status={}
                    self.arm_mode=arm_mode
                    self.runner_kind='runner'
                    self.runner=self.spawn([self.config['robot_python'],str(ROOT/'runner.py'),json.dumps(options)],'runner')
                elif name=='reset':
                    if active or self.worker:raise ValueError('Wait for Stop & Release to finish before resetting')
                    reset_mode=body.get('arm_mode',self.arm_mode)
                    if reset_mode not in ('single','bimanual'):raise ValueError('Invalid reset arm mode')
                    self.stop_preview()
                    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');run=ROOT/'runs'/stamp;run.mkdir()
                    (run/'resolved_config.json').write_text(json.dumps({'operation':'joint_zero','arm_mode':reset_mode,
                        'max_speed_percent':10,'end_speed_percent':5,'preserve_gripper':True,'contract':self.config},indent=2)+'\n')
                    if self.log:self.log.close()
                    self.log=(run/'session.log').open('x');self.phase='resetting';self.detail={};self.tracking_governor_status={}
                    self.runner_kind='reset'
                    try:
                        self.runner=self.spawn([self.config['robot_python'],str(ROOT/'reset_right.py'),'--arm-mode',reset_mode],'reset')
                    except Exception as exc:
                        self.phase='fault';self.detail={'event':'fault','message':str(exc)}
                        raise
                    self.message(f'Zero requested: {reset_mode}, 10% speed tapering to 5%; grippers unchanged')
                elif name=='heartbeat':
                    if active:self.send('heartbeat')
                    if self.preview is not None and self.preview.poll() is None:
                        self.preview.stdin.write(json.dumps({'action':'heartbeat'})+'\n');self.preview.stdin.flush()
                elif name=='stop':
                    if active:self.send('stop');self.phase='stopping'
                    self.stop_preview()
                elif name in ('run','pause','capture_reference','restore'):
                    if not active:raise ValueError('No prepared hardware session')
                    if self.arm_mode=='bimanual' and name in ('capture_reference','restore'):
                        raise ValueError('Reference restore is available only in single-arm mode')
                    allowed={'run':('prepared','paused'),'pause':('running','restoring'),
                             'capture_reference':('prepared','paused'),'restore':('prepared','paused')}
                    if self.phase not in allowed[name]:raise ValueError('Action is not allowed in the current state')
                    self.send(name)
                else:raise ValueError('Unknown action')

    def send(self,name):
        self.runner.stdin.write(json.dumps({'action':name})+'\n');self.runner.stdin.flush()

    def snapshot(self):
        with self.mu:
            return {'arm_mode':self.arm_mode,'recording_status':self.recording_status,'run_directory':self.run_directory,'tracking_governor_status':self.tracking_governor_status,'preview_active':bool(self.preview and self.preview.poll() is None),'preview_detail':self.preview_detail,'phase':self.phase,'state_input':self.state_input if self.policy_ready else None,'policy_ready':self.policy_ready,'model_busy':self.worker,
                'session_active':bool(self.runner and self.runner.poll() is None),
                'reset_active':bool(self.runner_kind=='reset' and self.runner and self.runner.poll() is None),'detail':self.detail,
                'logs':list(self.logs),'checkpoint':checkpoint_status(self.config)}

    def close(self):
        try:self.stop_preview()
        except ValueError as exc:self.message(str(exc))
        if self.runner and self.runner.poll() is None:
            self.send('stop')
            try:self.runner.wait(timeout=10)
            except subprocess.TimeoutExpired:self.message('Runner is still stopping; do not terminate it blindly')
        if self.policy and self.policy.poll() is None:self.policy.terminate()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8091);args=parser.parse_args()
    manager=Manager();token=secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data,mime='application/json'):
            if mime=='application/json':data=json.dumps(data,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers();self.wfile.write(data)
        def trusted(self):
            host=self.headers.get('Host','')
            return host in (f'127.0.0.1:{args.port}',f'localhost:{args.port}')
        def do_GET(self):
            if not self.trusted():self.reply(403,{'error':'Invalid Host'});return
            route=urlsplit(self.path).path
            try:
                if route=='/api/bootstrap':self.reply(200,{'token':token,'config':manager.config})
                elif route=='/api/state':self.reply(200,manager.snapshot())
                elif route in ('/','/app.js','/style.css'):
                    name={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}[route]
                    mime={'index.html':'text/html; charset=utf-8','app.js':'application/javascript','style.css':'text/css'}[name]
                    self.reply(200,(ROOT/'web'/name).read_bytes(),mime)
                elif route in ('/recording/head.mp4','/recording/session.log'):
                    directory=manager.recording_status.get('directory')
                    if not directory:raise ValueError('No recorded session available')
                    directory=Path(directory).resolve()
                    if not directory.is_relative_to((ROOT/'runs').resolve()):raise ValueError('Invalid recording directory')
                    name=route.rsplit('/',1)[1];path=directory/name
                    if not path.is_file():raise ValueError('Requested recording is not available yet')
                    data=path.read_bytes() if name.endswith('.log') else None
                    self.send_response(200);self.send_header('Content-Type','video/mp4' if name.endswith('.mp4') else 'text/plain; charset=utf-8')
                    self.send_header('Content-Length',str(len(data) if data is not None else path.stat().st_size));self.send_header('Content-Disposition',f'attachment; filename="{directory.name}_{name}"')
                    self.send_header('Cache-Control','no-store');self.end_headers()
                    try:
                        if data is not None:self.wfile.write(data);return
                        with path.open('rb') as stream:
                            for data in iter(lambda:stream.read(1024*1024),b''):self.wfile.write(data)
                    except (BrokenPipeError,ConnectionResetError):pass
                elif route in ('/camera/head','/camera/left','/camera/right'):
                    preview=manager.preview is not None and manager.preview.poll() is None
                    folder='live_previews' if preview else 'previews'
                    path=ROOT/'state'/folder/(route.rsplit('/',1)[1]+'.jpg')
                    import time
                    if not path.is_file() or (preview and time.time()-path.stat().st_mtime>1):
                        self.reply(404,{'error':'No fresh frame; start preview or prepare a session'})
                    else:self.reply(200,path.read_bytes(),'image/jpeg')
                else:self.reply(404,{'error':'Not found'})
            except Exception as exc:self.reply(400,{'error':str(exc)})
        def do_POST(self):
            origin=self.headers.get('Origin')
            if not self.trusted() or self.headers.get('X-Control-Token')!=token or (origin and origin!=f"http://{self.headers.get('Host')}"):
                self.reply(403,{'error':'Unauthorized origin or token'});return
            try:
                if not self.path.startswith('/api/'):raise ValueError('Invalid action path')
                length=int(self.headers.get('Content-Length','0'))
                if not 0<=length<=16000:raise ValueError('Invalid request size')
                body=json.loads(self.rfile.read(length)) if length else {}
                result=manager.action(self.path[len('/api/'):],body);self.reply(200,result or {'ok':True})
            except Exception as exc:
                manager.message(f'API {self.path} rejected: {exc}')
                self.reply(409,{'error':str(exc)})
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    def stop(*_):threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    print(f'Piper EEF console: http://127.0.0.1:{args.port}',flush=True)
    try:server.serve_forever()
    finally:manager.close();server.server_close()

if __name__=='__main__':main()
