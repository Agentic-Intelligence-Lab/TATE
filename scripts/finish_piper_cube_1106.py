"""Detached, checkpointed cross-embodiment SceneBridge coordinator."""
import fcntl,json,os,signal,subprocess,time,traceback
from pathlib import Path
ROOT=Path('/mnt/data/xule/TATE');WORK=ROOT/'outputs/piper_cube_1106';PY='/mnt/data/envs/lifego/bin/python'
def read(p):return json.loads(p.read_text())
def write(p,d):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def stage(name):
    checkpoint=WORK/f'{name}_complete.json'
    if checkpoint.exists():return
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (WORK/f'{name}.log').open('a') as log:
        process=subprocess.Popen([PY,'-u','scripts/piper_cube_bridge.py',name],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        write(WORK/'pipeline_status.json',dict(state='running',stage=name,pid=process.pid,supervisor_pid=os.getpid(),updated_at=time.time()))
        code=process.wait()
    if code:raise RuntimeError(f'{name} failed with {code}; see {WORK/name}.log')
    write(checkpoint,dict(status='complete',finished_at=time.time()))
def main():
    signal.signal(signal.SIGHUP,signal.SIG_IGN);lock=(WORK/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        stage('geometry')
        deadline=time.time()+12*3600
        write(WORK/'pipeline_status.json',dict(state='waiting',stage='ego_preprocess',supervisor_pid=os.getpid(),updated_at=time.time()))
        while True:
            p=WORK/'preprocess_status.json';status=read(p) if p.exists() else {}
            if status.get('state')=='complete':break
            if status.get('state')=='failed':raise RuntimeError('Ego preprocess failed; see preprocess_status.json')
            if time.time()>deadline:raise RuntimeError('Preprocessing deadline exceeded')
            time.sleep(20)
        stage('fit')
        result=read(WORK/'results.json')
        write(WORK/'pipeline_status.json',dict(state='complete',corrected_ego=result['corrected_ego'],healthy_piper=result['healthy_piper'],primary_model=str(WORK/'tray_normalized/r50/model.json'),finished_at=time.time()))
        print('COMPLETE',flush=True)
    except Exception:
        write(WORK/'pipeline_status.json',dict(state='failed',traceback=traceback.format_exc(),finished_at=time.time()));raise
if __name__=='__main__':main()
