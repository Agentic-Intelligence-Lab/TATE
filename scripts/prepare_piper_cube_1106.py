"""Detached ego reconstruction for cross-embodiment Piper cube calibration."""
import fcntl
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path
import yaml

ROOT=Path('/mnt/data/xule/TATE')
WORK=ROOT/'outputs/piper_cube_1106'

def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)

def main():
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(WORK/'preprocess.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        audit=json.loads((WORK/'source_audit.json').read_text())
        ids=[r['episode'] for r in audit['arx_episodes'] if r['domain']=='ego']
        assert len(ids)==120 and 182 in ids and 183 not in ids
        jobs=[]
        for worker in range(2):
            config=yaml.safe_load((ROOT/'outputs/cube_1027/expanded_w0.yaml').read_text())
            config['experiment_id']=f'w{worker}'
            config['source']['ego_dataset']='/mnt/data/xule/Data_TATE_1103/cube_1106'
            config['outputs']=dict(cache_root=str(WORK/'wilor_cache'),experiment_root=str(WORK/'preprocess'))
            cfg=WORK/f'w{worker}.yaml';cfg.write_text(yaml.safe_dump(config))
            command=['/mnt/data/envs/lifego/bin/python','-u','-m','preprocess.batch_preprocess','--config',str(cfg),'--episodes',','.join(map(str,ids[worker::2])),'--stages','wilor,eef']
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            with (WORK/f'w{worker}.log').open('a') as log:
                p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append((p,dict(worker=worker,pid=p.pid,command=command)))
        write(WORK/'jobs.json',[r for _,r in jobs])
        while any(p.poll() is None for p,_ in jobs):
            count=len(list((WORK/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))
            write(WORK/'preprocess_status.json',dict(state='running',ready=count,expected=len(ids),updated_at=time.time(),workers=[dict(r,returncode=p.poll()) for p,r in jobs]))
            time.sleep(20)
        codes=[p.returncode for p,_ in jobs]
        assert codes==[0,0],codes
        paths=list((WORK/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json'))
        assert len(paths)==len(ids)
        write(WORK/'preprocess_status.json',dict(state='complete',ready=len(paths),expected=len(ids),finished_at=time.time()))
    except Exception:
        write(WORK/'preprocess_status.json',dict(state='failed',traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
