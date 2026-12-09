"""Detached server-owned coordinator: wait -> geometry -> fit/eval -> recipes -> load.

Every stage writes a checkpoint and log. Can be restarted; completed stages skip.
No running stage depends on the client, SSH, or a controlling terminal.
"""
import os,sys,json,signal,subprocess,time,traceback,concurrent.futures,fcntl
from pathlib import Path
ROOT=Path('/mnt/data/xule/TATE');BASE=ROOT/'outputs/scenebridge_1103';PY='/mnt/data/envs/lifego/bin/python';TRAIN=str(ROOT/'thirdparty/openpi/.venv/bin/python')
def read(p):return json.loads(p.read_text())
def write(p,d):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def stage(task,name,command):
 work=BASE/task;checkpoint=work/f'{name}_complete.json'
 if checkpoint.exists():return
 for attempt in range(1,3):
  env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
  with (work/f'{name}.log').open('a') as log:
   log.write(f'\nSTART attempt {attempt}\n');log.flush();p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);write(work/'pipeline_status.json',dict(state='running',stage=name,attempt=attempt,pid=p.pid,supervisor_pid=os.getpid(),updated_at=time.time()));code=p.wait()
  if code==0:write(checkpoint,dict(returncode=0,command=command,finished_at=time.time()));return
  if attempt<2:time.sleep(10)
 raise RuntimeError(f'{name} failed twice; see {work/name}.log')
def run(task):
 work=BASE/task
 try:
  if (work/'pipeline_status.json').exists() and read(work/'pipeline_status.json')['state'] in ['complete','needs_attention']:return
  write(work/'pipeline_status.json',dict(state='waiting',stage='preprocess',supervisor_pid=os.getpid(),updated_at=time.time()));deadline=time.time()+12*3600
  while True:
   p=work/'preprocess_status.json';d=read(p) if p.exists() else {};count=len(list((work/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))
   if d.get('state')=='complete' and count==120:break
   if time.time()>deadline:raise RuntimeError('Preprocess did not finish within 12 hours; see preprocessing status/logs')
   time.sleep(20)
  stage(task,'geometry',[PY,'-u','scripts/extract_remaining_1103.py','--task',task])
  stage(task,'calibration_evaluation',[PY,'-u','scripts/run_remaining_1103.py','--task',task])
  stage(task,'cotrain_build',[PY,'-u','training/build_remaining_1103_cotrain.py','--task',task])
  stage(task,'loader_smoke',[TRAIN,'-u','scripts/smoke_remaining_1103.py','--task',task])
  status=read(work/'cotrain_status.json');write(work/'pipeline_status.json',dict(state=status['state'],stage='finished',datasets=status['datasets'],blocked_recipes=status['blocked_recipes'],finished_at=time.time()));print(task,'FINISHED',status['state'],flush=True)
 except Exception as e:
  write(work/'pipeline_status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc(),finished_at=time.time()));print(task,'FAILED',traceback.format_exc(),flush=True)
if __name__=='__main__':
 signal.signal(signal.SIGHUP,signal.SIG_IGN);lock=(BASE/'remaining_pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run,['hanging','drawer','cola']))
 write(BASE/'remaining_pipeline_summary.json',{t:read(BASE/t/'pipeline_status.json') for t in ['hanging','drawer','cola']})
