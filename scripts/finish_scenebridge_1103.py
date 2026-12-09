"""Run fitting once each task's GPU extraction is complete; preserve logs."""
import concurrent.futures,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/scenebridge_1103'
def run(task):
 work=OUT/task;last=-1
 while True:
  count=len(list((work/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))
  if count!=last:print(task,'ready',count,'/120',flush=True);last=count
  if count==120:break
  time.sleep(20)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with (work/'fit_eval.log').open('w') as log:
  result=subprocess.run(['/mnt/data/envs/lifego/bin/python','scripts/run_scenebridge_1103.py','--task',task],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 (work/'exit_status.json').write_text(json.dumps(dict(returncode=result.returncode)))
 print(task,'FINISHED',result.returncode,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:list(executor.map(run,['cube','bowl']))
