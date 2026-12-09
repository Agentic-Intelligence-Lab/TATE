"""Detached, resumable WiLoR preparation for hanging/drawer/cola 1103."""
import os,sys,json,subprocess,signal,time,concurrent.futures
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,cv2,yaml
ROOT=Path('/mnt/data/xule/TATE');BASE=ROOT/'outputs/scenebridge_1103';TASKS={'hanging':['right'],'drawer':['left','right'],'cola':['left','right']}
def write(p,d):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def prepare():
 for task,sides in TASKS.items():
  work=BASE/task;work.mkdir(exist_ok=True);src=ROOT.parent/'Data_TATE_1103'/f'{task}1103';assert json.loads((src/'meta/info.json').read_text())['total_episodes']==240;audit=[]
  for ep in range(240):
   tab=pq.read_table(src/f'data/chunk-000/file-{ep:03d}.parquet');s=np.array(tab['observation.state'].to_pylist());spans={side:float(np.linalg.norm(np.ptp(s[:,0:6] if side=='left' else s[:,7:13],axis=0))) for side in sides};grip_span=max(float(np.ptp(s[:,6 if side=='left' else 13])) for side in sides);kind='real' if max(spans.values())>.1 and grip_span>1 else 'ego';assert kind==('real' if ep%2==0 else 'ego'),(task,ep,spans);audit.append(dict(episode=ep,domain=kind,frames=len(tab),joint_spans=spans))
  write(work/'pairing.json',dict(pairs=[dict(pair_id=i,real_episode=2*i,ego_episode=2*i+1) for i in range(120)],audit=audit));ims=[]
  for ep in [0,1,60,61,120,121,238,239]:
   cap=cv2.VideoCapture(str(src/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4'));ok,im=cap.read();cap.release();assert ok;cv2.putText(im,f'{task} {ep}',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2);ims.append(im)
  cv2.imwrite(str(work/'initial_audit.jpg'),np.vstack([np.hstack(ims[j:j+2]) for j in range(0,8,2)]))
  for worker in range(4):
   config=yaml.safe_load((BASE/'cube/w0.yaml').read_text());config['experiment_id']=f'w{worker}';config['source']['ego_dataset']=str(src);config['outputs']=dict(cache_root=str(work/'wilor_cache'),experiment_root=str(work/'preprocess'));config['trajectory'].update(active_sides=sides,arm_mode='single_arm' if len(sides)==1 else 'bimanual');(work/f'w{worker}.yaml').write_text(yaml.safe_dump(config))
def task_run(task,gpu):
 work=BASE/task;state=work/'preprocess_status.json'
 for attempt in range(1,4):
  procs=[];logs=[]
  for worker in range(4):
   cmd=['/mnt/data/envs/lifego/bin/python','-u','-m','preprocess.batch_preprocess','--config',str(work/f'w{worker}.yaml'),'--episodes',','.join(str(2*i+1) for i in range(worker,120,4)),'--stages','wilor,eef'];log=(work/f'w{worker}.log').open('a');logs.append(log);p=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);procs.append(p)
  write(state,dict(state='running',gpu=gpu,attempt=attempt,supervisor_pid=os.getpid(),workers=[p.pid for p in procs]));codes=[p.wait() for p in procs]
  for log in logs:log.close()
  count=len(list((work/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))
  if all(c==0 for c in codes) and count==120:write(state,dict(state='complete',gpu=gpu,attempt=attempt,episodes=count,returncodes=codes));print(task,'COMPLETE',flush=True);return
  write(state,dict(state='retrying' if attempt<3 else 'failed',gpu=gpu,attempt=attempt,episodes=count,returncodes=codes));print(task,'RETRY',attempt,count,codes,flush=True)
  if attempt<3:time.sleep(10)
 raise RuntimeError(f'{task}: preprocessing failed after three attempts')
def lane(tasks,gpu):
 for task in tasks:task_run(task,gpu)
if __name__=='__main__':
 signal.signal(signal.SIGHUP,signal.SIG_IGN)
 if '--prepare-only' in sys.argv:prepare()
 elif '--drawer-only' in sys.argv:task_run('drawer',1)
 else:
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   futures=[pool.submit(lane,['hanging','cola'],0),pool.submit(lane,['drawer'],1)]
   for f in futures:f.result()
