"""Extract initial-scene covariates and per-arm real FK; no paired fitting."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.remaining_1103_common import *
import pyarrow.parquet as pq
from training import build_arx_cotrain_datasets as b
from preprocess.Hand2Gripper import debounce_grasp

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task',choices=list(TASKS),required=True);args=ap.parse_args();task=args.task;spec=TASKS[task];work=BASE/task;src=ROOT.parent/'Data_TATE_1103'/f'{task}1103';(work/'real_native').mkdir(exist_ok=True);fk=b.ArxForwardKinematics(b.DEFAULT_SCENE,b.DEFAULT_CALIBRATION);scenes=[];audit=[];thumbs=[]
 for ep in range(240):
  cap=cv2.VideoCapture(str(src/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4'));points={};first=None
  for idx in [0,5,10]:
   cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,im=cap.read();assert ok
   if first is None:first=im.copy()
   for key,val in detect(task,im).items():
    points.setdefault(key,[])
    if val is not None:points[key].append(val)
  cap.release();lm={}
  for key,values in points.items():
   if values:
    uv=np.array([v['uv'] for v in values]);center=np.median(uv,axis=0);lm[key]=dict(uv=center.tolist(),observations=len(values),jitter_px=float(np.max(np.linalg.norm(uv-center,axis=1))),area=float(np.median([v['area'] for v in values])))
   else:lm[key]=None
  healthy=all(v is not None and v['observations']==3 and v['jitter_px']<5 for v in lm.values());side_scenes={}
  for side in spec['sides']:
   keys=[side if task=='cola' else 'object','target']
   if all(lm[k] is not None and lm[k]['observations']==3 and lm[k]['jitter_px']<5 for k in keys):side_scenes[side]=scene_for(task,lm,side).tolist()
  scenes.append(dict(episode=ep,healthy=healthy,landmarks=lm,scenes=side_scenes))
  if ep%20==0 or not healthy:
   for key,l in lm.items():
    if l is not None:
     pt=tuple(int(x) for x in l['uv']);cv2.circle(first,pt,6,(0,0,255),2);cv2.putText(first,key,pt,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
   cv2.putText(first,str(ep),(10,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2);thumbs.append(cv2.resize(first,(320,240)))
  if ep%2==0:
   path=src/f'data/chunk-000/file-{ep:03d}.parquet';tab=pq.read_table(path);joints=np.array(tab['observation.state'].to_pylist());v=b.joints_to_eef(joints,fk,gripper_threshold=spec['threshold']);t=np.array(tab['timestamp'].to_pylist());ar={};repairs={}
   for side in spec['sides']:
    off=0 if side=='left' else 8;col=6 if side=='left' else 13;original=(joints[:,col]>spec['threshold']).astype(np.int8);g,nchanged=debounce_grasp(original.tolist(),10);v[:,off+7]=g;repairs[side]=dict(debounced_frames=nchanged,raw_states=original.tolist() if nchanged else None)
    try:row=pack(task,side,ep,t,v[:,off:off+7],np.ones(len(t),bool),np.array(g),scenes[-1]['scenes'].get(side,[0,0]));ar[side]=dict(phase_ok=True,health=row['health'])
    except ValueError as ex:ar[side]=dict(phase_ok=False,error=str(ex))
   np.savez_compressed(work/f'real_native/episode_{ep:06d}.npz',values=v,times=t);audit.append(dict(episode=ep,sha256=sha(path),arms=ar,gripper_debounce=repairs))
  if ep%40==0:print(task,ep,flush=True)
 write(work/'scene_audit.json',scenes);write(work/'real_audit.json',audit);write(work/'geometry_config.json',dict(task=task,definition='initial object minus target centroid /100; drawer shared scene vector, independently fitted arms',config=spec,calibration_sha256=sha(b.DEFAULT_CALIBRATION),script_sha256=sha(Path(__file__).resolve()),common_sha256=sha(ROOT/'scripts/remaining_1103_common.py')))
 if thumbs:
  while len(thumbs)%4:thumbs.append(np.zeros_like(thumbs[0]))
  cv2.imwrite(str(work/'landmark_audit.jpg'),np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,len(thumbs),4)]))
 print(task,'SCENE_FAILED',[x['episode'] for x in scenes if not x['healthy']],'REAL_PHASE_FAILED',[(x['episode'],side) for x in audit for side,a in x['arms'].items() if not a['phase_ok']],flush=True)
if __name__=='__main__':main()
