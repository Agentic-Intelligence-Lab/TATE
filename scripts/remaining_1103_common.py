"""Shared, source-only preparation for the remaining 1103 tasks."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from evaluation.types import ArmTrajectory,DualArmTrajectory
from evaluation.events import extract_events,event_health
ROOT=Path('/mnt/data/xule/TATE');BASE=ROOT/'outputs/scenebridge_1103'
TASKS={'hanging':dict(sides=['right'],events=[0,1,0],threshold=-1.65,prompt='hang the cup on the shelf',eval_end=2),'drawer':dict(sides=['left','right'],events=[0,1,0,1],threshold=-2.6,prompt='open the drawer and put the object inside',eval_end=3),'cola':dict(sides=['left','right'],events=[0,1,0,1],threshold=-2.6,prompt='pick two colas and stack them on the brown box',eval_end=2)}
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False));q.replace(p)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def component(mask,roi,minimum=100):
 x0,y0,x1,y1=roi;keep=np.zeros(mask.shape,np.uint8);keep[y0:y1,x0:x1]=mask[y0:y1,x0:x1].astype('uint8');n,_,stats,c=cv2.connectedComponentsWithStats(keep,8);good=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=minimum]
 if not good:return None
 i=max(good,key=lambda i:stats[i,cv2.CC_STAT_AREA]);return dict(uv=c[i].tolist(),area=int(stats[i,cv2.CC_STAT_AREA]),bbox=stats[i,:4].tolist())
def blue_can(mask,roi):
 x0,y0,x1,y1=roi;keep=np.zeros(mask.shape,np.uint8);keep[y0:y1,x0:x1]=mask[y0:y1,x0:x1].astype('uint8');n,labels,stats,c=cv2.connectedComponentsWithStats(keep,8);good=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=30]
 if not good:return None
 merged=np.isin(labels,good);ys,xs=np.where(merged)
 if len(xs)<150:return None
 return dict(uv=[float(xs.mean()),float(ys.mean())],area=len(xs),bbox=[int(xs.min()),int(ys.min()),int(np.ptp(xs)+1),int(np.ptp(ys)+1)])
def detect(task,im):
 h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
 if task=='hanging':
  return dict(object=component((h>=115)&(h<=165)&(s>35)&(v>25)&(v<210),(290,140,500,370),150),target=component((h>=5)&(h<=35)&(s>65)&(v>50),(160,200,350,355),500))
 if task=='drawer':
  return dict(object=component((h>=35)&(h<=85)&(s>65)&(v>40),(115,150,265,355),150),target=component((h>=65)&(h<=110)&(s>35)&(v<160),(240,100,410,285),1500))
 return dict(left=blue_can((h>=90)&(h<=125)&(s>65)&(v>35),(125,140,270,340)),right=blue_can((h>=90)&(h<=125)&(s>65)&(v>35),(375,140,515,350)),target=component((h>=5)&(h<=35)&(s>60)&(v>40),(255,185,385,330),1000))
def scene_for(task,landmarks,side):
 key=side if task=='cola' else 'object'
 return (np.asarray(landmarks[key]['uv'])-landmarks['target']['uv'])/100

def arm_trajectory(ep,t,pose,valid,g,side):return DualArmTrajectory(ep,t,{side:ArmTrajectory(pose,valid,g.astype(np.int8),f'{side}_flange_zero')})
def pack(task,side,ep,t,pose,valid,g,scene):
 tr=arm_trajectory(ep,t,pose,valid,g,side);ev=extract_events(tr,side);expected=['close' if x else 'open' for x in TASKS[task]['events']];health=event_health(ev,expected)
 if not health['valid']:raise ValueError(json.dumps(health))
 ix=np.flatnonzero(valid);knots=t[[ix[0],*[e.frame_index for e in ev],ix[-1]]]
 if np.any(np.diff(knots)<=0):raise ValueError('Invalid task-phase endpoints')
 anchors=np.arange(len(knots));grid=np.linspace(0,len(knots)-1,20*(len(knots)-1)+1);phase=np.interp(t,knots,anchors);gt=np.interp(grid,anchors,knots)
 p=np.column_stack([np.interp(gt,t[ix],pose[ix,k]) for k in range(3)]);r=Slerp(t[ix],R.from_quat(pose[ix,3:]))(gt).as_matrix()
 return dict(episode=ep,pair_id=ep//2,times=t,pose=pose,valid=valid,gripper=g,phase=phase,grid=grid,gridt=gt,p=p,r=r,scene=np.array(scene),trajectory=tr,health=health)
