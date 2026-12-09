"""Cache real FK and initial-frame scene covariates without modifying sources."""
import sys, json, hashlib, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pyarrow.parquet as pq
from training import build_arx_cotrain_datasets as b
from training.build_cube_1021_datasets import phase
from scripts.paired_redcube_extract import detect as cube_detect
from scripts.paired_bowl_extract import detect as bowl_detect
from scripts.paired_batch import load_pairs
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/scenebridge_1103'
ap=argparse.ArgumentParser();ap.add_argument('--tasks',nargs='+',choices=['cube','bowl','hanging'],default=['cube','bowl']);ap.add_argument('--output-base',type=Path,default=OUT);ap.add_argument('--source',type=Path);ap.add_argument('--pairs',type=int,default=120)
ap.add_argument('--hanging-target-roi',nargs=4,type=float,metavar=('X0','Y0','X1','Y1'),help='Optional normalized initial-image ROI for wood stand, to exclude skin distractors.')
args=ap.parse_args()
if args.hanging_target_roi:
    x0,y0,x1,y1=args.hanging_target_roi
    assert 0<=x0<x1<=1 and 0<=y0<y1<=1
assert args.source is None or len(args.tasks)==1
OUT=args.output_base
fk=b.ArxForwardKinematics(b.DEFAULT_SCENE,b.DEFAULT_CALIBRATION)
def hanging_detect(image,color):
    # Initial-image-only landmarks; whole wood stand and purple cup, excluding the background.
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV);h,s,v=cv2.split(hsv)
    mask=(((h>=115)&(h<=165)&(s>35)&(v>25)&(v<210)) if color=='red' else ((h>=5)&(h<=35)&(s>65)&(v>50))).astype('uint8')
    height,width=mask.shape;mask[:int(.22*height)]=0;mask[int(.9*height):]=0;mask[:,:int(.15*width)]=0;mask[:,int(.85*width):]=0
    if color=='blue' and args.hanging_target_roi:
        x0,y0,x1,y1=args.hanging_target_roi
        keep=np.zeros_like(mask);keep[int(y0*height):int(y1*height),int(x0*width):int(x1*width)]=1
        mask*=keep
    n,_,sizes,centers=cv2.connectedComponentsWithStats(mask,8)
    good=[i for i in range(1,n) if sizes[i,cv2.CC_STAT_AREA]>(150 if color=='red' else 500)]
    return centers[max(good,key=lambda i:sizes[i,cv2.CC_STAT_AREA])] if good else None
for task in args.tasks:
    work=OUT/task; src=args.source or Path('/mnt/data/xule/Data_TATE_1103')/(task+'1103'); (work/'real_native').mkdir(exist_ok=True)
    pairs=load_pairs(work,args.pairs);real_ids={r['real_episode'] for r in pairs.values()}
    detector={'cube':cube_detect,'bowl':bowl_detect,'hanging':hanging_detect}[task]; scenes=[]; real_audit=[];thumbs=[]
    assert json.loads((src/'meta/info.json').read_text())['total_episodes']==2*args.pairs
    for ep in range(2*args.pairs):
        video=src/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4';cap=cv2.VideoCapture(str(video));points={c:[] for c in ['red','blue']};first=None
        for frame in [0,5,10]:
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=cap.read();assert ok
            if first is None:first=im.copy()
            for col in points:
                pt=detector(im,col)
                if pt is not None:points[col].append(pt)
        cap.release();landmarks={}
        for col,pts in points.items():
            if pts:
                center=np.median(pts,axis=0);landmarks[col]=dict(uv=center.tolist(),observations=len(pts),jitter_px=float(np.max(np.linalg.norm(np.array(pts)-center,axis=1))))
            else:landmarks[col]=None
        healthy=all(v is not None and v['observations']==3 and v['jitter_px']<5 for v in landmarks.values())
        scene=(np.array(landmarks['red']['uv'])-landmarks['blue']['uv'])/100 if healthy else None
        scenes.append(dict(episode=ep,healthy=healthy,landmarks=landmarks,scene=None if scene is None else scene.tolist()))
        if ep%20==0 or not healthy:
            for color,lm in landmarks.items():
                if lm is not None:
                    xy=tuple(int(x) for x in lm['uv']);cv2.circle(first,xy,5,(0,0,255),2);cv2.putText(first,'object' if color=='red' else 'target',xy,cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
            cv2.putText(first,str(ep),(10,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2);thumbs.append(cv2.resize(first,(320,240)))
        if ep in real_ids:
            path=src/f'data/chunk-000/file-{ep:03d}.parquet';tab=pq.read_table(path);s=np.array(tab['observation.state'].to_pylist());v=b.joints_to_eef(s,fk,gripper_threshold=(-2.6 if task=='cube' else -1.65));v[:,15]=(s[:,13]>(-2.6 if task=='cube' else -1.65));t=np.array(tab['timestamp'].to_pylist());valid=np.ones(len(t),bool)
            events=np.flatnonzero(np.diff(v[:,15])!=0)+1
            row=dict(episode=ep,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),events=[dict(frame=int(i),state=int(v[i,15]),raw=float(s[i,13])) for i in events],gripper_quantiles=np.quantile(s[:,13],[0,.1,.5,.9,1]).tolist())
            try:ph,p=phase(v,valid,t);row['phase_ok']=True
            except ValueError as ex:row.update(phase_ok=False,error=str(ex));ph=np.zeros(len(t));p=np.zeros((81,3))
            np.savez_compressed(work/f'real_native/episode_{ep:06d}.npz',values=v,times=t,valid=valid,phase=ph,grid_p=p)
            real_audit.append(row)
        if ep%40==0:print(task,ep,flush=True)
    (work/'scene_audit.json').write_text(json.dumps(scenes,indent=2));(work/'real_audit.json').write_text(json.dumps(real_audit,indent=2))
    (work/'scene_detector_config.json').write_text(json.dumps(dict(hanging_target_roi=args.hanging_target_roi,selection='initial images only, no trajectory errors used'),indent=2))
    if thumbs:
        while len(thumbs)%4:thumbs.append(np.zeros_like(thumbs[0]))
        cv2.imwrite(str(work/'landmark_audit.jpg'),np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,len(thumbs),4)]))
    print(task,'scene failures',[x['episode'] for x in scenes if not x['healthy']],'phase failures',[x for x in real_audit if not x['phase_ok']],flush=True)
