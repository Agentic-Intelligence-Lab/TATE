"""Basis-only calibrated contact-plane prototype; paired GT only after sealing."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,cv2
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R,Slerp
import pyarrow.parquet as pq
from training.build_cube_1021_datasets import phase
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/cube_metric_contact_20261026';OUT.mkdir(exist_ok=True)
B=ROOT/'outputs/cube_scenebridge_20261026';models=json.loads((ROOT/'outputs/cube_rotation_20261025/models.json').read_text());audit=json.loads((B/'scene_features.json').read_text());lookup={x['video']:x['landmarks'] for x in audit}
f=Path(models['expanded']['source_files'][0]['path']);d=json.loads(f.read_text());K=np.array(d['k']);dist=np.array(d['d']);T=np.array(d['arm_transforms']['T_cam_in_output_frame']['right']);origin=T[:3,3]
def rays(root,ids,color):
 uv=np.array([lookup[str(Path(root)/f'videos/observation.images.head/chunk-000/file-{i:03d}.mp4')][color]['uv'] for i in ids]);xy=cv2.undistortPoints(uv[:,None,:],K,dist).reshape(-1,2);r=np.c_[xy,np.ones(len(xy))]@T[:3,:3].T;return r/r[:,2,None]
def fit(ray,y,mode):
 h=float(np.median(y[:,2]));a=ray[:,:2];b=origin[:2]-a*origin[2]
 if mode=='heightfit':
  ac=a-a.mean(0);yc=y[:,:2]-b;yc-=yc.mean(0)
  h=float(np.clip(np.sum(ac*yc)/max(np.sum(ac*ac),1e-12),h-.10,h+.10))
 off=np.median(y[:,:2]-(b+a*h),axis=0)
 return dict(height=h,z=float(np.median(y[:,2])),offset=off.tolist())
def predict(model,ray):return np.c_[origin[:2]+ray[:,:2]*(model['height']-origin[2])+model['offset'],np.full(len(ray),model['z'])]
results={};predictions={}
for group in ['expanded','overlap']:
 train=np.load(B/f'{group}_training.npz');basisids=models[group]['basis_episode_ids'];basisroot='/mnt/data/xule/Data_TATE_1021/cube_arx_basis';eroot='/mnt/data/xule/Data_TATE_1021/'+('cube_arxego_expanded' if group=='expanded' else 'cube_ego_overlap');eids=models[group]['ego_episode_ids'];out={};cv={}
 for mode in ['fixed','heightfit']:
  contacts=[];params=[];validation=[]
  for color,k in [('red',40),('blue',60)]:
   br=rays(basisroot,basisids,color);sr=rays(eroot,eids,color);y=train['target_p'][:,k];m=fit(br,y,mode);params.append(m);contacts.append(predict(m,sr));scores=[]
   for j in range(20):
    ix=np.arange(20)!=j;scores.append(float(np.linalg.norm(predict(fit(br[ix],y[ix],mode),br[j:j+1])[0]-y[j])))
   validation.append(float(np.mean(scores)))
  # Preserve shared-phase corrected motion; enforce calibrated contact targets.
  ds=ROOT/f'outputs/lerobot/local/cube_{group}_e50r20_tate_all81';base=[]
  for i in range(50):
   tab=pq.read_table(ds/f'data/chunk-000/file-{i:03d}.parquet');v=np.vstack([np.array(tab['observation.state'].to_pylist()),np.array(tab['action'].to_pylist())[-1]]);base.append(phase(v,np.ones(len(v),bool),np.arange(len(v))/30)[1])
  base=np.array(base);corrected=base.copy()
  for i in range(50):
   offsets=np.zeros((5,3));offsets[2]=contacts[0][i]-base[i,40];offsets[3]=contacts[1][i]-base[i,60];corrected[i]+=CubicSpline(np.arange(5),offsets,bc_type='natural')(np.linspace(0,4,81))
  out[mode]=corrected;cv[mode]=dict(basis_loo_grasp_m=validation[0],basis_loo_release_m=validation[1],contact_models=params)
 selected=min(cv,key=lambda m:cv[m]['basis_loo_grasp_m']+cv[m]['basis_loo_release_m']);predictions[group]=out;results[group]=dict(selected=selected,basis_cv=cv)
 np.savez_compressed(OUT/f'{group}_predictions.npz',**out)
(OUT/'frozen_models.json').write_text(json.dumps(dict(method='calibrated rays with basis-derived effective contact planes, not independent object/table calibration; no cross-camera validation',camera=T.tolist(),models=results),indent=2))
# Evaluation starts after model/prediction files have been written.
sys.path.insert(0,str(ROOT/'outputs/expanded_cube_20261023'));from pilot import trajectory
for group,out in predictions.items():
 if group=='expanded':
  gt=np.array([trajectory(ROOT/f'outputs/expanded_cube_20261023/real_fk/episode_{2*i+1:06d}.json',True)[0] for i in range(50)]);targets=[gt[i:i+1] for i in range(50)]
 else:
  gt=np.load(B/'overlap_gt.npz');targets=[gt['p'][gt['real_group']==g] for g in gt['ego_group']]
 results[group]['evaluation']={}
 for mode,p in out.items():
  rows=[]
  for i in range(50):
   e=np.linalg.norm(p[i][None]-targets[i],axis=2)*100;rows.append(dict(ego_episode=models[group]['ego_episode_ids'][i],path_cm=float(e.mean()),grasp_cm=float(e[:,40].mean()),release_cm=float(e[:,60].mean())))
  results[group]['evaluation'][mode]=dict(mean={k:float(np.mean([r[k] for r in rows])) for k in ['path_cm','grasp_cm','release_cm']},grasp_p95_cm=float(np.quantile([r['grasp_cm'] for r in rows],.95)),rows=rows)
(OUT/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps({g:dict(selected=v['selected'],cv=v['basis_cv'],metrics={m:{k:x for k,x in r.items() if k!='rows'} for m,r in v['evaluation'].items()}) for g,v in results.items()}),flush=True)
