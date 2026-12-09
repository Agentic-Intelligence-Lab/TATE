"""Frozen SceneBridge transfer to cube1021. Fit before evaluator references."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from correction.unpaired_scene_bridge import SceneBridge
sys.path.insert(0,'/mnt/data/xule/TATE/outputs/expanded_cube_20261023')
from pilot import trajectory
from scripts.paired_redcube_extract import detect
from scripts.paired_redcube_experiment import errors
from training.build_cube_1021_datasets import phase
import pyarrow.parquet as pq
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/cube_scenebridge_20261026';OUT.mkdir(exist_ok=True)
models=json.loads((ROOT/'outputs/cube_rotation_20261025/models.json').read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def scene(root,ep):
 video=Path(root)/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4';cap=cv2.VideoCapture(str(video));pts={c:[] for c in ['red','blue']}
 for ix in [0,5,10]:
  cap.set(cv2.CAP_PROP_POS_FRAMES,ix);ok,im=cap.read();assert ok,video
  for color in pts:
   pt=detect(im,color)
   if pt is not None:pts[color].append(pt)
 cap.release();landmarks={}
 for c,values in pts.items():
  assert len(values)==3,(video,c,values)
  values=np.array(values);center=np.median(values,axis=0);jitter=float(np.linalg.norm(values-center,axis=1).max());assert jitter<=3,(video,c,jitter)
  landmarks[c]=dict(uv=center.tolist(),jitter_px=jitter)
 audits.append(dict(video=str(video),landmarks=landmarks))
 return (np.array(landmarks['red']['uv'])-landmarks['blue']['uv'])/100

def dataset(group,suffix):
 ds=ROOT/f'outputs/lerobot/local/cube_{group}_e50r20_{suffix}'
 manifest=json.loads((ds/'cube_1021_manifest.json').read_text());pp=[];rr=[]
 for i,rec in enumerate(manifest['sources'][:50]):
  tab=pq.read_table(ds/f'data/chunk-000/file-{i:03d}.parquet');s=np.array(tab['observation.state'].to_pylist());a=np.array(tab['action'].to_pylist());v=np.vstack([s,a[-1]])
  native,p=phase(v,np.ones(len(v),bool),np.arange(len(v))/30)
  pp.append(p);rr.append(Slerp(native,R.from_quat(v[:,11:15]))(np.linspace(0,4,81)).as_matrix())
 return np.array(pp),np.array(rr)
audits=[];prepared={}
for group in ['expanded','overlap']:
 m=models[group];base=ROOT/f'outputs/lerobot/local/cube_{group}_e50r20_tate'
 manifest=json.loads((base/'cube_1021_manifest.json').read_text())
 files=m['source_files'];ego=[trajectory(Path(f['path']),False) for f in files]
 ep=np.array([x[0] for x in ego]);er=np.array([x[1] for x in ego]);mask=np.array([x[2] for x in ego]);es=np.array([scene(rec['root'],rec['episode']) for rec in manifest['sources'][:50]])
 basis=[trajectory(ROOT/f'outputs/expanded_cube_20261023/basis_fk/episode_{i:06d}.json',True) for i in m['basis_episode_ids']]
 rp=np.array([x[0] for x in basis]);rr=np.array([x[1] for x in basis]);rs=np.array([scene('/mnt/data/xule/Data_TATE_1021/cube_arx_basis',i) for i in m['basis_episode_ids']])
 np.savez_compressed(OUT/f'{group}_training.npz',source_p=ep,source_r=er,source_scene=es,target_p=rp,target_r=rr,target_scene=rs)
 model=SceneBridge().fit(ep,er,es,rp,rr,rs);cp,cr=model.predict(ep,er,es)
 rng=np.random.default_rng(881);a=rng.permutation(50);b=rng.permutation(20);other=SceneBridge().fit(ep[a],er[a],es[a],rp[b],rr[b],rs[b]).predict(ep,er,es)
 delta=max(np.max(abs(x-y)) for x,y in zip((cp,cr),other));assert delta<1e-8
 write(OUT/f'{group}_model.json',model.artifact());np.savez_compressed(OUT/f'{group}_predictions.npz',raw_p=ep,raw_r=er,bridge_p=cp,bridge_r=cr)
 prepared[group]=(ep,er,cp,cr,mask,es,rs)
 write(OUT/f'{group}_seal.json',dict(independent_permutation_error=float(delta),sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in OUT.glob(group+'_*') if f.suffix in ['.npz','.json'] and not f.name.endswith('seal.json')}))
 print(group,'fit and predictions sealed',flush=True)
write(OUT/'scene_features.json',audits)
# Only now load evaluation references. Expanded pairing is confirmed.
reports={}
for group,(ep,er,cp,cr,mask,es,rs) in prepared.items():
 if group=='expanded':
  gt=[trajectory(ROOT/f'outputs/expanded_cube_20261023/real_fk/episode_{2*i+1:06d}.json',True) for i in range(50)]
  gp=np.array([x[0] for x in gt]);gr=np.array([x[1] for x in gt]);valid=mask&np.array([x[2] for x in gt])
  ap,ar=dataset(group,'tate_all81');methods={'raw':(ep,er),'shared_phase_all81':(ap,ar),'SceneBridge':(cp,cr)};report={}
  for name,(p,r) in methods.items():
   e=errors(p,r,gp,gr,valid);report[name]={}
   for label,ix in [('all',np.arange(50)),('aligned',np.arange(25)),('rotated45',np.arange(25,50))]:report[name][label]={k:float(x[ix].mean()) for k,x in e.items()}
   report[name]['per_episode']=[dict(ego_episode=2*i,gt_episode=2*i+1,**{k:float(x[i]) for k,x in e.items()}) for i in range(50)]
  reports[group]=dict(protocol='81 task phase nodes, same grid for all methods; paired GT only evaluation; development experiment; original SceneBridge parameters',metrics=report)
 else:
  reports[group]=dict(status='fit complete; pairing awaiting confirmation',ego_count=50,real_basis_count=20)
 write(OUT/'results.json',reports)
print(json.dumps({g:{k:v for k,v in r.items() if k!='metrics'}|({'metrics':{n:{k:v for k,v in q.items() if k!='per_episode'} for n,q in r['metrics'].items()}} if 'metrics' in r else {}) for g,r in reports.items()}),flush=True)
