"""Fit/seal scene-free candidates before scoring existing references."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation as R
from correction.task_frame_calibration import TaskFrameCalibration
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/task_frame_calibration_20261026';OUT.mkdir(exist_ok=True)
inputs={'expanded':ROOT/'outputs/cube_scenebridge_20261026/expanded_training.npz','overlap':ROOT/'outputs/cube_scenebridge_20261026/overlap_training.npz','redcube_random':ROOT/'outputs/unpaired_redcube_20261011/20261011/training.npz'}
protocol=dict(primary='task_frame_preserve',methods=['raw','shared_geomedian','task_frame_preserve','task_frame_retain075'],parameters='No GT parameter selection; retain075 is a fixed diagnostic ablation, not primary. No scene covariates used.',outputs='81 phase position predictions; orientation inherited from existing all81 for cube if exported; this experiment does not refit orientation')
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));preds={};audits={}
for group,path in inputs.items():
 z=np.load(path);p=z['source_p'];target=z['target_p'];m=TaskFrameCalibration().fit(p,target)
 methods=dict(raw=p,shared_geomedian=m.predict(p,align=False),task_frame_preserve=m.predict(p),task_frame_retain075=m.predict(p,retention=.75))
 # Independent rigid transforms of both coordinate frames, with gravity transformed too.
 A=R.from_euler('xyz',[21,-33,72],degrees=True).as_matrix();B=R.from_euler('xyz',[-18,27,-46],degrees=True).as_matrix();a=np.array([.6,-.3,.2]);b=np.array([-.2,.8,.5]);p2=p@A.T+a;t2=target@B.T+b
 other=TaskFrameCalibration().fit(p2,t2,A@np.array([0,0,1]),B@np.array([0,0,1]));got=(other.predict(p2)-b)@B
 equiv=float(np.max(np.abs(got-methods['task_frame_preserve'])));assert equiv<1e-7
 rng=np.random.default_rng(981);shuffled=TaskFrameCalibration().fit(p[rng.permutation(len(p))],target[rng.permutation(len(target))]);perm=float(np.max(abs(shuffled.predict(p)-methods['task_frame_preserve'])));assert perm<1e-7
 before=np.linalg.norm(p[:,None,40]-p[None,:,40],axis=-1);after=np.linalg.norm(methods['task_frame_preserve'][:,None,40]-methods['task_frame_preserve'][None,:,40],axis=-1);assert np.max(abs(before-after))<1e-10
 np.savez_compressed(OUT/f'{group}_predictions.npz',**methods);(OUT/f'{group}_model.json').write_text(json.dumps(m.artifact(),indent=2));preds[group]=methods
 audits[group]=dict(source_count=len(p),target_count=len(target),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),coordinate_equivariance_max_m=equiv,independent_permutation_max_m=perm,task_frame_rotation_deg=float(np.degrees(R.from_matrix(m.rotation).magnitude())),source_span_m=m.source_span,target_span_m=m.target_span)
(OUT/'seal.json').write_text(json.dumps(dict(audits=audits,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*') if p.suffix in ['.npz','.json'] and p.name!='seal.json'}),indent=2))
print('All models sealed',json.dumps(audits),flush=True)
# Evaluator-only references below.
sys.path.insert(0,str(ROOT/'outputs/expanded_cube_20261023'));from pilot import trajectory
results={}
for group,methods in preds.items():
 if group=='expanded':
  gt=[trajectory(ROOT/f'outputs/expanded_cube_20261023/real_fk/episode_{2*i+1:06d}.json',True) for i in range(50)];targets=[x[0][None] for x in gt];masks=[x[2][None] for x in gt];splits={'all':np.arange(50),'aligned':np.arange(25),'rotated45':np.arange(25,50)}
 elif group=='overlap':
  gt=np.load(ROOT/'outputs/cube_scenebridge_20261026/overlap_gt.npz');targets=[gt['p'][gt['real_group']==g] for g in gt['ego_group']];masks=[np.ones(x.shape[:2],bool) for x in targets];splits={'all':np.arange(50)}
 else:
  gt=np.load(ROOT/'outputs/unpaired_redcube_20261011/20261011/evaluation_private.npz');targets=[p[None] for p in gt['real_p']];masks=[m[None] for m in gt['observed_mask']];prov=json.loads((ROOT/'outputs/lerobot/local/arx_eef_redcube_random_main_e50r20_tate_nodropout_train/cotrain_provenance.json').read_text());splits={'all100':np.arange(100),'heldout80':np.flatnonzero(gt['heldout_mask']),'train_ego50':np.flatnonzero(np.isin(gt['ego_episode_ids'],prov['ego_selected_episode_ids']))}
 results[group]={}
 for method,p in methods.items():
  rows=[]
  for i in range(len(p)):
   d=np.linalg.norm(p[i][None]-targets[i],axis=2)*100;mask=masks[i];rows.append(dict(path_cm=float(d[mask].mean()),grasp_cm=float(d[:,40].mean()),release_cm=float(d[:,60].mean())))
  results[group][method]={split:{**{k:float(np.mean([rows[i][k] for i in ix])) for k in rows[0]},'grasp_p95_cm':float(np.quantile([rows[i]['grasp_cm'] for i in ix],.95))} for split,ix in splits.items()};results[group][method]['per_episode']=rows
(OUT/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps({g:{m:{k:v for k,v in r.items() if k!='per_episode'} for m,r in d.items()} for g,d in results.items()}),flush=True)
