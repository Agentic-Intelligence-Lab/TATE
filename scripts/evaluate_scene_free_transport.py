"""Post-primary exploratory ablation: fixed residual transport without images."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from correction.unpaired_scene_bridge import SceneBridge
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/task_frame_calibration_20261026'
paths={'expanded':ROOT/'outputs/cube_scenebridge_20261026/expanded_training.npz','overlap':ROOT/'outputs/cube_scenebridge_20261026/overlap_training.npz','redcube_random':ROOT/'outputs/unpaired_redcube_20261011/20261011/training.npz'}
allpred={};models={}
for group,path in paths.items():
 z=np.load(path);p=z['source_p'];target=z['target_p'];s=np.zeros((len(p),2));t=np.zeros((len(target),2));model=SceneBridge();component=model.fit_component(p,s,target,t);pred=model.component_predict(component,p,s,'transport');allpred[group]=pred
 models[group]=dict(protocol='Zero scene covariates; SceneBridge defaults rank6/shrinkage0.3/outside0.25; no GT selection; exploratory after task-frame results inspected',grasp_spread_ratio=float(np.linalg.norm(pred[:,40].std(0))/np.linalg.norm(p[:,40].std(0))))
np.savez_compressed(OUT/'scene_free_predictions.npz',**allpred);(OUT/'scene_free_protocol.json').write_text(json.dumps(models,indent=2))
sys.path.insert(0,str(ROOT/'outputs/expanded_cube_20261023'));from pilot import trajectory
for group,p in allpred.items():
 if group=='expanded':
  gt=[trajectory(ROOT/f'outputs/expanded_cube_20261023/real_fk/episode_{2*i+1:06d}.json',True) for i in range(50)];targets=[x[0][None] for x in gt];masks=[x[2][None] for x in gt];splits={'all':np.arange(50)}
 elif group=='overlap':
  gt=np.load(ROOT/'outputs/cube_scenebridge_20261026/overlap_gt.npz');targets=[gt['p'][gt['real_group']==g] for g in gt['ego_group']];masks=[np.ones(x.shape[:2],bool) for x in targets];splits={'all':np.arange(50)}
 else:
  gt=np.load(ROOT/'outputs/unpaired_redcube_20261011/20261011/evaluation_private.npz');targets=[x[None] for x in gt['real_p']];masks=[x[None] for x in gt['observed_mask']];prov=json.loads((ROOT/'outputs/lerobot/local/arx_eef_redcube_random_main_e50r20_tate_nodropout_train/cotrain_provenance.json').read_text());splits={'heldout80':np.flatnonzero(gt['heldout_mask']),'train_ego50':np.flatnonzero(np.isin(gt['ego_episode_ids'],prov['ego_selected_episode_ids']))}
 rows=[]
 for i in range(len(p)):
  d=np.linalg.norm(p[i][None]-targets[i],axis=2)*100;rows.append(dict(path_cm=float(d[masks[i]].mean()),grasp_cm=float(d[:,40].mean()),release_cm=float(d[:,60].mean())))
 models[group]['metrics']={split:{**{k:float(np.mean([rows[i][k] for i in ix])) for k in rows[0]},'grasp_p95_cm':float(np.quantile([rows[i]['grasp_cm'] for i in ix],.95))} for split,ix in splits.items()}
 models[group]['per_episode']=rows
(OUT/'scene_free_results.json').write_text(json.dumps(models,indent=2));print(json.dumps({g:{k:v for k,v in r.items() if k!='per_episode'} for g,r in models.items()}),flush=True)
