"""Offline training-loader smoke test for one remaining 1103 task."""
import argparse,json
from pathlib import Path
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ap=argparse.ArgumentParser();ap.add_argument('--task',required=True);args=ap.parse_args();work=Path('/mnt/data/xule/TATE/outputs/scenebridge_1103')/args.task;reports=[]
for s in json.loads((work/'cotrain_summary.json').read_text()):
 root=Path(s['dataset']);ds=LeRobotDataset(repo_id=root.name,root=root,video_backend='pyav',delta_timestamps={'action':[0.,1/30,2/30]});assert len(ds)==s['frames'] and ds.meta.total_episodes==100;eps=[json.loads(l) for l in (root/'meta/episodes.jsonl').read_text().splitlines()];ne=s['counts']['ego']['episodes'];indices={0,len(ds)-1}
 if 0<ne<100:indices.add(sum(e['length'] for e in eps[:ne]))
 expected=json.loads((root/'meta/tasks.jsonl').read_text())['task'];mask=json.loads((root/'meta/info.json').read_text())['arx_eef']['default_action_mask']
 for i in sorted(indices):
  r=ds[i];assert tuple(r['observation.state'].shape)==(16,) and tuple(r['action'].shape)==(3,16);assert np.isfinite(r['observation.state'].numpy()).all() and np.isfinite(r['action'].numpy()).all();assert r['task']==expected;assert r['policy.action_mask'].tolist()==mask;d=int(r['policy.domain'].item());assert r['policy.image_mask'].tolist()==([True,False,False] if d==0 else [True,True,True])
  for k in ['head','left','right']:assert tuple(r[f'observation.images.{k}'].shape)==(3,480,640)
  if i==len(ds)-1:assert r['action_is_pad'].tolist()==[False,True,True]
 reports.append(dict(dataset=root.name,status='passed',indices=sorted(indices),frames=len(ds)));print('LOADED',root.name,flush=True);del ds
(work/'loader_validation.json').write_text(json.dumps(dict(status='passed',datasets=reports),indent=2))

result=json.loads((work/'results.json').read_text());status=json.loads((work/'cotrain_status.json').read_text())
lines=[f"# {args.task} 1103 processing results",'',f"Task: `{result['config']['prompt']}`",'',f"Corrected ego per arm: {result['corrected_per_arm']}",f"Fully observed healthy ego for cotrain: {len(result['fully_observed_healthy_ego_ids'])}",'','Models: default SceneBridge, separate fit per active arm, seed 1103, nested 25/50/75 real references. Ego source-domain fitting is transductive. Paired real references used for evaluation only except the selected calibration records.','']
for cohort,title in [('common_holdout45','Common held-out real references (45 pairs before health exclusions)'),('all_pairs','All eligible pairs (includes calibration real references)'),('holdout','Per-run held-out real references')]:
 lines += ['## '+title,'','| Arm | Calibration real | Evaluated pairs | Before position mm | After position mm | Before rotation deg | After rotation deg |','|---|---:|---:|---:|---:|---:|---:|']
 for row in result['runs']:
  if row['cohort']==cohort:lines.append(f"| {row['side']} | {row['real_count']} | {row['n']} | {row['before_pos_mm']:.2f} | {row['after_pos_mm']:.2f} | {row['before_rot_deg']:.2f} | {row['after_rot_deg']:.2f} |")
 lines.append('')
lines += ['## Cotrain datasets','',f"State: {status['state']}",'','| Dataset | Real | Ego | Frames |','|---|---:|---:|---:|']
for row in json.loads((work/'cotrain_summary.json').read_text()):lines.append(f"| {Path(row['dataset']).name} | {row['counts']['real']['episodes']} | {row['counts']['ego']['episodes']} | {row['frames']} |")
lines += ['','All exported datasets use r50 ego correction, full healthy episodes, single train split, no camera dropout, 16D native EEF with next-frame actions. Per-arm masks follow the task configuration. Persisted labels/statistics/videos and actual offline LeRobot loading passed validation.','']
if status['blocked_recipes']:lines += ['Unavailable recipes (no duplicated or incomplete examples substituted):','',json.dumps(status['blocked_recipes'],indent=2),'']
lines += ['Metrics use repository position DTW on 200 native-time samples. Position is accumulated Euclidean cost divided by mean valid input length, in mm; rotation is mean SO(3) error on the position DTW path, in degrees.',f"Event protocol: {result['config']}",'See exclusions.json and cotrain_selection.json for exact per-arm exclusions and selected episode IDs.']
(work/'report.md').write_text('\n'.join(lines)+'\n')
