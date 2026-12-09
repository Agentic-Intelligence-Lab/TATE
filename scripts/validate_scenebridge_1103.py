"""Independently verify persisted results against saved DTW paths and model seals."""
import csv,hashlib,json,argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.paired_batch import load_pairs
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path('/mnt/data/xule/TATE/outputs/scenebridge_1103')
ap=argparse.ArgumentParser();ap.add_argument('--tasks',nargs='+',choices=['cube','bowl','hanging'],default=['cube','bowl']);ap.add_argument('--output-base',type=Path,default=ROOT);args=ap.parse_args();ROOT=args.output_base
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for task in args.tasks:
 work=ROOT/task;split=json.loads((work/'split.json').read_text());seals=json.loads((work/'prediction_seals.json').read_text());result=json.loads((work/'results.json').read_text());pairs=load_pairs(work,result['ego_total']);checks=0;max_pos=0.;max_rot=0.
 for n in [25,50,75]:
  target=work/f'r{n}';model=json.loads((target/'model.json').read_text());train=set(model['provenance']['real_episode_ids']);holdout={pairs[i]['real_episode'] for i in split['common_holdout_pair_ids']};assert len(train)==n and not train&holdout
  assert sha(target/'model.json')==seals[str(n)]['model_sha256'];assert sha(target/'phase_predictions.npz')==seals[str(n)]['predictions_sha256']
  for file,digest in seals[str(n)]['native_eef_sha256'].items():assert sha(target/'corrected_eef'/file)==digest
  assert len(seals[str(n)]['native_eef_sha256'])==result['ego_corrected']
 records=list(csv.DictReader((work/'per_episode.csv').open()))
 for row in records:
  assert int(row['real_episode'])==pairs[int(row['pair_id'])]['real_episode'] and int(row['ego_episode'])==pairs[int(row['pair_id'])]['ego_episode']
  z=np.load(work/'alignments'/f'{row["variant"]}_pair_{int(row["pair_id"]):03d}.npz');a=z['ego_pose'][z['ego_indices']];b=z['real_pose'][z['real_indices']]
  pos=np.linalg.norm(a[:,:3]-b[:,:3],axis=1).sum()/((z['ego_valid'].sum()+z['real_valid'].sum())/2)*1000;rot=np.degrees((Rotation.from_quat(a[:,3:]).inv()*Rotation.from_quat(b[:,3:])).magnitude()).mean()
  max_pos=max(max_pos,abs(pos-float(row['D_pos_mm'])));max_rot=max(max_rot,abs(rot-float(row['D_rot_deg'])));assert np.isclose(pos,float(row['D_pos_mm']),atol=1e-9);assert np.isclose(rot,float(row['D_rot_deg']),atol=1e-9);checks+=1
 for row in result['runs']:
  n=row['real_count'];selected=set(split['permutation_pair_ids'] if row['cohort']=='all_pairs' else split['common_holdout_pair_ids'] if row['cohort'].startswith('common_holdout') else split['calibration'][str(n)]['holdout_pair_ids'])
  for variant,prefix in [('raw','before'),(f'r{n}','after')]:
   chosen=[r for r in records if r['variant']==variant and int(r['pair_id']) in selected];assert len(chosen)==row['n']
   for field,key in [('D_pos_mm','pos_mm'),('D_rot_deg','rot_deg')]:assert abs(np.mean([float(r[field]) for r in chosen])-row[prefix+'_'+key])<1e-9
 report=dict(status='passed',saved_alignment_checks=checks,max_position_recalculation_difference_mm=max_pos,max_rotation_recalculation_difference_deg=max_rot,models_checked=3,corrected_trajectories_checked=3*result['ego_corrected'],common_holdout_disjoint_from_all_calibration=True,summary_reaggregation=True)
 (work/'independent_validation.json').write_text(json.dumps(report,indent=2));print(task,report,flush=True)
