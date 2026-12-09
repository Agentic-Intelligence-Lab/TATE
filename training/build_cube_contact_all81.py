"""Combine frozen automatic-contact positions with existing all81 orientations."""
import sys,json,hashlib,shutil,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.interpolate import CubicSpline
ROOT=Path('/mnt/data/xule/TATE')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def copy(src,dst):
 if str(src).endswith('.mp4'):
  try:os.link(src,dst)
  except OSError:shutil.copy2(src,dst)
 else:shutil.copy2(src,dst)
 return dst

def main():
 bridge=ROOT/'outputs/cube_metric_contact_20261026';models=json.loads((ROOT/'outputs/cube_rotation_20261025/models.json').read_text());reports=[]
 for group in ['expanded','overlap']:
  source=ROOT/f'outputs/lerobot/local/cube_{group}_e50r20_tate_all81'
  dest=source.with_name(f'cube_{group}_e50r20_contact_all81');temp=dest.with_name(dest.name+'.building')
  if dest.exists() or temp.exists():raise FileExistsError(dest)
  frozen=json.loads((bridge/'frozen_models.json').read_text())
  selected=frozen['models'][group]['selected']
  pred=np.load(bridge/f'{group}_predictions.npz');bp=pred[selected];assert bp.shape==(50,81,3) and np.isfinite(bp).all()
  original={str(f.relative_to(source)):sha(f) for f in source.rglob('*') if f.is_file() and f.suffix!='.mp4'}
  manifest=json.loads((source/'cube_1021_manifest.json').read_text());shutil.copytree(source,temp,copy_function=copy)
  state_arrays=[];action_arrays=[];count=0;max_export_error=0.
  for i,record in enumerate(manifest['sources']):
   rel=Path(f'data/chunk-000/file-{i:03d}.parquet');path=temp/rel;table=pq.read_table(path)
   old_s=np.array(table['observation.state'].to_pylist(),dtype=np.float32);old_a=np.array(table['action'].to_pylist(),dtype=np.float32)
   if record['domain']=='ego':
    assert i==count and record['episode']==models[group]['ego_episode_ids'][count]
    entry=models[group]['source_files'][count];eef=Path(entry['path']);assert eef.resolve()==Path(record['eef_path']).resolve() and sha(eef)==entry['sha256']
    raw=json.loads(eef.read_text());frames=raw['frames'];times=np.array([f.get('timestamp_s',j/raw['fps']) for j,f in enumerate(frames)])
    grips=np.array([f['hand_r']['grasp_state'] for f in frames]);assert all(f['hand_r'].get('valid',True) for f in frames)
    events=np.flatnonzero(np.diff(grips)!=0)+1;assert grips[events].tolist()==[0,1,0]
    knots=times[[0,*events,len(times)-1]];assert np.all(np.diff(knots)>0)
    phase=np.interp(times,knots,np.arange(5));grid=np.linspace(0,4,81)
    interp=CubicSpline(grid,bp[count],bc_type='natural');assert np.max(abs(interp(grid)-bp[count]))<1e-10
    full=np.vstack([old_s,old_a[-1]]);assert len(full)==len(frames) and np.array_equal(old_a[:-1],old_s[1:])
    pp=interp(phase);full[:,8:11]=pp;s,a=full[:-1],full[1:]
    max_export_error=max(max_export_error,float(np.max(abs(full[:,8:11]-pp))))
    for key,values,old in [('observation.state',s,old_s),('action',a,old_a)]:
     assert np.array_equal(values[:,:8],old[:,:8]) and np.array_equal(values[:,11:],old[:,11:])
     field=table.schema.field(key);table=table.set_column(table.schema.get_field_index(key),field,pa.array(values.tolist(),type=field.type))
    pq.write_table(table,path,compression='zstd');count+=1
   else:
    assert sha(path)==original[str(rel)];s,a=old_s,old_a
   # Reload actual files and compare all labels and untouched auxiliary columns.
   persisted=pq.read_table(path);oldtable=pq.read_table(source/rel)
   for key,values in [('observation.state',s),('action',a)]:assert np.array_equal(np.array(persisted[key].to_pylist(),dtype=np.float32),values)
   for key in table.column_names:
    if key not in ['observation.state','action']:assert persisted[key].equals(oldtable[key])
   assert np.array_equal(a[:-1],s[1:]) and np.isfinite(s).all() and np.isfinite(a).all()
   for v in [s,a]:assert np.max(abs(np.linalg.norm(v[:,11:15],axis=1)-1))<1e-6
   state_arrays.append(s);action_arrays.append(a)
  assert count==50 and len(state_arrays)==70 and max_export_error<1e-6
  stats=json.loads((temp/'meta/stats.json').read_text())
  for key,arrays in [('observation.state',state_arrays),('action',action_arrays)]:
   v=np.concatenate(arrays);stats[key]={metric:getattr(v,metric)(axis=0).tolist() for metric in ['min','max','mean','std']};stats[key]['count']=[len(v)]
  write(temp/'meta/stats.json',stats)
  position=dict(method='automatic_contact',variant=selected,model_path=str(bridge/'frozen_models.json'),model_sha256=sha(bridge/'frozen_models.json'),predictions_sha256=sha(bridge/f'{group}_predictions.npz'),model=frozen,native_interpolation='natural CubicSpline in task phase through frozen 81-node contact-corrected predictions',fit_basis_episode_ids=models[group]['basis_episode_ids'],fit_ego_episode_ids=models[group]['ego_episode_ids'],gt_used_for_fit=False)
  provenance=json.loads((temp/'cotrain_provenance.json').read_text());provenance.update(position_correction_model=position,hybrid_parent=str(source),position_correction='automatic_contact')
  provenance.pop('position_only_parent',None)
  if isinstance(provenance.get('orientation_correction_model'),dict):provenance['orientation_correction_model']['position']='replaced with automatic contact correction; orientations unchanged from all81 parent'
  write(temp/'cotrain_provenance.json',provenance)
  manifest['summary']['dataset']=str(dest);manifest['position_correction']=position;manifest['hybrid_parent']=str(source);manifest.pop('position_only_parent',None)
  if isinstance(manifest.get('orientation_correction'),dict):manifest['orientation_correction']['position']='automatic_contact'
  write(temp/'cube_1021_manifest.json',manifest)
  # The copied validation describes the parent, not this new hybrid.
  (temp/'orientation_validation.json').unlink(missing_ok=True)
  for rel,digest in original.items():assert sha(source/rel)==digest
  videos=list((temp/'videos').rglob('*.mp4'));assert len(videos)==210
  for f in videos:
   old=source/f.relative_to(temp);assert os.path.samefile(f,old) or sha(f)==sha(old)
  report=dict(dataset=str(dest),parent=str(source),status='passed',episodes=70,ego=50,real=20,frames=sum(map(len,state_arrays)),videos=210,native_position_float32_max_error_m=max_export_error,checks=['frozen contact predictions and basis-only selected variant loaded','81-node position interpolation exact','persisted labels verified','orientation and gripper identical to all81','20 real parquet byte-identical','all auxiliary columns unchanged','unit quaternions','next-frame actions','stats recomputed','210 videos unchanged','parent unchanged'])
  write(temp/'hybrid_validation.json',report);temp.rename(dest);reports.append(report);print(json.dumps(report),flush=True)
 write(bridge/'hybrid_datasets_validation.json',reports)
if __name__=='__main__':main()
