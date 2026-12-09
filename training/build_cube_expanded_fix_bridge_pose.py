"""Export frozen SceneBridge positions and SceneBridge orientation predictions."""
import sys,json,hashlib,shutil,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation,RotationSpline
from training.build_cube_1021_datasets import phase
from training.build_arx_cotrain_datasets import continuous_quaternions
ROOT=Path('/mnt/data/xule/TATE');WORK=ROOT/'outputs/cube_expanded_fix_1027'
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def copy(src,dst):
 if str(src).endswith('.mp4'):
  try:os.link(src,dst)
  except OSError:shutil.copy2(src,dst)
 else:shutil.copy2(src,dst)
 return dst

def main():
 for name,digest in read(WORK/'seal.json').items():assert sha(WORK/name)==digest
 source=ROOT/'outputs/lerobot/local/cube_1_expanded_fix_e50r20_bridge_all81';dest=source.with_name('cube_1_expanded_fix_e50r20_bridge_pose');temp=dest.with_name(dest.name+'.building')
 assert not dest.exists() and not temp.exists()
 pred=np.load(WORK/'expanded_predictions.npz')['bridge_r'];assert pred.shape==(50,81,3,3)
 models=read(WORK/'models.json')['expanded'];manifest=read(source/'cube_1027_manifest.json');original={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file() and p.suffix!='.mp4'};shutil.copytree(source,temp,copy_function=copy)
 states=[];actions=[];max_error=0.;count=0
 for i,rec in enumerate(manifest['sources']):
  rel=Path(f'data/chunk-000/file-{i:03d}.parquet');path=temp/rel;tab=pq.read_table(path);old_s=np.array(tab['observation.state'].to_pylist(),np.float32);old_a=np.array(tab['action'].to_pylist(),np.float32)
  if rec['domain']=='ego':
   assert i==count and rec['episode']==models['ego_ids'][i];eef=Path(rec['eef_path']);assert sha(eef)==rec['input_sha256'];raw=read(eef);assert len(raw['frames'])==len(old_s)+1 and all(f.get('hand_r',{}).get('valid',True) for f in raw['frames'])
   table=pq.read_table(Path(rec['root'])/f"data/chunk-000/file-{rec['episode']:03d}.parquet");times=np.array(table['timestamp'].to_pylist());full=np.vstack([old_s,old_a[-1]]);native,_=phase(full,np.ones(len(full),bool),times);gridt=np.interp(np.linspace(0,4,81),native,times);interp=RotationSpline(gridt,Rotation.from_matrix(pred[i]));assert np.max((interp(gridt).inv()*Rotation.from_matrix(pred[i])).magnitude())<1e-10
   rotations=interp(times);full[:,11:15]=continuous_quaternions(rotations.as_quat());max_error=max(max_error,float(np.max((rotations.inv()*Rotation.from_quat(full[:,11:15])).magnitude())));s,a=full[:-1],full[1:]
   for key,v,old in [('observation.state',s,old_s),('action',a,old_a)]:
    assert np.array_equal(v[:,:11],old[:,:11]) and np.array_equal(v[:,15],old[:,15]);field=tab.schema.field(key);tab=tab.set_column(tab.schema.get_field_index(key),field,pa.array(v.tolist(),type=field.type))
   pq.write_table(tab,path,compression='zstd');count+=1
  else:s,a=old_s,old_a;assert sha(path)==original[str(rel)]
  actual=pq.read_table(path);parent=pq.read_table(source/rel)
  for key,v in [('observation.state',s),('action',a)]:assert np.array_equal(np.array(actual[key].to_pylist(),np.float32),v)
  for key in actual.column_names:
   if key not in ['observation.state','action']:assert actual[key].equals(parent[key])
  assert np.array_equal(a[:-1],s[1:]) and np.isfinite(s).all() and np.isfinite(a).all()
  for v in [s,a]:assert np.max(abs(np.linalg.norm(v[:,11:15],axis=1)-1))<1e-6
  states.append(s);actions.append(a)
 assert count==50 and len(states)==70 and max_error<1e-6
 stats=read(temp/'meta/stats.json')
 for key,arrays in [('observation.state',states),('action',actions)]:
  v=np.concatenate(arrays);stats[key]={k:getattr(v,k)(0).tolist() for k in ['min','max','mean','std']};stats[key]['count']=[len(v)]
 write(temp/'meta/stats.json',stats)
 model=dict(method='SceneBridge orientation transport',model_path=str(WORK/'models.json'),model_sha256=sha(WORK/'models.json'),predictions_sha256=sha(WORK/'expanded_predictions.npz'),orientation_model=models['bridge']['orientation'],reference=models['bridge']['reference'],native_interpolation='RotationSpline through 81 predicted rotations in physical seconds',gt_used_for_fit=False)
 cp=read(temp/'cotrain_provenance.json');cp.update(orientation_correction='SceneBridge',orientation_correction_model=model,position_correction='SceneBridge',parent=str(source));write(temp/'cotrain_provenance.json',cp)
 manifest['summary']['dataset']=str(dest);manifest.update(method='bridge_pose',orientation_correction=model,parent=str(source));write(temp/'cube_1027_manifest.json',manifest)
 for rel,digest in original.items():assert sha(source/rel)==digest
 videos=list((temp/'videos').rglob('*.mp4'));assert len(videos)==210
 for p in videos:
  src=source/p.relative_to(temp);assert os.path.samefile(src,p) or sha(src)==sha(p)
 report=dict(dataset=str(dest),parent=str(source),status='passed',episodes=70,ego=50,real=20,frames=sum(map(len,states)),videos=210,max_orientation_float32_error_rad=max_error,checks=['frozen prediction/model seal','81-node orientation interpolation exact','persisted labels','positions and grippers unchanged','20 real parquet byte-identical','auxiliary columns unchanged','finite unit poses','next-frame actions','statistics recomputed','videos unchanged','parent unchanged'])
 write(temp/'bridge_pose_validation.json',report);temp.rename(dest);write(WORK/'bridge_pose_validation.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
