"""Independently verify exported fixed-horizontal cube cotrain datasets."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/cube_expanded_fix_1027'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
 for name,digest in read(OUT/'seal.json').items():assert sha(OUT/name)==digest
 summaries=read(OUT/'datasets_summary.json');reports=[];orientations=[];hashes={}
 for summary in summaries:
  ds=Path(summary['dataset']);man=read(ds/'cube_1027_manifest.json');info=read(ds/'meta/info.json');stats=read(ds/'meta/stats.json');assert len(man['sources'])==info['total_episodes']==70 and info['total_videos']==210
  states=[];actions=[];rots=[]
  for i,rec in enumerate(man['sources']):
   tab=pq.read_table(ds/f'data/chunk-000/file-{i:03d}.parquet');s=np.array(tab['observation.state'].to_pylist(),np.float32);a=np.array(tab['action'].to_pylist(),np.float32);assert np.array_equal(a[:-1],s[1:]);assert np.isfinite(s).all() and np.isfinite(a).all()
   for v in [s,a]:assert np.max(abs(np.linalg.norm(v[:,11:15],axis=1)-1))<1e-6
   ego=rec['domain']=='ego';assert ego==(i<50);assert set(tab['policy.domain'].to_pylist())=={0 if ego else 1};assert np.all(np.array(tab['policy.image_mask'].to_pylist())==([1,0,0] if ego else [1,1,1]));assert not np.array(tab['policy.state_mask'].to_pylist())[:,:8].any()
   if ego:
    raw=read(Path(rec['eef_path']));g=np.array([f['hand_r']['grasp_state'] for f in raw['frames']]);assert len(g)==len(s)+1 and np.array_equal(s[:,15],g[:-1]) and np.array_equal(a[:,15],g[1:]);assert sha(Path(rec['eef_path']))==rec['input_sha256'];assert rec['episode']==i*2;rots.append(np.vstack([s,a[-1]])[:,11:15])
   else:
    ref=pq.read_table(ROOT/f'outputs/lerobot/local/cube_1_basis_r20/data/chunk-000/file-{i-50:03d}.parquet')
    for k,v in [('observation.state',s),('action',a)]:assert np.array_equal(v,np.array(ref[k].to_pylist(),np.float32))
   for key in ['observation.images.head','observation.images.left','observation.images.right']:
    p=ds/'videos'/key/'chunk-000'/f'file-{i:03d}.mp4';source=Path(rec['root'])/'videos'/key/'chunk-000'/f"file-{rec['episode']:03d}.mp4"
    if str(source) not in hashes:hashes[str(source)]=sha(source)
    assert sha(p)==hashes[str(source)]
   states.append(s);actions.append(a)
  for k,arrays in [('observation.state',states),('action',actions)]:
   v=np.concatenate(arrays);assert len(v)==info['total_frames']==summary['frames']
   for metric in ['mean','std','min','max']:assert np.allclose(getattr(v,metric)(0),stats[k][metric],atol=1e-6)
  orientations.append(rots);reports.append(dict(dataset=ds.name,status='passed',episodes=70,ego=50,real=20,frames=summary['frames'],checks=['sealed model/prediction hashes','source EEF fingerprints','raw grippers preserved','real labels equal basis dataset','finite unit poses','next-frame actions','domain/image/arm masks','210 source-identical videos','all state/action statistics']))
 for a,b in zip(*orientations):assert np.array_equal(a,b)
 (OUT/'independent_validation.json').write_text(json.dumps(reports,indent=2)+'\n');print(json.dumps(reports),flush=True)
if __name__=='__main__':main()
