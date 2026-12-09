"""Verify all bowl1027 exported configurations without changing labels."""
import sys,json,hashlib,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from training.build_arx_cotrain_datasets import VIDEO_KEYS
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/bowl_1027'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 for name,digest in read(OUT/'seal.json').items():assert sha(OUT/name)==digest
 reports=[];real_labels={};hashes={};rotations={};positions={};raw_grippers={}
 for summary in read(OUT/'datasets_summary.json'):
  ds=Path(summary['dataset']);man=read(ds/'bowl_1027_manifest.json');info=read(ds/'meta/info.json');stats=read(ds/'meta/stats.json');assert summary['episodes']==info['total_episodes']==len(man['sources']);assert info['total_videos']==3*info['total_episodes'];ss=[];aa=[];m=man['method'];domain_counts={'real':0,'ego':0}
  assert read(ds/'cotrain_provenance.json')['gripper_binary_comparison']=='>'
  for i,rec in enumerate(man['sources']):
   path=ds/f'data/chunk-000/file-{i:03d}.parquet';tab=pq.read_table(path);s=np.array(tab['observation.state'].to_pylist(),np.float32);a=np.array(tab['action'].to_pylist(),np.float32);ego=rec['domain']=='ego';domain_counts[rec['domain']]+=1;key=(rec['root'],rec['episode'],rec.get('source_frame_start',0),rec.get('source_frame_end',len(s)));assert np.array_equal(a[:-1],s[1:]);assert np.isfinite(s).all() and np.isfinite(a).all()
   for v in [s,a]:assert np.max(abs(np.linalg.norm(v[:,11:15],axis=1)-1))<1e-6
   assert set(tab['policy.domain'].to_pylist())=={0 if ego else 1};assert np.all(np.array(tab['policy.image_mask'].to_pylist())==([1,0,0] if ego else [1,1,1]));assert not np.array(tab['policy.state_mask'].to_pylist())[:,:8].any();full=np.vstack([s,a[-1]])
   if not ego:
    if key in real_labels:assert np.array_equal(full,real_labels[key])
    else:real_labels[key]=full
    joints=np.array(pq.read_table(Path(rec['root'])/f"data/chunk-000/file-{rec['episode']:03d}.parquet")['observation.state'].to_pylist());assert np.array_equal(full[:,15],(joints[:,-1]>-1.65))
   else:
    eef=Path(rec['eef_path']);assert sha(eef)==rec['input_sha256'];raw=read(eef);frames=raw['frames'][key[2]:key[3]+1];grip=np.array([f['hand_r']['grasp_state'] for f in frames]);assert len(full)==len(grip) and np.array_equal(full[:,15],grip);raw_grippers[key]=grip
    if m in ['none','shared_phase_position_only']:
     r=np.array([np.array(f['hand_r']['tcp_pose_eef_frame'])[:3,:3] for f in frames]);err=(Rotation.from_quat(full[:,11:15]).inv()*Rotation.from_matrix(r)).magnitude();assert err.max()<1e-6
    if m in ['shared_phase','bridge','contact']:
     if key in rotations:assert np.array_equal(full[:,11:15],rotations[key])
     else:rotations[key]=full[:,11:15]
    if m in ['bridge','full_bridge']:
     if key in positions:assert np.array_equal(full[:,8:11],positions[key])
     else:positions[key]=full[:,8:11]
   for video in VIDEO_KEYS:
    p=ds/'videos'/video/'chunk-000'/f'file-{i:03d}.mp4';src=Path(rec['root'])/'videos'/video/'chunk-000'/f"file-{rec['episode']:03d}.mp4"
    if key[2]==0 and len(s)+1==len(pq.read_table(Path(rec['root'])/f"data/chunk-000/file-{rec['episode']:03d}.parquet")):
     if not os.path.samefile(p,src):
      if str(src) not in hashes:hashes[str(src)]=sha(src)
      assert sha(p)==hashes[str(src)]
    else:
     import cv2
     cap=cv2.VideoCapture(str(p));source_cap=cv2.VideoCapture(str(src));assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(s)+1
     for out_frame,src_frame in [(0,key[2]),(len(s),key[3])]:
      cap.set(cv2.CAP_PROP_POS_FRAMES,out_frame);source_cap.set(cv2.CAP_PROP_POS_FRAMES,src_frame);ok,x=cap.read();ok2,y=source_cap.read();assert ok and ok2;assert np.abs(x.astype(float)-y).mean()<12
     cap.release();source_cap.release()
   ss.append(s);aa.append(a)
  assert domain_counts['real']==(20 if domain_counts['ego'] else summary['episodes']);assert len({(r['root'],r['episode']) for r in man['sources'] if r['domain']=='ego'}) in [0,50]
  for key,arrays in [('observation.state',ss),('action',aa)]:
   v=np.concatenate(arrays);assert len(v)==summary['frames']==info['total_frames']
   for metric in ['min','max','mean','std']:assert np.allclose(getattr(v,metric)(0),stats[key][metric],atol=1e-6)
  reports.append(dict(dataset=ds.name,status='passed',episodes=summary['episodes'],frames=summary['frames'],domains=domain_counts));print(ds.name,'verified',flush=True)
 (OUT/'independent_validation.json').write_text(json.dumps(dict(status='passed',datasets=reports,checks=['sealed model/prediction hashes','real labels identical across configurations','bowl real gripper raw > -1.65','raw ego grippers and EEF hashes','raw rotations preserved for none/position-only','all81 rotations shared across position methods','Bridge positions identical across orientation variants','finite unit poses','next-frame actions','domain/image/arm masks','whole videos source-identical; split clips frame count and endpoint content verified','all state/action statistics']),indent=2)+'\n')
if __name__=='__main__':main()
