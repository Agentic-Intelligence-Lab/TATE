"""Build/validate 1103 recipes from only complete healthy independent-arm r50 EEF."""
import sys,argparse,csv,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.remaining_1103_common import *
import pyarrow.parquet as pq
from training import build_arx_cotrain_datasets as b
from evaluation.loaders.eef_json import load_eef_json
RECIPES=[(100,0),(80,20),(60,40),(50,50),(40,60),(20,80),(0,100)]
def stats(x):return {k:getattr(x,k)(axis=0).tolist() for k in ['min','max','mean','std']}|{'count':[len(x)]}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task',choices=list(TASKS),required=True);args=ap.parse_args();task=args.task;spec=TASKS[task];work=BASE/task;out=ROOT/'outputs/lerobot';source=ROOT.parent/'Data_TATE_1103'/f'{task}1103';info=read(source/'meta/info.json');result=read(work/'results.json');seals=read(work/'prediction_seals.json')['50'];audit={r['episode']:r for r in read(work/'ego_audit.json')};raudit={r['episode']:r for r in read(work/'real_audit.json')};order=read(work/'split.json')['permutation_pair_ids'];good=set(result['fully_observed_healthy_ego_ids']);eo=[2*i+1 for i in order if 2*i+1 in good];ro=[2*i for i in order if all(a['phase_ok'] for a in raudit[2*i]['arms'].values()) and all(a['debounced_frames']==0 for a in raudit[2*i]['gripper_debounce'].values())];mask=b.eef_mask(tuple(spec['sides']));models=seals['models']
 for m in models.values():assert sha(Path(m['path']))==m['sha256']
 selection=dict(task=task,seed=1103,ego_order=eo,real_order=ro,healthy_ego_count=len(eo),healthy_real_count=len(ro),excluded_ego_ids=sorted(set(audit)-good),excluded_real_ids=sorted(set(raudit)-set(ro)),ego_correction_real_count=50,independent_arm_models=models,task_prompt=spec['prompt']);write(work/'cotrain_selection.json',selection);cache={};summaries=[];blocked=[]
 for domain,ids in [('real',ro[:100]),('ego',eo[:100])]:
  for ep in ids:
   path=source/f'data/chunk-000/file-{ep:03d}.parquet';tab=pq.read_table(path);count=len(tab);frames=np.asarray(tab['frame_index'].to_pylist());assert np.array_equal(frames,np.arange(count));rec=dict(domain=domain,episode=ep,source_root=str(source),source_parquet=str(path),source_sha256=sha(path),source_frames=count)
   if domain=='real':
    assert rec['source_sha256']==raudit[ep]['sha256'];z=np.load(work/f'real_native/episode_{ep:06d}.npz');values=b.apply_arm_mask(z['values'],mask);j=np.array(tab['observation.state'].to_pylist())
    for side in spec['sides']:
     off=0 if side=='left' else 8;col=6 if side=='left' else 13;assert np.array_equal(values[:,off+7],(j[:,col]>spec['threshold']).astype(int))
   else:
    eef=work/f'r50/corrected_eef/episode_{ep:06d}.json';assert sha(eef)==seals['native_eef_sha256'][eef.name];tr=load_eef_json(eef,ep);original=Path(audit[ep]['path']);assert sha(original)==audit[ep]['sha256'];old=load_eef_json(original);meta=read(eef)['metadata']['scene_bridge'];assert set(meta['corrected_sides'])==set(spec['sides']);assert tr.n==count;values=np.tile(np.r_[b.CANONICAL_ARM,b.CANONICAL_ARM],(count,1))
    for side in spec['sides']:
     a=tr.sides[side];assert a.valid.all() and old.sides[side].valid.all();assert np.array_equal(a.gripper_binary,old.sides[side].gripper_binary);off=0 if side=='left' else 8;values[:,off:off+7]=a.pose_xyzw;values[:,off+7]=a.gripper_binary
    rec.update(eef_path=str(eef),eef_sha256=sha(eef),original_eef_path=str(original),original_eef_sha256=sha(original))
   for off in [3,11]:values[:,off:off+4]=b.continuous_quaternions(values[:,off:off+4])
   assert len(values)==count and np.isfinite(values).all();cache[domain,ep]=(values.astype(np.float32),frames,rec)
   for key in b.VIDEO_KEYS:
    video=b.source_video(source,key,ep);cap=cv2.VideoCapture(str(video));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));ok,_=cap.read();cap.release();assert ok and n>=count,(video,n,count)
 print(task,'COTRAIN_PREFLIGHT',len(ro),len(eo),flush=True)
 for nr,ne in RECIPES:
  name=f'{task}_1103_r{nr}e{ne}';dest=out/name
  if nr>len(ro) or ne>len(eo):blocked.append(dict(dataset=name,requested_real=nr,requested_ego=ne,available_healthy_real=len(ro),available_healthy_ego=len(eo),reason='not enough complete healthy source episodes; no duplication or repaired samples used'));continue
  if dest.exists():
   man=read(dest/'dataset_manifest.json');assert man['status']=='validated' and man['selection']==selection;summaries.append(man['summary']);continue
  staging=dest.with_name(dest.name+'.building')
  if staging.exists():
   # Only this builder's incomplete staging tree is eligible for rebuilding.
   owner=read(staging/'build_owner.json');assert owner['dataset']==name and owner['builder']=='remaining_1103';import shutil;shutil.rmtree(staging)
  ts=b.TaskSpec(name,'scenebridge_1103','r50',spec['prompt'],tuple(spec['sides']),source,work/'r50/corrected_eef');writer=b.DatasetWriter(staging,info,ts,'train','nodropout','head',eo[:ne],ro[:nr],mask,'seed1103 nested healthy domain prefixes, all train',False,real_gripper_threshold=spec['threshold']);write(staging/'build_owner.json',dict(dataset=name,builder='remaining_1103'));records=[];epstats=[]
  for domain,ids in [('ego',eo[:ne]),('real',ro[:nr])]:
   for ep in ids:
    v,frames,rec=cache[domain,ep];n=len(v);writer.add(source=domain,source_root=source,source_episode=ep,selected=np.arange(n-1),source_length=n,state=v[:-1],action=v[1:],source_frame_index=frames[:-1],image_mask=np.tile([1,0,0] if domain=='ego' else [1,1,1],(n-1,1)).astype(bool));records.append(dict(output_episode=len(records),**rec));epstats.append(dict(episode_index=len(epstats),stats={'observation.state':stats(v[:-1]),'action':stats(v[1:])}))
  summary=writer.finish();summary['dataset']=str(dest);assert summary['episodes']==100;meta=read(staging/'meta/info.json');meta['total_videos']=300;meta['arx_eef']['gripper']=f'binary; real raw > {spec["threshold"]} closed';write(staging/'meta/info.json',meta);b.write_jsonl(staging/'meta/episodes_stats.jsonl',epstats);prov=read(staging/'cotrain_provenance.json');prov.update(correction=None,correction_models=models if ne else {},ego_label_source='direct native r50 SceneBridge EEF, per-arm independent fit',ego_correction_real_count=50 if ne else None,ego_gripper_binary_threshold_raw=None,ego_gripper_source='original healthy grasp_state',gripper_binary_comparison='>',camera_dropout=False,task_prompt=spec['prompt']);write(staging/'cotrain_provenance.json',prov)
  arrays={'observation.state':[],'action':[]};counts={'real':0,'ego':0};offset=0;largest_pose_delta=0.
  for i,rec in enumerate(records):
   tab=pq.read_table(staging/f'data/chunk-000/file-{i:03d}.parquet');s=np.array(tab['observation.state'].to_pylist(),np.float32);a=np.array(tab['action'].to_pylist(),np.float32);v=cache[rec['domain'],rec['episode']][0];assert np.array_equal(s,v[:-1]) and np.array_equal(a,v[1:]);assert np.array_equal(a[:-1],s[1:]);full=np.vstack([s,a[-1]]);assert np.isfinite(full).all();counts[rec['domain']]+=1
   if rec['domain']=='ego':
    tr=load_eef_json(Path(rec['eef_path']))
    for side in spec['sides']:
     off=0 if side=='left' else 8;pose=tr.sides[side].pose_xyzw;delta=float(np.max(abs(full[:,off:off+3]-pose[:,:3])));assert delta<1e-6;largest_pose_delta=max(delta,largest_pose_delta);assert np.max((R.from_quat(full[:,off+3:off+7]).inv()*R.from_quat(pose[:,3:])).magnitude())<1e-6
   for off in [3,11]:assert np.max(abs(np.linalg.norm(full[:,off:off+4],axis=1)-1))<1e-6;assert np.min(np.sum(full[1:,off:off+4]*full[:-1,off:off+4],axis=1))>=-1e-7
   assert np.all(np.array(tab['policy.state_mask'].to_pylist())==mask);assert tab['policy.state_mask'].to_pylist()==tab['policy.action_mask'].to_pylist();assert np.all(np.array(tab['policy.image_mask'].to_pylist())==([1,0,0] if rec['domain']=='ego' else [1,1,1]));assert set(tab['policy.domain'].to_pylist())=={0 if rec['domain']=='ego' else 1};assert set(tab['policy.source_episode_index'].to_pylist())=={rec['episode']};assert np.array_equal(tab['index'].to_pylist(),np.arange(offset,offset+len(s)));assert np.array_equal(tab['frame_index'].to_pylist(),np.arange(len(s)));offset+=len(s)
   for key in b.VIDEO_KEYS:
    dst=staging/'videos'/key/'chunk-000'/f'file-{i:03d}.mp4';src=b.source_video(source,key,rec['episode']);assert dst.is_file() and dst.stat().st_size>0
    if not os.path.samefile(dst,src):assert sha(dst)==sha(src)
   arrays['observation.state'].append(s);arrays['action'].append(a)
  assert counts==dict(real=nr,ego=ne);assert offset==summary['frames'];assert len(list((staging/'videos').rglob('*.mp4')))==300;aggregate=read(staging/'meta/stats.json')
  for key,aa in arrays.items():
   x=np.concatenate(aa)
   for metric in ['min','max','mean','std']:assert np.allclose(getattr(x,metric)(axis=0),aggregate[key][metric],atol=1e-6)
  validation=dict(status='passed',episodes=100,counts=counts,videos=300,frames=offset,max_position_export_error_m=largest_pose_delta,no_repaired_or_incomplete_ego=True,independent_active_arms=spec['sides']);write(staging/'validation.json',validation);write(staging/'dataset_manifest.json',dict(status='validated',task=task,recipe=dict(real=nr,ego=ne),summary=summary,selection=selection,sources=records,validation=validation));staging.rename(dest);summaries.append(summary);write(work/'cotrain_summary.json',summaries);print(task,'COTRAIN_BUILT',name,offset,flush=True)
 write(work/'cotrain_summary.json',summaries);write(work/'cotrain_status.json',dict(state='complete' if not blocked else 'needs_attention',datasets=len(summaries),blocked_recipes=blocked,healthy_real=len(ro),healthy_ego=len(eo)))
 with (work/'cotrain_summary.csv').open('w') as f:
  rows=[dict(dataset=Path(s['dataset']).name,real=s['counts']['real']['episodes'],ego=s['counts']['ego']['episodes'],episodes=s['episodes'],frames=s['frames']) for s in summaries];w=csv.DictWriter(f,fieldnames=['dataset','real','ego','episodes','frames']);w.writeheader();w.writerows(rows)
 print(task,'COTRAIN_COMPLETE',len(summaries),'blocked',len(blocked),flush=True)
if __name__=='__main__':main()
