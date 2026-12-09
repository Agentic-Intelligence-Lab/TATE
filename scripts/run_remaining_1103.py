"""Independent per-arm SceneBridge fitting, sealed native export and paired DTW."""
from pathlib import Path
import sys,argparse,copy,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.remaining_1103_common import *
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.loaders.eef_json import load_eef_json
from evaluation.align import align_pair
from evaluation.metrics import evaluate_pair_side
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import RotationSpline
from scripts.evaluate_five_task_corrections import compile_dtw

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task',choices=list(TASKS),required=True);args=ap.parse_args();task=args.task;spec=TASKS[task];work=BASE/task;scenes=read(work/'scene_audit.json');real_audit=read(work/'real_audit.json');assert all(x['healthy'] for x in scenes if x['episode']%2==0);assert all(v['phase_ok'] for x in real_audit for v in x['arms'].values())
 order=np.random.default_rng(1103).permutation(120);write(work/'split.json',dict(seed=1103,permutation_pair_ids=order.tolist(),common_holdout_pair_ids=order[75:].tolist(),calibration={str(n):dict(pair_ids=order[:n].tolist(),real_episode_ids=(2*order[:n]).tolist(),holdout_pair_ids=order[n:].tolist()) for n in [25,50,75]}))
 sources={};arms={side:{} for side in spec['sides']};audit=[];exclusions=[]
 for i in range(120):
  ep=2*i+1;paths=list((work/'preprocess').glob(f'*/artifacts/eef/*/episode_{ep:06d}/eef_raw.json'));assert len(paths)==1,(task,ep);path=paths[0];tr=load_eef_json(path,ep);raw=read(path);sources[i]=dict(path=path,raw=raw,trajectory=tr);record=dict(episode=ep,path=str(path),sha256=sha(path),total_frames=tr.n,arms={})
  for side in spec['sides']:
   a=tr.sides[side];health=event_health(extract_events(tr,side),['close' if s else 'open' for s in spec['events']]);rec=dict(valid_frames=int(a.valid.sum()),total_frames=tr.n,event_health=health,scene_healthy=side in scenes[ep]['scenes'],phase_ok=False)
   try:
    if side not in scenes[ep]['scenes']:raise ValueError('unstable/missing initial scene landmark for this arm')
    row=pack(task,side,ep,tr.timestamps_s,a.pose_xyzw,a.valid,a.gripper_binary,scenes[ep]['scenes'][side]);arms[side][i]=row;rec['phase_ok']=True
   except ValueError as e:exclusions.append(dict(episode=ep,side=side,reason=str(e)));rec['error']=str(e)
   record['arms'][side]=rec
  audit.append(record)
 write(work/'ego_audit.json',audit);write(work/'exclusions.json',exclusions);write(work/'grasp_event_repairs.json',[])
 def real(i,side):
  z=np.load(work/f'real_native/episode_{2*i:06d}.npz');off=0 if side=='left' else 8;v=z['values'];return pack(task,side,2*i,z['times'],v[:,off:off+7],np.ones(len(v),bool),v[:,off+7].astype(np.int8),scenes[2*i]['scenes'][side])
 predictions={n:{} for n in [25,50,75]};seals={};permutation_checks={};model_paths={}
 for side,cohort in arms.items():
  assert len(cohort)>=6;ids=list(cohort);rows=list(cohort.values());p=np.array([r['p'] for r in rows]);rot=np.array([r['r'] for r in rows]);scene=np.array([r['scene'] for r in rows]);checks={}
  for n in [25,50,75]:
   out=work/f'r{n}';out.mkdir(exist_ok=True);refs=[real(int(i),side) for i in order[:n]];rp=np.array([r['p'] for r in refs]);rr=np.array([r['r'] for r in refs]);rs=np.array([r['scene'] for r in refs]);model=SceneBridge().fit(p,rot,scene,rp,rr,rs);cp,cr=model.predict(p,rot,scene);artifact=model.artifact();artifact['provenance']=dict(task=task,side=side,seed=1103,real_episode_ids=(2*order[:n]).tolist(),ego_episode_ids=[cohort[i]['episode'] for i in ids],paired_correspondence_used_for_fit=False,source_domain='transductive healthy ego arm cohort',task_config=spec);mp=out/f'model_{side}.json';write(mp,artifact);model_paths[n,side]=mp;restored=SceneBridge.from_artifact(read(mp)).predict(p,rot,scene);assert max(float(np.max(abs(a-b))) for a,b in zip((cp,cr),restored))<1e-10
   rng=np.random.default_rng(881);a=rng.permutation(len(ids));b=rng.permutation(n);other=SceneBridge().fit(p[a],rot[a],scene[a],rp[b],rr[b],rs[b]).predict(p,rot,scene);delta=max(float(np.max(abs(a-b))) for a,b in zip((cp,cr),other));assert delta<1e-8;checks[str(n)]=delta
   np.savez_compressed(out/f'phase_predictions_{side}.npz',pair_ids=np.array(ids),raw_p=p,raw_r=rot,corrected_p=cp,corrected_r=cr)
   for j,i in enumerate(ids):
    row=cohort[i];ps=CubicSpline(row['grid'],cp[j],bc_type='natural');rspline=RotationSpline(row['gridt'],R.from_matrix(cr[j]));pose=np.c_[ps(row['phase']),rspline(row['times']).as_quat()];predictions[n].setdefault(i,{})[side]=pose
   print(task,side,'FITTED',n,len(ids),flush=True)
  permutation_checks[side]=checks
 for n in [25,50,75]:
  out=work/f'r{n}';native=out/'corrected_eef';native.mkdir(exist_ok=True);digests={}
  for i,by_side in predictions[n].items():
   original=sources[i];raw=copy.deepcopy(original['raw']);tr=original['trajectory'];t=tr.timestamps_s;meta={}
   for side,pose in by_side.items():
    key='hand_l' if side=='left' else 'hand_r';valid=tr.sides[side].valid;rr=R.from_quat(pose[:,3:]);mat=np.tile(np.eye(4),(len(t),1,1));mat[:,:3,:3]=rr.as_matrix();mat[:,:3,3]=pose[:,:3];inv=np.linalg.inv(np.asarray(raw['arm_transforms']['T_cam_in_output_frame'][side]));lin=np.gradient(pose[:,:3],t,axis=0);ang=np.zeros_like(lin);ang[:-1]=(rr[1:]*rr[:-1].inv()).as_rotvec()/np.diff(t)[:,None];ang[-1]=ang[-2]
    for k,f in enumerate(raw['frames']):
     h=f.get(key)
     if h is None or not valid[k]:continue
     h.update(tcp_pose_eef_frame=mat[k].tolist(),eef_pose_world=mat[k].tolist(),tcp_pose_cam=(inv@mat[k]).tolist(),eef_pose_cam=(inv@mat[k]).tolist(),eef_translation_world=pose[k,:3].tolist(),eef_linear_velocity_world=lin[k].tolist(),eef_angular_velocity_world=ang[k].tolist())
    mp=model_paths[n,side];meta[side]=dict(model=str(mp),sha256=sha(mp),real_count=n)
   raw.setdefault('metadata',{})['scene_bridge']=dict(task=task,corrected_sides=list(by_side),models=meta,source_sha256=sha(original['path']),independent_arm_fit=True);raw['kinematic_limits']=dict(source_limits=raw.get('kinematic_limits'),applied_to='original reconstruction only, not re-applied after correction');path=native/f'episode_{2*i+1:06d}.json';write(path,raw);loaded=load_eef_json(path)
   for side,pose in by_side.items():
    a=loaded.sides[side];v=a.valid;assert np.array_equal(v,tr.sides[side].valid);assert np.array_equal(a.gripper_binary,tr.sides[side].gripper_binary);assert np.allclose(a.position[v],pose[v,:3],atol=1e-12);assert np.max((R.from_quat(a.quaternion_xyzw[v]).inv()*R.from_quat(pose[v,3:])).magnitude())<1e-10
   digests[path.name]=sha(path)
  seals[str(n)]=dict(models={side:dict(path=str(model_paths[n,side]),sha256=sha(model_paths[n,side]),independent_permutation_error=permutation_checks[side][str(n)]) for side in arms},native_eef_sha256=digests);write(work/'prediction_seals.json',seals);print(task,'SEALED',n,len(digests),flush=True)
 # No paired heldout trajectories read before all models and exports are sealed.
 write(work/'dtw_validation.json',compile_dtw());config=dict(method='position_dtw',sample_count=200,max_invalid_gap_s=.25,segment=dict(start_event=0,end_event=spec['eval_end']),dtw_window_ratio=None);write(work/'eval_config.json',config);metrics=[];alroot=work/'alignments';alroot.mkdir(exist_ok=True);maxcheck=0.
 for side,cohort in arms.items():
  for j,(i,row) in enumerate(cohort.items()):
   target=real(i,side)['trajectory']
   for variant,path in [('raw',sources[i]['path'])]+[(f'r{n}',work/f'r{n}/corrected_eef/episode_{2*i+1:06d}.json') for n in [25,50,75]]:
    source=load_eef_json(path,2*i+1);al=align_pair(source,target,side,config);m=evaluate_pair_side(source,target,side,al,config);record=dict(task=task,side=side,variant=variant,pair_id=i,ego_episode=2*i+1,real_episode=2*i,D_pos_mm=m['D_pos_m']*1000,D_rot_deg=m['D_rot_deg']);metrics.append(record);ap=alroot/f'{side}_{variant}_pair_{i:03d}.npz';np.savez_compressed(ap,ego_indices=al.ego_indices,real_indices=al.real_indices,ego_pose=al.ego.pose_xyzw,real_pose=al.real.pose_xyzw,ego_valid=al.ego.valid,real_valid=al.real.valid)
    z=np.load(ap);a=z['ego_pose'][z['ego_indices']];b=z['real_pose'][z['real_indices']];pos=np.linalg.norm(a[:,:3]-b[:,:3],axis=1).sum()/((z['ego_valid'].sum()+z['real_valid'].sum())/2)*1000;rot=np.degrees((R.from_quat(a[:,3:]).inv()*R.from_quat(b[:,3:])).magnitude()).mean();delta=max(abs(pos-record['D_pos_mm']),abs(rot-record['D_rot_deg']));maxcheck=max(maxcheck,delta);assert delta<1e-8
   if j%20==0:print(task,side,'EVALUATED',j,flush=True)
 with (work/'per_episode.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
 summaries=[]
 for side in spec['sides']:
  for n in [25,50,75]:
   for label,pool in [('all_pairs',range(120)),('holdout',order[n:]),('common_holdout45',order[75:])]:
    pool=set(int(i) for i in pool);before=[r for r in metrics if r['side']==side and r['variant']=='raw' and r['pair_id'] in pool];after=[r for r in metrics if r['side']==side and r['variant']==f'r{n}' and r['pair_id'] in pool];assert [r['pair_id'] for r in before]==[r['pair_id'] for r in after];assert before
    summaries.append(dict(task=task,side=side,real_count=n,cohort=label,n=len(before),before_pos_mm=float(np.mean([r['D_pos_mm'] for r in before])),after_pos_mm=float(np.mean([r['D_pos_mm'] for r in after])),before_rot_deg=float(np.mean([r['D_rot_deg'] for r in before])),after_rot_deg=float(np.mean([r['D_rot_deg'] for r in after]))))
 healthy=[a['episode'] for a in audit if all(v['phase_ok'] and v['valid_frames']==v['total_frames'] for v in a['arms'].values())]
 result=dict(task=task,config=spec,ego_total=120,corrected_per_arm={s:len(c) for s,c in arms.items()},fully_observed_healthy_ego_ids=healthy,exclusions=exclusions,runs=summaries);write(work/'results.json',result)
 with (work/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
 write(work/'independent_validation.json',dict(status='passed',saved_alignment_checks=len(metrics),max_recalculation_error=maxcheck,independent_arm_permutation_errors=permutation_checks,common_holdout_disjoint=True,corrected_ego_with_all_active_arms=len(set.intersection(*(set(c) for c in arms.values())))))
 print(task,'COMPLETE',len(healthy),'fully observed healthy episodes',flush=True)
if __name__=='__main__':main()
