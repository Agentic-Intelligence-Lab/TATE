"""SceneBridge calibration and exact adjacent-reference DTW evaluation for 1103.

Fits default unpaired SceneBridge on all healthy ego and nested real subsets.
Exports native-time corrected EEF sidecars, then evaluates saved artifacts using
repository alignment and metrics. Paired reference trajectories are not inputs
to fitting except when explicitly selected in that run's calibration subset.
"""
from pathlib import Path
import argparse, copy, csv, hashlib, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R, Slerp, RotationSpline
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.loaders.eef_json import load_eef_json
from evaluation.types import ArmTrajectory, DualArmTrajectory
from evaluation.align import align_pair
from evaluation.metrics import evaluate_pair_side
from evaluation.events import extract_events, event_health
from preprocess.Hand2Gripper import debounce_grasp
from training.build_cube_1021_datasets import phase
from scripts.evaluate_five_task_corrections import compile_dtw
from scripts.paired_batch import load_pairs
ROOT=Path('/mnt/data/xule/TATE'); BASE=ROOT/'outputs/scenebridge_1103'; GRID=np.linspace(0,4,81)
CONFIG=dict(method='position_dtw',sample_count=200,max_invalid_gap_s=.25,segment=dict(start_event='first',end_event='last'),dtw_window_ratio=None)
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def trajectory(ep,v,t,valid):
    return DualArmTrajectory(ep,t,{'right':ArmTrajectory(v[:,8:15],valid,v[:,15].astype(np.int8),'right_flange_zero')})
def pack(ep,v,t,valid,sc):
    ph,p=phase(v,valid,t);ix=np.flatnonzero(valid);gt=np.interp(GRID,ph[ix],t[ix]);r=Slerp(t[ix],R.from_quat(v[ix,11:15]))(gt).as_matrix()
    return dict(episode=ep,values=v,times=t,valid=valid,phase=ph,p=p,r=r,gridt=gt,scene=np.array(sc),trajectory=trajectory(ep,v,t,valid))
def export_native(row,p,r,out,meta):
    # Preserve frame count, timestamps, validity and gripper signal. Native spline
    # interpolation follows the existing full-Bridge bowl exporter.
    t=row['times'];ps=CubicSpline(GRID,p,bc_type='natural');rs=RotationSpline(row['gridt'],R.from_matrix(r));v=row['values'].copy();v[:,8:11]=ps(row['phase']);v[:,11:15]=rs(t).as_quat()
    raw=copy.deepcopy(row['raw']);cam_inv=np.linalg.inv(np.array(raw['arm_transforms']['T_cam_in_output_frame']['right']));mats=np.tile(np.eye(4),(len(t),1,1));mats[:,:3,:3]=R.from_quat(v[:,11:15]).as_matrix();mats[:,:3,3]=v[:,8:11]
    lin=np.gradient(v[:,8:11],t,axis=0);angular_body=rs(t,1);angular_world=np.einsum('nij,nj->ni',mats[:,:3,:3],angular_body)
    for i,frame in enumerate(raw['frames']):
        hand=frame.get('hand_r')
        if hand is None or not row['valid'][i]:continue
        m=mats[i];cm=cam_inv@m
        hand.update(tcp_pose_eef_frame=m.tolist(),eef_pose_world=m.tolist(),tcp_pose_cam=cm.tolist(),eef_pose_cam=cm.tolist(),eef_translation_world=m[:3,3].tolist(),eef_linear_velocity_world=lin[i].tolist(),eef_angular_velocity_world=angular_world[i].tolist())
    raw.setdefault('metadata',{})['scene_bridge']=meta
    raw['kinematic_limits']=dict(source_limits=raw.get('kinematic_limits'),applied_to='source reconstruction only; not re-applied to SceneBridge output')
    path=out/f'episode_{row["episode"]:06d}.json';path.write_text(json.dumps(raw,separators=(',',':'),allow_nan=False))
    valid=row['valid'];np.savez_compressed(out/f'episode_{row["episode"]:06d}.npz',timestamps_s=t,pose_xyzw=v[:,8:15],valid=valid,gripper_binary=v[:,15].astype(np.int8),next_frame_action_xyzw=v[1:,8:15],next_frame_action_gripper=v[1:,15].astype(np.int8),transition_valid=valid[:-1]&valid[1:])
    loaded=load_eef_json(path,episode_id=row['episode']);a=loaded.sides['right'];assert np.array_equal(a.valid,valid);assert np.array_equal(a.gripper_binary,row['values'][:,15].astype(np.int8));assert np.allclose(a.pose_xyzw[valid,:3],v[valid,8:11],atol=1e-12);assert np.max(np.abs(np.linalg.norm(a.quaternion_xyzw[valid],axis=1)-1))<1e-10
    return path

def prepare_ego(path, work):
    """Recover missing task events from ego-only aperture clusters.

    Only used when the fixed default detector fails event health. Never uses
    robot timing, robot geometry, trajectory errors or correction outputs.
    """
    tr=load_eef_json(path);health=event_health(extract_events(tr,'right'),['open','close','open'])
    if health['valid']:return path,None
    original=json.loads(path.read_text());a=tr.sides['right'];events=extract_events(tr,'right')
    if not events or events[0].transition!='open':return path,None
    start=events[0].frame_index;ratio=a.grasp_ratio;ix=np.flatnonzero(a.valid & np.isfinite(ratio) & (np.arange(tr.n)>=start+10))
    if len(ix)<30:return path,None
    x=ratio[ix];cent=np.quantile(x,[.25,.75])
    for _ in range(100):
        labels=np.argmin(abs(x[:,None]-cent),axis=1)
        if min(np.bincount(labels,minlength=2))<10:return path,None
        new=np.array([np.mean(x[labels==k]) for k in range(2)])
        if np.max(abs(cent-new))<1e-9:break
        cent=new
    low,high=sorted(cent)
    if high-low<.25:return path,None
    close=low+.4*(high-low);op=low+.6*(high-low);state=0;g=a.gripper_binary.copy()
    for i in range(start+1,tr.n):
        if not a.valid[i]:continue
        if state==0 and ratio[i]<close:state=1
        elif state==1 and ratio[i]>op:state=0
        g[i]=state
    states,changed=debounce_grasp([int(g[i]) if a.valid[i] else None for i in range(tr.n)],10)
    for i,v in enumerate(states):
        if v is not None:g[i]=v
    trial=copy.deepcopy(tr);trial.sides['right'].gripper_binary=g
    recovered=event_health(extract_events(trial,'right'),['open','close','open'])
    if not recovered['valid']:return path,None
    repair=dict(method='ego-only two-cluster aperture fallback for invalid default sequence',source_path=str(path),source_sha256=sha(path),original_event_health=health,recovered_event_health=recovered,cluster_centers=[float(low),float(high)],close_ratio=float(close),open_ratio=float(op),min_frames=10,debounced_frames=changed,paired_real_used=False)
    for i,frame in enumerate(original['frames']):
        if a.valid[i]:frame['hand_r']['grasp_state']=int(g[i])
    original.setdefault('metadata',{})['grasp_event_repair']=repair
    out=work/'prepared_eef';out.mkdir(exist_ok=True);target=out/(path.parent.name+'.json');target.write_text(json.dumps(original,separators=(',',':')))
    return target,repair

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=['cube','bowl','hanging'],required=True);ap.add_argument('--seed',type=int,default=1103)
    ap.add_argument('--output-base',type=Path,default=BASE);ap.add_argument('--pairs',type=int,default=120)
    args=ap.parse_args();work=args.output_base/args.task;pair_count=args.pairs
    pairs=load_pairs(work,pair_count)
    assert pair_count>75
    scenes=json.loads((work/'scene_audit.json').read_text());assert all(x['healthy'] for x in scenes)
    real_audit=json.loads((work/'real_audit.json').read_text());assert all(x['phase_ok'] for x in real_audit)
    # Split is fixed independently of any measured correction error.
    order=np.random.default_rng(args.seed).permutation(pair_count);split=dict(seed=args.seed,permutation_pair_ids=order.tolist(),common_holdout_pair_ids=order[75:].tolist(),calibration={str(n):dict(pair_ids=order[:n].tolist(),real_episode_ids=[pairs[int(i)]['real_episode'] for i in order[:n]],holdout_pair_ids=order[n:].tolist()) for n in [25,50,75]});write(work/'split.json',split)
    ego=[];exclusions=[];audits=[];repairs=[]
    for i in range(pair_count):
        ep=pairs[i]['ego_episode'];paths=list((work/'preprocess').glob(f'*/artifacts/eef/*/episode_{ep:06d}/eef_raw.json'));assert len(paths)==1,(ep,paths)
        path,repair=prepare_ego(paths[0],work)
        if repair is not None:repairs.append(dict(episode=ep,**repair))
        tr=load_eef_json(path,ep);a=tr.sides['right'];v=np.zeros((tr.n,16));v[:,11:15]=[0,0,0,1];v[:,8:15]=a.pose_xyzw;v[:,15]=a.gripper_binary
        health=event_health(extract_events(tr,'right'),['open','close','open']);audit=dict(episode=ep,pair_id=i,path=str(path),sha256=sha(path),valid_frames=int(a.valid.sum()),total_frames=tr.n,event_health=health)
        audits.append(audit)
        try:
            if not health['valid']:raise ValueError(str(health))
            row=pack(ep,v,tr.timestamps_s,a.valid,scenes[ep]['scene']);row.update(pair_id=i,path=path,raw=json.loads(path.read_text()));ego.append(row)
        except ValueError as ex:exclusions.append(dict(episode=ep,pair_id=i,reason=str(ex)))
    write(work/'grasp_event_repairs.json',repairs);write(work/'ego_audit.json',audits);write(work/'exclusions.json',exclusions);assert len(ego)>=6
    ep=np.array([r['p'] for r in ego]);er=np.array([r['r'] for r in ego]);es=np.array([r['scene'] for r in ego]);ids=np.array([r['pair_id'] for r in ego]);np.savez_compressed(work/'ego_phase.npz',pair_ids=ids,p=ep,r=er,scene=es)
    def real(i):
        real_ep=pairs[i]['real_episode'];z=np.load(work/f'real_native/episode_{real_ep:06d}.npz');return pack(real_ep,z['values'],z['times'],z['valid'],scenes[real_ep]['scene'])
    models={};pred_paths={};seals={}
    for n in [25,50,75]:
        out=work/f'r{n}';out.mkdir(exist_ok=True);native=out/'corrected_eef';native.mkdir(exist_ok=True)
        refs=[real(int(i)) for i in order[:n]];rp=np.array([r['p'] for r in refs]);rr=np.array([r['r'] for r in refs]);rs=np.array([r['scene'] for r in refs]);model=SceneBridge().fit(ep,er,es,rp,rr,rs);cp,cr=model.predict(ep,er,es)
        model_data=model.artifact();model_data['provenance']=dict(task=args.task,seed=args.seed,real_episode_ids=[pairs[int(i)]['real_episode'] for i in order[:n]],ego_episode_ids=[r['episode'] for r in ego],paired_correspondence_used_for_fit=False,source_domain='transductive: all healthy ego trajectories',scene_definition='(initial manipulated-object centroid - target centroid)/100 pixels; median frames 0,5,10',phase_nodes=GRID.tolist(),real_gripper_threshold=-2.6 if args.task=='cube' else -1.65)
        write(out/'model.json',model_data);reload=SceneBridge.from_artifact(json.loads((out/'model.json').read_text()));cp2,cr2=reload.predict(ep,er,es);assert np.allclose(cp,cp2,atol=1e-12) and np.allclose(cr,cr2,atol=1e-12)
        # Independent within-domain ordering must not supply pairing information.
        rng=np.random.default_rng(881);a=rng.permutation(len(ep));b=rng.permutation(n);other=SceneBridge().fit(ep[a],er[a],es[a],rp[b],rr[b],rs[b]).predict(ep,er,es);delta=max(float(np.max(abs(x-y))) for x,y in zip((cp,cr),other));assert delta<1e-8,delta
        np.savez_compressed(out/'phase_predictions.npz',pair_ids=ids,raw_p=ep,raw_r=er,corrected_p=cp,corrected_r=cr)
        pred_paths[n]=[]
        for j,row in enumerate(ego):pred_paths[n].append(export_native(row,cp[j],cr[j],native,dict(model_path=str(out/'model.json'),model_sha256=sha(out/'model.json'),real_count=n,source_eef_sha256=sha(row['path']))))
        seals[str(n)]=dict(model_sha256=sha(out/'model.json'),predictions_sha256=sha(out/'phase_predictions.npz'),independent_permutation_max_error=delta,native_eef_sha256={p.name:sha(p) for p in pred_paths[n]});write(work/'prediction_seals.json',seals);print(args.task,'SEALED',n,len(ego),flush=True)
    # Load paired evaluation references only after all predictions have been saved.
    write(work/'dtw_validation.json',compile_dtw());write(work/'eval_config.json',CONFIG)
    rows=[];alignment_root=work/'alignments';alignment_root.mkdir(exist_ok=True)
    for j,row in enumerate(ego):
        ref=real(row['pair_id'])['trajectory']
        for name,path in [('raw',row['path'])]+[(f'r{n}',pred_paths[n][j]) for n in [25,50,75]]:
            tr=load_eef_json(path,row['episode']);al=align_pair(tr,ref,'right',CONFIG);metrics=evaluate_pair_side(tr,ref,'right',al,CONFIG)
            rows.append(dict(task=args.task,variant=name,pair_id=row['pair_id'],ego_episode=row['episode'],real_episode=pairs[row['pair_id']]['real_episode'],D_pos_mm=metrics['D_pos_m']*1000,D_rot_deg=metrics['D_rot_deg'],dtw_path_length=len(al.ego_indices),ego_valid_samples=int(al.ego.valid.sum()),real_valid_samples=int(al.real.valid.sum())))
            np.savez_compressed(alignment_root/f'{name}_pair_{row["pair_id"]:03d}.npz',ego_indices=al.ego_indices,real_indices=al.real_indices,ego_pose=al.ego.pose_xyzw,real_pose=al.real.pose_xyzw,ego_valid=al.ego.valid,real_valid=al.real.valid)
        if j%20==0:print(args.task,'EVALUATED',j,flush=True)
    with (work/'per_episode.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    result=dict(task=args.task,seed=args.seed,ego_total=pair_count,ego_corrected=len(ego),grasp_event_repaired=len(repairs),exclusions=exclusions,metrics_definition=dict(D_pos_mm='Repository position DTW accumulated Euclidean cost divided by average input length, mm (not DTW path length)',D_rot_deg='Mean SO(3) geodesic error along position DTW path, degrees',segment='first-to-last gripper event; uniform native time resampling to 200 samples'),runs=[])
    summary=[]
    for n in [25,50,75]:
        for cohort,selected in [('all_pairs',np.arange(pair_count)),('holdout',order[n:]),(f'common_holdout{pair_count-75}',order[75:])]:
            selected=set(int(x) for x in selected);before=[x for x in rows if x['variant']=='raw' and x['pair_id'] in selected];after=[x for x in rows if x['variant']==f'r{n}' and x['pair_id'] in selected];assert [x['pair_id'] for x in before]==[x['pair_id'] for x in after]
            r=dict(task=args.task,real_count=n,cohort=cohort,n=len(before),before_pos_mm=float(np.mean([x['D_pos_mm'] for x in before])),after_pos_mm=float(np.mean([x['D_pos_mm'] for x in after])),before_rot_deg=float(np.mean([x['D_rot_deg'] for x in before])),after_rot_deg=float(np.mean([x['D_rot_deg'] for x in after])))
            r.update(position_reduction_pct=100*(1-r['after_pos_mm']/r['before_pos_mm']),rotation_reduction_pct=100*(1-r['after_rot_deg']/r['before_rot_deg']));summary.append(r)
    result['runs']=summary;write(work/'results.json',result)
    with (work/'summary.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(summary[0]));wr.writeheader();wr.writerows(summary)
    write(work/'source_fingerprints.json',{str(ROOT/p):sha(ROOT/p) for p in ['correction/unpaired_scene_bridge.py','correction/scene_transport.py','evaluation/align.py','evaluation/metrics.py','evaluation/events.py','evaluation/resample.py','cfg/preprocess/base/RealSenseD405.yaml','scripts/run_scenebridge_1103.py','scripts/extract_scenebridge_1103.py']});print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
