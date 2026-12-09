"""Frozen-pair Hand2Gripper comparison, raw and independently refit r50/rank6."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R, RotationSpline

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.align import align_pair
from evaluation.loaders.eef_json import load_eef_json
from evaluation.metrics import evaluate_pair_side
from evaluation.types import ArmTrajectory, DualArmTrajectory
from preprocess.PipelineIO import export_eef_from_cache
from scripts.ablate_scenebridge_rank_1116 import packed
from scripts.evaluate_five_task_corrections import compile_dtw
from scripts.paired_batch import load_pairs

TASKS=[('cube','1106',['right']),('bowl','1106',['right']),('hanging','1106',['right']),
       ('cola','1103',['left','right']),('drawer','1103',['left','right'])]
METHODS=['finger_center','humanego','qwen']
DIAGNOSTIC='qwen_left_axis_aligned'
CONFIGS={scope:dict(method='position_dtw',sample_count=200,max_invalid_gap_s=.25,
                   segment=segment,dtw_window_ratio=None)
         for scope,segment in [('whole_recording',dict(start_event=None,end_event=None)),
                               ('grasp_to_release',dict(start_event=1,end_event=2))]}
_DTW_READY=False


def read(p):return json.loads(p.read_text())


def write(p,value):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def save_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def save_native(path,tr,sides):
    values=np.zeros((tr.n,16));values[:,3:7]=[0,0,0,1];values[:,11:15]=[0,0,0,1]
    arrays=dict(times=tr.timestamps_s)
    for side in sides:
        off=0 if side=='left' else 8;a=tr.sides[side]
        values[:,off:off+7]=a.pose_xyzw;values[:,off+7]=a.gripper_binary
        arrays[side+'_valid']=a.valid
    np.savez_compressed(path,values=values,**arrays)


def load_native(path,ep,sides):
    z=np.load(path);values=z['values'];arms={}
    for side in sides:
        off=0 if side=='left' else 8
        arms[side]=ArmTrajectory(values[:,off:off+7],z[side+'_valid'],values[:,off+7].astype(np.int8),f'{side}_flange_zero')
    return DualArmTrajectory(ep,z['times'],arms)


def stable_angles(a,b):
    q1=a/np.linalg.norm(a,axis=1)[:,None];q2=b/np.linalg.norm(b,axis=1)[:,None]
    q2=np.where((q1*q2).sum(1)[:,None]<0,-q2,q2)
    return np.degrees(4*np.arctan2(np.linalg.norm(q1-q2,axis=1),np.linalg.norm(q1+q2,axis=1)))


def run_task(repo_text,out_text,task,batch,sides):
    global _DTW_READY
    repo,out=Path(repo_text),Path(out_text);dest=out/f'{task}_{batch}';dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():return read(dest/'complete.json')
    work=repo/f'outputs/scenebridge_{batch}'/task;result=read(work/'results.json');pairs=load_pairs(work,result['ego_total'])
    audit={r['episode']:r for r in read(work/'ego_audit.json')};scenes={r['episode']:r for r in read(work/'scene_audit.json')}
    split=read(work/'split.json')['calibration']['50'];train=split['pair_ids'];heldout=set(split['holdout_pair_ids'])
    assert len(train)==50 and len(heldout)==70 and not set(train)&heldout
    with (work/'per_episode.csv').open() as f:
        eligible={(int(r['pair_id']),r.get('side','right')) for r in csv.DictReader(f) if r['variant']=='r50'}
    ids=sorted({i for i,s in eligible});cal=repo/'cfg/preprocess/base/RealSenseD405.yaml';eef=repo/'cfg/preprocess/base/EEFExport.yaml'
    for mode in METHODS:(dest/mode).mkdir(exist_ok=True)
    provenance=[];max_finger_reexport=0.
    if not (dest/'prepared.json').exists():
        for j,i in enumerate(ids):
            ep=pairs[i]['ego_episode'];original_path=Path(audit[ep]['path']);meta=read(original_path);raw=load_eef_json(original_path,ep)
            assert raw.source['fingerprint']==audit[ep]['sha256']
            cache=Path(meta.get('source_hand_cache') or meta['source_wilor_cache'])
            save_native(dest/'finger_center'/f'episode_{ep:06d}.npz',raw,sides)
            for mode in (METHODS if j==0 else METHODS[1:]):
                temp=dest/f'_temporary_{mode}.json'
                payload=export_eef_from_cache(cache,cal,temp,eef,hand2gripper_mode=mode,grasp_mode='finger_center',
                    grasp_close_ratio=.85,grasp_open_ratio=.90,grasp_min_frames=10,
                    active_sides=sides,arm_mode='single_arm' if len(sides)==1 else 'bimanual')
                converted=load_eef_json(temp,ep)
                assert np.array_equal(raw.timestamps_s,converted.timestamps_s)
                arms={}
                for side in sides:
                    a,b=raw.sides[side],converted.sides[side]
                    assert np.array_equal(a.valid,b.valid),(task,ep,mode,side,'validity changed')
                    if mode=='finger_center':
                        delta=max(float(np.max(abs(a.position[a.valid]-b.position[a.valid]))),float(stable_angles(a.quaternion_xyzw[a.valid],b.quaternion_xyzw[a.valid]).max()))
                        max_finger_reexport=max(max_finger_reexport,delta);assert delta<1e-8
                    if mode=='humanego':assert np.allclose(a.position[a.valid],b.position[a.valid],atol=1e-12,rtol=0)
                    # Preserve published episode-specific event repairs and exact boundaries.
                    arms[side]=ArmTrajectory(b.pose_xyzw,a.valid.copy(),a.gripper_binary.copy(),a.frame_name)
                if mode!='finger_center':save_native(dest/mode/f'episode_{ep:06d}.npz',DualArmTrajectory(ep,raw.timestamps_s,arms),sides)
                if j==0:write(dest/f'{mode}_conversion_metadata.json',{k:v for k,v in payload.items() if k!='frames'})
                temp.unlink()
            provenance.append(dict(pair_id=i,ego_episode=ep,real_episode=pairs[i]['real_episode'],original_path=str(original_path),original_sha256=raw.source['fingerprint'],cache_path=str(cache),cache_sha256=sha(cache)))
            if j%20==0:print(task,'CONVERTED',j,'/',len(ids),flush=True)
        write(dest/'prepared.json',dict(max_finger_reexport_difference=max_finger_reexport,calibration_sha256=sha(cal),eef_config_sha256=sha(eef),source_provenance=provenance))
    preparation=read(dest/'prepared.json')
    assert preparation['calibration_sha256']==sha(cal) and preparation['eef_config_sha256']==sha(eef)
    expected=['open','close','open','close'] if len(sides)==2 else ['open','close','open']
    sources={};phase={};predictions={};checks=[];model_seals=[];real_cache={}
    def feature(ep,side):return np.array(scenes[ep]['scene'] if 'scene' in scenes[ep] else scenes[ep]['scenes'][side])
    def real(i,side):
        if (i,side) not in real_cache:
            ep=pairs[i]['real_episode'];z=np.load(work/'real_native'/f'episode_{ep:06d}.npz');v,t=z['values'],z['times'];off=0 if side=='left' else 8
            valid=z['valid'] if 'valid' in z else np.ones(len(t),bool)
            tr=DualArmTrajectory(ep,t,{side:ArmTrajectory(v[:,off:off+7],valid,v[:,off+7].astype(np.int8),f'{side}_flange_zero')})
            real_cache[i,side]=packed(tr,side,expected)
        return real_cache[i,side]
    for side in sides:
        sideids=[i for i in ids if (i,side) in eligible]
        refs=[real(i,side) for i in train];tp=np.array([x['p'] for x in refs]);tr=np.array([x['r'] for x in refs]);tf=np.array([feature(pairs[i]['real_episode'],side) for i in train])
        variants=METHODS+([DIAGNOSTIC] if side=='left' else [])
        for mode in variants:
            rows=[]
            for i in sideids:
                ep=pairs[i]['ego_episode'];stored_mode='qwen' if mode==DIAGNOSTIC else mode
                trajectory=load_native(dest/stored_mode/f'episode_{ep:06d}.npz',ep,[side])
                if mode==DIAGNOSTIC:
                    a=trajectory.sides[side];pose=a.pose_xyzw.copy();v=a.valid
                    # Known frame-gauge control, determined from code only; no GT fit.
                    pose[v,3:]=(R.from_quat(pose[v,3:])*R.from_rotvec([np.pi,0,0])).as_quat()
                    trajectory=DualArmTrajectory(ep,trajectory.timestamps_s,{side:ArmTrajectory(pose,a.valid,a.gripper_binary,a.frame_name)})
                sources[i,side,mode]=trajectory
                row=packed(trajectory,side,expected);phase[i,side,mode]=row;rows.append(row)
            p=np.array([x['p'] for x in rows]);r=np.array([x['r'] for x in rows]);f=np.array([feature(pairs[i]['ego_episode'],side) for i in sideids])
            model=SceneBridge(rank=6,outside_scale=.25,shrinkage=.3).fit(p,r,f,tp,tr,tf);cp,cr=model.predict(p,r,f)
            artifact=model.artifact();artifact['provenance']=dict(task=task,batch=batch,side=side,method=mode,real_episode_ids=[pairs[i]['real_episode'] for i in train],ego_episode_ids=[pairs[i]['ego_episode'] for i in sideids],paired_correspondence_used_for_fit=False,fixed_grasp_mode='published finger_center events')
            modelpath=dest/f'{side}_{mode}_model.json';write(modelpath,artifact)
            path=dest/f'{side}_{mode}_predictions.npz';np.savez_compressed(path,pair_ids=np.array(sideids),corrected_p=cp,corrected_r=cr)
            model_seals.append(dict(side=side,method=mode,model_sha256=sha(modelpath),prediction_sha256=sha(path)))
            if mode=='finger_center':
                original_phase=work/'r50'/('phase_predictions.npz' if (work/'r50/phase_predictions.npz').exists() else f'phase_predictions_{side}.npz')
                z=np.load(original_phase);assert sideids==list(z['pair_ids'])
                delta=max(float(np.max(abs(a-b))) for a,b in zip((p,r,cp,cr),(z['raw_p'],z['raw_r'],z['corrected_p'],z['corrected_r'])))
                assert delta<1e-8,(task,side,delta)
                checks.append(dict(side=side,finger_phase_max_difference=delta))
            for j,i in enumerate(sideids):
                source=sources[i,side,mode];row=phase[i,side,mode];a=source.sides[side]
                pos=CubicSpline(row['grid'],cp[j],bc_type='natural')(row['phase'])
                quat=RotationSpline(row['gridt'],R.from_matrix(cr[j]))(source.timestamps_s).as_quat()
                predictions[i,side,mode]=DualArmTrajectory(source.episode_id,source.timestamps_s,{side:ArmTrajectory(np.c_[pos,quat],a.valid,a.gripper_binary,a.frame_name)})
            print(task,side,mode,'FIT',flush=True)
    write(dest/'prediction_seal.json',dict(models=model_seals,calibration_pair_ids=train,heldout_pair_ids=sorted(heldout),sealed_before_heldout_real_loading=True))
    if not _DTW_READY:compile_dtw();_DTW_READY=True
    with (repo/'outputs/mixed_batch_r50_evaluation_1116/per_pair.csv').open() as f:
        baseline={(int(r['pair_id']),r['side'],r['scope']):r for r in csv.DictReader(f) if r['task']==task and r['scope'] in CONFIGS}
    details=[];max_metric_difference=0.;max_angle_check=0.
    for j,i in enumerate(ids):
        for side in sides:
            if (i,side) not in eligible:continue
            target=real(i,side)['trajectory'];variants=METHODS+([DIAGNOSTIC] if side=='left' else [])
            for scope,config in CONFIGS.items():
                common_paths={}
                for mode in variants:
                    for state in ['before','after']:
                        pred=sources[i,side,mode] if state=='before' else predictions[i,side,mode]
                        al=align_pair(pred,target,side,config);metric=evaluate_pair_side(pred,target,side,al,config)
                        if mode=='finger_center':common_paths[state]=al
                        ref=common_paths[state]
                        assert np.array_equal(al.ego.valid,ref.ego.valid) and np.array_equal(al.real.valid,ref.real.valid)
                        qa=al.ego.pose_xyzw[al.ego_indices,3:];qb=al.real.pose_xyzw[al.real_indices,3:]
                        own_rot=float(stable_angles(qa,qb).mean());delta=abs(own_rot-metric['D_rot_deg']);max_angle_check=max(max_angle_check,delta);assert delta<1e-7
                        fixed_rot=float(stable_angles(al.ego.pose_xyzw[ref.ego_indices,3:],al.real.pose_xyzw[ref.real_indices,3:]).mean())
                        record=dict(task=task,batch=batch,side=side,pair_id=i,ego_episode=pairs[i]['ego_episode'],real_episode=pairs[i]['real_episode'],heldout=i in heldout,method=mode,state=state,scope=scope,rot_deg=metric['D_rot_deg'],fixed_finger_path_rot_deg=fixed_rot,pos_mm=metric['D_pos_m']*1000)
                        details.append(record)
                        if mode=='finger_center':
                            original=baseline[i,side,scope]
                            diff=max(abs(record['rot_deg']-float(original[state+'_rot_deg'])),abs(record['pos_mm']-float(original[state+'_pos_mm'])))
                            max_metric_difference=max(max_metric_difference,diff);assert diff<1e-7,(task,side,i,scope,state,diff)
                        if mode=='humanego':
                            assert np.array_equal(al.ego_indices,ref.ego_indices) and np.array_equal(al.real_indices,ref.real_indices)
        if j%20==0:print(task,'EVALUATED',j,'/',len(ids),flush=True)
    save_csv(dest/'per_pair.csv',details)
    validation=dict(task=task,batch=batch,status='passed',eligible_arms=len(eligible),checks=checks,finger_metric_max_difference=max_metric_difference,independent_angle_max_difference=max_angle_check,rows=len(details),source_preparation_sha256=sha(dest/'prepared.json'))
    write(dest/'complete.json',validation);print(task,'COMPLETE',flush=True);return validation


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=Path,default=Path('/mnt/data/xule/TATE'));ap.add_argument('--workers',type=int,default=2);args=ap.parse_args()
    out=args.repo/'outputs/h2g_comparison_1116';out.mkdir(exist_ok=True)
    protocol=dict(tasks=TASKS,methods=METHODS,states=['before','after'],configs=CONFIGS,calibration=dict(real_count=50,rank=6,outside_scale=.25,shrinkage=.3,independent_fit_per_method_and_arm=True),grasp_signal='published finger_center signal including prior source-only repairs, fixed for all methods',common_frames='assert exact match to original valid masks',cohorts=['all_pairs','heldout_real'],mapping='current shared per-arm T_tcp_in_hand and camera calibration; no GT-tuned frame alignment',diagnostic=dict(method=DIAGNOSTIC,side='left only',transform='right-multiply raw TCP rotation by diag(1,-1,-1); then refit own SceneBridge; compensates code-defined Qwen left hand gauge',not_part_of_main_three_methods=True),script_sha256=sha(Path(__file__)),method_sha256=sha(args.repo/'preprocess/Hand2Gripper.py'),export_sha256=sha(args.repo/'preprocess/PipelineIO.py'))
    write(out/'protocol.json',protocol);write(out/'status.json',dict(state='running',pid=os.getpid(),started_at=time.time()))
    validations=[]
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(run_task,str(args.repo),str(out),*task) for task in TASKS]
            for future in as_completed(jobs):
                validations.append(future.result());write(out/'status.json',dict(state='running',pid=os.getpid(),completed_tasks=len(validations),validations=validations,updated_at=time.time()))
        details=[]
        for task,batch,sides in TASKS:
            with (out/f'{task}_{batch}'/'per_pair.csv').open() as f:
                for r in csv.DictReader(f):
                    r.update(pair_id=int(r['pair_id']),heldout=r['heldout']=='True',rot_deg=float(r['rot_deg']),fixed_finger_path_rot_deg=float(r['fixed_finger_path_rot_deg']),pos_mm=float(r['pos_mm']));details.append(r)
        summary=[]
        for task,batch,sides in TASKS:
            for side in sides:
                for method in METHODS+([DIAGNOSTIC] if side=='left' else []):
                    for state in ['before','after']:
                        for scope in CONFIGS:
                            for cohort in ['all_pairs','heldout_real']:
                                rows=[r for r in details if r['task']==task and r['side']==side and r['method']==method and r['state']==state and r['scope']==scope and (cohort=='all_pairs' or r['heldout'])]
                                summary.append(dict(task=task,batch=batch,side=side,method=method,state=state,scope=scope,cohort=cohort,n=len(rows),rot_deg=float(np.mean([r['rot_deg'] for r in rows])),fixed_finger_path_rot_deg=float(np.mean([r['fixed_finger_path_rot_deg'] for r in rows])),pos_mm=float(np.mean([r['pos_mm'] for r in rows]))))
        averages=[]
        for method in METHODS+['qwen_axis_aligned_diagnostic']:
            for state in ['before','after']:
                for scope in CONFIGS:
                    for cohort in ['all_pairs','heldout_real']:
                        arms=[]
                        for task,batch,sides in TASKS:
                            for side in sides:
                                actual=DIAGNOSTIC if method=='qwen_axis_aligned_diagnostic' and side=='left' else 'qwen' if method=='qwen_axis_aligned_diagnostic' else method
                                arms.append(next(r for r in summary if r['task']==task and r['side']==side and r['method']==actual and r['state']==state and r['scope']==scope and r['cohort']==cohort))
                        values={key:float(np.mean([np.mean([r[key] for r in arms if r['task']==task]) for task,batch,sides in TASKS])) for key in ['rot_deg','fixed_finger_path_rot_deg','pos_mm']}
                        averages.append(dict(method=method,state=state,scope=scope,cohort=cohort,**values))
        save_csv(out/'per_pair.csv',details);save_csv(out/'per_arm_summary.csv',summary);save_csv(out/'task_macro_averages.csv',averages)
        write(out/'results.json',dict(protocol=protocol,validation=validations,per_arm=summary,averages=averages))
        write(out/'status.json',dict(state='complete',pid=os.getpid(),completed_tasks=len(validations),detail_rows=len(details),finished_at=time.time()));print('ALL COMPLETE',flush=True)
    except Exception:
        write(out/'status.json',dict(state='failed',pid=os.getpid(),completed_tasks=len(validations),traceback=traceback.format_exc(),updated_at=time.time()));raise


if __name__=='__main__':main()
