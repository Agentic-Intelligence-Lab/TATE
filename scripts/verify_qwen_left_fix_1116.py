"""Re-export Qwen with the official basis fix, refit and recompute both scopes."""
from concurrent.futures import ProcessPoolExecutor
import csv,json,os,sys,time,traceback
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from scipy.spatial.transform import Rotation as R,RotationSpline
from scipy.interpolate import CubicSpline
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.compare_h2g_methods_1116 import (TASKS,METHODS,CONFIGS,read,write,sha,save_csv,save_native,load_native,stable_angles)
from scripts.ablate_scenebridge_rank_1116 import packed
from scripts.paired_batch import load_pairs
from scripts.evaluate_five_task_corrections import compile_dtw
from preprocess.PipelineIO import export_eef_from_cache
from evaluation.loaders.eef_json import load_eef_json
from evaluation.types import ArmTrajectory,DualArmTrajectory
from evaluation.align import align_pair
from evaluation.metrics import evaluate_pair_side
from correction.unpaired_scene_bridge import SceneBridge


def run(task,repo_text):
    repo=Path(repo_text);out=repo/'outputs/qwen_left_fix_1116'/task;out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return read(out/'complete.json')
    prev=repo/'outputs/h2g_comparison_1116'/f'{task}_1103';work=repo/'outputs/scenebridge_1103'/task
    prepared=read(prev/'prepared.json');pairs=load_pairs(work,120);split=read(work/'split.json')['calibration']['50'];scenes={r['episode']:r for r in read(work/'scene_audit.json')}
    with (work/'per_episode.csv').open() as f:eligible={(int(r['pair_id']),r['side']) for r in csv.DictReader(f) if r['variant']=='r50'}
    actual={};max_native_angle=max_native_pos=0.;expected_events=['open','close','open','close']
    for j,record in enumerate(prepared['source_provenance']):
        i,ep=record['pair_id'],record['ego_episode'];cache=Path(record['cache_path']);assert sha(cache)==record['cache_sha256']
        temp=out/'_temporary_export.json'
        metadata=export_eef_from_cache(cache,repo/'cfg/preprocess/base/RealSenseD405.yaml',temp,repo/'cfg/preprocess/base/EEFExport.yaml',hand2gripper_mode='qwen',grasp_mode='finger_center',grasp_close_ratio=.85,grasp_open_ratio=.9,grasp_min_frames=10,active_sides=['left','right'],arm_mode='bimanual')
        assert 'left' in metadata['tcp_local_transform']['convention_adjustments']
        tr=load_eef_json(temp,ep);old=load_native(prev/'qwen'/f'episode_{ep:06d}.npz',ep,['left','right']);signals=load_native(prev/'finger_center'/f'episode_{ep:06d}.npz',ep,['left','right'])
        arms={};assert np.array_equal(tr.timestamps_s,old.timestamps_s)
        for side in ['left','right']:
            a,b=tr.sides[side],old.sides[side];assert np.array_equal(a.valid,b.valid);v=a.valid
            target=R.from_quat(b.quaternion_xyzw[v])
            if side=='left':target=target*R.from_rotvec([np.pi,0,0])
            angle=(R.from_quat(a.quaternion_xyzw[v]).inv()*target).magnitude()
            dp=float(np.max(abs(a.position[v]-b.position[v])));dr=float(np.degrees(angle).max())
            max_native_pos=max(max_native_pos,dp);max_native_angle=max(max_native_angle,dr)
            assert dp<1e-10 and dr<1e-7,(task,ep,side,dp,dr)
            arms[side]=ArmTrajectory(a.pose_xyzw,a.valid,signals.sides[side].gripper_binary,a.frame_name)
        tr=DualArmTrajectory(ep,tr.timestamps_s,arms);actual[i]=tr;save_native(out/f'episode_{ep:06d}.npz',tr,['left','right']);temp.unlink()
        if j==0:write(out/'export_metadata.json',{k:v for k,v in metadata.items() if k!='frames'})
        if j%30==0:print(task,'REEXPORTED',j,flush=True)
    predictions={};target_cache={};model_checks=[]
    def real(i,side):
        if (i,side) not in target_cache:
            ep=pairs[i]['real_episode'];z=np.load(work/'real_native'/f'episode_{ep:06d}.npz');v,t=z['values'],z['times'];off=0 if side=='left' else 8
            target_cache[i,side]=DualArmTrajectory(ep,t,{side:ArmTrajectory(v[:,off:off+7],np.ones(len(t),bool),v[:,off+7].astype(np.int8),f'{side}_flange_zero')})
        return target_cache[i,side]
    for side in ['left','right']:
        ids=[i for i in sorted(actual) if (i,side) in eligible];rows=[packed(actual[i],side,expected_events) for i in ids]
        refs=[packed(real(i,side),side,expected_events) for i in split['pair_ids']]
        p,r=np.array([x['p'] for x in rows]),np.array([x['r'] for x in rows]);f=np.array([scenes[pairs[i]['ego_episode']]['scenes'][side] for i in ids]);tf=np.array([scenes[pairs[i]['real_episode']]['scenes'][side] for i in split['pair_ids']])
        m=SceneBridge().fit(p,r,f,np.array([x['p'] for x in refs]),np.array([x['r'] for x in refs]),tf);cp,cr=m.predict(p,r,f)
        old_method='qwen_left_axis_aligned' if side=='left' else 'qwen';expected=np.load(prev/f'{side}_{old_method}_predictions.npz')
        assert list(expected['pair_ids'])==ids
        delta=max(float(np.max(abs(cp-expected['corrected_p']))),float(np.max(abs(cr-expected['corrected_r']))));assert delta<1e-8
        artifact=m.artifact();artifact['provenance']=dict(method='qwen',real_count=50,task=task,side=side,real_episode_ids=[pairs[i]['real_episode'] for i in split['pair_ids']],official_left_frame_fix=True)
        write(out/f'{side}_model.json',artifact);np.savez_compressed(out/f'{side}_predictions.npz',pair_ids=ids,corrected_p=cp,corrected_r=cr);model_checks.append(dict(side=side,max_phase_difference=delta))
        for j,i in enumerate(ids):
            row=rows[j];a=actual[i].sides[side];pose=np.c_[CubicSpline(row['grid'],cp[j],bc_type='natural')(row['phase']),RotationSpline(row['gridt'],R.from_matrix(cr[j]))(actual[i].timestamps_s).as_quat()]
            predictions[i,side]=DualArmTrajectory(actual[i].episode_id,actual[i].timestamps_s,{side:ArmTrajectory(pose,a.valid,a.gripper_binary,a.frame_name)})
    write(out/'sealed.json',dict(models=model_checks,exporter_sha256=sha(repo/'preprocess/PipelineIO.py'),sealed_before_heldout_real_loading=True))
    with (prev/'per_pair.csv').open() as f:
        baseline={(int(r['pair_id']),r['side'],r['state'],r['scope']):r for r in csv.DictReader(f) if r['method']==('qwen_left_axis_aligned' if r['side']=='left' else 'qwen')}
    compile_dtw();rows=[];max_metric=0.
    for j,i in enumerate(sorted(actual)):
        for side in ['left','right']:
            if (i,side) not in eligible:continue
            target=real(i,side)
            for state in ['before','after']:
                source=actual[i] if state=='before' else predictions[i,side]
                for scope,config in CONFIGS.items():
                    al=align_pair(source,target,side,config);m=evaluate_pair_side(source,target,side,al,config)
                    independent=float(stable_angles(al.ego.pose_xyzw[al.ego_indices,3:],al.real.pose_xyzw[al.real_indices,3:]).mean());assert abs(independent-m['D_rot_deg'])<1e-7
                    old=baseline[i,side,state,scope];difference=max(abs(m['D_rot_deg']-float(old['rot_deg'])),abs(m['D_pos_m']*1000-float(old['pos_mm'])));assert difference<1e-7;max_metric=max(max_metric,difference)
                    rows.append(dict(task=task,batch='1103',side=side,pair_id=i,ego_episode=pairs[i]['ego_episode'],real_episode=pairs[i]['real_episode'],heldout=i in split['holdout_pair_ids'],method='qwen',state=state,scope=scope,rot_deg=m['D_rot_deg'],pos_mm=m['D_pos_m']*1000))
        if j%30==0:print(task,'EVALUATED',j,flush=True)
    save_csv(out/'per_pair.csv',rows)
    validation=dict(task=task,status='passed',native_position_max_difference_m=max_native_pos,native_rotation_max_difference_deg=max_native_angle,phase_checks=model_checks,metric_max_difference=max_metric,rows=len(rows));write(out/'complete.json',validation);print(task,'COMPLETE',flush=True);return validation


def main():
    repo=Path('/mnt/data/xule/TATE');out=repo/'outputs/qwen_left_fix_1116';out.mkdir(exist_ok=True);write(out/'status.json',dict(state='running',pid=os.getpid()))
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:validation=list(pool.map(run,['cola','drawer'],[str(repo)]*2))
        old=read(repo/'outputs/h2g_comparison_1116/results.json');records=[r for r in old['per_arm'] if r['method'] in METHODS and not(r['task'] in ['cola','drawer'] and r['method']=='qwen')];details=[]
        for task in ['cola','drawer']:
            with (out/task/'per_pair.csv').open() as f:
                for r in csv.DictReader(f):r.update(heldout=r['heldout']=='True',rot_deg=float(r['rot_deg']),pos_mm=float(r['pos_mm']));details.append(r)
        for task in ['cola','drawer']:
            for side in ['left','right']:
                for state in ['before','after']:
                    for scope in CONFIGS:
                        for cohort in ['all_pairs','heldout_real']:
                            a=[r for r in details if r['task']==task and r['side']==side and r['state']==state and r['scope']==scope and (cohort=='all_pairs' or r['heldout'])]
                            records.append(dict(task=task,batch='1103',side=side,method='qwen',state=state,scope=scope,cohort=cohort,n=len(a),rot_deg=float(np.mean([r['rot_deg'] for r in a])),pos_mm=float(np.mean([r['pos_mm'] for r in a]))))
        summaries=[]
        for method in METHODS:
            for state in ['before','after']:
                for scope in CONFIGS:
                    for cohort in ['all_pairs','heldout_real']:
                        arms=[r for r in records if r['method']==method and r['state']==state and r['scope']==scope and r['cohort']==cohort]
                        summaries.append(dict(method=method,state=state,scope=scope,cohort=cohort,rot_deg=float(np.mean([np.mean([r['rot_deg'] for r in arms if r['task']==task]) for task,batch,sides in TASKS]))))
        write(out/'results.json',dict(validation=validation,averages=summaries,per_arm=records,protocol=old['protocol'],fix='mode-aware Qwen left input-basis correction in official exporter; qwen-left EEF stage cache version 3'))
        save_csv(out/'task_macro_averages.csv',summaries)
        # The common public fields are identical for all method rows.
        save_csv(out/'per_arm_summary.csv',[{k:r[k] for k in ['task','batch','side','method','state','scope','cohort','n','rot_deg','pos_mm']} for r in records])
        write(out/'status.json',dict(state='complete',pid=os.getpid(),finished_at=time.time()));print('ALL COMPLETE',flush=True)
    except Exception:write(out/'status.json',dict(state='failed',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
