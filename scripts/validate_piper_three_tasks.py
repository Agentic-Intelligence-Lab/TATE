"""Independent persisted-output, split, scene-match and summary validation."""
import csv
import time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation as R
from correction.piper_tcp import tool_config
from scripts.run_piper_three_tasks import ROOT,BASE,TASKS,read,write,sha,scene_tool_config
from scripts.evaluate_five_task_corrections import compile_dtw



def finalize_metadata(task):
    # Correct frame labels in the shared tool template for the left-arm exports.
    # Numeric predictions/NPZs remain byte-for-byte unchanged.
    work=BASE/task;changes=[]
    for name in ['geometry.json','reference_conversion_validation.json','results.json']:
        path=work/name;obj=read(path);obj['tool_transform']=scene_tool_config()
        obj['tool_transforms_by_side']={s:scene_tool_config(s) for s in TASKS[task]['sides']}
        write(path,obj)
    for side in TASKS[task]['sides']:
        for method in ['pixel','normalized']:
            for n in [25,50,75]:
                out=work/side/method/f'r{n}';path=out/'model.json';obj=read(path);seal=read(out/'prediction_seals.json')
                old_hash=sha(path);assert old_hash==seal['model_sha256']
                old_config=dict(obj['tool_transform']);new_config=scene_tool_config(side)
                assert {k:v for k,v in old_config.items() if k!='coordinate_frame'}=={k:v for k,v in new_config.items() if k!='coordinate_frame'}
                if old_config==new_config:continue
                obj['tool_transform']=new_config;write(path,obj);new_hash=sha(path)
                for name,digest in seal['native_sha256'].items():
                    native=out/'corrected_native'/name;assert sha(native)==digest
                    metadata=read(native.with_suffix('.json'));metadata['tool_transform']=new_config;metadata['model_sha256']=new_hash
                    write(native.with_suffix('.json'),metadata)
                seal['model_sha256']=new_hash;write(out/'prediction_seals.json',seal)
                changes.append(dict(model=str(path),original_model_sha256=old_hash,final_model_sha256=new_hash,native_predictions_unchanged=True))
    write(work/'metadata_finalization.json',dict(status='passed',frame_label_corrections=changes,numeric_predictions_unchanged=True))


def validate(task):
    work=BASE/task;result=read(work/'results.json');geo=read(work/'geometry.json');split=read(work/'split.json');sides=TASKS[task]['sides']
    records={d:{r['episode']:r for r in geo['records'] if r['domain']==d} for d in ['ego','real']}
    assert result['corrected_ego']==len(records['ego']) and result['healthy_piper']==len(records['real'])
    assert result['tool_transform']==scene_tool_config()
    assert set(split['calibration']['25']['train'])<set(split['calibration']['50']['train'])<set(split['calibration']['75']['train'])
    for n in [25,50,75]:
        a=split['calibration'][str(n)]
        assert not set(a['train'])&set(a['holdout']) and set(a['train'])|set(a['holdout'])==set(records['real'])
    matches=read(work/'scene_neighbor_matches.json')
    for match in matches:
        n=match['real_count'];ep=match['ego_episode'];candidates=split['calibration'][str(n)]['holdout']
        source=np.concatenate([records['ego'][ep]['scene']['features'][s]['normalized'] for s in sides])
        target=np.asarray([np.concatenate([records['real'][k]['scene']['features'][s]['normalized'] for s in sides]) for k in candidates])
        distances=np.linalg.norm(target-source,axis=1);j=int(np.argmin(distances))
        assert candidates[j]==match['piper_episode'] and abs(float(distances[j])-match['scene_distance'])<1e-10
    count=0;frames=0;maximum=0.;model_count=0
    for side in sides:
        for rec in records['real'].values():
            z=np.load(rec['arms'][side]['native']);rot=R.from_quat(z['flange_pose_xyzw'][:,3:]).as_matrix()
            local=np.einsum('nji,nj->ni',rot,z['pose_xyzw'][:,:3]-z['flange_pose_xyzw'][:,:3])
            error=float(np.max(abs(local-[0,0,.145])));maximum=max(maximum,error);assert error<1e-12
        for method in ['pixel','normalized']:
            for n in [25,50,75]:
                out=work/side/method/f'r{n}';seal=read(out/'prediction_seals.json');model=read(out/'model.json')
                assert sha(out/'model.json')==seal['model_sha256'] and sha(out/'phase_predictions.npz')==seal['phase_sha256']
                assert model['train_real_ids']==split['calibration'][str(n)]['train'] and model['tool_transform']==scene_tool_config(side)
                assert model['source_ego_ids']==split['ego_ids'];model_count+=1
                assert len(seal['native_sha256'])==len(records['ego'])
                for name,digest in seal['native_sha256'].items():
                    path=out/'corrected_native'/name;assert sha(path)==digest
                    meta=read(path.with_suffix('.json'));assert meta['reference_point']=='grasp_center_tcp' and meta['side']==side and meta['tool_transform']==scene_tool_config(side)
                    z=np.load(path);pose=z['pose_xyzw'];ep=meta['episode'];src=np.load(records['ego'][ep]['arms'][side]['native'])
                    assert np.isfinite(pose).all() and z['valid'].all()
                    for key,srckey in [('timestamps_s','times'),('gripper_binary','gripper_binary'),('valid','valid')]:np.testing.assert_array_equal(z[key],src[srckey])
                    full=np.c_[pose,z['gripper_binary']]
                    np.testing.assert_array_equal(z['state'],full[:-1]);np.testing.assert_array_equal(z['action'],full[1:])
                    np.testing.assert_allclose(np.linalg.norm(pose[:,3:],axis=1),1,atol=1e-12)
                    assert np.min(np.sum(pose[:-1,3:]*pose[1:,3:],axis=1))>=-1e-12
                    assert str(z['target_frame'])==f'piper_{side}_base'
                    count+=1;frames+=len(pose)
    details=list(csv.DictReader((work/'per_scene_neighbor.csv').open()))
    for s in result['runs']:
        rows=[r for r in details if r['side']==s['side'] and r['method']==s['method'] and int(r['real_count'])==s['real_count'] and (s['cohort']=='all_scene_neighbors' or r['close_scene']=='True')]
        assert len(rows)==s['n']
        for key in ['scene_distance','dtw_pos_mm','dtw_rot_deg','grasp_pos_mm','grasp_rot_deg']:
            if rows:assert abs(float(np.mean([float(r[key]) for r in rows]))-s[key])<1e-9
            else:assert s[key] is None
    if task=='cola':
        refs={}
        for row in details:
            key=(int(row['real_count']),int(row['ego_episode']))
            if key in refs:assert refs[key]==int(row['piper_episode'])
            else:refs[key]=int(row['piper_episode'])
        for ep in records['ego']:
            a=np.load(work/f'left/normalized/r50/corrected_native/episode_{ep:06d}.npz');b=np.load(work/f'right/normalized/r50/corrected_native/episode_{ep:06d}.npz')
            assert np.array_equal(a['timestamps_s'],b['timestamps_s']) and np.array_equal(a['source_frame_index'],b['source_frame_index'])
    report=dict(status='passed',task=task,models_checked=model_count,native_exports_checked=count,native_frames_checked=frames,metric_records_checked=len(details),max_tool_offset_local_error_m=maximum,heldout_nearest_scene_selection_independently_verified=True,source_timestamps_and_grippers_preserved=True,next_frame_actions_verified=True,paired_ground_truth=False)
    write(work/'independent_validation.json',report);print('VALIDATED',report,flush=True)
    return report


def main():
    deadline=time.time()+6*3600
    while time.time()<deadline:
        status=read(BASE/'pipeline_status.json')
        if status['state']=='failed':raise RuntimeError(status)
        if status['state']=='complete' and status['stage']=='fit':break
        time.sleep(15)
    else:raise TimeoutError('Calibration did not finish')
    assert read(BASE/'piper_protocol_validation.json')['status']=='passed'
    write(BASE/'dtw_implementation_validation.json',compile_dtw())
    for task in TASKS:finalize_metadata(task)
    reports=[validate(task) for task in TASKS]
    write(BASE/'independent_validation.json',dict(status='passed',tasks=reports))
    status=read(BASE/'pipeline_status.json');status.update(independent_validation='passed');write(BASE/'pipeline_status.json',status)


if __name__=='__main__':main()
