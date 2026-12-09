"""Validate saved TCP outputs and compare to post-converted old r50 predictions."""
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from correction.piper_tcp import flange_to_tcp,tool_config
from scripts import piper_cube_bridge as b
from evaluation.events import extract_events

OLD=b.ROOT/'outputs/piper_cube_1106'
NEW=b.ROOT/'outputs/piper_cube_1106_tcp145'
assert b.read(NEW/'pipeline_status.json')['state']=='complete'
assert b.read(OLD/'split.json')==b.read(NEW/'split.json')
assert b.read(OLD/'scene_neighbor_matches.json')==b.read(NEW/'scene_neighbor_matches.json')
assert not b.read(NEW/'exclusions.json')
exports=0
for method in ['pixel','tray_normalized']:
    for n in [25,50,75]:
        root=NEW/method/f'r{n}';model=b.read(root/'model.json');seals=b.read(root/'prediction_seals.json')
        assert b.sha(root/'model.json')==seals['model_sha256']
        assert model['provenance']['tool_transform']==tool_config()
        assert model['provenance']['target_reference_point']=='grasp_center_tcp'
        assert len(seals['native_sha256'])==120
        for name,digest in seals['native_sha256'].items():
            path=root/'corrected_native'/name;assert b.sha(path)==digest
            z=np.load(path);pose=z['pose_xyzw'];full=np.c_[pose,z['gripper_binary']]
            assert np.isfinite(full).all() and z['valid'].all()
            np.testing.assert_array_equal(z['state'],full[:-1]);np.testing.assert_array_equal(z['action'],full[1:])
            np.testing.assert_allclose(np.linalg.norm(pose[:,3:],axis=1),1,atol=1e-12)
            meta=b.read(path.with_suffix('.json'));assert meta['reference_point']=='grasp_center_tcp' and meta['tool_transform']==tool_config()
            exports+=1
rows=list(csv.DictReader((NEW/'per_scene_neighbor.csv').open()))
summary=b.read(NEW/'results.json')['runs']
for s in summary:
    selected=[r for r in rows if r['method']==s['method'] and int(r['real_count'])==s['real_count'] and (s['cohort']=='all_scene_neighbors' or r['close_scene']=='True')]
    assert len(selected)==s['n']
    for key in ['dtw_pos_mm','dtw_rot_deg','grasp_pos_mm','grasp_rot_deg']:
        assert abs(np.mean([float(r[key]) for r in selected])-s[key])<1e-9
b.compile_dtw()
config=dict(method='position_dtw',sample_count=200,max_invalid_gap_s=.25,segment=dict(start_event=0,end_event=2),dtw_window_ratio=None)
details=[]
for row in [r for r in rows if r['method']=='tray_normalized' and r['real_count']=='50']:
    ep=int(row['ego_episode']);refep=int(row['piper_episode'])
    old=np.load(OLD/f'tray_normalized/r50/corrected_native/episode_{ep:06d}.npz')
    pose=flange_to_tcp(old['pose_xyzw']);ref=np.load(NEW/f'piper_native/episode_{refep:06d}.npz')
    candidate=b.trajectory(ep,old['timestamps_s'],pose,old['valid'],old['gripper_binary'],b.FRAME)
    target=b.trajectory(refep,ref['times'],ref['pose_xyzw'],ref['valid'],ref['gripper_binary'],b.FRAME)
    alignment=b.align_pair(candidate,target,'right',config)
    metrics=b.evaluate_pair_side(candidate,target,'right',alignment,config)
    a=extract_events(candidate,'right')[1].frame_index;c=extract_events(target,'right')[1].frame_index
    details.append(dict(ego_episode=ep,piper_episode=refep,dtw_pos_mm=metrics['D_pos_m']*1000,dtw_rot_deg=metrics['D_rot_deg'],grasp_pos_mm=float(np.linalg.norm(pose[a,:3]-ref['pose_xyzw'][c,:3])*1000),grasp_rot_deg=float(np.degrees((Rotation.from_quat(pose[a,3:]).inv()*Rotation.from_quat(ref['pose_xyzw'][c,3:])).magnitude()))))
    if len(details)%30==0:print('COMPARISON',len(details),flush=True)
b.csvwrite(NEW/'old_model_converted_tcp_r50.csv',details)
baseline={key:float(np.mean([r[key] for r in details])) for key in ['dtw_pos_mm','dtw_rot_deg','grasp_pos_mm','grasp_rot_deg']}
current=next(s for s in summary if s['method']=='tray_normalized' and s['real_count']==50 and s['cohort']=='all_scene_neighbors')
b.write(NEW/'tcp_target_comparison.json',dict(is_ground_truth_error=False,same_holdout_and_scene_matching=True,old_flange_model_then_tcp_conversion=baseline,direct_tcp_target_refit=current))
b.write(NEW/'independent_output_validation.json',dict(status='passed',native_exports_checked=exports,metric_records=len(rows),same_episode_splits=True,same_scene_neighbor_matches=True,all_models_and_native_hashes_verified=True,reference_point_and_tool_metadata_verified=True,state_and_next_frame_action_exact=True))
print('VALIDATED',exports,baseline,flush=True)
