"""Read-only audit of raw acquisition, exported labels, and paired event geometry."""
import json
import sys
import time
from pathlib import Path

ROOT = Path('/mnt/data/xule/TATE')
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.spatial.transform import Rotation
from evaluation.loaders.eef_json import load_eef_json

OUT = ROOT/'outputs/hanging_1106_diagnosis_1110'
OUT.mkdir(parents=True, exist_ok=True)


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def quant(x):
    x = np.asarray(x)
    return dict(zip(['min', 'p10', 'median', 'p90', 'p99', 'max'],
                    np.quantile(x, [0, .1, .5, .9, .99, 1]).tolist()))


def changes(v):
    return (np.flatnonzero(np.diff(v) != 0)+1).tolist()


def grasp_release(v):
    close = int(np.flatnonzero(np.diff(np.asarray(v, int)) > 0)[0]+1)
    release = next(i for i in changes(v) if i > close and not v[i])
    return close, release


def read(name):
    return json.loads(Path(name).read_text())


def video_frame(source, camera, ep, frame):
    cap = cv2.VideoCapture(str(source/f'videos/observation.images.{camera}/chunk-000/file-{ep:03d}.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    cap.release()
    assert ok, (source, camera, ep, frame)
    return image


def main():
    report = {}
    for task, batch in [('hanging', '1106'), ('hanging', '1103'), ('cube', '1106'), ('bowl', '1106')]:
        label = f'{task}_{batch}'
        src = ROOT.parent/'Data_TATE_1103'/(label if batch == '1106' else task+batch)
        cal = ROOT/f'outputs/scenebridge_{batch}'/task
        pairfile = cal/'pairing.json'
        pairs = read(pairfile)['pairs'] if pairfile.exists() else [dict(real_episode=i*2, ego_episode=i*2+1, pair_id=i) for i in range(120)]
        real_ids = {p['real_episode'] for p in pairs}
        episodes = []
        poses = {'real': [], 'ego_raw': [], 'ego_corrected': []}
        pose_stats = {k: [] for k in poses}
        audits = {x['episode']: x for x in read(cal/'ego_audit.json')}
        for ep in range(240):
            tab = pq.read_table(src/f'data/chunk-000/file-{ep:03d}.parquet')
            state = np.asarray(tab['observation.state'].to_pylist())
            action = np.asarray(tab['action'].to_pylist())
            t = np.asarray(tab['timestamp'].to_pylist())
            is_real = ep in real_ids
            gr = state[:, 13]
            threshold = -2.6 if task == 'cube' else -1.65
            binary = (gr > threshold).astype(int)
            ev = changes(binary)
            close, release = grasp_release(binary) if is_real else (None, None)
            row = dict(episode=ep, domain='real' if is_real else 'ego', frames=len(tab),
                       dt_seconds=quant(np.diff(t)), timestamp_start=float(t[0]),
                       frame_index_valid=bool(np.array_equal(tab['frame_index'].to_pylist(), np.arange(len(tab)))),
                       state_action_max_abs=float(np.max(abs(state-action))),
                       right_joint_span=np.ptp(state[:, 7:13], axis=0).tolist())
            if is_real:
                values = np.load(cal/f'real_native/episode_{ep:06d}.npz')['values']
                grip_mismatch = (gr >= -2.6) != (gr > threshold)
                row.update(gripper_raw=quant(gr), gripper_events=ev,
                           events_deploy_default=changes((gr >= -2.6).astype(int)),
                           deploy_gripper_mismatch_frames=int(grip_mismatch.sum()),
                           left_initial_joints=state[0, :7].tolist(),
                           pre_close_frames=close,
                           post_release_frames=len(tab)-release)
                poses['real'].append(values)
                for stage, idx in [('initial', 0), ('close', close), ('release', release), ('final', len(values)-1)]:
                    row[stage+'_pose'] = values[idx, 8:16].tolist()
                for col in range(7, 13):
                    row.setdefault('max_joint_step_rad', []).append(float(np.max(abs(np.diff(state[:, col])))))
            else:
                for name, path in [('ego_raw', Path(audits[ep]['path'])), ('ego_corrected', cal/f'r50/corrected_eef/episode_{ep:06d}.json')]:
                    tr = load_eef_json(path, ep)
                    arm = tr.sides['right']
                    values = np.column_stack([np.tile([0, 0, 0, 0, 0, 0, 1, 0], (tr.n, 1)), arm.pose_xyzw, arm.gripper_binary])
                    poses[name].append(values)
            episodes.append(row)
        for domain, trajectories in poses.items():
            steps, rotations, allp = [], [], []
            for v in trajectories:
                steps.extend(np.linalg.norm(np.diff(v[:, 8:11], axis=0), axis=1)*1000)
                rots = Rotation.from_quat(v[:, 11:15])
                rotations.extend(np.rad2deg((rots[:-1].inv()*rots[1:]).magnitude()))
                allp.append(v[:, 8:11])
            xyz = np.concatenate(allp)
            pose_stats[domain] = dict(position_step_mm=quant(steps), rotation_step_deg=quant(rotations),
                                      xyz_min=xyz.min(axis=0).tolist(), xyz_max=xyz.max(axis=0).tolist(),
                                      outside_default_workspace_fraction=float(np.mean(np.any((xyz < [-.02, -.20, -.25]) | (xyz > [.45, .40, .18]), axis=1))))
        paired = []
        scene = {x['episode']: x for x in read(cal/'scene_audit.json')}
        for p in pairs:
            rv = np.load(cal/f"real_native/episode_{p['real_episode']:06d}.npz")['values']
            re = grasp_release(rv[:, 15])
            rr = dict(pair_id=p['pair_id'], real_episode=p['real_episode'], ego_episode=p['ego_episode'])
            if scene[p['real_episode']]['healthy'] and scene[p['ego_episode']]['healthy'] and 'scene' in scene[p['real_episode']]:
                rr['scene_pair_difference_px'] = float(np.linalg.norm(np.asarray(scene[p['real_episode']]['scene'])-scene[p['ego_episode']]['scene'])*100)
            for variant, path in [('raw', Path(audits[p['ego_episode']]['path'])), ('corrected', cal/f"r50/corrected_eef/episode_{p['ego_episode']:06d}.json")]:
                arm = load_eef_json(path, p['ego_episode']).sides['right']
                try:
                    ee = grasp_release(arm.gripper_binary)
                except (IndexError, StopIteration):
                    ee = changes(arm.gripper_binary)
                    rr[variant+'_event_count'] = len(ee)
                    continue
                for stage, ri, ei in [('initial', 0, 0), ('close', re[0], ee[0]), ('release', re[-1], ee[-1]), ('final', len(rv)-1, len(arm.position)-1)]:
                    rr[f'{variant}_{stage}_pos_mm'] = float(np.linalg.norm(rv[ri, 8:11]-arm.position[ei])*1000)
                    rr[f'{variant}_{stage}_rot_deg'] = float(np.rad2deg((Rotation.from_quat(rv[ri, 11:15]).inv()*Rotation.from_quat(arm.quaternion_xyzw[ei])).magnitude()))
            paired.append(rr)
        save(label+'_raw_audit.json', episodes)
        save(label+'_pair_events.json', paired)
        summary = dict(episodes=240, real=120, ego=120, pose_stats=pose_stats,
                       frame_count_by_domain={d: quant([r['frames'] for r in episodes if r['domain']==d]) for d in ['real', 'ego']},
                       real_pre_close_frames=quant([r['pre_close_frames'] for r in episodes if r['domain']=='real']),
                       real_post_release_frames=quant([r['post_release_frames'] for r in episodes if r['domain']=='real']),
                       real_gripper_mismatch_fraction=sum(r.get('deploy_gripper_mismatch_frames', 0) for r in episodes)/sum(r['frames'] for r in episodes if r['domain']=='real'),
                       pair_metrics={key: quant([r[key] for r in paired if key in r]) for key in paired[0] if key not in ['pair_id', 'real_episode', 'ego_episode']})
        report[label] = summary
        print('AUDITED', label, flush=True)
        save('data_summary.json', report)
        if label == 'hanging_1106':
            calibration = yaml.safe_load((ROOT/'cfg/preprocess/base/RealSenseD405.yaml').read_text())
            cam = calibration['arm_extrinsics']['right']
            T_cam_eef = np.linalg.inv(np.array(cam['T_eef_frame_in_arm_base'])) @ np.array(cam['T_cam_in_right_arm_base'])
            T_eef_cam = np.linalg.inv(T_cam_eef)
            K = np.array(calibration['intrinsics']['profiles']['640x480']['K'])
            dist = np.array(calibration['intrinsics']['profiles']['640x480']['d'])
            rows = []
            for ep in [0, 50, 100, 150, 200, 238]:
                v = np.load(cal/f'real_native/episode_{ep:06d}.npz')['values']
                ev = grasp_release(v[:, 15])
                images = []
                for stage, frame in [('initial', 0), ('close', ev[0]), ('carry', (ev[0]+ev[1])//2), ('release', ev[1]), ('final', len(v)-1)]:
                    im = video_frame(src, 'head', ep, frame)
                    point = T_eef_cam @ np.r_[v[frame, 8:11], 1]
                    uv, _ = cv2.projectPoints(point[:3].reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)
                    uv = np.rint(uv[0, 0]).astype(int)
                    cv2.drawMarker(im, tuple(uv), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
                    cv2.putText(im, f'ep{ep} {stage} f{frame}', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, .58, (0, 0, 255), 2)
                    images.append(cv2.resize(im, (384, 288)))
                rows.append(np.hstack(images))
            cv2.imwrite(str(OUT/'hanging_real_events_projection.jpg'), np.vstack(rows))
            rows = []
            for ep in [0, 1, 100, 101, 238, 239]:
                images = []
                for camera in ['head', 'left', 'right']:
                    im = video_frame(src, camera, ep, 0)
                    cv2.putText(im, f'ep{ep} {camera}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
                    images.append(cv2.resize(im, (384, 288)))
                rows.append(np.hstack(images))
            cv2.imwrite(str(OUT/'hanging_initial_three_cameras.jpg'), np.vstack(rows))
    # Read every exported hanging dataset: index, time, next-frame labels, camera mask and stats.
    datasets = []
    for path in sorted((ROOT/'outputs/lerobot/local').glob('hanging_1106_*')):
        if not (path/'dataset_manifest.json').is_file():
            continue
        manifest = read(path/'dataset_manifest.json')
        info = read(path/'meta/info.json')
        states, actions = [], []
        for rec in manifest['sources']:
            i = rec['output_episode']
            table = pq.read_table(path/f'data/chunk-000/file-{i:03d}.parquet')
            s = np.asarray(table['observation.state'].to_pylist(), np.float32)
            a = np.asarray(table['action'].to_pylist(), np.float32)
            assert np.array_equal(s[1:], a[:-1]), (path, i, 'action alignment')
            assert np.array_equal(table['frame_index'].to_pylist(), np.arange(len(s)))
            assert np.allclose(np.asarray(table['timestamp'].to_pylist()), np.arange(len(s))/info['fps'], atol=1e-5)
            mask = [True, False, False] if 'head_only' in path.name or rec['domain']=='ego' else [True, True, True]
            assert np.array_equal(np.asarray(table['policy.image_mask'].to_pylist()), np.tile(mask, (len(s), 1)))
            states.append(s)
            actions.append(a)
        stat = read(path/'meta/stats.json')
        for col, values in [('observation.state', np.concatenate(states)), ('action', np.concatenate(actions))]:
            for metric in ['min', 'max', 'mean', 'std']:
                assert np.allclose(getattr(values, metric)(axis=0), stat[col][metric], atol=1e-6), (path, col, metric)
        datasets.append(dict(dataset=path.name, episodes=len(states), frames=sum(len(v) for v in states),
                             prompt=(path/'meta/tasks.jsonl').read_text(), next_frame_alignment=True,
                             camera_masks=True, statistics=True))
    save('export_audit.json', datasets)
    save('data_status.json', dict(state='complete', datasets=len(datasets), finished_at=time.time()))
    print('DATA_AUDIT_COMPLETE', len(datasets), flush=True)


if __name__ == '__main__':
    main()
