"""Evaluate persisted r50 TCP poses at corresponding native gripper events."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.events import extract_events, event_health
from evaluation.loaders.eef_json import load_eef_json
from evaluation.types import ArmTrajectory, DualArmTrajectory
from scripts.paired_batch import load_pairs


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/mnt/data/xule/TATE/outputs/scenebridge_1103'))
    parser.add_argument('--tasks', nargs='+', choices=['cube','bowl','hanging','drawer','cola'], default=['cube','bowl','hanging','drawer','cola'])
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--include-release', action='store_true',
                        help='Also evaluate open events after a grasp, excluding initial opening.')
    args = parser.parse_args()
    out = args.output_dir or args.root / 'grasp_r50'
    out.mkdir(exist_ok=True)
    details, summaries, dtw = [], [], []
    max_phase_error = 0.0
    max_rotation_check_error = 0.0
    for task in args.tasks:
        work = args.root / task
        dual = task in ['drawer', 'cola']
        sides = ['left', 'right'] if dual else ['right']
        expected = ['open', 'close', 'open', 'close'] if dual else ['open', 'close', 'open']
        result = read(work / 'results.json')
        pairs = load_pairs(work, result['ego_total'])
        dtw.extend(dict(side=r.get('side', 'right'), **r) if 'side' not in r else r
                   for r in result['runs'] if r['real_count'] == 50)
        split = read(work / 'split.json')['calibration']['50']
        holdout = set(split['holdout_pair_ids'])
        train = set(split['pair_ids'])
        assert len(train) == 50 and len(holdout) == result['ego_total']-50 and not train & holdout
        audits = {r['episode']: r for r in read(work / 'ego_audit.json')}
        repairs = {r['episode'] for r in read(work / 'grasp_event_repairs.json')}
        seals = read(work / 'prediction_seals.json')['50']['native_eef_sha256']
        with (work / 'per_episode.csv').open() as f:
            eligible = {(int(r['pair_id']), r.get('side', 'right'))
                        for r in csv.DictReader(f) if r['variant'] == 'r50'}
        phase = {s: np.load(work / 'r50' / ('phase_predictions.npz' if (work/'r50/phase_predictions.npz').exists() else f'phase_predictions_{s}.npz')) for s in sides}
        for i in sorted({i for i, _ in eligible}):
            ep = pairs[i]['ego_episode']
            real_ep = pairs[i]['real_episode']
            raw = load_eef_json(audits[ep]['path'], ep)
            path = work / 'r50' / 'corrected_eef' / f'episode_{ep:06d}.json'
            corrected = load_eef_json(path, ep)
            assert corrected.source['fingerprint'] == seals[path.name]
            assert np.array_equal(raw.timestamps_s, corrected.timestamps_s)
            z = np.load(work / 'real_native' / f'episode_{real_ep:06d}.npz')
            for side in sides:
                if (i, side) not in eligible:
                    continue
                off = 0 if side == 'left' else 8
                valid = z['valid'] if 'valid' in z else np.ones(len(z['times']), dtype=bool)
                target = DualArmTrajectory(real_ep, z['times'], {side: ArmTrajectory(
                    z['values'][:, off:off+7], valid, z['values'][:, off+7].astype(np.int8), f'{side}_flange_zero')})
                a, c, b = raw.sides[side], corrected.sides[side], target.sides[side]
                assert a.frame_name == b.frame_name == c.frame_name
                assert np.array_equal(a.valid, c.valid) and np.array_equal(a.gripper_binary, c.gripper_binary)
                ee, re = extract_events(raw, side), extract_events(target, side)
                assert event_health(ee, expected)['valid'] and event_health(re, expected)['valid']
                saved = phase[side]
                j = list(saved['pair_ids']).index(i)
                ordinals = ([1, 2, 3] if dual else [1, 2]) if args.include_release else ([1, 3] if dual else [1])
                for ordinal in ordinals:
                    e, r = ee[ordinal], re[ordinal]
                    event_type = 'grasp' if ordinal % 2 else 'release'
                    assert e.transition == r.transition == ('close' if ordinal % 2 else 'open')
                    ei, ri = e.frame_index, r.frame_index
                    assert a.valid[ei] and c.valid[ei] and b.valid[ri]
                    row = dict(task=task, side=side, pair_id=i, ego_episode=ep, real_episode=real_ep,
                               close_number=(ordinal+1)//2 if ordinal % 2 else None,
                               event_type=event_type, event_ordinal=ordinal,
                               holdout=i in holdout, repaired_ego_event=ep in repairs,
                               ego_frame=ei, real_frame=ri, ego_time_s=e.timestamp_s, real_time_s=r.timestamp_s,
                               ego_invalid_gap_s=e.invalid_gap_s, real_invalid_gap_s=r.invalid_gap_s)
                    for label, pose in [('before', a.pose_xyzw[ei]), ('after', c.pose_xyzw[ei])]:
                        ref = b.pose_xyzw[ri]
                        delta = (pose[:3] - ref[:3]) * 1000
                        angle = float(np.degrees((Rotation.from_quat(pose[3:]).inv() * Rotation.from_quat(ref[3:])).magnitude()))
                        q1, q2 = np.asarray(pose[3:], dtype=np.float64), np.asarray(ref[3:], dtype=np.float64)
                        q1, q2 = q1/np.linalg.norm(q1), q2/np.linalg.norm(q2)
                        # Chord formula avoids arccos precision loss near zero.
                        if np.dot(q1, q2) < 0:
                            q2 = -q2
                        independent = float(np.degrees(4*np.arctan2(np.linalg.norm(q1-q2), np.linalg.norm(q1+q2))))
                        max_rotation_check_error = max(max_rotation_check_error, abs(angle-independent))
                        row.update({f'{label}_pos_mm': float(np.linalg.norm(delta)), f'{label}_rot_deg': angle})
                        for axis, value in zip('xyz', delta):
                            row[f'{label}_d{axis}_mm'] = float(value)
                    node = (ordinal+1)*20
                    pe = np.linalg.norm(c.position[ei]-saved['corrected_p'][j,node])
                    ae = (Rotation.from_quat(c.quaternion_xyzw[ei]).inv()*Rotation.from_matrix(saved['corrected_r'][j,node])).magnitude()
                    max_phase_error = max(max_phase_error, float(pe), float(ae))
                    assert pe < 1e-8 and ae < 1e-8
                    details.append(row)
            if i % 30 == 0:
                print(task, i, flush=True)
        for side in sides:
            ordinals = ([1,2,3] if dual else [1,2]) if args.include_release else ([1,3] if dual else [1])
            for close in ordinals:
                for cohort in ['all_pairs', 'holdout', 'unrepaired_all_pairs']:
                    rows = [r for r in details if r['task']==task and r['side']==side and r['event_ordinal']==close
                            and (cohort!='holdout' or r['holdout'])
                            and (cohort!='unrepaired_all_pairs' or not r['repaired_ego_event'])]
                    item = dict(task=task, side=side, close_number=(close+1)//2 if close % 2 else None,
                                event_type='grasp' if close % 2 else 'release', cohort=cohort, n=len(rows))
                    for label in ['before', 'after']:
                        for metric in ['pos_mm', 'rot_deg']:
                            values = [r[f'{label}_{metric}'] for r in rows]
                            for stat, value in [('mean',np.mean(values)),('median',np.median(values)),('p90',np.percentile(values,90)),('max',np.max(values))]:
                                item[f'{label}_{metric}_{stat}'] = float(value)
                    item['position_reduction_pct'] = 100*(1-item['after_pos_mm_mean']/item['before_pos_mm_mean'])
                    item['rotation_reduction_pct'] = 100*(1-item['after_rot_deg_mean']/item['before_rot_deg_mean'])
                    summaries.append(item)
        print(task, 'complete', flush=True)
    assert max_rotation_check_error < 1e-7, max_rotation_check_error
    save_csv(out/'per_event.csv', details)
    save_csv(out/'summary.csv', summaries)
    (out/'results.json').write_text(json.dumps(dict(real_count=50,
        definition='Corresponding native grasp/close events and optional post-grasp release/open events; initial opening excluded; TCP Euclidean position and SO(3) angle, no DTW. Second closes separately reported, semantics unverified.',
        source_domain='transductive ego; holdout excludes real references used in calibration',
        validation=dict(status='passed',saved_native_hashes_verified=True,event_rows=len(details),max_phase_node_error=max_phase_error,max_quaternion_angle_difference_deg=max_rotation_check_error),
        runs=summaries,trajectory_dtw_r50=dtw), indent=2, allow_nan=False)+'\n')
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
