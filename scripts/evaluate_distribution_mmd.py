"""CPU, 20-reference scene/action mixture MMD on four ARX and Piper tasks.

Reuses sealed ARX r20 transformations; refits Piper r20 from existing healthy
phase inputs, preserving each task's previously validated orientation charts.
Never overwrites existing transformations, raw data, or LeRobot datasets.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.distribution import (
    arm_features, combine_arms, scene_scaler, scale_scenes, kernel_triplets,
    mmd2_from_grams, bootstrap_scores, balanced_reference,
)
from evaluation.events import extract_events
from evaluation.loaders.eef_json import load_eef_json
from evaluation.types import ArmTrajectory, DualArmTrajectory
from scripts.paired_batch import load_pairs

TASKS = ['cube', 'bowl', 'cola', 'drawer']
ARX_BATCH = dict(cube='1106', bowl='1106', cola='1103', drawer='1103')
PIPER_WORK = dict(cube='piper_cube_1106_tcp145', bowl='piper_tasks_1122/bowl_1118',
                  cola='piper_tasks_1112/cola', drawer='piper_tasks_1122/drawer')
MODES = dict(mean_only='mean', mean_plus_raw_residual='residual', scene_bridge='transport')
LABELS = dict(raw='Original ego coordinates', mean_only='Conditional mean',
              mean_plus_raw_residual='Mean + original residual', scene_bridge='Full SceneBridge')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csvwrite(path, rows):
    with Path(path).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def native_info(t, g, valid):
    t, g, valid = np.asarray(t), np.asarray(g), np.asarray(valid, bool)
    good = np.flatnonzero(valid)
    if len(good) < 4 or np.any(np.diff(t) <= 0):
        raise ValueError('Invalid native trajectory')
    transitions = good[1:][np.diff(g[good]) != 0]
    if len(transitions) < 3 or list(g[transitions[:3]]) != [0, 1, 0]:
        raise ValueError('Expected first open/close/release sequence')
    knots = t[[good[0], *transitions[:3], good[-1]]]
    duration = np.diff(knots)
    assert np.all(duration > 0)
    query = np.linspace(t[good[0]], t[good[-1]], 51)
    indices = np.searchsorted(t[good], query, side='right') - 1
    return dict(duration=duration, gripper=g[good[np.clip(indices, 0, len(good)-1)]],
                valid_fraction=float(np.mean(valid)), native_knots=knots)


def phase_pack(tr, side):
    arm = tr.sides[side]
    t = tr.timestamps_s
    good = np.flatnonzero(arm.valid)
    events = extract_events(tr, side)
    knots = t[[good[0], *[e.frame_index for e in events], good[-1]]]
    assert len(events) in [3, 4] and np.all(np.diff(knots) > 0)
    phase = np.arange(len(knots))
    grid = np.linspace(0, len(knots)-1, 20*(len(knots)-1)+1)
    times = np.interp(grid, phase, knots)
    p = np.column_stack([np.interp(times, t[good], arm.position[good, k]) for k in range(3)])
    r = Slerp(t[good], Rotation.from_quat(arm.quaternion_xyzw[good]))(times).as_matrix()
    return p, r, native_info(t, arm.gripper_binary, arm.valid)


def arx_arm(repo, task, side, dest):
    batch = ARX_BATCH[task]
    work = repo / f'outputs/scenebridge_{batch}' / task
    prior = repo / 'outputs/scenebridge_r20_evaluation_1126' / f'{task}_{batch}_{side}'
    hashes = {}
    def track(path):
        hashes[str(path)] = sha(path)
        return path
    split = read(track(prior/'split.json'))
    seal = read(track(prior/'prediction_seal.json'))
    model_path = track(prior/'model_r20.json')
    assert sha(model_path) == seal['model_sha256']
    inputs = track(prior/'training_inputs.npz')
    assert sha(inputs) == seal['training_inputs_sha256']
    z = np.load(inputs)
    assert len(z['target_p']) == 20
    model = SceneBridge.from_artifact(read(model_path))
    pairs = load_pairs(work, read(track(work/'results.json'))['ego_total'])
    if (work/'pairing.json').exists(): track(work/'pairing.json')
    scenes = {r['episode']: r for r in read(track(work/'scene_audit.json'))}
    audits = {r['episode']: r for r in read(track(work/'ego_audit.json'))}
    pp = track(prior/'scene_bridge_phase.npz')
    stored = np.load(pp)
    ids = list(map(int, stored['pair_ids']))
    assert read(model_path)['provenance']['ego_episode_ids'] == [pairs[i]['ego_episode'] for i in ids]
    holdout = set(split['heldout_pair_ids'])
    selected = [j for j, i in enumerate(ids) if i in holdout]
    chosen = [ids[j] for j in selected]
    assert not set(chosen) & set(split['train_pair_ids'])
    def scene(ep):
        row = scenes[ep]
        return row['scene'] if 'scene' in row else row['scenes'][side]
    source_info = []
    target_info = []
    tp, tr, ts = [], [], []
    for j, pair_id in zip(selected, chosen):
        ep = pairs[pair_id]['ego_episode']
        path = track(Path(audits[ep]['path']))
        assert sha(path) == audits[ep]['sha256']
        src = load_eef_json(path, ep)
        p, r, info = phase_pack(src, side)
        np.testing.assert_allclose(p, z['source_p'][j], atol=1e-12, rtol=0)
        np.testing.assert_allclose(r, z['source_r'][j], atol=1e-12, rtol=0)
        source_info.append(info)
        ep = pairs[pair_id]['real_episode']
        path = track(work/f'real_native/episode_{ep:06d}.npz')
        native = np.load(path)
        t, v = native['times'], native['values']
        offset = 0 if side == 'left' else 8
        valid = native['valid'] if 'valid' in native else np.ones(len(t), bool)
        arm = ArmTrajectory(v[:, offset:offset+7], valid, v[:, offset+7].astype(np.int8), f'{side}_flange_zero')
        ref = DualArmTrajectory(ep, t, {side: arm})
        p, r, info = phase_pack(ref, side)
        tp.append(p); tr.append(r); ts.append(scene(ep)); target_info.append(info)
    predictions = {'raw': (z['source_p'][selected], z['source_r'][selected])}
    for mode, keyword in MODES.items():
        p, r = model.predict(z['source_p'], z['source_r'], z['source_scene'], mode=keyword)
        path = track(prior/f'{mode}_phase.npz')
        assert sha(path) == seal['predictions'][path.name]
        old = np.load(path)
        np.testing.assert_allclose(p, old['p'], atol=1e-10, rtol=0)
        np.testing.assert_allclose(r, old['r'], atol=1e-10, rtol=0)
        predictions[mode] = (p[selected], r[selected])
    source_ids = [pairs[i]['ego_episode'] for i in chosen]
    target_ids = [pairs[i]['real_episode'] for i in chosen]
    metadata = dict(robot='arx', task=task, batch=batch, side=side, paired=True,
                    train_real_ids=split['calibration_real_ids'], source_ids=source_ids, target_ids=target_ids,
                    pair_ids=chosen, source_frame=f'{side}_flange_zero', target_frame=f'{side}_flange_zero',
                    source_domain='transductive', original_model=str(model_path), input_hashes=hashes,
                    source_valid_fraction_min=min(v['valid_fraction'] for v in source_info),
                    reference_point='existing ARX TCP convention; no additional offset')
    return dict(predictions=predictions, source_scene=z['source_scene'][selected], source_info=source_info,
                target_p=np.asarray(tp), target_r=np.asarray(tr), target_scene=np.asarray(ts), target_info=target_info,
                training_scene=z['target_scene'], source_ids=source_ids, target_ids=target_ids, metadata=metadata)


def piper_arm(repo, task, side, dest):
    work = repo/'outputs'/PIPER_WORK[task]
    hashes = {}
    def track(path):
        hashes[str(path)] = sha(path)
        return path
    split = read(track(work/'split.json'))
    geo = read(track(work/'geometry.json'))
    path = track(work/('phase_inputs.npz' if task == 'cube' else f'phase_inputs_{side}.npz'))
    z = np.load(path)
    source_ids, all_target_ids = [list(map(int, z[k])) for k in ['source_ids', 'target_ids']]
    train_ids = (split['target']['50']['train_episodes'] if task == 'cube' else split['calibration']['50']['train'])[:20]
    ix = [all_target_ids.index(ep) for ep in train_ids]
    heldout = [i for i, ep in enumerate(all_target_ids) if ep not in train_ids]
    target_ids = [all_target_ids[i] for i in heldout]
    assert len(ix) == len(set(ix)) == 20 and not set(train_ids) & set(target_ids)
    sp, sr, ss = (z[k] for k in ['source_p', 'source_r', 'source_scene'])
    tp, tr, ts = (z[k][ix] for k in ['target_p', 'target_r', 'target_scene'])
    # Preserve previously validated per-task charts; cube originally fits the
    # direct chart, while the other Piper tasks use domain-centered rotations.
    centered = task != 'cube'
    def fit(p, r, s, qp, qr, qs):
        offset = np.tile(np.eye(3), (r.shape[1], 1, 1))
        if centered:
            source_mean = np.array([Rotation.from_matrix(r[:, k]).mean().as_matrix() for k in range(r.shape[1])])
            target_mean = np.array([Rotation.from_matrix(qr[:, k]).mean().as_matrix() for k in range(qr.shape[1])])
            offset = np.einsum('tij,tkj->tik', target_mean, source_mean)
        aligned = np.einsum('tij,ntjk->ntik', offset, r)
        return SceneBridge(rank=6, outside_scale=.25, shrinkage=.3).fit(p, aligned, s, qp, qr, qs), offset
    model, offset = fit(sp, sr, ss, tp, tr, ts)
    aligned = np.einsum('tij,ntjk->ntik', offset, sr)
    np.savez_compressed(dest/'fitting_inputs.npz', source_p=sp, source_r=sr, source_scene=ss,
                        target_p=tp, target_r=tr, target_scene=ts, train_real_ids=train_ids)
    artifact = dict(core=model.artifact(), orientation_pre_rotation=offset.tolist(),
                    real_count=20, train_real_ids=train_ids, source_ego_ids=source_ids,
                    target_frame=f'piper_{side}_base', reference_point='grasp_center_tcp', tool_offset_m=.145,
                    centered_orientation_chart=centered, source_domain='transductive', paired_fit=False)
    write(dest/'model_r20.json', artifact)
    restored = SceneBridge.from_artifact(read(dest/'model_r20.json')['core'])
    rng = np.random.default_rng(1126)
    a, b = rng.permutation(len(sp)), rng.permutation(20)
    shuffled, so = fit(sp[a], sr[a], ss[a], tp[b], tr[b], ts[b])
    predictions = dict(raw=(sp, sr))
    max_error = 0.
    for mode, keyword in MODES.items():
        p, r = model.predict(sp, aligned, ss, mode=keyword)
        rp, rr = restored.predict(sp, aligned, ss, mode=keyword)
        np.testing.assert_allclose(p, rp, atol=1e-10, rtol=0)
        np.testing.assert_allclose(r, rr, atol=1e-10, rtol=0)
        ap, ar = shuffled.predict(sp, np.einsum('tij,ntjk->ntik', so, sr), ss, mode=keyword)
        error = max(float(np.max(abs(p-ap))), float(np.max(abs(r-ar))))
        assert error < 1e-8
        max_error = max(max_error, error)
        predictions[mode] = (p, r)
        np.savez_compressed(dest/f'{mode}_phase.npz', source_ids=source_ids, p=p, r=r)
    write(dest/'fit_validation.json', dict(status='passed', real_count=20, train_real_ids=train_ids,
          heldout_real_ids=target_ids, independent_domain_permutation_max_error=max_error,
          target_statistics_from_training_indices_only=True,
          fitting_inputs_sha256=sha(dest/'fitting_inputs.npz'), model_sha256=sha(dest/'model_r20.json')))
    records = {(r['domain'], r['episode']): r for r in geo['records']}
    health = {r['episode']: r for r in read(track(work/'ego_health.json'))} if task == 'cube' else None
    def infos(domain, ids):
        result = []
        for ep in ids:
            if task == 'cube' and domain == 'ego':
                path = track(Path(health[ep]['source_path']))
                assert sha(path) == health[ep]['source_sha256']
                row = load_eef_json(path, ep); arm = row.sides['right']
                result.append(native_info(row.timestamps_s, arm.gripper_binary, arm.valid))
            else:
                rec = records[('piper' if task == 'cube' else domain), ep]
                path = track(Path(rec['native_path'] if task == 'cube' else rec['arms'][side]['native']))
                digest = rec['tcp_native_sha256'] if task == 'cube' else rec['arms'][side]['sha256']
                assert sha(path) == digest
                native = np.load(path)
                info = native_info(native['times'], native['gripper_binary'], native['valid'])
                j = (source_ids if domain == 'ego' else all_target_ids).index(ep)
                prefix = 'source' if domain == 'ego' else 'target'
                np.testing.assert_allclose(native['p'], z[prefix+'_p'][j], atol=1e-12, rtol=0)
                np.testing.assert_allclose(native['r'], z[prefix+'_r'][j], atol=1e-12, rtol=0)
                result.append(info)
        return result
    source_info = infos('ego', source_ids)
    target_info = infos('real', target_ids)
    metadata = dict(robot='piper', task=task, batch=PIPER_WORK[task], side=side, paired=False,
                    train_real_ids=train_ids, source_ids=source_ids, target_ids=target_ids,
                    input_hashes=hashes, source_domain='transductive', centered_orientation_chart=centered,
                    target_frame=f'piper_{side}_base', reference_point='grasp_center_tcp', tool_offset_m=.145,
                    raw_baseline_warning='Untransformed ego coordinates are not Piper base coordinates; raw MMD is a numeric domain-gap diagnostic, not physical pose error')
    return dict(predictions=predictions, source_scene=ss, source_info=source_info,
                target_p=z['target_p'][heldout], target_r=z['target_r'][heldout], target_scene=z['target_scene'][heldout],
                target_info=target_info, training_scene=ts, source_ids=source_ids, target_ids=target_ids, metadata=metadata)


def features(data, ids, domain, mode='raw'):
    indices = [data[domain+'_ids'].index(i) for i in ids]
    infos = [data[domain+'_info'][i] for i in indices]
    if domain == 'source':
        p, r = data['predictions'][mode]
    else:
        p, r = data['target_p'], data['target_r']
    return arm_features(p[indices], r[indices], [i['duration'] for i in infos], [i['gripper'] for i in infos])


def evaluate_group(robot, task, name, arms, dest):
    """Evaluate the common episode intersection for a joint bimanual group."""
    source_ids = sorted(set.intersection(*[set(a['source_ids']) for a in arms]))
    target_ids = sorted(set.intersection(*[set(a['target_ids']) for a in arms]))
    paired = robot == 'arx'
    if paired:
        # Pairing can be reversed (cube episode 182/183); never infer parity.
        lookup = {s: t for s, t in zip(arms[0]['source_ids'], arms[0]['target_ids'])}
        source_ids = [s for s in source_ids if lookup[s] in target_ids]
        target_ids = [lookup[s] for s in source_ids]
        for a in arms:
            other = dict(zip(a['source_ids'], a['target_ids']))
            assert all(other[s] == t for s, t in zip(source_ids, target_ids))
    assert len(source_ids) >= 4 and len(target_ids) >= 4
    train_ids = arms[0]['metadata']['train_real_ids']
    assert len(train_ids) == 20 and not set(train_ids) & set(target_ids)
    assert all(a['metadata']['train_real_ids'] == train_ids for a in arms)
    train_scene = np.concatenate([a['training_scene'] for a in arms], axis=1)
    scaler = scene_scaler(train_scene)
    def scenes(domain, ids):
        return np.concatenate([a[domain+'_scene'][[a[domain+'_ids'].index(i) for i in ids]] for a in arms], axis=1)
    source_scene = scale_scenes(scenes('source', source_ids), scaler)
    target_scene = scale_scenes(scenes('target', target_ids), scaler)
    target = combine_arms([features(a, target_ids, 'target') for a in arms])
    target['scene'] = target_scene
    group_dest = dest/name
    group_dest.mkdir(exist_ok=True)
    write(group_dest/'cohort.json', dict(source_ids=source_ids, target_ids=target_ids, train_real_ids=train_ids,
                                       paired=paired, scene_scaler=scaler, sides=[a['metadata']['side'] for a in arms]))
    np.savez_compressed(group_dest/'target_features.npz', **target)
    rows, diagnostics, boot = [], {}, {}
    for mode in ['raw', *MODES]:
        source = combine_arms([features(a, source_ids, 'source', mode) for a in arms])
        source['scene'] = source_scene
        np.savez_compressed(group_dest/f'{mode}_features.npz', **source)
        triplets = kernel_triplets(source, target)
        for metric, grams in triplets.items():
            score = mmd2_from_grams(*grams)
            samples = bootstrap_scores(grams, paired=paired)
            boot[mode, metric] = samples
            rr = balanced_reference(grams)
            rows.append(dict(robot=robot, task=task, group=name, real_count=20, source_n=len(source_ids),
                             heldout_real_n=len(target_ids), mode=mode, metric=metric, mmd2=score,
                             bootstrap_p025=float(np.quantile(samples, .025)), bootstrap_p975=float(np.quantile(samples, .975)),
                             balanced_n=rr['n_per_set'], balanced_mmd2=rr['candidate']['mean'],
                             balanced_real_real_mmd2=rr['real_real']['mean'],
                             real_real_subset_p05=rr['real_real']['p05'], real_real_subset_p95=rr['real_real']['p95']))
        # An independently reordered empirical set must yield exactly the same score.
        perm = np.random.default_rng(17).permutation(len(source_ids))
        assert abs(mmd2_from_grams(*triplets['joint']) - mmd2_from_grams(
            triplets['joint'][0][np.ix_(perm, perm)], triplets['joint'][1], triplets['joint'][2][perm])) < 1e-12
        if mode == 'scene_bridge':
            # Shuffle actions relative to scenes: an actual negative control, not
            # an assertion that finite-sample results must move in one direction.
            rng = np.random.default_rng(1130)
            sx, sy, sxy = triplets['scene']
            ax, ay, axy = triplets['action']
            shuffled = []
            for _ in range(200):
                j = rng.permutation(len(source_ids))
                shuffled.append(mmd2_from_grams(sx*ax[np.ix_(j,j)], sy*ay, sxy*axy[j]))
            diagnostics['scene_action_shuffle'] = dict(original_mmd2=mmd2_from_grams(*triplets['joint']),
                shuffled_mean=float(np.mean(shuffled)), shuffled_p05=float(np.quantile(shuffled,.05)),
                shuffled_p95=float(np.quantile(shuffled,.95)), repeats=200)
            # Check two predeclared kernel scales, without choosing a winner.
            diagnostics['bandwidth_sensitivity'] = {}
            for multiplier in [.5, 2.]:
                kt = kernel_triplets(source, target, bandwidths=np.array([.5,1.,2.])*multiplier)
                diagnostics['bandwidth_sensitivity'][str(multiplier)] = {k:mmd2_from_grams(*v) for k,v in kt.items()}
    differences = []
    for mode in ['mean_only', 'mean_plus_raw_residual']:
        for metric in ['joint', 'action', 'pose']:
            delta = boot['scene_bridge', metric] - boot[mode, metric]
            values = {r['mode']:r['mmd2'] for r in rows if r['metric']==metric}
            differences.append(dict(comparison='scene_bridge - '+mode, metric=metric,
                delta_mmd2=values['scene_bridge']-values[mode], bootstrap_p025=float(np.quantile(delta,.025)),
                bootstrap_p975=float(np.quantile(delta,.975))))
    diagnostics['paired_method_differences'] = differences
    csvwrite(group_dest/'summary.csv', rows)
    write(group_dest/'diagnostics.json', diagnostics)
    return rows


def run_task(repo_text, out_text, robot, task):
    repo, out = Path(repo_text), Path(out_text)
    dest = out/f'{robot}_{task}'
    dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        done = read(dest/'complete.json')
        assert done['runner_sha256'] == sha(Path(__file__))
        assert done['metric_sha256'] == sha(repo/'evaluation/distribution.py')
        for metadata in done['arms']:
            for path, digest in metadata['input_hashes'].items(): assert sha(path) == digest
        return done
    arms = []
    for side in (['left', 'right'] if task in ['cola', 'drawer'] else ['right']):
        arm_dest = dest/('inputs_'+side)
        arm_dest.mkdir(exist_ok=True)
        adapter = arx_arm if robot == 'arx' else piper_arm
        data = adapter(repo, task, side, arm_dest)
        write(arm_dest/'provenance.json', data['metadata'])
        arms.append(data)
        print('PREPARED', robot, task, side, len(data['source_ids']), len(data['target_ids']), flush=True)
    rows = evaluate_group(robot, task, 'task', arms, dest)
    if len(arms) > 1:
        for arm in arms: rows.extend(evaluate_group(robot, task, arm['metadata']['side'], [arm], dest))
    csvwrite(dest/'summary.csv', rows)
    done = dict(status='complete', robot=robot, task=task, rows=rows, arms=[a['metadata'] for a in arms],
                runner_sha256=sha(Path(__file__)), metric_sha256=sha(repo/'evaluation/distribution.py'))
    write(dest/'complete.json', done)
    print('COMPLETE', robot, task, flush=True)
    return done


def report(out, completed):
    rows = [row for task in completed for row in task['rows']]
    csvwrite(out/'summary.csv', rows)
    primary = [r for r in rows if r['group']=='task']
    csvwrite(out/'task_summary.csv', primary)
    lookup = {(r['robot'],r['task'],r['mode'],r['metric']): r for r in primary}
    lines = ['# ARX / Piper 四任务的 20-reference 混合核联合 MMD', '',
        '主分数为非负经验 MMD²（V-statistic），无量纲，越小表示在固定特征和核下两批样本越接近。以下表格乘以 1000 便于阅读；CSV 保留原值。不是 DTW、毫米误差、成功率，也不是 formal conditional MMD。', '',
        '使用 cube、bowl、cola、drawer。ARX 为 cube/bowl_1106、cola/drawer_1103；Piper 为 cube TCP145、bowl_1118、cola_1112、drawer_1122。每个目标机器人、任务、臂恰好使用原随机顺序前 20 条真机拟合。ARX 复用已封存 r20 模型；Piper 新拟合，保持原任务旋转处理方式。', '',
        '## 任务级场景 × 动作联合 MMD² × 1000', '',
        '| 机器人 | 任务 | ego / 留出真机 | 原始 ego† | 仅条件均值 | 均值＋原始残差 | 完整 SceneBridge |',
        '|---|---|---:|---:|---:|---:|---:|']
    for robot in ['arx','piper']:
        for task in TASKS:
            r = lookup[robot,task,'scene_bridge','joint']
            values = ' | '.join(f"{lookup[robot,task,m,'joint']['mmd2']*1000:.3f}" for m in ['raw',*MODES])
            lines.append(f"| {robot.upper()} | {task} | {r['source_n']} / {r['heldout_real_n']} | {values} |")
    lines += ['', '† Piper 原始 ego 仍在源坐标系，因此其原始值仅是数值域差异的诊断，不能视为已统一坐标后的物理误差。ARX/Piper 的不同任务也不应按 MMD 绝对值排名。', '',
        '## 分解与真机参考', '',
        '完整 SceneBridge 的结果；动作 MMD 不包含场景核，位姿 MMD 还去掉耗时和夹爪块。场景 MMD 在四种变换模式下完全相同。', '',
        '| 机器人 | 任务 | 动作 MMD²×1000 | 位姿 MMD²×1000 | 场景 MMD²×1000 | 等量每组 n | 等量联合 MMD²×1000 | Real–Real ×1000 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for robot in ['arx','piper']:
        for task in TASKS:
            r = lookup[robot,task,'scene_bridge','joint']
            v = [lookup[robot,task,'scene_bridge',k]['mmd2']*1000 for k in ['action','pose','scene']]
            lines.append(f"| {robot.upper()} | {task} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | {r['balanced_n']} | {r['balanced_mmd2']*1000:.3f} | {r['balanced_real_real_mmd2']*1000:.3f} |")
    lines += ['', 'Real–Real：从留出真机中抽取两个不重叠的等量集合；方法–Real 使用相同样本量。重复 200 次取均值，不把它当理论下界或接受阈值。具体子集范围见 CSV。', '',
        '## 固定协议', '',
        '- 每个 episode 一条样本；双臂任务取两臂健康 episode 的交集并拼接双臂特征，主表不是左右臂 MMD 的平均值。逐臂结果保存在各任务目录。',
        '- 原有任务相位网格上取 21 点：位置尺度 50 mm；姿态使用旋转矩阵，Frobenius 距离除以 sqrt(2)，尺度 30°。前者是明确的物理尺度，后者为 SO(3) 角的小角度近似而不是欧拉角差。',
        '- 耗时取首次 open、close、release 划分的四段原生时间间隔，使用 log(1+秒)/log(2)；夹爪取完整原生时间轴均匀 51 点的二值状态。位置、姿态、耗时、夹爪四块等权；保留 ego 原生时序，TATE 没有变换耗时/夹爪。',
        '- 场景直接采用每任务原有 image-only 特征；标准化和中位距离带宽仅用 20 条拟合真机确定，所有方法共用。Piper 为目标物尺寸归一化图像特征，不是经过标定的跨相机三维场景坐标。',
        '- 每个核是带宽 0.5、1、2 的 RBF 等权混合；联合核 k = k_scene × k_action。主分数为 mean(Kxx)+mean(Kyy)-2mean(Kxy)，包括对角项，因此有有限样本偏差。',
        '- ARX 使用留出真机对应的 ego；Piper 没有逐条对应，用全部健康 ego 和独立的留出真机集合，不使用最近邻真机重复充当样本。全体 ego 参与源域拟合，属于转导设置。',
        '- 500 次 bootstrap：ARX 按场景配对同时重采样；Piper 两域独立重采样。区间仅是固定模型下的描述性百分位区间，不涵盖重新选择 20 条拟合示范的随机性，不报告两样本独立性假设下的 p 值。',
        '- Piper 两域场景分布不一致，联合 MMD 同时受场景覆盖和动作分布影响；不能将其单独解释成纯条件变换误差。场景 MMD 和动作 MMD 必须一起看。',
        '- 双臂位姿使用各臂原有阶段定义；原生耗时和统一录制时间上的夹爪特征保留部分协同信息，但这不是碰撞检测或完整同步执行检验。',
        '- 每组额外保存 200 次场景–动作打乱诊断和带宽 ×0.5/×2 敏感性。打乱是否变差由数据决定，不据此选择指标或更改参数。', '',
        '## 复现', '',
        '```bash', 'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\',
        '  /mnt/data/envs/lifego/bin/python scripts/evaluate_distribution_mmd.py \\',
        '  --repo /mnt/data/xule/TATE --output outputs/distribution_mmd_r20_1126 --workers 2', '```', '',
        '代码：evaluation/distribution.py、scripts/evaluate_distribution_mmd.py；测试：tests/test_distribution_mmd.py。',
        '结果：task_summary.csv、summary.csv；每组保存 cohort.json、固定特征 NPZ、diagnostics.json；Piper 每臂另保存新 r20 模型、拟合输入和预测。原数据与原变换产物未覆盖。', '',
        '参考：[Gretton et al., A Kernel Two-Sample Test](https://www.jmlr.org/papers/v13/gretton12a.html)。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    write(out/'results.json', dict(tasks=completed, primary_rows=primary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/mnt/data/xule/TATE'))
    parser.add_argument('--output', type=Path, default=Path('outputs/distribution_mmd_r20_1126'))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    out = args.output if args.output.is_absolute() else args.repo/args.output
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    lock = (out/'pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = dict(schema='tate.distribution_mmd.v1', tasks=TASKS, robots=['arx','piper'], real_count=20,
                    seed=1126, estimator='empirical biased MMD squared / V-statistic', bandwidths=[.5,1,2],
                    joint_kernel='mixture_rbf(scene) * mixture_rbf(action)', position_scale_m=.05,
                    rotation_scale_deg=30, pose_nodes=21, gripper_nodes=51, action_block_weights=[.25]*4,
                    bootstrap_repeats=500, real_real_repeats=200, source_fit='transductive',
                    runner_sha256=sha(Path(__file__)), metric_sha256=sha(args.repo/'evaluation/distribution.py'),
                    scenebridge_sha256=sha(args.repo/'correction/unpaired_scene_bridge.py'))
    if (out/'protocol.json').exists(): assert read(out/'protocol.json') == protocol
    write(out/'protocol.json', protocol)
    def status(state, **kwargs):
        write(out/'status.json', dict(state=state, pid=os.getpid(), updated_at=time.time(), **kwargs))
    done = []
    status('running', completed_tasks=[])
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run_task, str(args.repo), str(out), robot, task) for robot in ['arx','piper'] for task in TASKS]
            for job in as_completed(jobs):
                done.append(job.result())
                status('running', completed_tasks=[d['robot']+'_'+d['task'] for d in done])
        done.sort(key=lambda d:(d['robot'], TASKS.index(d['task'])))
        report(out, done)
        status('complete', completed_tasks=[d['robot']+'_'+d['task'] for d in done])
        print('ALL_COMPLETE', out, flush=True)
    except Exception:
        status('failed', completed_tasks=[d['robot']+'_'+d['task'] for d in done], traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
