"""Rebuild BOTH domains' normalized scenes from audited image landmarks.

Refit the same r20 Piper transformations and rerun MMD in a new output folder.
Explicitly verifies fitting and evaluation scenes against image geometry.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import signal
import sys
import traceback
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from evaluation.scene_features import target_relative_scene
from evaluation.distribution import kernel_triplets, mmd2_from_grams
from scripts.evaluate_distribution_mmd import (
    TASKS, PIPER_WORK, piper_arm, evaluate_group, read, write, sha, csvwrite,
)


def run(repo_text, out_text, task):
    repo, out = Path(repo_text), Path(out_text)
    dest = out/f'piper_{task}'
    dest.mkdir(parents=True,exist_ok=True)
    work = repo/'outputs'/PIPER_WORK[task]
    geo = read(work/'geometry.json')
    records = {(r['domain'],r['episode']):r for r in geo['records']}
    arms, audit = [], []
    for side in (['left','right'] if task in ['cola','drawer'] else ['right']):
        path = work/('phase_inputs.npz' if task=='cube' else f'phase_inputs_{side}.npz')
        cache = np.load(path)
        rebuilt = {}
        for prefix,domain in [('source','ego'),('target','piper' if task=='cube' else 'real')]:
            rows = []
            for ep in cache[prefix+'_ids']:
                lm = records[domain,int(ep)]['scene']['landmarks']
                obj = lm['red' if task=='cube' else side]
                target = lm['blue' if task=='cube' else 'target']
                scene = target_relative_scene(obj['uv'],target['uv'],target['bbox'])
                fixed = (np.asarray(obj['uv'])-target['uv'])/100
                audit.append(dict(task=task,side=side,domain=domain,episode=int(ep),
                    object_u=obj['uv'][0],object_v=obj['uv'][1],target_u=target['uv'][0],target_v=target['uv'][1],
                    target_width=target['bbox'][2],target_height=target['bbox'][3],s_u=float(scene[0]),s_v=float(scene[1]),
                    cached_u=float(cache[prefix+'_scene'][len(rows),0]),cached_v=float(cache[prefix+'_scene'][len(rows),1]),
                    cached_max_error=float(np.max(abs(scene-cache[prefix+'_scene'][len(rows)]))),
                    fixed100_max_difference=float(np.max(abs(scene-fixed)))))
                rows.append(scene)
            rebuilt[prefix] = np.asarray(rows)
            # Fail closed rather than silently fitting with a mismatched cache.
            np.testing.assert_allclose(rebuilt[prefix],cache[prefix+'_scene'],rtol=0,atol=1e-12)
        arm_dest = dest/('inputs_'+side)
        arm_dest.mkdir(exist_ok=True)
        data = piper_arm(repo,task,side,arm_dest)
        source_ids = list(map(int,cache['source_ids']))
        target_ids = list(map(int,cache['target_ids']))
        train_ids = data['metadata']['train_real_ids']
        assert data['source_ids']==source_ids and len(train_ids)==20
        # Explicit geometry-derived arrays are used for the evaluation.
        data['source_scene'] = rebuilt['source']
        data['training_scene'] = rebuilt['target'][[target_ids.index(i) for i in train_ids]]
        data['target_scene'] = rebuilt['target'][[target_ids.index(i) for i in data['target_ids']]]
        fitting = np.load(arm_dest/'fitting_inputs.npz')
        np.testing.assert_array_equal(fitting['source_scene'],data['source_scene'])
        np.testing.assert_array_equal(fitting['target_scene'],data['training_scene'])
        np.savez_compressed(arm_dest/'rebuilt_scenes.npz', source_ids=source_ids,target_ids=target_ids,
                            source_scene=rebuilt['source'],target_scene=rebuilt['target'])
        data['metadata']['scene_rule'] = 'Both ego and real: (object_uv-target_uv)/target_bbox_wh from their own initial images'
        write(arm_dest/'provenance.json',data['metadata'])
        arms.append(data)
        print('NORMALIZED_AND_REFIT',task,side,flush=True)
    rows = evaluate_group('piper',task,'task',arms,dest)
    if len(arms)>1:
        for arm in arms:
            rows.extend(evaluate_group('piper',task,arm['metadata']['side'],[arm],dest))
    csvwrite(dest/'scene_audit.csv',audit)
    csvwrite(dest/'summary.csv',rows)
    # Independently check every group using the saved, explicit feature arrays.
    error = 0.
    from scripts.validate_distribution_mmd import score
    for group in sorted({r['group'] for r in rows}):
        folder = dest/group
        target = dict(np.load(folder/'target_features.npz'))
        for mode in ['raw','mean_only','mean_plus_raw_residual','scene_bridge']:
            source = dict(np.load(folder/f'{mode}_features.npz'))
            for metric in ['pose','action','scene','joint']:
                value = score(source,target,metric,1.)
                old = next(r['mmd2'] for r in rows if r['group']==group and r['mode']==mode and r['metric']==metric)
                error = max(error,abs(value-old))
    assert error<1e-10
    done = dict(task=task,status='complete',rows=rows,scene_records=len(audit),
                maximum_cached_scene_difference=max(r['cached_max_error'] for r in audit),
                independent_mmd_max_difference=error,geometry_sha256=sha(work/'geometry.json'),
                train_real_ids=arms[0]['metadata']['train_real_ids'])
    write(dest/'complete.json',done)
    print('COMPLETE',task,flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('/mnt/data/xule/TATE'))
    ap.add_argument('--output',type=Path,default=Path('outputs/piper_mmd_both_normalized_r20_1126'))
    args=ap.parse_args()
    out = args.output if args.output.is_absolute() else args.repo/args.output
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    write(out/'protocol.json',dict(real_count=20,tasks=TASKS,
        scene_rule='Both ego and real use their own target bbox width and height; no fixed100 normalization',
        metric='Same frozen scene x action mixture RBF MMD squared as original run',
        runner_sha256=sha(Path(__file__)),helper_sha256=sha(args.repo/'scripts/evaluate_distribution_mmd.py'),
        scene_module_sha256=sha(args.repo/'evaluation/scene_features.py')))
    write(out/'status.json',dict(state='running',pid=os.getpid()))
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(run,str(args.repo),str(out),task) for task in TASKS]
            done=[job.result() for job in as_completed(jobs)]
        rows=[r for d in done for r in d['rows']]
        csvwrite(out/'summary.csv',rows)
        chosen=[r for r in rows if r['group']=='task' and r['mode'] in ['mean_only','scene_bridge','raw']]
        csvwrite(out/'requested_results.csv',chosen)
        old=read(args.repo/'outputs/distribution_mmd_r20_1126/results.json')['primary_rows']
        differences=[abs(r['mmd2']-next(p['mmd2'] for p in old if p['robot']=='piper' and p['task']==r['task'] and p['mode']==r['mode'] and p['metric']==r['metric'])) for r in chosen]
        delta=max(differences)
        lines=['# Piper 两域显式归一化后的 MMD 复算','',
            '对 ego 与真机逐条从各自初始图像关键点重建 s=[(u_obj-u_target)/w_target, (v_obj-v_target)/h_target]。同时校验拟合输入和评估输入。20 条真机拟合集、留出集、动作特征、核带宽均沿用前次设置；重新拟合所有 Piper r20 模型并复算。','',
            '审计发现：上一轮 Piper 两侧均已采用这一归一化方式，并不存在 ego 固定分母 100、真机目标框归一化的混用。所有重建场景特征与缓存完全一致。ARX 的场景规则与 Piper 不同，之前的说明容易引起混淆。','',
            '| 任务 | ego / 留出真机 | 仅条件均值 | 完整 SceneBridge | 未变换 ego |',
            '|---|---:|---:|---:|---:|']
        for task in TASKS:
            rr={r['mode']:r for r in chosen if r['task']==task and r['metric']=='joint'}
            r=rr['scene_bridge']
            values=' | '.join(f"{rr[m]['mmd2']*1000:.3f}" for m in ['mean_only','scene_bridge','raw'])
            lines.append(f"| {task} | {r['source_n']} / {r['heldout_real_n']} | {values} |")
        lines += ['',f'主表为经验联合 MMD² × 1000，无量纲、越低越好；与上一轮相同条目的最大差为 {delta:.3g}。双臂任务按完整双臂 episode 联合计算。', '',
            '未变换 ego 的动作仍在源坐标系，因此该列反映源域到 Piper 的数值分布差异，不能解释为统一坐标后的物理误差。两侧 s 都已归一化，但真实场景覆盖和相机视角仍可能不同；联合 MMD 不是纯条件动作误差。', '',
            '全部健康 ego 参与源域拟合，属于转导评估；未参与拟合的是测试真机。仅一次固定 20 条抽样，不是多种子平均。', '',
            '代码：scripts/recompute_piper_mmd_normalized.py；显式场景公式：evaluation/scene_features.py；回归测试：tests/test_scene_normalization.py。',
            'scene_audit.csv 逐条记录关键点、目标宽高、重建 s、原缓存 s 和固定分母 100 的差异；inputs_*/rebuilt_scenes.npz 保存两侧重建结果。', '',
            '复现：', '```bash', 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \\',
            '  /mnt/data/envs/lifego/bin/python scripts/recompute_piper_mmd_normalized.py', '```', '']
        (out/'report.md').write_text('\n'.join(lines))
        write(out/'validation.json',dict(status='passed',tasks=done,maximum_previous_mmd_difference=delta))
        write(out/'status.json',dict(state='complete',tasks=TASKS))
    except Exception:
        write(out/'status.json',dict(state='failed',traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
