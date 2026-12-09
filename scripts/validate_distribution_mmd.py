"""Independently recompute saved MMD features, check cohorts and plot results."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np


def read(p):
    return json.loads(p.read_text())


def hashfile(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kernel(x, y, multiplier):
    """Independent dot-product implementation; production uses scipy cdist."""
    d = np.maximum(np.sum(x*x, 1)[:, None] + np.sum(y*y, 1)[None, :] - 2*x@y.T, 0.)
    return sum(np.exp(-d/(2*(multiplier*s)**2)) for s in [.5, 1., 2.])/3


def score(x, y, metric, multiplier):
    keys = ['scene', 'action'] if metric == 'joint' else [metric]
    def gram(a, b):
        result = np.ones((len(a[keys[0]]), len(b[keys[0]])))
        for key in keys:
            result *= kernel(a[key], b[key], multiplier)
        return result
    return float(gram(x,x).mean()+gram(y,y).mean()-2*gram(x,y).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=Path('outputs/distribution_mmd_r20_1126'))
    args = ap.parse_args()
    out = args.output
    assert read(out/'status.json')['state'] == 'complete'
    protocol = read(out/'protocol.json')
    repo = Path(__file__).resolve().parents[1]
    assert protocol['runner_sha256'] == hashfile(repo/'scripts/evaluate_distribution_mmd.py')
    assert protocol['metric_sha256'] == hashfile(repo/'evaluation/distribution.py')
    assert protocol['scenebridge_sha256'] == hashfile(repo/'correction/unpaired_scene_bridge.py')
    with (out/'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    modes = ['raw','mean_only','mean_plus_raw_residual','scene_bridge']
    by_key = {(r['robot'], r['task'], r['group'], r['mode'], r['metric']):r for r in rows}
    checks, sensitivity = [], []
    maximum = 0.
    for task_dir in sorted(out.glob('*_*')):
        if not task_dir.is_dir() or not (task_dir/'complete.json').exists():
            continue
        done = read(task_dir/'complete.json')
        robot, task = done['robot'], done['task']
        for arm in done['arms']:
            assert len(arm['train_real_ids']) == len(set(arm['train_real_ids'])) == 20
            assert not set(arm['train_real_ids']) & set(arm['target_ids'])
            for path, digest in arm['input_hashes'].items():
                assert hashfile(path) == digest, path
            if robot == 'piper':
                fit = read(task_dir/('inputs_'+arm['side'])/'fit_validation.json')
                assert fit['status'] == 'passed' and fit['real_count'] == 20
                z = np.load(task_dir/('inputs_'+arm['side'])/'fitting_inputs.npz')
                assert z['target_p'].shape[0] == z['target_r'].shape[0] == z['target_scene'].shape[0] == 20
                assert list(z['train_real_ids']) == arm['train_real_ids']
        for group in sorted(task_dir.iterdir()):
            if not (group/'target_features.npz').exists():
                continue
            target = dict(np.load(group/'target_features.npz'))
            cohort = read(group/'cohort.json')
            assert not set(cohort['train_real_ids']) & set(cohort['target_ids'])
            scene = None
            for mode in modes:
                source = dict(np.load(group/f'{mode}_features.npz'))
                assert len(source['action']) == len(cohort['source_ids'])
                assert len(target['action']) == len(cohort['target_ids'])
                if scene is not None: np.testing.assert_array_equal(source['scene'], scene)
                scene = source['scene']
                for metric in ['pose', 'action', 'scene', 'joint']:
                    value = score(source, target, metric, 1.)
                    old = float(by_key[robot,task,group.name,mode,metric]['mmd2'])
                    error = abs(value-old)
                    maximum = max(maximum, error)
                    assert error < 1e-10
                    if group.name == 'task':
                        for multiplier in [.5, 1., 2.]:
                            sensitivity.append(dict(robot=robot, task=task, mode=mode, metric=metric,
                                bandwidth_multiplier=multiplier, mmd2=score(source,target,metric,multiplier)))
            checks.append(dict(robot=robot, task=task, group=group.name, source_n=len(cohort['source_ids']),
                               heldout_real_n=len(cohort['target_ids']), fitting_real_n=20))
    assert len(checks) == 16 and len(rows) == 256
    with (out/'bandwidth_sensitivity.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(sensitivity[0]));writer.writeheader();writer.writerows(sensitivity)
    validation = dict(status='passed', independent_kernel='dot-product squared distance; production uses cdist',
                      max_absolute_score_difference=maximum, validated_groups=checks, summary_rows=len(rows),
                      input_fingerprints_verified=True, training_holdout_disjoint=True, real_fit_count=20,
                      validator_sha256=hashfile(Path(__file__)))
    (out/'independent_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    # Static research figure; individual y axes avoid hiding ARX behind Piper.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,4,figsize=(13,6.5),constrained_layout=True)
    colors = ['#9aabb9','#e6a23a','#248a9a']
    for row_i, robot in enumerate(['arx','piper']):
        for col_i, task in enumerate(['cube','bowl','cola','drawer']):
            ax = axes[row_i,col_i]
            selected = [by_key[robot,task,'task',m,'joint'] for m in modes[1:]]
            values = [float(r['mmd2'])*1000 for r in selected]
            ax.bar(range(3), values, color=colors, width=.65)
            for i,v in enumerate(values): ax.text(i,v+max(values)*.025,f'{v:.2f}',ha='center',fontsize=9)
            ax.set_xticks(range(3),['Mean','Mean + raw\nresidual','Full'])
            ax.set_title(f'{robot.upper()} / {task}')
            ax.set_ylim(0,max(values)*1.22)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
            if col_i==0: ax.set_ylabel('Joint MMD squared x 1000')
    fig.suptitle('20 robot references: scene x action mixture-kernel MMD\nHeld-out robot trajectories; fixed metric; bimanual tasks evaluated jointly',fontsize=13)
    fig.savefig(out/'joint_mmd_comparison.png',dpi=180)
    fig.savefig(out/'joint_mmd_comparison.pdf')
    plt.close(fig)
    marker = '\n## 独立复算与结果解读\n'
    text = (out/'report.md').read_text().split(marker)[0]
    more = [marker, '',
        f'独立 dot-product 距离实现复算全部 256 行，与主实现 scipy cdist 的最大绝对差为 {maximum:.3g}。已校验 16 个任务级/逐臂组的输入指纹、20 条拟合集及留出集不相交。6 项单元测试覆盖不等样本量、独立排列不变性、均值坍缩、错误场景对应、配对 bootstrap 及原生时间保留。', '',
        '当前预先固定主带宽下，完整 SceneBridge 的联合 MMD 点估计在八组中均低于仅均值；ARX bowl、cola、drawer 三组为三种变换模式中最低。均值＋原始残差在 ARX cube 和四个 Piper 任务上的主分数更低。不能据此声称完整方法处处最优。', '',
        '两个 bowl 任务中完整方法与仅均值的差值 bootstrap 区间跨过零；ARX cube 的完整方法与原始残差版本差异也不明确。这里只报告固定模型下的描述性区间，不将其当成多随机种子或多重比较校正后的显著性结论。', '',
        '主指标同时包含未被变换的原生耗时/夹爪，以及两域场景分布差异。Piper cola/drawer 的场景 MMD 较大，打乱场景–动作关系后联合分数的变化也较小，说明当前联合分数不能单独证明这两项任务的条件动作对应正确。', '',
        '## 预先定义的位姿分布分解：MMD² × 1000', '',
        '此表只保留相位位姿特征，不含场景、耗时和夹爪。它与主表回答不同问题，不能在看过结果后替代主指标。', '',
        '| 机器人 | 任务 | 仅条件均值 | 均值＋原始残差 | 完整 SceneBridge |',
        '|---|---|---:|---:|---:|']
    for robot in ['arx','piper']:
        for task in ['cube','bowl','cola','drawer']:
            values = [float(by_key[robot,task,'task',m,'pose']['mmd2'])*1000 for m in modes[1:]]
            more.append(f'| {robot.upper()} | {task} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |')
    more += ['', '位姿分布分解中，完整 SceneBridge 在四个 ARX 任务以及 Piper bowl/cola 上最低；Piper cube/drawer 仍为均值＋原始残差最低。Piper cola 的动作 MMD 也以完整方法最低，但联合指标排序相反，进一步说明场景覆盖差异会影响联合分数。', '',
        '全部三个变换模式都进行了整体带宽 ×0.5、×1、×2 的敏感性检查。七个任务的最低分方法不变；Piper bowl 在 ×2 时由原始残差版本变为仅均值，三者差异很小。完整结果见 bandwidth_sensitivity.csv。', '',
        '![联合 MMD 比较](joint_mmd_comparison.png)', '',
        '独立验证与绘图：', '', '```bash',
        '/mnt/data/envs/lifego/bin/python -m unittest discover -s tests -p test_distribution_mmd.py -v',
        'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\',
        '  /mnt/data/envs/lifego/bin/python scripts/validate_distribution_mmd.py \\',
        '  --output outputs/distribution_mmd_r20_1126', '```', '']
    (out/'report.md').write_text(text+'\n'.join(more))
    print(json.dumps(validation,indent=2))
    print('SENSITIVITY WINNERS (three transformed modes):')
    for robot in ['arx','piper']:
        for task in ['cube','bowl','cola','drawer']:
            print(robot, task, [(b,min([r for r in sensitivity if r['robot']==robot and r['task']==task and r['metric']=='joint' and r['bandwidth_multiplier']==b and r['mode']!='raw'],key=lambda r:r['mmd2'])['mode']) for b in [.5,1.,2.]])


if __name__ == '__main__':
    main()
