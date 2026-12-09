"""Aggregate frozen-model mode ablations and render a repository report."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS=['mean_only','mean_plus_raw_residual','scene_bridge']
NAMES=dict(mean_only='仅条件均值',mean_plus_raw_residual='均值加原始残差',scene_bridge='完整 SceneBridge',raw='校正前')
SCOPES=['original_event_segment','grasp_to_release','whole_recording','first_grasp','first_release']


def read(path):
    return json.loads(path.read_text())


def csv_read(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for key in ['real_count','pair_id','ego_episode','real_episode','n']:
            if key in row:
                row[key]=int(row[key])
        for key in ['pos_mm','rot_deg','pos_mm_median','rot_deg_median','pos_mm_p90','rot_deg_p90']:
            if key in row:
                row[key]=float(row[key])
        for key in ['heldout','common_holdout','repaired_ego_event']:
            if key in row:
                row[key]=row[key]=='True'
    return rows


def save_csv(path, rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('/mnt/data/xule/TATE/outputs/scenebridge_mode_ablation_1124'))
    args=ap.parse_args();out=args.output
    assert read(out/'status.json')['state'] in ['evaluation_complete','complete']
    protocol=read(out/'protocol.json');rows=csv_read(out/'summary.csv');details=csv_read(out/'per_pair.csv')
    lookup={(r['task'],r['batch'],r['side'],r['real_count'],r['mode'],r['scope'],r['cohort']):r for r in rows}
    tasks=protocol['tasks'];counts=protocol['real_counts']
    groups=[(task,batch,side) for task,batch,sides in tasks for side in sides]
    for task,batch,side in groups:
        done=read(out/f'{task}_{batch}_{side}/complete.json')
        model_paths=[Path(p) for p in done['input_hashes'] if Path(p).name in ['model.json','model_left.json','model_right.json']]
        assert len(model_paths)==len(counts)
        for path in model_paths:
            assert read(path)['parameters']==dict(rank=6,outside_scale=.25,shrinkage=.3)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==done['input_hashes'][str(path)]
    # Verify all published aggregates directly from per-pair records.
    indexed={}
    for r in details:
        key=(r['task'],r['batch'],r['side'],r['real_count'],r['mode'],r['scope'])
        indexed.setdefault(key,[]).append(r)
    for row in rows:
        candidates=indexed[row['task'],row['batch'],row['side'],row['real_count'],row['mode'],row['scope']]
        selected=[r for r in candidates if row['cohort']=='all_pairs'
                  or row['cohort']=='heldout_real' and r['heldout']
                  or row['cohort']=='common_holdout' and r['common_holdout']
                  or row['cohort']=='unrepaired_heldout_real' and r['heldout'] and not r['repaired_ego_event']]
        assert len(selected)==row['n']
        for metric in ['pos_mm','rot_deg']:
            assert abs(np.mean([r[metric] for r in selected])-row[metric])<1e-9
    macro=[]
    for n in counts:
        for mode in ['raw',*METHODS]:
            for scope in SCOPES:
                for cohort in ['all_pairs','heldout_real','common_holdout','unrepaired_heldout_real']:
                    means={metric:float(np.mean([np.mean([lookup[task,batch,side,n,mode,scope,cohort][metric] for side in sides]) for task,batch,sides in tasks])) for metric in ['pos_mm','rot_deg']}
                    macro.append(dict(real_count=n,mode=mode,scope=scope,cohort=cohort,
                                      aggregation='equal five tasks; average arms within each bimanual task',**means))
    save_csv(out/'task_macro_summary.csv',macro)
    # Paired bootstrap within each arm; exploratory, unadjusted intervals.
    comparisons=[]
    for task,batch,side in groups:
        for scope in ['original_event_segment','first_grasp']:
            baseline={r['pair_id']:r for r in indexed[task,batch,side,50,'mean_only',scope] if r['heldout']}
            for mode in ['mean_plus_raw_residual','scene_bridge']:
                candidate={r['pair_id']:r for r in indexed[task,batch,side,50,mode,scope] if r['heldout']}
                assert baseline.keys()==candidate.keys()
                ids=sorted(baseline)
                indices=np.random.default_rng(1124).integers(len(ids),size=(2000,len(ids)))
                for metric in ['pos_mm','rot_deg']:
                    delta=np.array([candidate[i][metric]-baseline[i][metric] for i in ids])
                    ci=np.quantile(delta[indices].mean(1),[.025,.975])
                    comparisons.append(dict(task=task,batch=batch,side=side,real_count=50,scope=scope,
                        comparator=mode,baseline='mean_only',metric=metric,n=len(ids),
                        mean_difference=float(delta.mean()),bootstrap_ci95_low=float(ci[0]),bootstrap_ci95_high=float(ci[1]),
                        difference_definition='comparator minus mean_only; negative is lower error',draws=2000))
    save_csv(out/'paired_comparisons_r50.csv',comparisons)
    phase_residuals=[]
    for task,batch,side in groups:
        dest=out/f'{task}_{batch}_{side}'
        for n in counts:
            mean=np.load(dest/f'r{n}_mean_only_phase.npz')['p']
            for mode in METHODS:
                p=np.load(dest/f'r{n}_{mode}_phase.npz')['p']
                phase_residuals.append(dict(task=task,batch=batch,side=side,real_count=n,mode=mode,
                    residual_rms_mm=float(np.sqrt(np.mean(np.sum((p-mean)**2,axis=2)))*1000),
                    definition='RMS distance from target conditional mean over full phase grid and all source ego arms'))
    save_csv(out/'conditional_residual_rms.csv',phase_residuals)
    previous=out.parent/'scenebridge_rank_ablation_1116/per_arm_summary.csv'
    prior_checks=[]
    if previous.exists():
        for old in csv_read(previous):
            key=(old['task'],old['batch'],old['side'])
            if key not in groups or old['cohort']!='heldout_real' or old['variant'] not in ['mean_only','rank_6']:
                continue
            mode='scene_bridge' if old['variant']=='rank_6' else 'mean_only'
            now=lookup[(*key,50,mode,'grasp_to_release','heldout_real')]
            delta=max(abs(now[k]-old[k]) for k in ['pos_mm','rot_deg'])
            assert delta<1e-6,(key,mode,delta)
            prior_checks.append(dict(task=key[0],batch=key[1],side=key[2],mode=mode,max_error=delta))
    (out/'previous_ablation_crosscheck.json').write_text(json.dumps(prior_checks,indent=2)+'\n')
    fig,axs=plt.subplots(1,2,figsize=(14,5))
    labels=[f'{task}_{batch}\n{side}' for task,batch,side in groups]
    x=np.arange(len(groups))
    colors=['#4477aa','#ee7733','#228833']
    for ax,metric,title in zip(axs,['pos_mm','rot_deg'],['Position DTW (mm)','Orientation on position-DTW path (deg)']):
        for offset,mode,color in zip([-.22,0,.22],METHODS,colors):
            values=[lookup[task,batch,side,50,mode,'original_event_segment','heldout_real'][metric] for task,batch,side in groups]
            ax.bar(x+offset,values,width=.21,label=mode,color=color)
        ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_ylabel(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axs[0].legend();fig.suptitle('Latest ARX batches: 50 real references; held-out target pairs')
    fig.tight_layout();fig.savefig(out/'r50_mode_comparison.png',dpi=170);fig.savefig(out/'r50_mode_comparison.pdf')
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,metric in zip(axs,['pos_mm','rot_deg']):
        for mode,color in zip(METHODS,colors):
            vals=[next(r[metric] for r in macro if r['real_count']==n and r['mode']==mode and r['scope']=='original_event_segment' and r['cohort']=='common_holdout') for n in counts]
            ax.plot(counts,vals,'o-',label=mode,color=color)
        ax.set_xticks(counts);ax.set_xlabel('Real calibration references');ax.set_ylabel('Position DTW (mm)' if metric=='pos_mm' else 'Rotation error (deg)');ax.grid(alpha=.2)
    axs[0].legend();fig.suptitle('Equal-task macro average on fixed common held-out pairs')
    fig.tight_layout();fig.savefig(out/'budget_mode_comparison.png',dpi=170)
    def table(n,scope,cohort):
        lines=['| 任务与活动臂 | N | 校正前 | 仅条件均值 | 均值加原始残差 | 完整 SceneBridge |',
               '|---|---:|---:|---:|---:|---:|']
        for task,batch,side in groups:
            entries=[lookup[task,batch,side,n,mode,scope,cohort] for mode in ['raw',*METHODS]]
            assert len({r['n'] for r in entries})==1
            cells=' | '.join(f"{r['pos_mm']:.2f} / {r['rot_deg']:.2f}" for r in entries)
            lines.append(f"| {task}_{batch} {'左臂' if side=='left' else '右臂'} | {entries[0]['n']} | {cells} |")
        return lines
    main_macro=[r for r in macro if r['real_count']==50 and r['scope']=='original_event_segment' and r['cohort']=='heldout_real']
    full=next(r for r in main_macro if r['mode']=='scene_bridge')
    mean=next(r for r in main_macro if r['mode']=='mean_only')
    wins={metric:sum(lookup[t,b,s,50,'scene_bridge','original_event_segment','heldout_real'][metric]<lookup[t,b,s,50,'mean_only','original_event_segment','heldout_real'][metric] for t,b,s in groups) for metric in ['pos_mm','rot_deg']}
    lines=['# 最新 ARX 五任务 SceneBridge 残差消融','',
           '比较 cube_1106、bowl_1106、hanging_1116、cola_1103、drawer_1103 的仅条件均值、均值加原始残差和完整 SceneBridge。'
           '主实验固定使用已保存的 50 条真机校正模型，在对应真机未参与拟合的配对上评估。Piper 数据不在本实验中。','',
           f"五任务等权宏平均中，仅条件均值的位置 DTW 为 {mean['pos_mm']:.2f} mm、姿态误差为 {mean['rot_deg']:.2f}°；"
           f"完整 SceneBridge 为 {full['pos_mm']:.2f} mm、{full['rot_deg']:.2f}°。"
           f"完整方法在 7 个活动臂中的 {wins['pos_mm']} 个臂上位置误差更低，在 {wins['rot_deg']} 个臂上姿态误差更低。"
           '此处是配对轨迹参考误差，不是策略成功率。','',
           '## 三种模式的控制条件','',
           '位置公式为：仅条件均值 `mu_R(c)`；均值加原始残差 `mu_R(c) + p_E - mu_E(c)`；完整方法 `mu_R(c) + B(p_E - mu_E(c))`。'
           '姿态在同一参考旋转的 SO(3) 局部切空间应用对应模式后映回旋转矩阵。三种模式共用原模型的条件均值、场景特征和阶段定义；没有重新拟合模型或按测试误差选择参数。'
           '完整方法沿用 rank=6、outside_scale=0.25、shrinkage=0.3。均值加原始残差直接保留残差，不能理解为保留完整 OT 后仅关闭某个权重。','',
           '原始记录、有效帧、事件修复与剔除名单、原生时间轴、自然三次位置样条和 RotationSpline 姿态插值均保持一致。'
           'cube 的反序 pair 使用原 pairing.json。双臂分别校正和评估。各方法输出先保存并校验，再读取留出真机评估。','',
           '## 50 条真机校正的原有事件区间 DTW','',
           '每格为位置误差 mm / 姿态误差 °，越低越好。各方法使用相同的留出配对；N 为有效臂配对数。'
           '区间沿用各批次已有 eval_config：单臂从首次 open 至末次 open，drawer 从首次 open 至末次 close，cola 从首次 open 至首次 release。','']
    lines+=table(50,'original_event_segment','heldout_real')
    lines+=['','## 50 条真机校正的首次抓取点误差','',
            '使用各自原生 first close 事件处的 TCP 欧氏距离和 SO(3) 角度，不做 DTW，也不寻找最近点。闭爪信号是抓取时刻代理。','']
    lines+=table(50,'first_grasp','heldout_real')
    lines+=['','## 50 条真机校正的首次抓取至释放区间 DTW','',
            '所有任务统一评估 event 1 至 event 2，与 11 月 16 日已有秩消融的区间口径一致；hanging 使用更新的 1116 批次。','']
    lines+=table(50,'grasp_to_release','heldout_real')
    lines+=['','## 校正预算对比','',
            '以下使用固定共同留出集：这些真机未参与 25、50、75 任意一档的拟合。各档和方法评估完全相同的配对。'
            '五任务等权宏平均先平均每个双臂任务的两臂，再平均五个任务，避免双臂任务获得双倍权重。','',
            '| 真机校正条数 | 仅条件均值 mm / ° | 均值加原始残差 mm / ° | 完整 SceneBridge mm / ° |',
            '|---|---:|---:|---:|']
    for n in counts:
        cells=[]
        for mode in METHODS:
            r=next(r for r in macro if r['real_count']==n and r['mode']==mode and r['scope']=='original_event_segment' and r['cohort']=='common_holdout')
            cells.append(f"{r['pos_mm']:.2f} / {r['rot_deg']:.2f}")
        lines.append(f"| {n} | "+' | '.join(cells)+' |')
    for n in counts:
        lines+=['',f'### {n} 条真机校正的共同留出集','']+table(n,'original_event_segment','common_holdout')
    lines+=['','## 指标解释与复核','',
            '轨迹均按各自原生时间均匀重采样至 200 点。位置 DTW 为路径累计欧氏距离除以平均有效输入点数，单位 mm，未除以 DTW 路径长度。'
            '姿态为沿该方法自己的位置 DTW 路径计算的 SO(3) 平均角。首次抓取和释放指标没有 DTW。此协议不同于 10 月旧 redcube/bowl 的 81 点阶段对齐误差。','',
            '源域为转导设置：全部原有有效 ego 参与了已冻结模型的源域拟合；heldout_real 只表示对应真机未参与目标域拟合，不表示未见过 ego。'
            '仅条件均值在给定场景和阶段下输出条件平均轨迹，会去掉单条 ego 的位置和姿态残差。较低配对误差不能直接证明更忠实地保留人类动作细节，或得到更高策略成功率。','',
            '完整 SceneBridge 的阶段预测与既有预测逐项一致；复算原有区间的逐条 DTW 与历史 per_episode.csv 差异小于 1e-6。'
            '每臂每档检查首尾样例的原生完整方法输出及历史 JSON 指纹，位置与旋转误差小于 1e-9；所有新指标通过独立路径累计距离与四元数弦角复算。'
            '所有方法的各组配对 ID 一致，所有汇总均由 per_pair.csv 独立重新聚合验证。','',
            '配对差值与 2000 次 episode bootstrap 区间保存在 paired_comparisons_r50.csv，差值为候选方法减仅均值，负数表示误差更低。'
            '这些区间未做多重比较校正，且未覆盖重新抽取校正参考的随机性。','',
            '## 结果文件','',
            '服务器目录：`'+str(out)+'`。','',
            '- `summary.csv`：所有预算、方法、区间、样本集合的分臂均值、中位数和 P90。',
            '- `per_pair.csv`：逐条位置和姿态误差；`protocol.json`：冻结方法与指标口径。',
            '- `task_macro_summary.csv`：五任务等权宏平均；`conditional_residual_rms.csv`：相对目标条件均值的轨迹残差 RMS。',
            '- 各任务臂目录的 `prediction_seal.json`、`complete.json`：输入与模型 SHA、预测封存和复核结果。',
            '- 各任务臂目录的 `r*_native_predictions.npz`：三种模式的原生时间戳输出；没有替换现有校正 EEF 或训练数据集。','',
            '![50 条真机校正三方法对比](r50_mode_comparison.png)','',
            '![共同留出集校正预算对比](budget_mode_comparison.png)','']
    (out/'report.md').write_text('\n'.join(lines))
    result=dict(protocol=protocol,runs=rows,task_macro=macro,paired_comparisons=comparisons,
                conditional_residual_rms=phase_residuals,validation=read(out/'validation.json'),
                summary_reaggregation_passed=True,previous_ablation_crosschecks=prior_checks)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    status=read(out/'status.json');status.update(state='complete',report='report.md',summary_reaggregation_passed=True)
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print('REPORT_COMPLETE',len(rows),'summary rows',flush=True)


if __name__=='__main__':
    main()
