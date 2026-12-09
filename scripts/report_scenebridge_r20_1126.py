"""Report real20 refits and compare real20/real50 on identical heldout pairs."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.report_scenebridge_modes_1124 import csv_read, save_csv, METHODS, NAMES


def read(path):
    return json.loads(path.read_text())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=args.output;prior=out.parent/'scenebridge_mode_ablation_1124'
    assert read(out/'status.json')['state'] in ['evaluation_complete','complete']
    protocol=read(out/'protocol.json');tasks=protocol['tasks']
    rows=csv_read(out/'summary.csv');details=csv_read(out/'per_pair.csv')
    for row in details:
        row['heldout_real']=row['heldout_real']=='True'
        row['matched_r50_holdout']=row['matched_r50_holdout']=='True'
    oldrows=csv_read(prior/'summary.csv');olddata=csv_read(prior/'per_pair.csv')
    groups=[(task,batch,side) for task,batch,sides in tasks for side in sides]
    scopes=protocol['scopes'];modes=['raw',*METHODS]
    lookup={(r['task'],r['batch'],r['side'],r['mode'],r['scope'],r['cohort']):r for r in rows}
    oldlookup={(r['task'],r['batch'],r['side'],r['mode'],r['scope']):r for r in oldrows if r['real_count']==50 and r['cohort']=='heldout_real'}
    indexed={};oldindexed={}
    for r in details:
        indexed.setdefault((r['task'],r['batch'],r['side'],r['mode'],r['scope']),[]).append(r)
    for r in olddata:
        if r['real_count']==50 and r['heldout']:
            oldindexed.setdefault((r['task'],r['batch'],r['side'],r['mode'],r['scope']),[]).append(r)
    # Independent aggregation and leakage/count checks.
    for row in rows:
        candidates=indexed[row['task'],row['batch'],row['side'],row['mode'],row['scope']]
        selected=[r for r in candidates if row['cohort']=='all_pairs' or r[row['cohort']]]
        assert len(selected)==row['n']
        for metric in ['pos_mm','rot_deg']:
            assert abs(np.mean([r[metric] for r in selected])-row[metric])<1e-9
    validation=read(out/'validation.json')
    for arm in validation['arms']:
        dest=out/f"{arm['task']}_{arm['batch']}_{arm['side']}"
        seal=read(dest/'prediction_seal.json');split=read(dest/'split.json')
        assert len(set(seal['target_records_read_before_prediction_seal']))==20
        assert len(split['calibration_real_ids'])==20
        assert seal['target_records_read_before_prediction_seal']==split['calibration_real_ids']
        assert not set(split['train_pair_ids'])&set(split['heldout_pair_ids'])
        assert read(dest/'model_r20.json')['provenance']['real_episode_ids']==split['calibration_real_ids']
    comparisons=[];raw_delta=0.
    for task,batch,side in groups:
        for mode in modes:
            for scope in scopes:
                key=(task,batch,side,mode,scope)
                new={r['pair_id']:r for r in indexed[key] if r['matched_r50_holdout']}
                old={r['pair_id']:r for r in oldindexed[key]}
                assert new.keys()==old.keys()
                nr=lookup[(*key,'matched_r50_holdout')]
                previous=oldlookup[key];assert nr['n']==previous['n']
                entry=dict(task=task,batch=batch,side=side,mode=mode,scope=scope,n=len(new))
                ids=sorted(new);idx=np.random.default_rng(1126).integers(len(ids),size=(2000,len(ids)))
                for metric in ['pos_mm','rot_deg']:
                    a,b=np.array([new[i][metric] for i in ids]),np.array([old[i][metric] for i in ids])
                    delta=a-b
                    if mode=='raw':
                        raw_delta=max(raw_delta,float(np.max(abs(delta))));assert np.max(abs(delta))<1e-7
                    ci=np.quantile(delta[idx].mean(1),[.025,.975])
                    entry.update({f'r20_{metric}':float(a.mean()),f'r50_{metric}':float(b.mean()),
                        f'difference_r20_minus_r50_{metric}':float(delta.mean()),
                        f'difference_ci95_low_{metric}':float(ci[0]),f'difference_ci95_high_{metric}':float(ci[1])})
                comparisons.append(entry)
    save_csv(out/'matched_r20_vs_r50.csv',comparisons)
    macro=[]
    for mode in modes:
        for scope in scopes:
            for cohort in protocol['cohorts']:
                values={m:float(np.mean([np.mean([lookup[task,batch,side,mode,scope,cohort][m] for side in sides]) for task,batch,sides in tasks])) for m in ['pos_mm','rot_deg']}
                macro.append(dict(real_count=20,mode=mode,scope=scope,cohort=cohort,**values))
    for mode in modes:
        for scope in scopes:
            values={m:float(np.mean([np.mean([oldlookup[task,batch,side,mode,scope][m] for side in sides]) for task,batch,sides in tasks])) for m in ['pos_mm','rot_deg']}
            macro.append(dict(real_count=50,mode=mode,scope=scope,cohort='matched_r50_holdout',**values))
    save_csv(out/'task_macro_summary.csv',macro)
    def table(scope,cohort,old=False):
        lines=['| 任务与活动臂 | N | 校正前 mm / ° | 仅条件均值 mm / ° | 均值加原始残差 mm / ° | 完整 SceneBridge mm / ° |',
               '|---|---:|---:|---:|---:|---:|']
        for task,batch,side in groups:
            a=[oldlookup[task,batch,side,mode,scope] if old else lookup[task,batch,side,mode,scope,cohort] for mode in modes]
            assert len({r['n'] for r in a})==1
            cells=' | '.join(f"{r['pos_mm']:.2f} / {r['rot_deg']:.2f}" for r in a)
            lines.append(f"| {task}_{batch} {'左臂' if side=='left' else '右臂'} | {a[0]['n']} | {cells} |")
        return lines
    fig,axs=plt.subplots(1,2,figsize=(14,5));x=np.arange(len(groups));colors=['#4477aa','#ee7733','#228833']
    labels=[f'{t}_{b}\n{s}' for t,b,s in groups]
    for ax,metric in zip(axs,['pos_mm','rot_deg']):
        for shift,mode,color in zip([-.22,0,.22],METHODS,colors):
            values=[lookup[t,b,s,mode,'original_event_segment','heldout_real'][metric] for t,b,s in groups]
            ax.bar(x+shift,values,width=.21,label=mode,color=color)
        ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_ylabel('Position DTW (mm)' if metric=='pos_mm' else 'Rotation error (deg)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axs[0].legend();fig.suptitle('20 real references: latest ARX tasks; target-held-out pairs')
    fig.tight_layout();fig.savefig(out/'r20_comparison.png',dpi=170);fig.savefig(out/'r20_comparison.pdf')
    fig,axs=plt.subplots(1,2,figsize=(11,4));x=np.arange(len(METHODS))
    for ax,metric in zip(axs,['pos_mm','rot_deg']):
        for shift,count,color in [(-.17,20,'#4477aa'),(.17,50,'#228833')]:
            values=[next(r[metric] for r in macro if r['real_count']==count and r['mode']==mode and r['scope']=='original_event_segment' and r['cohort']=='matched_r50_holdout') for mode in METHODS]
            ax.bar(x+shift,values,width=.32,label=f'{count} real',color=color)
        ax.set_xticks(x,METHODS,rotation=12);ax.set_ylabel('Position DTW (mm)' if metric=='pos_mm' else 'Rotation error (deg)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axs[0].legend();fig.suptitle('20 vs 50 references: identical held-out pairs; equal-task macro average')
    fig.tight_layout();fig.savefig(out/'r20_vs_r50_matched.png',dpi=170)
    a=next(r for r in macro if r['mode']=='mean_only' and r['scope']=='original_event_segment' and r['cohort']=='heldout_real')
    b=next(r for r in macro if r['mode']=='scene_bridge' and r['scope']=='original_event_segment' and r['cohort']=='heldout_real')
    lines=['# 最新 ARX 五任务使用 20 条真机校正的评估','',
           '任务为 cube_1106、bowl_1106、hanging_1116、cola_1103、drawer_1103，不包含 Piper。每个任务从原随机排列中取前 20 条真机，'
           '与既有 25、50、75 条参考集合嵌套。每个活动臂重新拟合条件均值、姿态参考与残差传输；三种模式使用同一个新的 20 条模型。','',
           f"20 条模型在其对应真机未参与拟合的留出集上，仅条件均值的五任务宏平均 DTW 为 {a['pos_mm']:.2f} mm / {a['rot_deg']:.2f}°，"
           f"完整 SceneBridge 为 {b['pos_mm']:.2f} mm / {b['rot_deg']:.2f}°。双臂先平均两臂，再平均五任务。",
           '', '## 20 条模型的留出集轨迹误差','',
           '共有 100 对潜在留出配对，逐臂沿用原有健康与有效性名单后得到表中 N；三种方法的配对 ID 完全相同。'
           '位置是原有事件区间内的仓库 DTW，姿态是沿各方法位置 DTW 路径的 SO(3) 平均角。','']
    lines+=table('original_event_segment','heldout_real')
    lines+=['','## 20 条模型的首次抓取点误差','',
            '首次 close 的各自原生帧 TCP 欧氏距离与 SO(3) 夹角，不做 DTW；close 是抓取时刻代理。','']+table('first_grasp','heldout_real')
    lines+=['','## 与 50 条模型的公平对比','',
            '本节仅使用之前 50 条实验的留出配对。它们也未参与新 20 条模型拟合。两档模型的样本、事件、插值和指标相同；'
            '原始轨迹误差逐条复算一致。不能用前面 20 条模型的 100 对留出均值，直接与之前 50 条模型的约 70 对均值相减。','',
            '| 方法 | 20 条位置 mm | 50 条位置 mm | 20 条姿态 ° | 50 条姿态 ° |',
            '|---|---:|---:|---:|---:|']
    for mode in METHODS:
        rr={n:next(r for r in macro if r['real_count']==n and r['mode']==mode and r['scope']=='original_event_segment' and r['cohort']=='matched_r50_holdout') for n in [20,50]}
        lines.append(f"| {NAMES[mode]} | {rr[20]['pos_mm']:.2f} | {rr[50]['pos_mm']:.2f} | {rr[20]['rot_deg']:.2f} | {rr[50]['rot_deg']:.2f} |")
    lines+=['','### 相同配对上的 20 条模型','']+table('original_event_segment','matched_r50_holdout')
    lines+=['','### 相同配对上的 50 条模型','']+table('original_event_segment','matched_r50_holdout',old=True)
    lines+=['','## 拟合和评估协议','',
            '参考集合由已有 split.json 的随机排列前缀确定，不按本次误差挑选。cube/bowl 使用原 seed 1106，hanging 使用 1116，cola/drawer 使用 1103。'
            '每臂 model.fit 仅接收全体原有健康 ego 的位置、姿态、场景三个数组，以及 20 条真机的对应三个数组，不接收跨域配对标识。'
            '源域仍是转导设置；未用于拟合的是留出真机轨迹，不是全部未见 ego。','',
            '参数沿用 rank=6、outside_scale=0.25、shrinkage=0.3。条件均值的正则化仅按各域自身的留一误差选择。'
            '仅均值丢弃残差，均值加原始残差保留全部 ego 残差，完整方法进行低秩高斯残差传输；姿态在公共 SO(3) 切空间使用同样模式后映回。'
            '20 条模型的目标均值、参考旋转和协方差都重新拟合，没有沿用 50 条模型中的目标统计。','',
            '预测保存、序列化重载与两域独立随机置乱检查通过后，才读取其余真机参考计算误差。每臂 prediction_seal.json 明确记录封存前读取的 20 条真实 episode。'
            '位置用自然三次样条，姿态用 RotationSpline 插回原生时间戳；保留帧数、有效掩码和夹爪事件。'
            '轨迹重采样 200 点，位置 DTW 累计成本除以平均有效输入点数；姿态沿相应位置路径平均，episode 等权。','',
            '事件区间与旧报告一致：单臂首次 open 至末次 open，cola 首次 open 至首次 release，drawer 首次 open 至末次 close。'
            '完整录制、抓取至释放、首次释放点以及共同留出 45 对也保存在 CSV 中。双臂分别拟合与评估，不把一个臂的对应轨迹用于另一个臂。','',
            '同一方法的 20−50 配对差值及 2000 次 episode bootstrap 区间见 matched_r20_vs_r50.csv。区间未作多重比较校正，'
            '且没有覆盖重新抽取 20 条参考的随机性。本次是每任务一个固定随机前缀，不是多随机种子均值。'
            '这些是配对真机参考误差，不能直接等同于策略成功率。','',
            '## 文件位置','',f'服务器目录：`{out}`。','',
            '- `summary.csv`、`per_pair.csv`：逐臂、逐条误差；`matched_r20_vs_r50.csv`：同配对预算比较。',
            '- 各臂 `split.json`：具体 20 条参考 ID；`model_r20.json`、`training_inputs.npz`：新模型及六个实际拟合数组。',
            '- 各臂 `prediction_seal.json`、`complete.json`：模型与输入指纹、独立置乱和指标校验。',
            '- 各臂 `native_predictions.npz`：三种模式的原生时间轴位姿；旧模型和数据集未被替换。','',
            '![20 条真机校正对比](r20_comparison.png)','',
            '![相同留出配对上 20 条和 50 条的对比](r20_vs_r50_matched.png)','']
    (out/'report.md').write_text('\n'.join(lines))
    result=dict(protocol=protocol,runs=rows,task_macro=macro,matched_comparisons=comparisons,validation=validation,
                independent_reaggregation_passed=True,matched_raw_baseline_max_difference=raw_delta)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    status=read(out/'status.json');status.update(state='complete',report='report.md',finished_at=__import__('time').time())
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print('REPORT_COMPLETE',len(rows),'summary rows',flush=True)


if __name__=='__main__':
    main()
