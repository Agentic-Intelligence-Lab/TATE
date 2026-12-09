"""Paired scene bootstrap and plots for the frozen-r50 rank experiment."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/private/tmp/tate-rank-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/tate-rank-cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--bootstrap',type=int,default=3000)
    args=ap.parse_args();base=args.repo/'outputs/scenebridge_rank_ablation_1116'
    data=json.loads((base/'results.json').read_text());protocol=data['protocol']
    assert all(r['status']=='passed' for r in data['validation']) and len(data['validation'])==7
    with (base/'per_pair.csv').open() as f:rows=list(csv.DictReader(f))
    variants=protocol['variants'];ranks=protocol['ranks'];tasks=protocol['tasks'];baseline_index=variants.index('rank_6')
    # Resample pair IDs jointly for both arms, independently within each task.
    rng=np.random.default_rng(1116);samples=np.zeros((len(variants),args.bootstrap,2));arm_samples={}
    for task,batch,sides in tasks:
        selected=[r for r in rows if r['task']==task and r['heldout']=='True']
        ids=sorted({int(r['pair_id']) for r in selected});assert len(ids)==70
        value=np.full((len(variants),len(sides),len(ids),2),np.nan)
        lookup={i:j for j,i in enumerate(ids)}
        for r in selected:
            value[variants.index(r['variant']),sides.index(r['side']),lookup[int(r['pair_id'])]]=[float(r['pos_mm']),float(r['rot_deg'])]
        ix=rng.integers(0,len(ids),(args.bootstrap,len(ids)))
        sampled=np.nanmean(value[:,:,ix,:],axis=3)
        assert np.isfinite(sampled).all()
        samples+=sampled.mean(axis=1)/len(tasks)
        for j,side in enumerate(sides):arm_samples[task,side]=sampled[:,j]
    summary=[]
    averages={(r['variant'],r['cohort']):r for r in data['averages']}
    for index,variant in enumerate(variants):
        r=dict(variant=variant,**{k:averages[variant,'heldout_real'][k] for k in ['pos_mm','rot_deg']})
        r.update(all_pos_mm=averages[variant,'all_pairs']['pos_mm'],all_rot_deg=averages[variant,'all_pairs']['rot_deg'])
        for j,key in enumerate(['pos_mm','rot_deg']):
            ci=np.percentile(samples[index,:,j],[2.5,97.5]);delta=samples[index,:,j]-samples[baseline_index,:,j]
            delta_ci=np.percentile(delta,[2.5,97.5])
            r[key+'_ci95']=ci.tolist()
            r[key+'_delta_vs_rank6']=r[key]-averages['rank_6','heldout_real'][key]
            r[key+'_delta_vs_rank6_ci95']=delta_ci.tolist()
        summary.append(r)
    arm_summary=[]
    for task,batch,sides in tasks:
        for side in sides:
            relevant=[r for r in data['per_arm'] if r['task']==task and r['side']==side and r['cohort']=='heldout_real']
            base_arm=next(r for r in relevant if r['variant']=='rank_6')
            for r in relevant:
                v=variants.index(r['variant']);row=dict(r)
                for j,key in enumerate(['pos_mm','rot_deg']):
                    row[key+'_delta_vs_rank6']=r[key]-base_arm[key]
                    row[key+'_delta_vs_rank6_ci95']=np.percentile(arm_samples[task,side][v,:,j]-arm_samples[task,side][baseline_index,:,j],[2.5,97.5]).tolist()
                arm_summary.append(row)
    result=dict(bootstrap=dict(replicates=args.bootstrap,seed=1116,unit='paired scene IDs; both arms jointly resampled within task; five tasks equal-weight',interval='percentile 95%; exploratory, not multiplicity-adjusted'),averages=summary,per_arm=arm_summary)
    (base/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (base/'macro_summary.csv').open('w') as f:
        fields=['variant','pos_mm','rot_deg','pos_mm_delta_vs_rank6','rot_deg_delta_vs_rank6','all_pos_mm','all_rot_deg']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in summary)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4));rankrows=[next(r for r in summary if r['variant']==f'rank_{k}') for k in ranks]
    mean=next(r for r in summary if r['variant']=='mean_only')
    for ax,key,label,color in zip(axes,['pos_mm','rot_deg'],['Position DTW (mm)','Rotation on position-DTW path (deg)'],['#257bb0','#be5b2a']):
        y=np.array([r[key] for r in rankrows]);ci=np.array([r[key+'_ci95'] for r in rankrows])
        ax.plot(ranks,y,'o-',color=color,label='SceneBridge rank')
        ax.fill_between(ranks,ci[:,0],ci[:,1],alpha=.15,color=color,label='Paired-scene bootstrap 95% interval')
        ax.axhline(mean[key],ls='--',color='#555',label='Conditional mean only')
        ax.scatter([6],[next(r for r in rankrows if r['variant']=='rank_6')[key]],s=95,facecolor='none',edgecolor='black',lw=1.5,zorder=4)
        ax.set_xscale('log',base=2);ax.set_xticks(ranks,[str(k) for k in ranks])
        ax.set(xlabel='Residual rank (same rank for position and rotation)',ylabel=label)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7,loc='best')
    fig.suptitle('Grasp-to-release / 50 real calibration records / held-out real references\nFive-task macro average; rank 6 circled',fontsize=11)
    fig.tight_layout();fig.savefig(base/'rank_vs_error.png',dpi=180);fig.savefig(base/'rank_vs_error.pdf');plt.close(fig)
    # Differences are in physical units, relative to the existing rank-6 baseline.
    matrix_variants=['mean_only']+[f'rank_{k}' for k in ranks]
    arms=[(task,side) for task,batch,sides in tasks for side in sides]
    fig,axes=plt.subplots(1,2,figsize=(14,5.6))
    for ax,key,title in zip(axes,['pos_mm','rot_deg'],['Position difference vs rank 6 (mm)','Rotation difference vs rank 6 (deg)']):
        values=np.array([[next(r for r in arm_summary if r['task']==task and r['side']==side and r['variant']==variant)[key+'_delta_vs_rank6'] for variant in matrix_variants] for task,side in arms])
        limit=max(.1,np.max(np.abs(values)));im=ax.imshow(values,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(len(matrix_variants)),['Mean']+[str(k) for k in ranks]);ax.set_yticks(range(len(arms)),[f'{t}/{s}' for t,s in arms]);ax.set_title(title,fontsize=11);ax.set_xlabel('Rank; negative difference means lower error')
        for i in range(len(arms)):
            for j in range(len(matrix_variants)):
                ax.text(j,i,f'{values[i,j]:+.2f}',ha='center',va='center',fontsize=7,color='white' if abs(values[i,j])>.6*limit else 'black')
        fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle('Held-out real references: task/arm differences',fontsize=12);fig.tight_layout();fig.savefig(base/'per_arm_rank_differences.png',dpi=170);plt.close(fig)
    lines=['# SceneBridge rank 消融：仅首次抓取—释放阶段','',
           '日期：2026-11-16。cube/bowl/hanging 使用1106，cola/drawer 使用1103；固定原50条真机、全部有效ego、原始场景特征、事件和原生插值方法。这里只改变位置和姿态共同使用的rank，其余参数outside_scale=0.25、shrinkage=0.3不变。','',
           '所有rank仍拟合完整规范化轨迹，评估范围只取本臂首次闭合至随后首次张开；没有改变模型拟合范围。轨迹阶段按原生时间重采样200点，沿位置DTW路径评估位置及SO(3)姿态角。','',
           '## 主要发现','',
           '本次固定数据与划分下，rank=6并非最优。保留残差的测试配置中，rank=1的五任务平均位置和姿态误差均最低；较高rank整体更差。但任务间并不单调一致，不能把这个结论推广为每臂都应降低rank。','',
           'rank=1相对rank=6的位置误差降低2.50%（14.168→13.814 mm），姿态降低10.91%（6.604→5.884°）。配对bootstrap的差值95%区间分别为[-0.554,-0.159] mm、[-0.889,-0.546]°。rank=2/4相对6的位置差值区间包含0，本次证据不足以区分其位置误差。','',
           '额外的“仅场景条件均值”基线，在全部7个臂的两项指标上都低于所有测试rank；五任务平均为11.997 mm、5.563°，相对rank=6分别降低15.32%、15.76%。它依赖该条ego的初始场景特征，但不保留该条ego的轨迹残差，不应称为原实现的rank=0。','',
           '重要例外：cola右臂rank=1位置误差为24.614 mm，高于rank=6的18.043 mm；所测非零rank中，位置最低在rank=32（17.410 mm），姿态最低在rank=2（8.899°）。','',
           '这些结果提示：在当前指标和任务分布下，保留更多残差可能保留了无法与配对真机对应的运动变化或重建噪声；仅凭本消融不能判定具体噪声来源。均值基线会舍弃个体示范差异，DTW更低不代表策略训练效果或闭环成功率必然更高。','',
           '## 固定留出真机参考：主要比较','',
           '每臂先等权平均有效配对，双臂任务先平均左右臂，最后五个任务等权平均。名义每任务70个留出场景，健康排除后共481个臂配对。全部有效ego参与源域拟合，因此是transductive评估。','',
           '| 方法 | 位置 mm | 姿态 ° | 相对rank6位置变化 mm [95%区间] | 相对rank6姿态变化 ° [95%区间] |',
           '|---|---:|---:|---|---|']
    def name(v):return {'raw':'未校正','mean_only':'仅条件均值'}.get(v,v.replace('rank_','rank='))
    for r in summary:
        entries=[]
        for key in ['pos_mm','rot_deg']:
            ci=r[key+'_delta_vs_rank6_ci95'];entries.append(f"{r[key+'_delta_vs_rank6']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        lines.append(f"| {name(r['variant'])} | {r['pos_mm']:.3f} | {r['rot_deg']:.3f} | {entries[0]} | {entries[1]} |")
    lines+=['','![rank曲线](../outputs/scenebridge_rank_ablation_1116/rank_vs_error.png)','',
            '区间为3000次配对场景bootstrap的百分位区间：每个任务内对场景ID抽样，双臂使用同一抽样ID，五个任务固定不抽样。区间反映这份固定校正集下评估场景的变动，不包含重新抽50条校正数据或重新采集的变动；未做多重比较校正。','',
            '## 各臂差异','',
            '下图为相对现有rank6的误差差值，负值表示更低。','',
            '![各臂差异](../outputs/scenebridge_rank_ablation_1116/per_arm_rank_differences.png)','',
            '| 任务/臂 | rank6位置 mm | 最低位置误差的方法 | 其位置 mm | rank6姿态 ° | 最低姿态误差的方法 | 其姿态 ° |',
            '|---|---:|---|---:|---:|---|---:|']
    for task,side in arms:
        relevant=[r for r in arm_summary if r['task']==task and r['side']==side and r['variant']!='raw'];b=next(r for r in relevant if r['variant']=='rank_6');bp=min(relevant,key=lambda r:r['pos_mm']);br=min(relevant,key=lambda r:r['rot_deg'])
        lines.append(f"| {task}/{side} | {b['pos_mm']:.3f} | {name(bp['variant'])} | {bp['pos_mm']:.3f} | {b['rot_deg']:.3f} | {name(br['variant'])} | {br['rot_deg']:.3f} |")
    lines+=['','这里的最低值是同一留出集上的事后描述，不是经独立验证的最优rank。位置与姿态的最低值可能来自不同方法，不能拼接成一条已验证模型。','',
            '## 全部有效配对：辅助结果','',
            '包含拟合真机参考；所有rank使用同一827个有效臂配对，没有按消融误差再筛选。','',
            '| 方法 | 位置 mm | 姿态 ° |','|---|---:|---:|']
    for r in summary:lines.append(f"| {name(r['variant'])} | {r['all_pos_mm']:.3f} | {r['all_rot_deg']:.3f} |")
    lines+=['','## 方法与复核','',
            '- 比较rank=1/2/4/6/8/12/16/32/47；50条真机、3个条件回归系数下代码上限为min(rank,Nego−3,Nreal−3)=47。位置/姿态的残差子空间分别拟合，rank不是笛卡尔维数。',
            '- “仅条件均值”使用同一条件回归预测，但完全不保留ego残差；它是额外基线，未把rank=0直接传给原实现。',
            '- 双域均值回归的ridge仍使用原有域内LOO选取，与原方法一致；不是针对每个rank使用配对GT调参。',
            '- 每个臂的全部rank模型与相位预测在加载留出真机轨迹用于评估前完成并封存。既有模型、校正数据集和机器人配置没有替换。',
            '- rank6重新拟合的相位预测与既有保存结果一致；raw和rank6的每条抓取—释放位置/姿态误差均与上一轮评估逐条核对。每次DTW的位置成本与独立四元数旋转角也复算通过。',
            '- 同时改变位置和姿态的rank，且姿态沿位置DTW路径评估；因此本实验不是位置rank与姿态rank的独立因果消融。',
            '- 本研究沿用已查看过的固定留出集，属于探索性比较。若据此选择rank，需另留独立数据验证，不能将最低值当作无偏最终测试结果。','',
            '```json',json.dumps(data['validation'],indent=2),'```','',
            '服务器完整模型/预测：`/mnt/data/xule/TATE/outputs/scenebridge_rank_ablation_1116/`。本地精确汇总、配对区间与逐臂数值：同名outputs目录的analysis.json、macro_summary.csv、per_arm_summary.csv、per_pair.csv。','']
    path=args.repo/'docs/scenebridge_rank_ablation_1116.md';path.write_text('\n'.join(lines));print(path)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
