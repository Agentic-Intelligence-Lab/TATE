"""Aggregate the H2G comparison and paired-scene uncertainty."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/private/tmp/tate-h2g-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/tate-h2g-cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'finger_center':'Finger-center','humanego':'HumanEgo','qwen':'Qwen',
       'qwen_axis_aligned_diagnostic':'Qwen（左臂轴约定对照）'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);args=ap.parse_args()
    base=args.repo/'outputs/h2g_comparison_1116';data=json.loads((base/'results.json').read_text())
    assert len(data['validation'])==5 and all(r['status']=='passed' for r in data['validation'])
    tasks=data['protocol']['tasks'];methods=data['protocol']['methods']+['qwen_axis_aligned_diagnostic']
    scopes=['whole_recording','grasp_to_release'];states=['before','after'];metrics=['rot_deg','fixed_finger_path_rot_deg']
    with (base/'per_pair.csv').open() as f:details=list(csv.DictReader(f))
    averages={(r['method'],r['state'],r['scope'],r['cohort']):r for r in data['averages']}
    rng=np.random.default_rng(1116);resamples={}
    for task,batch,sides in tasks:
        ids=sorted({int(r['pair_id']) for r in details if r['task']==task and r['heldout']=='True'})
        assert len(ids)==70;resamples[task]=(ids,rng.integers(0,len(ids),(3000,len(ids))))
    analysis=[]
    for scope in scopes:
        for state in states:
            boot=np.zeros((len(methods),3000,len(metrics)))
            for task,batch,sides in tasks:
                ids,ix=resamples[task];lookup={i:j for j,i in enumerate(ids)}
                value=np.full((len(methods),len(sides),len(ids),len(metrics)),np.nan)
                selected=[r for r in details if r['task']==task and r['scope']==scope and r['state']==state and r['heldout']=='True']
                for mi,method in enumerate(methods):
                    for si,side in enumerate(sides):
                        actual=('qwen_left_axis_aligned' if side=='left' else 'qwen') if method=='qwen_axis_aligned_diagnostic' else method
                        for r in selected:
                            if r['method']==actual and r['side']==side:value[mi,si,lookup[int(r['pair_id'])]]=[float(r[k]) for k in metrics]
                sampled=np.nanmean(value[:,:,ix,:],axis=3).mean(axis=1)
                assert np.isfinite(sampled).all();boot+=sampled/len(tasks)
            for mi,method in enumerate(methods):
                row=dict(method=method,scope=scope,state=state)
                for ki,key in enumerate(metrics):
                    row[key]=averages[method,state,scope,'heldout_real'][key]
                    row['all_'+key]=averages[method,state,scope,'all_pairs'][key]
                    row[key+'_ci95']=np.percentile(boot[mi,:,ki],[2.5,97.5]).tolist()
                    row[key+'_delta_vs_finger']=row[key]-averages['finger_center',state,scope,'heldout_real'][key]
                    row[key+'_delta_vs_finger_ci95']=np.percentile(boot[mi,:,ki]-boot[0,:,ki],[2.5,97.5]).tolist()
                analysis.append(row)
    (base/'analysis.json').write_text(json.dumps(dict(bootstrap=dict(n=3000,seed=1116,unit='paired scenes jointly sampled across arms within task; equal five tasks',scope='fixed calibration set; percentile intervals, no multiplicity correction'),averages=analysis),indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharey='row')
    colors=['#3385b2','#e39a42','#6a9e74']
    ylimits=[0.,0.]
    for row,state in enumerate(states):
        for col,scope in enumerate(scopes):
            selected=[next(r for r in analysis if r['method']==m and r['state']==state and r['scope']==scope) for m in methods[:3]]
            y=np.array([r['rot_deg'] for r in selected]);ci=np.array([r['rot_deg_ci95'] for r in selected])
            ax=axes[row,col];ax.bar(range(3),y,color=colors,width=.6)
            # Display percentile endpoints directly, rather than requiring symmetry.
            for x,lo,hi in zip(range(3),ci[:,0],ci[:,1]):ax.plot([x,x],[lo,hi],color='black',lw=1.2)
            ax.set_xticks(range(3),[NAMES[m] for m in methods[:3]],fontsize=9)
            ax.set_ylabel('Mean SO(3) error (deg)')
            ax.set_title(('Whole recording' if scope=='whole_recording' else 'First grasp to release')+' / '+('Before correction' if state=='before' else 'After r50, rank 6'),fontsize=10)
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            for x,v in enumerate(y):ax.annotate(f'{v:.2f}°',(x,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
            ylimits[row]=max(ylimits[row],float(max(y.max(),ci.max())*1.18))
    for row in range(2):axes[row,0].set_ylim(0,ylimits[row])
    fig.suptitle('Hand2Gripper / current shared TCP convention / held-out real references\nFive-task macro average; 95% paired-scene bootstrap intervals',fontsize=11)
    fig.tight_layout();fig.savefig(base/'orientation_comparison.png',dpi=180);fig.savefig(base/'orientation_comparison.pdf');plt.close(fig)
    lines=['# 三种 Hand2Gripper 方法的姿态误差比较','',
           '日期：2026-11-16。cube、bowl、hanging 使用1106批次；cola、drawer使用1103批次。比较finger_center、humanego、qwen，完整录制与首次抓取—释放阶段，校正前及各方法独立SceneBridge校正后。','',
           '## 主要发现','',
           '在当前共享TCP变换的转换链中，校正前Finger-center的五任务平均姿态误差最低；经过各方法独立r50/rank6校正后，Finger-center与HumanEgo的平均误差非常接近。全部有效配对上，HumanEgo比Finger-center低约0.016°（完整）和0.053°（抓取—释放），实际幅度很小。','',
           '固定留出参考上，HumanEgo−Finger-center的完整录制差值为−0.006°，配对bootstrap区间[−0.034,+0.023]°，跨0；抓取—释放差值为−0.038°，区间[−0.077,−0.001]°，虽略低但效应很小，且未对多重比较或重抽校正集做校正，不能据此认定普遍更优。','',
           'Qwen原转换链误差更大，但左臂有明确的轴约定混杂因素。按代码定义补偿固定左臂轴符号后，五任务留出均值为完整7.598°、抓取—释放6.806°（校正后）。对照与Finger-center的抓取阶段差值区间为[−0.090,+0.558]°，不足以区分；完整阶段仍较高，其中drawer右臂差异较突出。不得把原始Qwen左臂大误差直接归因于手部重建或映射几何本身。','',
           '固定Finger-center位置对齐路径的附加评估中，各种宏平均姿态值与主指标相差均小于0.03°；本次方法间的大差异并非由位置DTW路径变化主导。','',
           '## 平均结果','',
           '每臂先平均有效配对，双臂任务先平均左右臂，再对五个任务等权平均；以下全部单位为度。主指标沿各方法自己的位置DTW路径计算SO(3)角误差。','']
    def macro_table(cohort,method_list):
        output=['| 方法 | 完整录制：前→后 | 抓取—释放：前→后 |','|---|---:|---:|']
        for method in method_list:
            v=[averages[method,state,scope,cohort]['rot_deg'] for scope in scopes for state in states]
            output.append(f'| {NAMES[method]} | {v[0]:.3f} → {v[1]:.3f} | {v[2]:.3f} → {v[3]:.3f} |')
        return output+['']
    lines+=['### 全部有效配对','', '包含校正真机参考，共827个有效臂配对。','']+macro_table('all_pairs',methods[:3])
    lines+=['### 固定留出真机参考','', '目标真机未参与模型拟合，共481个有效臂配对；有效ego全部参与源域拟合，因此是transductive。','']+macro_table('heldout_real',methods[:3])
    lines+=['![姿态误差比较](../outputs/h2g_comparison_1116/orientation_comparison.png)','',
            '## 每臂结果','', '以下为全部有效配对，单元格为校正前→校正后，单位度。','']
    for scope,label in [('whole_recording','完整录制'),('grasp_to_release','首次抓取—释放')]:
        lines+=['### '+label,'','| 任务/臂 | N | Finger-center | HumanEgo | Qwen |','|---|---:|---:|---:|---:|']
        for task,batch,sides in tasks:
            for side in sides:
                selected=[r for r in data['per_arm'] if r['task']==task and r['side']==side and r['scope']==scope and r['cohort']=='all_pairs']
                cells=[]
                for method in methods[:3]:
                    a=next(r for r in selected if r['method']==method and r['state']=='before');b=next(r for r in selected if r['method']==method and r['state']=='after');cells.append(f"{a['rot_deg']:.3f} → {b['rot_deg']:.3f}")
                lines.append(f"| {task}_{batch}/{side} | {a['n']} | {' | '.join(cells)} |")
        lines+=['']
    lines+=['## Qwen左臂轴约定对照','',
            '主结果保留仓库现有共享TCP变换。Qwen._jaw_axis_raw对左手额外取负，导致jaw与up同时翻转；而现有左臂T_tcp_in_hand基于finger_center约定。因而Qwen主结果混合了几何定义变化与该固定轴约定差异，不能直接将很大的左臂误差解释为三维关键点估计质量差。','',
            '另外做一个预先由代码确定、不使用GT选角度的控制：仅在Qwen左臂将原生TCP旋转右乘Rx(π)=diag(1,-1,-1)，位置、有效帧、夹爪信号均不变，再独立拟合同样的r50/rank6模型。此矩阵来自把左手jaw/up的符号翻转转换到现有TCP轴；它不是学习出的姿态偏置。这是诊断对照，未修改现有标定或数据集。','',
            '固定留出真机参考上的五任务均值：','']+macro_table('heldout_real',['qwen','qwen_axis_aligned_diagnostic'])
    lines+=['## 固定位置路径的姿态对照','',
            'HumanEgo与Finger-center位置定义相同，代码已逐条确认二者校正前后的位置DTW路径完全相同。Qwen位置定义也变化，因此附加固定Finger-center路径的SO(3)误差，区分姿态改变与位置对应改变；没有用姿态重新搜索路径。下表使用留出真机参考。','',
            '| 方法 | 完整录制固定路径：前→后 | 抓取—释放固定路径：前→后 |','|---|---:|---:|']
    for method in methods:
        v=[averages[method,state,scope,'heldout_real']['fixed_finger_path_rot_deg'] for scope in scopes for state in states]
        lines.append(f'| {NAMES[method]} | {v[0]:.3f} → {v[1]:.3f} | {v[2]:.3f} → {v[3]:.3f} |')
    lines+=['','## 不确定性','',
            '按任务内配对场景做3000次bootstrap，双臂使用同一场景抽样，五个任务权重固定。这里仅量化固定校正集下评估场景的变动，不包含重抽50条校正数据或重新采集的变动；未作多重比较校正。','',
            '| 阶段 | 状态 | 方法 | 相对Finger-center的姿态差 ° [95%区间] |','|---|---|---|---|']
    for r in analysis:
        if r['method']=='finger_center':continue
        ci=r['rot_deg_delta_vs_finger_ci95'];label='完整' if r['scope']=='whole_recording' else '抓取—释放';state='前' if r['state']=='before' else '后'
        lines.append(f"| {label} | {state} | {NAMES[r['method']]} | {r['rot_deg_delta_vs_finger']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    lines+=['','## 统一实验口径与验证','',
            '- 同一份WiLoR关键点缓存、同一相机标定和TCP局部变换、同一速度限制（线速度0.6m/s、角速度0.8rad/s）；无需重新重建手部。速度限制用于原始TCP导出，SceneBridge校正后不重复施加，与原流程一致。',
            '- 三种方法均使用已发布Finger-center夹爪状态，包括原有仅依赖自身ego信号的事件修复，固定抓取/释放边界；有效帧掩码必须逐帧一致，原有有效臂集合不变。',
            '- 完整录制覆盖首帧至末帧，抓取—释放为首次闭合至随后首次张开；每段原生时间均匀采样200点，无窗口位置DTW，姿态为同一路径的SO(3)最小角平均，单位度。',
            '- 各方法、各臂分别使用原50条真机重新拟合默认SceneBridge：rank6、outside_scale0.25、shrinkage0.3。没有把Finger-center的模型直接套给另外两种方法。全部有效ego参与源域，配对真机对应关系只用于评估。',
            '- 原始规范化完整轨迹拟合范围不变；位置和姿态同时校正。各方法模型/预测在读取留出真机轨迹做评估前封存。',
            '- Finger-center从缓存重导出样例与旧结果一致，所有Finger-center规范化输入/预测和逐条位置、姿态评估均与此前已发布结果复核；每次姿态误差还用独立双精度四元数公式复核。',
            '- 三种映射的姿态定义不同。此实验比较当前代码转换链及其校正结果，不能直接解释为手部重建模型精度排名或策略闭环成功率。','',
            '```json',json.dumps(data['validation'],indent=2),'```','',
            '完整模型、压缩原生轨迹与输入指纹保存在服务器 /mnt/data/xule/TATE/outputs/h2g_comparison_1116/。本地同名outputs目录包含results.json、analysis.json、task_macro_averages.csv、per_arm_summary.csv、per_pair.csv。','']
    path=args.repo/'docs/h2g_method_comparison_1116.md';path.write_text('\n'.join(lines));print(path)
    print(json.dumps(data['averages'],indent=2))


if __name__=='__main__':main()
