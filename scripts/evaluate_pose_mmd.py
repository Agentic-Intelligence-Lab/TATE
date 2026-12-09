"""Re-evaluate frozen r20 ARX/Piper transformations with position/rotation only.

Loads only the independently validated 'pose' and 'scene' arrays from the
previous evaluation. Never reads its 'action' block; no refitting or reselecting
episodes is needed when changing the evaluation metric.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import os
from pathlib import Path
import signal
import sys
import traceback
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from evaluation.pose_distribution import pose_kernel_triplets
from evaluation.distribution import mmd2_from_grams,bootstrap_scores,balanced_reference
from scripts.evaluate_distribution_mmd import read,write,sha,csvwrite,TASKS

MODES=['mean_only','scene_bridge','raw']


def independent_score(x,y,s,t,joint):
    def kernel(a,b):
        d=np.maximum(np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*a@b.T,0)
        return sum(np.exp(-d/(2*h*h)) for h in [.5,1,2])/3
    xx,yy,xy=kernel(x,x),kernel(y,y),kernel(x,y)
    if joint:
        xx*=kernel(s,s);yy*=kernel(t,t);xy*=kernel(s,t)
    return float(xx.mean()+yy.mean()-2*xy.mean())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('/mnt/data/xule/TATE'))
    ap.add_argument('--output',type=Path,default=Path('outputs/distribution_mmd_pose_only_r20_1126'))
    args=ap.parse_args();repo=args.repo
    out=args.output if args.output.is_absolute() else repo/args.output
    out.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(out/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(out/'protocol.json',dict(version=2,action_features='21 phase positions and rotation matrices only',
        excluded_features=['duration','native-time gripper','phase gripper'],real_count=20,
        position_scale_m=.05,rotation_scale_deg=30,block_weights=[.5,.5],bandwidths=[.5,1,2],
        metrics=['pose','scene_pose_joint'],estimator='biased empirical MMD squared, reported times1000',
        reuse='frozen r20 transformations, same validated phase-pose arrays, scene scaler and cohorts',
        runner_sha256=sha(Path(__file__)),pose_module_sha256=sha(repo/'evaluation/pose_distribution.py')))
    write(out/'status.json',dict(state='running',pid=os.getpid()))
    rows=[];checks=[];max_error=old_error=0.
    try:
        for robot in ['arx','piper']:
            oldroot=repo/'outputs'/('distribution_mmd_r20_1126' if robot=='arx' else 'piper_mmd_both_normalized_r20_1126')
            assert read(oldroot/'status.json')['state']=='complete'
            with (oldroot/'summary.csv').open() as f: previous=list(csv.DictReader(f))
            for task in TASKS:
                oldtask=oldroot/f'{robot}_{task}'
                for group in ['task']+(['left','right'] if task in ['cola','drawer'] else []):
                    old=oldtask/group;dest=out/f'{robot}_{task}'/group;dest.mkdir(parents=True,exist_ok=True)
                    cohort=read(old/'cohort.json')
                    assert len(cohort['train_real_ids'])==20 and not set(cohort['train_real_ids'])&set(cohort['target_ids'])
                    z=np.load(old/'target_features.npz');y,t=z['pose'],z['scene']
                    assert y.shape==(len(cohort['target_ids']),252*len(cohort['sides']))
                    hashes={str(old/'target_features.npz'):sha(old/'target_features.npz'),str(old/'cohort.json'):sha(old/'cohort.json')}
                    np.savez_compressed(dest/'target_features.npz',pose=y,scene=t)
                    write(dest/'cohort.json',cohort)
                    for mode in MODES:
                        path=old/f'{mode}_features.npz';hashes[str(path)]=sha(path)
                        z=np.load(path);x,s=z['pose'],z['scene']
                        assert x.shape==(len(cohort['source_ids']),252*len(cohort['sides']))
                        np.savez_compressed(dest/f'{mode}_features.npz',pose=x,scene=s)
                        grams=pose_kernel_triplets(x,y,s,t)
                        for metric,ks in grams.items():
                            score=mmd2_from_grams(*ks)
                            error=abs(score-independent_score(x,y,s,t,metric=='scene_pose_joint'))
                            max_error=max(max_error,error);assert error<1e-10
                            if metric=='pose':
                                prior=next(r for r in previous if r['robot']==robot and r['task']==task and r['group']==group and r['mode']==mode and r['metric']=='pose')
                                delta=abs(score-float(prior['mmd2']));old_error=max(old_error,delta);assert delta<1e-12
                            b=bootstrap_scores(ks,paired=robot=='arx');rr=balanced_reference(ks)
                            rows.append(dict(robot=robot,task=task,group=group,mode=mode,metric=metric,real_count=20,
                                ego_n=len(x),heldout_real_n=len(y),mmd2=score,bootstrap_p025=float(np.quantile(b,.025)),
                                bootstrap_p975=float(np.quantile(b,.975)),balanced_n=rr['n_per_set'],
                                balanced_mmd2=rr['candidate']['mean'],balanced_real_real_mmd2=rr['real_real']['mean']))
                    write(dest/'provenance.json',dict(input_hashes=hashes,used_npz_keys=['pose','scene'],
                        action_key_not_loaded=True,timing_and_gripper_excluded=True))
                    checks.append(dict(robot=robot,task=task,group=group,n=len(cohort['source_ids']),m=len(cohort['target_ids'])))
                print('COMPLETE',robot,task,flush=True)
        assert len(rows)==96 and len(checks)==16
        csvwrite(out/'summary.csv',rows)
        mainrows=[r for r in rows if r['group']=='task'];csvwrite(out/'task_summary.csv',mainrows)
        lines=['# 仅位置与姿态的 r20 MMD 评估','',
            '动作特征只有 21 个相位点的位置和旋转矩阵；删除时间和夹爪特征。位置尺度 50 mm、姿态尺度 30°，两块各占 1/2。双臂拼接后除以 sqrt(2)。模型、20 条拟合集、评估样本与场景标准化参数均沿用已验证版本。','',
            '纯位姿 MMD 不含场景；场景 × 位姿联合 MMD 使用原场景核，但动作核已经替换为仅位姿。两者分别命名和报告，不能混用。以下均为经验 MMD² × 1000，越低越好。','']
        for metric,title in [('pose','纯位姿 MMD'),('scene_pose_joint','场景 × 位姿联合 MMD')]:
            lines += [f'## {title}','','| 机器人 | 任务 | ego / 留出真机 | 仅条件均值 | 完整 SceneBridge | 未变换 ego |','|---|---|---:|---:|---:|---:|']
            for robot in ['arx','piper']:
                for task in TASKS:
                    rr={r['mode']:r for r in mainrows if r['robot']==robot and r['task']==task and r['metric']==metric}
                    r=rr['scene_bridge'];vals=' | '.join(f"{rr[m]['mmd2']*1000:.3f}" for m in MODES)
                    lines.append(f"| {robot.upper()} | {task} | {r['ego_n']} / {r['heldout_real_n']} | {vals} |")
            lines.append('')
        lines += ['## 定义与限制','',
            '单臂 f_p=vec(p_1,...,p_21)/(0.05*sqrt(21))；f_R=vec(R_1,...,R_21)/((pi/6)*sqrt(42))；a=[f_p,f_R]/sqrt(2)，共252维。每条 episode 等权。','',
            'k_pose 是带宽 0.5、1、2 的三个 RBF 核的平均；联合核为 k_scene*k_pose。MMD²=mean(Kxx)+mean(Kyy)-2mean(Kxy)，包含对角项，不开平方。纯位姿分数与旧报告的 pose 分解完全一致；联合分数是本次新算的场景×位姿，不能继续沿用旧场景×四块动作分数。','',
            '相位网格仍由夹爪事件定义，但夹爪状态和时间不进入核特征。保留完整录制区间及各任务原有相位定义，因此 ARX 双臂和 Piper 的相位锚点数仍可能不同。','',
            'Piper 两侧场景均使用各自图像目标框宽高归一化。纯位姿 MMD 仍受两域场景采样覆盖的间接影响；联合 MMD 还直接包含场景分布差异。','',
            '未变换 Piper ego 仍在源坐标系，该列只表示数值域差异，不是统一坐标下的物理误差。源域为转导拟合，测试真机未参与拟合。Bootstrap 区间条件于固定模型，不覆盖20条示范重新抽样的不确定性。','',
            f'16 个组、96 个分数经独立实现校验，最大绝对误差 {max_error:.3g}；与旧纯位姿分数最大差 {old_error:.3g}。','',
            '复现：','```bash','OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\',
            '  /mnt/data/envs/lifego/bin/python scripts/evaluate_pose_mmd.py','```','']
        (out/'report.md').write_text('\n'.join(lines))
        write(out/'validation.json',dict(status='passed',groups=checks,rows=len(rows),
            independent_max_error=max_error,previous_pose_max_error=old_error,timing_and_gripper_excluded=True))
        write(out/'status.json',dict(state='complete',rows=len(rows)))
    except Exception:
        write(out/'status.json',dict(state='failed',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
