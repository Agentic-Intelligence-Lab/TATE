"""Render the mixed 1106/1103 four-scope evaluation report."""
import argparse
import json
from pathlib import Path

SCOPES = [('whole_recording','完整录制轨迹'),('grasp_to_release','首次抓取—首次释放阶段'),
          ('first_grasp','第一次抓取点'),('first_release','第一次释放点')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    base=args.repo/'outputs/mixed_batch_r50_evaluation_1116'
    data=json.loads((base/'results.json').read_text())
    assert data['validation']['status']=='passed'
    models=json.loads((base/'model_validation.json').read_text())
    assert len(models)==7 and all(r['status']=='passed' and r['real_count']==50 for r in models)
    lines=['# 五任务 r50 校正评估：1106 单臂 + 1103 双臂','',
           '评估日期：2026-11-16。cube、bowl、hanging 使用 1106 批次；cola、drawer 使用 1103 批次。沿用已保存的 50 条真机拟合 SceneBridge，位置与姿态同时校正，双臂分别校正。此次只补充评估，没有重新拟合模型或修改数据集。','',
           '## 统一评估口径','',
           '- 完整录制轨迹：各自原始记录首帧至末帧，包括接近、抓取、搬运/操作、释放及收尾。此前报告中的 first-to-last gripper event 段不覆盖完整录制，因此本次重新计算。',
           '- 抓取—释放阶段：每臂第一次 open→close（事件 1）至其随后第一次 close→open（事件 2），包含两端点。每条 ego 与配对真机分别使用自己的事件边界。',
           '- 抓取点、释放点：在各自原生事件帧直接比较 TCP 三维位置和姿态，分别计算，不做动态时间对齐；信号阈值事件是接触/释放时刻的代理，不等同于经视频确认的真实接触时刻。',
           '- 两种轨迹指标使用仓库评估：各段原生时间均匀重采样 200 点，按位置执行无窗口约束 DTW。位置为路径累积欧氏距离除以双方平均有效输入样本数（非 DTW 路径长度）；姿态为同一位置 DTW 路径上的 SO(3) 角度均值。',
           '- 点指标位置为欧氏距离（mm），姿态为 SO(3) 最小旋转角（°）。各有效配对等权平均，不对双臂合并，不对带符号误差向量先取平均。',
           '- 原生 TCP 坐标为每臂 flange_zero；同一臂 ego/真机帧名一致。',
           '- cube_1106 的 pair 91 使用已有审计配对：ego episode 182、真机 episode 183，避免用偶奇规则误配。',
           '- drawer 每臂独立取首次抓取和随后释放，其物理对象可能不同；两臂事件不要求同时发生。','',
           '## 全部有效配对','',
           '包含校正拟合使用的真机参考；N 是参与评估的有效臂配对数。四项使用同一有效配对集合，校正前后也保持一致。箭头表示校正前 → 校正后。','']
    def table(cohort,scope):
        selected=[r for r in data['runs'] if r['cohort']==cohort and r['scope']==scope]
        assert len(selected)==7
        result=['| 任务/批次 | 臂 | N | 平均位置误差（mm）：前→后 | 平均姿态误差（°）：前→后 |',
                '|---|---|---:|---:|---:|']
        for r in selected:
            result.append(f"| {r['task']}_{r['batch']} | {'左' if r['side']=='left' else '右'} | {r['n']} | {r['before_pos_mm']:.2f} → {r['after_pos_mm']:.2f} | {r['before_rot_deg']:.2f} → {r['after_rot_deg']:.2f} |")
        return result+['']
    for scope,label in SCOPES:
        lines+=['### '+label,'']+table('all_pairs',scope)
    lines+=['## 留出真机参考','',
            '固定留出集合的真机轨迹不参与该模型拟合；ego 源域仍为 transductive（所有有效 ego 参与源域拟合）。1106 使用原种子 1106，1103 使用原种子 1103；没有按本次评估误差重选集合。','']
    for scope,label in SCOPES:
        lines+=['### '+label,'']+table('heldout_real',scope)
    lines+=['## 样本健康与事件修复','',
            '| 任务/批次 | 臂 | 有效配对 | 未进入已有校正/评估的臂 | 有自身 ego 事件修复的配对 |',
            '|---|---|---:|---:|---:|']
    for r in data['counts']:
        lines.append(f"| {r['task']}_{r['batch']} | {r['side']} | {r['eligible_pairs']} | {r['excluded_ego_arms']} | {r['repaired_ego_events']} |")
    lines+=['',
            '沿用原校正可评估集合；这与 LeRobot 导出时要求所有帧无漏检、无事件修复的更严格样本池不同。原有无效臂未新增校正；既有事件修复使用自身 ego 信号。此次不因误差较大剔除样本。重采样期间的无效帧按照仓库掩码处理，原生事件帧必须有效。','',
            '## 验证','',
            '七个臂模型均核对了 50 个唯一真机 ID、原始校正 split 及封存模型哈希（model_validation.json）。逐条核对原始 ego 审计 SHA-256、校正文件预测封存 SHA-256、时间戳、有效掩码及夹爪信号；所有配对按已审计 pairing.json 加载。每次轨迹评估的路径结果由位置距离和独立双精度四元数角度公式复核。第一次抓取点的各臂校正前后均值还与原批次已发布结果核对，以检测批次、配对或帧选择错误。', '',
            '```json',json.dumps(data['validation'],ensure_ascii=False,indent=2),'```','',
            'Numba DTW 在运行前与仓库 Python 路径/累积成本核对，测试包含随机与重复成本及不同路径窗口；详见 dtw_validation.json。','',
            '## 文件','',
            '- 汇总：`outputs/mixed_batch_r50_evaluation_1116/summary.csv`、`results.json`。',
            '- 逐条明细：同目录 `per_pair.csv` 及每任务 CSV。',
            '- 评估参数：`protocol.json`；原始与校正输入路径/哈希：`source_provenance.json`。',
            '- 服务器目录：`/mnt/data/xule/TATE/outputs/mixed_batch_r50_evaluation_1116`。',
            '- 复现：`scripts/evaluate_mixed_batch_r50_1116.py`、`scripts/report_mixed_batch_r50_1116.py`。','']
    path=args.repo/'docs/mixed_batch_r50_evaluation_1116.md'
    path.write_text('\n'.join(lines))
    print(path)


if __name__=='__main__':
    main()
