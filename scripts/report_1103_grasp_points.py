"""Render the saved r50 event evaluation as a Chinese Markdown report."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    base = args.root / 'outputs/scenebridge_1103/grasp_r50'
    data = json.loads((base/'results.json').read_text())
    rows = data['runs']
    lines = [
        '# 五任务抓取点评估：50 条真机数据校正', '',
        '方法：SceneBridge，同时校正位置和姿态；随机种子 1103。双臂分别拟合，使用相同的 50 条真机 episode。', '',
        '抓取点定义为每个臂首次 open→close 的有效帧（事件序号 1）。ego 与相邻真机分别取各自事件帧，直接比较 TCP 位姿，不做 DTW、不搜索最近轨迹点。', '',
        '位置误差为三维欧氏距离（mm）；姿态误差为 SO(3) 最小旋转角（°）。每条有效配对等权，先算每条误差，再取均值；不是平均位置向量之差。', '',
        '这是夹爪闭合时刻的 TCP 误差。闭合信号是抓取时刻的代理，不能据此确认实际接触点或抓取成功率。', '',
        '## 首次闭合：全部有效配对', '',
        '包含用于拟合的真机参考。N 是该臂有效评估配对数，不是模型校正数据条数。', '',
    ]
    def table(selected):
        output = ['| 任务 | 臂 | N | 位置均值：前→后 (mm) | 位置下降 | 姿态均值：前→后 (°) | 姿态下降 |',
                  '|---|---|---:|---:|---:|---:|---:|']
        for r in selected:
            output.append(f"| {r['task']} | {'左' if r['side']=='left' else '右'} | {r['n']} | {r['before_pos_mm_mean']:.2f} → {r['after_pos_mm_mean']:.2f} | {r['position_reduction_pct']:.1f}% | {r['before_rot_deg_mean']:.2f} → {r['after_rot_deg_mean']:.2f} | {r['rotation_reduction_pct']:.1f}% |")
        return output + ['']
    lines += table([r for r in rows if r['close_number']==1 and r['cohort']=='all_pairs'])
    lines += ['## 首次闭合：留出真机参考', '',
              '这部分真机参考未参与拟合；名义 70 对，排除无效臂后按实际 N 统计。ego 源域使用全部有效 ego，因此不是完全未见 ego 的测试。', '']
    lines += table([r for r in rows if r['close_number']==1 and r['cohort']=='holdout'])
    lines += ['## 校正后误差分布：全部有效配对、首次闭合', '',
              '| 任务 | 臂 | 位置中位数 (mm) | 位置 P90 (mm) | 位置最大值 (mm) | 姿态中位数 (°) | 姿态 P90 (°) |',
              '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['close_number']==1 and r['cohort']=='all_pairs':
            lines.append(f"| {r['task']} | {r['side']} | {r['after_pos_mm_median']:.2f} | {r['after_pos_mm_p90']:.2f} | {r['after_pos_mm_max']:.2f} | {r['after_rot_deg_median']:.2f} | {r['after_rot_deg_p90']:.2f} |")
    lines += ['', 'P90 表示 90% 的有效配对误差不超过此值。', '',
              '## 第二次闭合：单独列示', '',
              'drawer、cola 还有第二次 close（事件序号 3）。未逐条人工确认其接触语义，因此不合并进首次抓取指标，也不将其统一称为再次抓取。以下为全部有效配对。', '']
    lines += table([r for r in rows if r['close_number']==2 and r['cohort']=='all_pairs'])
    lines += ['## 样本与限制', '',
              '- 与已有轨迹评估使用同一有效臂集合：cube/bowl/hanging 各 120；drawer 左 112、右 120；cola 左 116、右 119。异常事件序列或场景特征不可靠的臂沿用已有排除清单。',
              '- cube 的 14 条 ego 使用此前基于自身夹爪开度修复的事件；未使用配对真机修复。其余任务没有此事件修复。',
              '- 本报告的有效评估集合不同于 LeRobot 数据集使用的“全帧无漏检”集合。',
              '- 未修复 cube 子集的敏感性结果如下；所有任务的 unrepaired_all_pairs 行也保存在 CSV。', '']
    lines += table([r for r in rows if r['task']=='cube' and r['close_number']==1 and r['cohort']=='unrepaired_all_pairs'])
    with (base/'per_event.csv').open() as f:
        events = list(csv.DictReader(f))
    gaps = sum(float(r['ego_invalid_gap_s'])>0 or float(r['real_invalid_gap_s'])>0 for r in events)
    lines += [f'- 所有被评估闭合事件中，有 {gaps} 个事件跨越短缺失帧间隔；超过 0.25 s 的歧义事件已由原有健康检查排除。', '',
              '## 首次闭合的大误差样本', '',
              '按校正后位置误差排序，保留在全部统计中；本次没有按误差大小剔除样本。原因尚未逐条视频复核。episode 使用数据原始的零基编号。', '',
              '| 任务 | 臂 | ego episode | 真机 episode | 留出参考 | 校正前 (mm) | 校正后 (mm) |',
              '|---|---|---:|---:|---|---:|---:|']
    first = [r for r in events if r['close_number']=='1']
    for r in sorted(first, key=lambda r: float(r['after_pos_mm']), reverse=True)[:5]:
        lines.append(f"| {r['task']} | {r['side']} | {r['ego_episode']} | {r['real_episode']} | {r['holdout']} | {float(r['before_pos_mm']):.2f} | {float(r['after_pos_mm']):.2f} |")
    lines += ['',
              '## 复核', '',
              '逐条验证已保存校正文件的 SHA-256、时间戳、有效帧和夹爪信号不变；校正事件位姿与模型保存的相位节点一致；姿态误差使用双精度四元数弦长公式独立复核。', '',
              '```json', json.dumps(data['validation'], indent=2), '```', '',
              '## 附：r50 整段轨迹 DTW 均值（全部有效配对）', '',
              '此表是此前整段轨迹指标，与上述抓取点直接误差含义不同。位置为仓库 DTW 累积距离除以平均有效输入长度；姿态为沿位置 DTW 路径的 SO(3) 角度均值。', '',
              '| 任务 | 臂 | N | 位置：前→后 (mm) | 姿态：前→后 (°) |',
              '|---|---|---:|---:|---:|']
    for r in data['trajectory_dtw_r50']:
        if r['cohort']=='all_pairs':
            lines.append(f"| {r['task']} | {r['side']} | {r['n']} | {r['before_pos_mm']:.2f} → {r['after_pos_mm']:.2f} | {r['before_rot_deg']:.2f} → {r['after_rot_deg']:.2f} |")
    lines += ['', '原始明细：`outputs/scenebridge_1103/grasp_r50/per_event.csv`；汇总：同目录 `summary.csv` 与 `results.json`。', '']
    path = args.root/'docs/scenebridge_1103_r50_grasp_report.md'
    path.write_text('\n'.join(lines))
    print(path)


if __name__ == '__main__':
    main()
