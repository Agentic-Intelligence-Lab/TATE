"""Write the final hanging_1116 correction and dataset report from saved records."""
import argparse
import json
from pathlib import Path
import time

ROOT=Path('/mnt/data/xule/TATE')
WORK=ROOT/'outputs/scenebridge_1116/hanging'
DATA=ROOT/'outputs/cotrain_1116'


def read(p):return json.loads(p.read_text())


def main():
    result=read(WORK/'results.json');events=read(WORK/'grasp_release_r50/results.json')
    summaries=read(DATA/'datasets_summary.json');loader=read(DATA/'loader_validation.json')
    assert len(summaries)==9 and loader['status']=='passed' and len(loader['datasets'])==9
    assert events['validation']['status']=='passed'
    selection=read(DATA/'hanging_selection.json')
    lines=['# hanging_1116 校正及训练数据集','',
           '原始数据：`/mnt/data/xule/Data_TATE_1103/hanging_1116`；120条真机与120条ego，相邻配对。右臂活动，左臂使用canonical常量及loss mask。',
           '校正方法与此前一致：SceneBridge同时校正位置和SO(3)姿态，rank=6、outside_scale=0.25、shrinkage=0.3；25/50/75条真机为种子1116排列的嵌套前缀，数据集ego统一使用r50。',
           '源数据只读；原v3逐episode数据和视频保持原样，输出为训练端兼容的LeRobot v2.1。','',
           '## r50 抓取与释放时刻误差','',
           '在各自原生时间轴上，取首次抓取close及随后的release/open事件；初始张开不计为释放。比较ego与配对真机对应事件的TCP欧氏位置误差和SO(3)测地角，不进行DTW。闭爪/开爪信号是事件代理，不等于实测接触/脱离。','',
           '| 事件 | 集合 | 配对数 | 位置均值：前→后(mm) | 姿态均值：前→后(°) | 校正后位置P90(mm) | 校正后姿态P90(°) |',
           '|---|---|---:|---:|---:|---:|---:|']
    for row in events['runs']:
        if row['cohort'] not in ['all_pairs','holdout']:continue
        lines.append(f"| {row['event_type']} | {row['cohort']} | {row['n']} | {row['before_pos_mm_mean']:.2f} → {row['after_pos_mm_mean']:.2f} | {row['before_rot_deg_mean']:.2f} → {row['after_rot_deg_mean']:.2f} | {row['after_pos_mm_p90']:.2f} | {row['after_rot_deg_p90']:.2f} |")
    lines+=['','all_pairs包含拟合参考；holdout排除参与校正的50条真机。源域使用所有健康ego拟合，是transductive评估。','',
            '## r50 轨迹DTW','',
            '| 集合 | 配对数 | 位置：前→后(mm) | 姿态：前→后(°) |','|---|---:|---:|---:|']
    for r in result['runs']:
        if r['real_count']==50 and r['cohort'] in ['all_pairs','holdout']:
            lines.append(f"| {r['cohort']} | {r['n']} | {r['before_pos_mm']:.2f} → {r['after_pos_mm']:.2f} | {r['before_rot_deg']:.2f} → {r['after_rot_deg']:.2f} |")
    lines+=['','DTW使用仓库评估代码：初次张开至最终释放，原生时间均匀重采样200点；位置为累计欧氏代价除以平均有效输入长度，姿态沿同一位置DTW路径取平均SO(3)夹角。',
            '', '## 数据质量与选择', '',
            f"校正轨迹{result['ego_corrected']}条；事件修复{result['grasp_event_repaired']}条；完整健康ego池{selection['healthy_ego']}条，真机池{selection['healthy_real']}条。训练排除任何漏检或事件修复ego。",
            'r50精确使用校正参考50条；r20按种子1109从r50中不放回选20条；r20⊂r50⊂r100。e50、e80、e100使用同一健康随机排序的前缀；各none版使用与校正版完全相同的样本和视频，只替换ego位姿。',
            '两条ego（29、85）的肤色曾被初始颜色检测器误认为木支架；已依据初始画面为支架限定normalized ROI [0.15,0.10,0.55,0.70]，未使用轨迹误差挑选检测参数。修正后240条场景健康检查通过。',
            '', '## 训练数据集', '',
            '位置：`/mnt/data/xule/TATE/outputs/lerobot/local/`。全部单一train split，无相机dropout；ego仅头部有效，真机三路有效。任务文本：`hang the cup on the shelf`。','',
            '| 数据集 | ego | 真机 | 帧数 |','|---|---:|---:|---:|']
    for s in summaries:
        lines.append(f"| {Path(s['dataset']).name} | {s['counts']['ego']['episodes']} | {s['counts']['real']['episodes']} | {s['frames']} |")
    lines+=['','全部逐帧标签、next-state动作、索引、视频对应、相机/活动臂mask及统计量验证通过；实际LeRobot解码和50步窗口、episode边界补齐、跨配方标签一致性验证通过。新名称训练前需生成对应OpenPI normalization stats。校正e100r0仍使用过50条真机拟合校正器，不代表零真机监督。',
            '', '完整逐事件与分组统计：`grasp_release_r50/per_event.csv`、`grasp_release_r50/results.json`；配方选择：`outputs/cotrain_1116/hanging_selection.json`；后台日志：`pipeline.log`。','']
    text='\n'.join(lines)
    for p in [WORK/'report.md',DATA/'report.md']:p.write_text(text)
    print(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    if args.wait:
        while True:
            state=read(WORK/'pipeline_status.json')['state']
            if state=='failed':raise RuntimeError('Main pipeline failed; inspect pipeline_status.json')
            if state=='complete':break
            time.sleep(20)
    main()
