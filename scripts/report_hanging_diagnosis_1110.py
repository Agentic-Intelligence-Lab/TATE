"""Summarize completed read-only hanging diagnosis and plot grasp predictions."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/mnt/data/xule/TATE')
OUT = ROOT/'outputs/hanging_1106_diagnosis_1110'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    models = ['hanging_1106_e0r100', 'hanging_1106_e50r50', 'cube_1106_e0r100']
    summaries = []
    figure, axes = plt.subplots(2, len(models), figsize=(15, 7), squeeze=False)
    for column, label in enumerate(models):
        data = read(OUT/(label+'_policy.json'))
        results = data['results']
        arrays = np.load(OUT/(label+'_policy.npz'))
        pred, truth = arrays['predictions'], arrays['targets']
        manifest = read(ROOT/'outputs/lerobot/local'/label/'dataset_manifest.json')
        cache = {}
        for record in results:
            if record['output_episode'] not in cache:
                ep = record['output_episode']
                tab = pq.read_table(ROOT/'outputs/lerobot/local'/label/f'data/chunk-000/file-{ep:03d}.parquet')
                cache[ep] = np.asarray(tab['observation.state'].to_pylist(), np.float32)
        for index, record in enumerate(results):
            state = cache[record['output_episode']][record['frame']]
            record['first_action_z_change_from_observation_mm'] = float((pred[index, 0, 10]-state[10])*1000)
            record['first_action_open_and_up_5mm'] = bool(pred[index, 0, 15]<=.5 and pred[index, 0, 10]-state[10]>.005)
            record['target_first_action_open_and_up_5mm'] = bool(truth[index, 0, 15]<=.5 and truth[index, 0, 10]-state[10]>.005)
        before = [r for r in results if r['variant']=='recorded' and r['close_offset']<0]
        summary = dict(dataset=label, checkpoint=data['checkpoint'], episodes=len({r['source_episode'] for r in results}),
                       preclose_samples=len(before),
                       elevated_before_predicted_close=sum(r['prediction_lift_before_close'] for r in before),
                       target_elevated_before_close=sum(r['target_lift_before_close'] for r in before),
                       first_action_up_more_than_5mm=sum(r['first_action_z_change_from_observation_mm']>5 for r in before),
                       first_action_open_and_up_5mm=sum(r['first_action_open_and_up_5mm'] for r in before),
                       target_first_action_open_and_up_5mm=sum(r['target_first_action_open_and_up_5mm'] for r in before),
                       preclose_first_action_pos_error_mm=float(np.mean([r['first_action_pos_error_mm'] for r in before])),
                       preclose_first_action_z_error_mm=float(np.mean([r['first_action_z_error_mm'] for r in before])),
                       preclose_first_action_z_change_from_observation_mm=float(np.mean([r['first_action_z_change_from_observation_mm'] for r in before])),
                       close_delay_frames_mean=float(np.mean([r['close_delay_frames'] for r in before if r['close_delay_frames'] is not None])),
                       state_counterfactuals=[{k:r[k] for k in ['variant', 'max_prediction_change_from_recorded']} for r in results if r['variant'] in ['pose_shift_100mm', 'all_zero_state']])
        summaries.append(summary)
        write(OUT/(label+'_policy.json'), dict(data, results=results))
        index = next(i for i, r in enumerate(results) if r['close_offset']==-6 and r['variant']=='recorded')
        result = results[index]
        state = cache[result['output_episode']][result['frame']]
        ts = np.arange(50)/30
        for array, name in [(truth, 'target'), (pred, 'prediction')]:
            axes[0, column].plot(ts, (array[index, :, 10]-state[10])*1000, label=name)
            axes[1, column].plot(ts, array[index, :, 15], label=name)
        axes[0, column].axhline(0, color='gray', linestyle=':', label='observed TCP height')
        axes[0, column].set_title(f'{label}\nsource ep{result["source_episode"]}, close -6 frames')
        axes[0, column].set_ylabel('TCP z relative to observation (mm)')
        axes[1, column].axhline(.5, color='gray', linestyle=':')
        axes[1, column].set_ylabel('Gripper prediction (0=open, 1=closed)')
        axes[1, column].set_xlabel('Chunk horizon time at dataset 30 fps (s)')
        for axis in axes[:, column]:
            axis.grid(alpha=.2);axis.legend()
    figure.tight_layout();figure.savefig(OUT/'policy_grasp_prediction_profiles.png', dpi=150)
    write(OUT/'policy_summary.json', summaries)
    training = read(OUT/'training_audit.json')
    current = [r for r in training if r['experiment'].startswith('hanging_1106_')]
    assert len(current)==10
    assert all(r['config']['model']['pi05'] and not r['config']['model']['discrete_state_input'] for r in current)
    assert all(r['checkpoint_matches_current_assets'] for r in current)
    assert all(r['norm_state_mean_max_error']<1e-4 and r['norm_state_std_max_error']<1e-4 for r in current)
    exports = read(OUT/'export_audit.json')
    timing = read(OUT/'grasp_timing_summary.json')
    h = timing['hanging_1106']
    # Freeze primary source excerpts for this diagnosis; sources may evolve later.
    snippets = []
    for name, start, end in [('training/arx_eef_config.py', 155, 180),
                             ('thirdparty/openpi/src/openpi/training/config.py', 126, 138),
                             ('thirdparty/openpi/src/openpi/models_pytorch/pi0_pytorch.py', 238, 279),
                             ('deployment/eef_math.py', 14, 55),
                             ('deployment/eef_math.py', 98, 104),
                             ('deployment/robot_runner.py', 698, 709)]:
        path = ROOT/name
        lines = path.read_text().splitlines()
        snippets.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             start_line=start, end_line=end, excerpt='\n'.join(f'{i+1}: {lines[i]}' for i in range(start-1, min(end, len(lines))))))
    write(OUT/'code_evidence.json', snippets)
    lines = ['# hanging_1106 抓取失败排查（2026-11-10）', '',
             '用户现象：抓杯时手臂提前抬升，尚未抓稳便离开杯子。此次仅做数据审计和服务器离线推理，没有改动原始数据、已有数据集、训练检查点或机器人控制参数。', '',
             '## 已确认的主要发现', '',
             '纯真机模型在自己的训练示范画面上也输出了抓取前偏高的目标，因此故障不能仅归因于 ego 校正。'
             '混合模型同样复现。当前最直接的证据是 policy 抓取关键帧的高度误差，以及 Pi0.5 的状态输入被关闭。', '',
             '| 模型 | 示范数 | 抓取前时刻数 | 首动作仍开爪且要求向上超过 5 mm | 首动作位置误差均值(mm) | 首动作高度偏差均值(mm) | 首动作相对当前高度变化(mm) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append(f"| {s['dataset']} | {s['episodes']} | {s['preclose_samples']} | {s['first_action_open_and_up_5mm']}/{s['preclose_samples']} | {s['preclose_first_action_pos_error_mm']:.2f} | {s['preclose_first_action_z_error_mm']:+.2f} | {s['preclose_first_action_z_change_from_observation_mm']:+.2f} |")
    lines += ['', '评估协议：从各模型真机训练序列的随机排列前缀选取示范，在首次抓取 close 的 -12、-6、0、+6、+18 帧输入各自真实图像与状态；表格只统计 -12、-6。'
              'hanging 两模型使用相同 6 条真机示范（214、198、218、98、52、54）；cube 使用前 4 条。采用检查点内的归一化统计、10 个 flow steps、按源 episode/时刻固定的 Gaussian noise。'
              '这是 teacher-forced 小样本诊断，既不是机器人闭环成功率，也不是 held-out 泛化指标。表格的提前抬升采用严格判据：首个预测动作仍为 open（<=0.5），而 z 目标比当前观测 TCP 高超过 5 mm；全部对应 GT 首动作的该计数为 0。'
              '早期中间记录还保留了“chunk 在闭爪前已高于 GT 抓取高度 10 mm”的指标，该指标会把原本较高的下降接近阶段也计入，不能直接当作提前抬升；本表使用相对当前观测的严格指标。'
              'cube 对照也出现偏高与状态不敏感，提示需要检查共享训练配置，不能把这些问题限定为 hanging 数据。', '',
              '## 状态输入没有被模型使用', '',
              '10 个 hanging_1106 已训练检查点均为 `pi05=True, discrete_state_input=False`。配置关闭了状态 token；该 PyTorch Pi0.5 模型只在 `not self.pi05` 时建立连续 state embedding，故当前训练与推理均不依赖机器人状态值（仅使用其 shape）。', '',
              '混合模型固定同一组图像、prompt 和噪声后，把右臂 xyz 各平移 0.1 m，或将全部 16 维 state 置零，完整 50×16 动作输出的最大绝对变化均为 **0.0**。'
              '纯真机模型的 4 个夹爪状态反事实测试也都是 0.0。该配置是允许的 vision-only 模式，不能仅凭此断言它是唯一根因；但在本任务的抓取误差下，它使模型无法利用 TCP/夹爪反馈纠正视觉判断。', '',
              '对应证据：`training_audit.json`、`code_evidence.json`、`*_policy.json`、`*_policy.npz`。不能只在旧 checkpoint 部署时打开状态 token：这会改变训练输入分布，需要单独训练并匹配部署配置。', '',
              '## 原始抓取顺序与夹爪差异', '',
              f"120 条真机和 120 条 r50 校正 ego 中，首次抓取闭合后才出现相对局部最低点持续抬高 10 mm；未发现抬高 10 mm 早于/同时闭合的示范（真机 {h['real_lift_before_or_at_close']}/120，ego {h['ego_lift_before_or_at_close']}/120）。"
              f"真机闭合至抬高的中位间隔 {h['real']['lift_minus_close_frames']['median']:.0f} 帧（约 {h['real']['lift_minus_close_frames']['median']/30:.2f} s），ego {h['ego_corrected']['lift_minus_close_frames']['median']:.0f} 帧。"
              '此处闭合为阈值信号代理，不等于实际接触或抓牢时刻。', '',
              '原始 parquet 的 `action[:-1]` 与 `observation.state[1:]` 完全一致；它记录的是下一帧状态，不能据此把 `action` 当作独立的操作者闭爪指令。导出 next-state 语义未增加额外一帧延迟。', '',
              'hanging 抓取前张开的 raw 最小值中位数为 -2.603（10–90%：-2.940 至 -2.302），cube 为 -3.375，bowl 为 -3.329。'
              'hanging 数据集使用 `raw > -1.65` 作为闭合标签；仓库部署反馈使用 `raw >= -2.6`，59/120 条 hanging 的抓取前 open-close 将在后一阈值下消失。'
              '此外，部署把模型 open/close 映射为 -3.4/0.1 两个端点：hanging 训练中的部分张开与部署完全张开不一致，可能增加闭爪行程与所需时间。尚无实际执行日志证明它造成了本次失败。', '',
              '**反馈 raw 阈值 -1.65/-2.6 与模型输出闭合阈值 0.5 是两个不同参数。**当前模型完全忽略 state，单改反馈 raw 阈值不会改变旧模型输出；若启用状态训练，则必须同时统一反馈语义。', '',
              '## 已排除的明确处理错误与仍未验证的环节', '',
              f'重新遍历 hanging_1106 的 {len(exports)} 个数据集：episode/frame 索引、30 fps 时间戳、next-state action、逐帧相机 mask、全局统计量均通过。'
              '检查 10 个已训练 hanging_1106 检查点：使用对应数据集及其归一化统计，checkpoint 与当前 assets 的统计文件逐字节一致；state 均值/方差独立重算误差均小于 1e-4。'
              '训练 task 条目为 `hang the cup on the shelf`；配置中的默认 fold-box prompt 不会覆盖数据 task（prompt_from_task=True）。', '',
              '10 个训练均约 2 epochs、batch size 32，最后 step 为 1885–1919。训练示范关键帧仍有厘米级误差，值得优先检查收敛程度；目前没有 loss 曲线或更长训练的对照，不能把“2 epochs”单独定为根因。', '',
              '没有取得当前实际部署 checkpoint、执行参数和日志；ARX 主机 SSH 需要未提供的登录凭据，8089 状态端点没有响应。'
              '因此无法确认用户实际使用的反馈阈值、动作执行频率、chunk 长度、TCP offset、初始姿态、真实闭爪耗时和图像/反馈同步。'
              '仓库默认 5 Hz / 每次 50 action 与数据 30 fps 不同；是否在实际部署中生效尚未证实，不能把默认值当作用户现场参数。'
              '原始视频已抽查抓取与挂杯过程，但均匀时间戳与正确索引不等于已经证明硬件视频和关节毫秒级同步。', '',
              '## 建议的处理顺序', '',
              '1. 先做纯真机 e0r100 的控制实验：启用 Pi0.5 状态 token，保持数据、seed、batch、训练步数一致，训练/部署共同保存并使用该开关；先检查上述抓取关键帧是否不再输出偏高目标。不能靠给旧 checkpoint 临时加 token 替代训练。',
              '2. 对表现好的配置延长训练并看抓取/挂杯阶段离线误差曲线；以此区分状态输入缺失和训练不充分。此后再比较 e50r50，避免同时改变数据、state 与训练步数导致无法归因。',
              '3. 统一 hanging 的数据与部署夹爪语义，核查部分开度到闭合端点的真实耗时；如需要闭爪等待或保留连续开度，应作为单独控制实验，先做不接触硬件的重放验证。',
              '4. 有现场日志后，核对目标 z 开始升高、闭爪下发、实际夹爪收拢、重新推理的时间戳。当前不直接更改现场频率/阈值或发送机器人动作。', '',
              '## 图表', '', '![抓取前模型预测与目标](policy_grasp_prediction_profiles.png)', '',
              '![原始示范的闭爪与抬升时序](grasp_lift_timing.png)', '',
              '原始帧证据：`hanging_grasp_frame_strip.jpg`、`hanging_initial_three_cameras.jpg`。', '',
              '服务器审计目录：`/mnt/data/xule/TATE/outputs/hanging_1106_diagnosis_1110`。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    write(OUT/'status.json', dict(state='complete', raw_batches=4, exported_hanging_datasets=len(exports),
          hanging_checkpoints_audited=len(current), offline_policy_models=len(models),
          robot_execution_performed=False, production_data_or_config_modified=False))
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
