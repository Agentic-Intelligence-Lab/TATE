# 评估与策略训练

[English](evaluation.md) · [简体中文](evaluation-zh.md) · [TATE](../../README-zh.md)

评估和训练可独立使用。[处理流程](workflow-zh.md#transform)生成评估清单和训练数据。训练前按[环境说明](setup-zh.md)安装 OpenPI 并准备初始权重。

<a id="evaluation"></a>

## 评估轨迹变换

处理前，在任务 YAML 的 `robot.holdout_ids` 中指定留作评估的机器人演示。至少留出 4 段，另保留至少 20 段机器人演示用于拟合。如需评估逐对轨迹差异，在 `pairs` 中按 [人类演示编号, 留出机器人演示编号] 填写实际对应的演示对，每侧编号均须互异。省略 `pairs` 时只计算分布指标。

例如，若留出机器人演示 20–23，且下列两对演示确实对应，可将以下字段合并到任务 YAML，保留已有的其他机器人配置。

```yaml
robot:
  holdout_ids: [20, 21, 22, 23]
pairs: [[0, 20], [1, 21]]
alignment:
  method: position_dtw
  sample_count: 200
  max_invalid_gap_s: 0.25
```

```bash
RUN=outputs/task-prepare
python -m evaluation.heldout "$RUN/evaluation.json" > "$RUN/metrics.json"
```

逐步处理时，将 `RUN` 改为 `outputs/run-steps`。评估使用三个固定随机种子，每次抽取 20 段机器人演示重新拟合。在 `metrics.json` 中，`candidate` 表示待评估轨迹与留出机器人轨迹的位姿分布差异 MMD²，`real_real` 给出留出机器人数据两个不相交子集间的参考值。两者均报告 200 次抽样的均值及第 5、95 百分位数。指定演示对后，`dtw_mm_deg` 给出沿时间对齐路径的平均平移差异（毫米）和旋转差异（度）。源、目标机器人 ID 及坐标系名称相同时，还会报告原始轨迹基线。

逐对比较的参数在任务 YAML 的 `alignment` 下配置。若只想重算评估，可直接调整已生成的 `evaluation.json` 中的同名参数。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `method` | `position_dtw` | 根据位置做 DTW 时间对齐；也可设为 `normalized_time`，按相同的相对进度比较。 |
| `sample_count` | 200 | 比较前每条轨迹在时间轴上的重采样点数。 |
| `dtw_window_ratio` | 不限制 | 按轨迹长度比例限制 DTW 搜索窗口。 |
| `max_invalid_gap_s` | 0.25 | 插值时允许跨越的最大无效时间间隔，单位为秒。 |

<a id="training"></a>

## 训练 π0.5 策略

使用以下默认参数，在一键处理生成的数据集上训练。

```bash
PER_GPU_BS=32 NUM_EPOCHS=10 bash scripts/train_arx_pi05_state.sh
```

可调整 `PER_GPU_BS`（每张 GPU 的批大小）和 `NUM_EPOCHS`（训练轮数）。训练上面的 4:2 数据集时，同时设置 `DATASET=task-e4r2` 和 `DATASET_ROOT=outputs/run-steps/local/task-e4r2`。`WEIGHTS` 指定 π0.5 初始权重，`ASSETS` 指定归一化参数目录，`CHECKPOINTS` 指定训练检查点目录。不同配比使用不同的数据集名称，以便分别计算归一化参数。
