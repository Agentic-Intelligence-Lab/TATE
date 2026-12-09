# 全任务状态输入配置核查（2026-11-10）

范围：服务器 `/mnt/data/xule/TATE/outputs/openpi_checkpoints` 下、`arx_eef` 训练目录内具有 `metadata.pt` 的所有数字 step 检查点。只读取训练元数据，没有加载模型权重或修改配置。

共 310 个训练实验、778 个检查点，全部记录 `pi05=True, discrete_state_input=False`，读取失败数为 0。这些检查点的状态 token 通道均被关闭。未训练的数据集、空实验目录、其他保存位置的模型不在此结论范围。

| 系列 | 已读取训练实验 | 检查点 | 全部关闭状态 token |
|---|---:|---:|---|
| cube_1103 | 10 | 20 | 是 |
| bowl_1103 | 10 | 20 | 是 |
| hanging_1103 | 8 | 24 | 是 |
| drawer_1103 | 8 | 25 | 是 |
| cola_1103 | 8 | 25 | 是 |
| cube_1105 | 1 | 2 | 是 |
| cube_1106 | 13 | 36 | 是 |
| bowl_1106 | 13 | 27 | 是 |
| hanging_1106 | 10 | 20 | 是 |
| piper_cube_1106 | 7 | 14 | 是 |

Pi0.5 在此实现中通过离散状态 token 接收本体状态，连续 state projection 只属于 Pi0 分支。因此这些配置未把机器人 state 数值用于策略预测。固定图像/噪声的反事实输出测试已在 hanging 和 cube 的部分模型上完成；其余模型此次核查的是保存配置，没有逐个重复推理实验。

这是多个任务共享的配置。该事实本身不能证明每个任务的性能问题都由此导致；启用状态输入需要单独训练并使用匹配的部署配置，不能仅对旧模型临时改开关。

完整记录：`outputs/state_input_audit_1110/checkpoints.json`、`summary.json`、`errors.json`。
