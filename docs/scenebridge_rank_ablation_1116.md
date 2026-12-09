# SceneBridge rank 消融：仅首次抓取—释放阶段

日期：2026-11-16。cube/bowl/hanging 使用1106，cola/drawer 使用1103；固定原50条真机、全部有效ego、原始场景特征、事件和原生插值方法。这里只改变位置和姿态共同使用的rank，其余参数outside_scale=0.25、shrinkage=0.3不变。

所有rank仍拟合完整规范化轨迹，评估范围只取本臂首次闭合至随后首次张开；没有改变模型拟合范围。轨迹阶段按原生时间重采样200点，沿位置DTW路径评估位置及SO(3)姿态角。

## 主要发现

本次固定数据与划分下，rank=6并非最优。保留残差的测试配置中，rank=1的五任务平均位置和姿态误差均最低；较高rank整体更差。但任务间并不单调一致，不能把这个结论推广为每臂都应降低rank。

rank=1相对rank=6的位置误差降低2.50%（14.168→13.814 mm），姿态降低10.91%（6.604→5.884°）。配对bootstrap的差值95%区间分别为[-0.554,-0.159] mm、[-0.889,-0.546]°。rank=2/4相对6的位置差值区间包含0，本次证据不足以区分其位置误差。

额外的“仅场景条件均值”基线，在全部7个臂的两项指标上都低于所有测试rank；五任务平均为11.997 mm、5.563°，相对rank=6分别降低15.32%、15.76%。它依赖该条ego的初始场景特征，但不保留该条ego的轨迹残差，不应称为原实现的rank=0。

重要例外：cola右臂rank=1位置误差为24.614 mm，高于rank=6的18.043 mm；所测非零rank中，位置最低在rank=32（17.410 mm），姿态最低在rank=2（8.899°）。

这些结果提示：在当前指标和任务分布下，保留更多残差可能保留了无法与配对真机对应的运动变化或重建噪声；仅凭本消融不能判定具体噪声来源。均值基线会舍弃个体示范差异，DTW更低不代表策略训练效果或闭环成功率必然更高。

## 固定留出真机参考：主要比较

每臂先等权平均有效配对，双臂任务先平均左右臂，最后五个任务等权平均。名义每任务70个留出场景，健康排除后共481个臂配对。全部有效ego参与源域拟合，因此是transductive评估。

| 方法 | 位置 mm | 姿态 ° | 相对rank6位置变化 mm [95%区间] | 相对rank6姿态变化 ° [95%区间] |
|---|---:|---:|---|---|
| 未校正 | 127.241 | 23.656 | +113.073 [+111.936, +114.166] | +17.052 [+16.667, +17.442] |
| 仅条件均值 | 11.997 | 5.563 | -2.171 [-2.566, -1.825] | -1.041 [-1.266, -0.811] |
| rank=1 | 13.814 | 5.884 | -0.354 [-0.554, -0.159] | -0.721 [-0.889, -0.546] |
| rank=2 | 14.036 | 6.255 | -0.132 [-0.297, +0.028] | -0.349 [-0.464, -0.228] |
| rank=4 | 14.190 | 6.496 | +0.022 [-0.075, +0.114] | -0.108 [-0.164, -0.053] |
| rank=6 | 14.168 | 6.604 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| rank=8 | 14.449 | 6.688 | +0.280 [+0.160, +0.401] | +0.084 [+0.047, +0.123] |
| rank=12 | 14.629 | 6.777 | +0.461 [+0.270, +0.645] | +0.172 [+0.123, +0.225] |
| rank=16 | 14.779 | 6.871 | +0.611 [+0.393, +0.830] | +0.266 [+0.205, +0.332] |
| rank=32 | 15.148 | 6.989 | +0.980 [+0.723, +1.249] | +0.385 [+0.311, +0.460] |
| rank=47 | 15.336 | 7.041 | +1.168 [+0.908, +1.437] | +0.437 [+0.359, +0.516] |

![rank曲线](../outputs/scenebridge_rank_ablation_1116/rank_vs_error.png)

区间为3000次配对场景bootstrap的百分位区间：每个任务内对场景ID抽样，双臂使用同一抽样ID，五个任务固定不抽样。区间反映这份固定校正集下评估场景的变动，不包含重新抽50条校正数据或重新采集的变动；未做多重比较校正。

## 各臂差异

下图为相对现有rank6的误差差值，负值表示更低。

![各臂差异](../outputs/scenebridge_rank_ablation_1116/per_arm_rank_differences.png)

| 任务/臂 | rank6位置 mm | 最低位置误差的方法 | 其位置 mm | rank6姿态 ° | 最低姿态误差的方法 | 其姿态 ° |
|---|---:|---|---:|---:|---|---:|
| cube/right | 12.231 | 仅条件均值 | 11.179 | 4.677 | 仅条件均值 | 4.027 |
| bowl/right | 12.699 | 仅条件均值 | 10.979 | 6.311 | 仅条件均值 | 4.712 |
| hanging/right | 12.067 | 仅条件均值 | 10.662 | 6.657 | 仅条件均值 | 5.615 |
| cola/left | 19.845 | 仅条件均值 | 15.958 | 8.458 | 仅条件均值 | 7.763 |
| cola/right | 18.043 | 仅条件均值 | 14.092 | 9.281 | 仅条件均值 | 8.647 |
| drawer/left | 19.155 | 仅条件均值 | 17.079 | 9.016 | 仅条件均值 | 7.398 |
| drawer/right | 10.646 | 仅条件均值 | 7.202 | 3.999 | 仅条件均值 | 3.120 |

这里的最低值是同一留出集上的事后描述，不是经独立验证的最优rank。位置与姿态的最低值可能来自不同方法，不能拼接成一条已验证模型。

## 全部有效配对：辅助结果

包含拟合真机参考；所有rank使用同一827个有效臂配对，没有按消融误差再筛选。

| 方法 | 位置 mm | 姿态 ° |
|---|---:|---:|
| 未校正 | 127.190 | 23.692 |
| 仅条件均值 | 11.905 | 5.529 |
| rank=1 | 13.854 | 5.867 |
| rank=2 | 14.007 | 6.251 |
| rank=4 | 14.115 | 6.516 |
| rank=6 | 14.125 | 6.642 |
| rank=8 | 14.344 | 6.749 |
| rank=12 | 14.525 | 6.850 |
| rank=16 | 14.702 | 6.942 |
| rank=32 | 15.058 | 7.082 |
| rank=47 | 15.234 | 7.130 |

## 方法与复核

- 比较rank=1/2/4/6/8/12/16/32/47；50条真机、3个条件回归系数下代码上限为min(rank,Nego−3,Nreal−3)=47。位置/姿态的残差子空间分别拟合，rank不是笛卡尔维数。
- “仅条件均值”使用同一条件回归预测，但完全不保留ego残差；它是额外基线，未把rank=0直接传给原实现。
- 双域均值回归的ridge仍使用原有域内LOO选取，与原方法一致；不是针对每个rank使用配对GT调参。
- 每个臂的全部rank模型与相位预测在加载留出真机轨迹用于评估前完成并封存。既有模型、校正数据集和机器人配置没有替换。
- rank6重新拟合的相位预测与既有保存结果一致；raw和rank6的每条抓取—释放位置/姿态误差均与上一轮评估逐条核对。每次DTW的位置成本与独立四元数旋转角也复算通过。
- 同时改变位置和姿态的rank，且姿态沿位置DTW路径评估；因此本实验不是位置rank与姿态rank的独立因果消融。
- 本研究沿用已查看过的固定留出集，属于探索性比较。若据此选择rank，需另留独立数据验证，不能将最低值当作无偏最终测试结果。

```json
[
  {
    "task": "cube",
    "batch": "1106",
    "side": "right",
    "status": "passed",
    "n": 120,
    "heldout_n": 70,
    "rank6_phase_max_difference": 7.216449660063518e-15,
    "raw_rank6_metric_max_difference": 2.930988785010413e-14,
    "metric_recompute_pos_max_difference": 1.7053025658242404e-13,
    "metric_recompute_rot_max_difference": 5.329070518200751e-15,
    "detail_rows": 1320
  },
  {
    "task": "bowl",
    "batch": "1106",
    "side": "right",
    "status": "passed",
    "n": 120,
    "heldout_n": 70,
    "rank6_phase_max_difference": 1.7208456881689926e-15,
    "raw_rank6_metric_max_difference": 5.062616992290714e-14,
    "metric_recompute_pos_max_difference": 1.4210854715202004e-13,
    "metric_recompute_rot_max_difference": 7.105427357601002e-15,
    "detail_rows": 1320
  },
  {
    "task": "hanging",
    "batch": "1106",
    "side": "right",
    "status": "passed",
    "n": 120,
    "heldout_n": 70,
    "rank6_phase_max_difference": 2.1094237467877974e-15,
    "raw_rank6_metric_max_difference": 3.907985046680551e-14,
    "metric_recompute_pos_max_difference": 1.4210854715202004e-13,
    "metric_recompute_rot_max_difference": 7.105427357601002e-15,
    "detail_rows": 1320
  },
  {
    "task": "cola",
    "batch": "1103",
    "side": "left",
    "status": "passed",
    "n": 116,
    "heldout_n": 67,
    "rank6_phase_max_difference": 0.0,
    "raw_rank6_metric_max_difference": 3.552713678800501e-15,
    "metric_recompute_pos_max_difference": 1.7053025658242404e-13,
    "metric_recompute_rot_max_difference": 7.105427357601002e-15,
    "detail_rows": 1276
  },
  {
    "task": "drawer",
    "batch": "1103",
    "side": "left",
    "status": "passed",
    "n": 112,
    "heldout_n": 65,
    "rank6_phase_max_difference": 0.0,
    "raw_rank6_metric_max_difference": 5.329070518200751e-15,
    "metric_recompute_pos_max_difference": 1.7053025658242404e-13,
    "metric_recompute_rot_max_difference": 7.105427357601002e-15,
    "detail_rows": 1232
  },
  {
    "task": "cola",
    "batch": "1103",
    "side": "right",
    "status": "passed",
    "n": 119,
    "heldout_n": 69,
    "rank6_phase_max_difference": 0.0,
    "raw_rank6_metric_max_difference": 7.105427357601002e-15,
    "metric_recompute_pos_max_difference": 1.4210854715202004e-13,
    "metric_recompute_rot_max_difference": 1.4210854715202004e-14,
    "detail_rows": 1309
  },
  {
    "task": "drawer",
    "batch": "1103",
    "side": "right",
    "status": "passed",
    "n": 120,
    "heldout_n": 70,
    "rank6_phase_max_difference": 0.0,
    "raw_rank6_metric_max_difference": 3.552713678800501e-15,
    "metric_recompute_pos_max_difference": 1.2789769243681803e-13,
    "metric_recompute_rot_max_difference": 7.105427357601002e-15,
    "detail_rows": 1320
  }
]
```

服务器完整模型/预测：`/mnt/data/xule/TATE/outputs/scenebridge_rank_ablation_1116/`。本地精确汇总、配对区间与逐臂数值：同名outputs目录的analysis.json、macro_summary.csv、per_arm_summary.csv、per_pair.csv。
