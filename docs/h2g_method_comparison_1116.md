# 三种 Hand2Gripper 方法的姿态误差比较

日期：2026-11-16。cube、bowl、hanging 使用1106批次；cola、drawer使用1103批次。比较finger_center、humanego、qwen，完整录制与首次抓取—释放阶段，校正前及各方法独立SceneBridge校正后。

## 主要发现

在当前共享TCP变换的转换链中，校正前Finger-center的五任务平均姿态误差最低；经过各方法独立r50/rank6校正后，Finger-center与HumanEgo的平均误差非常接近。全部有效配对上，HumanEgo比Finger-center低约0.016°（完整）和0.053°（抓取—释放），实际幅度很小。

固定留出参考上，HumanEgo−Finger-center的完整录制差值为−0.006°，配对bootstrap区间[−0.034,+0.023]°，跨0；抓取—释放差值为−0.038°，区间[−0.077,−0.001]°，虽略低但效应很小，且未对多重比较或重抽校正集做校正，不能据此认定普遍更优。

Qwen原转换链误差更大，但左臂有明确的轴约定混杂因素。按代码定义补偿固定左臂轴符号后，五任务留出均值为完整7.598°、抓取—释放6.806°（校正后）。对照与Finger-center的抓取阶段差值区间为[−0.090,+0.558]°，不足以区分；完整阶段仍较高，其中drawer右臂差异较突出。不得把原始Qwen左臂大误差直接归因于手部重建或映射几何本身。

固定Finger-center位置对齐路径的附加评估中，各种宏平均姿态值与主指标相差均小于0.03°；本次方法间的大差异并非由位置DTW路径变化主导。

## 平均结果

每臂先平均有效配对，双臂任务先平均左右臂，再对五个任务等权平均；以下全部单位为度。主指标沿各方法自己的位置DTW路径计算SO(3)角误差。

### 全部有效配对

包含校正真机参考，共827个有效臂配对。

| 方法 | 完整录制：前→后 | 抓取—释放：前→后 |
|---|---:|---:|
| Finger-center | 28.296 → 6.510 | 23.692 → 6.642 |
| HumanEgo | 45.620 → 6.494 | 37.330 → 6.589 |
| Qwen | 78.885 → 8.997 | 65.964 → 8.487 |

### 固定留出真机参考

目标真机未参与模型拟合，共481个有效臂配对；有效ego全部参与源域拟合，因此是transductive。

| 方法 | 完整录制：前→后 | 抓取—释放：前→后 |
|---|---:|---:|
| Finger-center | 28.251 → 6.546 | 23.656 → 6.604 |
| HumanEgo | 45.748 → 6.540 | 37.542 → 6.566 |
| Qwen | 79.004 → 8.931 | 66.144 → 8.411 |

![姿态误差比较](../outputs/h2g_comparison_1116/orientation_comparison.png)

## 每臂结果

以下为全部有效配对，单元格为校正前→校正后，单位度。

### 完整录制

| 任务/臂 | N | Finger-center | HumanEgo | Qwen |
|---|---:|---:|---:|---:|
| cube_1106/right | 120 | 22.888 → 5.324 | 36.303 → 5.324 | 50.765 → 5.725 |
| bowl_1106/right | 120 | 21.259 → 5.919 | 39.463 → 5.946 | 64.856 → 6.043 |
| hanging_1106/right | 120 | 27.808 → 6.275 | 43.440 → 6.345 | 56.383 → 7.031 |
| cola_1103/left | 116 | 37.304 → 8.102 | 60.830 → 7.924 | 158.532 → 14.157 |
| cola_1103/right | 119 | 35.126 → 10.099 | 50.024 → 9.908 | 50.867 → 9.855 |
| drawer_1103/left | 112 | 35.482 → 6.389 | 57.667 → 6.355 | 160.699 → 14.504 |
| drawer_1103/right | 120 | 31.138 → 5.471 | 49.269 → 5.519 | 74.750 → 13.858 |

### 首次抓取—释放

| 任务/臂 | N | Finger-center | HumanEgo | Qwen |
|---|---:|---:|---:|---:|
| cube_1106/right | 120 | 16.512 → 4.572 | 20.441 → 4.497 | 17.524 → 5.134 |
| bowl_1106/right | 120 | 19.357 → 6.227 | 34.744 → 6.240 | 62.692 → 5.838 |
| hanging_1106/right | 120 | 25.422 → 6.714 | 35.771 → 6.756 | 38.939 → 7.305 |
| cola_1103/left | 116 | 20.970 → 8.911 | 43.986 → 8.687 | 168.848 → 14.666 |
| cola_1103/right | 119 | 29.010 → 9.354 | 31.430 → 9.270 | 28.654 → 8.989 |
| drawer_1103/left | 112 | 29.194 → 9.362 | 57.617 → 9.326 | 167.378 → 19.777 |
| drawer_1103/right | 120 | 35.167 → 3.766 | 58.355 → 3.621 | 56.450 → 4.887 |

## Qwen左臂轴约定对照

主结果保留仓库现有共享TCP变换。Qwen._jaw_axis_raw对左手额外取负，导致jaw与up同时翻转；而现有左臂T_tcp_in_hand基于finger_center约定。因而Qwen主结果混合了几何定义变化与该固定轴约定差异，不能直接将很大的左臂误差解释为三维关键点估计质量差。

另外做一个预先由代码确定、不使用GT选角度的控制：仅在Qwen左臂将原生TCP旋转右乘Rx(π)=diag(1,-1,-1)，位置、有效帧、夹爪信号均不变，再独立拟合同样的r50/rank6模型。此矩阵来自把左手jaw/up的符号翻转转换到现有TCP轴；它不是学习出的姿态偏置。这是诊断对照，未修改现有标定或数据集。

固定留出真机参考上的五任务均值：

| 方法 | 完整录制：前→后 | 抓取—释放：前→后 |
|---|---:|---:|
| Qwen | 79.004 → 8.931 | 66.144 → 8.411 |
| Qwen（左臂轴约定对照） | 60.083 → 7.598 | 41.905 → 6.806 |

## 固定位置路径的姿态对照

HumanEgo与Finger-center位置定义相同，代码已逐条确认二者校正前后的位置DTW路径完全相同。Qwen位置定义也变化，因此附加固定Finger-center路径的SO(3)误差，区分姿态改变与位置对应改变；没有用姿态重新搜索路径。下表使用留出真机参考。

| 方法 | 完整录制固定路径：前→后 | 抓取—释放固定路径：前→后 |
|---|---:|---:|
| Finger-center | 28.251 → 6.546 | 23.656 → 6.604 |
| HumanEgo | 45.748 → 6.540 | 37.542 → 6.566 |
| Qwen | 78.980 → 8.939 | 66.139 → 8.409 |
| Qwen（左臂轴约定对照） | 60.058 → 7.601 | 41.902 → 6.805 |

## 不确定性

按任务内配对场景做3000次bootstrap，双臂使用同一场景抽样，五个任务权重固定。这里仅量化固定校正集下评估场景的变动，不包含重抽50条校正数据或重新采集的变动；未作多重比较校正。

| 阶段 | 状态 | 方法 | 相对Finger-center的姿态差 ° [95%区间] |
|---|---|---|---|
| 完整 | 前 | HumanEgo | +17.497 [+17.162, +17.836] |
| 完整 | 前 | Qwen | +50.752 [+49.877, +51.797] |
| 完整 | 前 | Qwen（左臂轴约定对照） | +31.832 [+30.920, +32.908] |
| 完整 | 后 | HumanEgo | -0.006 [-0.034, +0.023] |
| 完整 | 后 | Qwen | +2.385 [+2.128, +2.689] |
| 完整 | 后 | Qwen（左臂轴约定对照） | +1.052 [+0.828, +1.330] |
| 抓取—释放 | 前 | HumanEgo | +13.886 [+13.449, +14.326] |
| 抓取—释放 | 前 | Qwen | +42.488 [+41.282, +44.012] |
| 抓取—释放 | 前 | Qwen（左臂轴约定对照） | +18.249 [+17.053, +19.798] |
| 抓取—释放 | 后 | HumanEgo | -0.038 [-0.077, -0.001] |
| 抓取—释放 | 后 | Qwen | +1.806 [+1.455, +2.225] |
| 抓取—释放 | 后 | Qwen（左臂轴约定对照） | +0.201 [-0.090, +0.558] |

## 统一实验口径与验证

- 同一份WiLoR关键点缓存、同一相机标定和TCP局部变换、同一速度限制（线速度0.6m/s、角速度0.8rad/s）；无需重新重建手部。速度限制用于原始TCP导出，SceneBridge校正后不重复施加，与原流程一致。
- 三种方法均使用已发布Finger-center夹爪状态，包括原有仅依赖自身ego信号的事件修复，固定抓取/释放边界；有效帧掩码必须逐帧一致，原有有效臂集合不变。
- 完整录制覆盖首帧至末帧，抓取—释放为首次闭合至随后首次张开；每段原生时间均匀采样200点，无窗口位置DTW，姿态为同一路径的SO(3)最小角平均，单位度。
- 各方法、各臂分别使用原50条真机重新拟合默认SceneBridge：rank6、outside_scale0.25、shrinkage0.3。没有把Finger-center的模型直接套给另外两种方法。全部有效ego参与源域，配对真机对应关系只用于评估。
- 原始规范化完整轨迹拟合范围不变；位置和姿态同时校正。各方法模型/预测在读取留出真机轨迹做评估前封存。
- Finger-center从缓存重导出样例与旧结果一致，所有Finger-center规范化输入/预测和逐条位置、姿态评估均与此前已发布结果复核；每次姿态误差还用独立双精度四元数公式复核。
- 三种映射的姿态定义不同。此实验比较当前代码转换链及其校正结果，不能直接解释为手部重建模型精度排名或策略闭环成功率。

```json
[
  {
    "task": "bowl",
    "batch": "1106",
    "status": "passed",
    "eligible_arms": 120,
    "checks": [
      {
        "side": "right",
        "finger_phase_max_difference": 1.8318679906315083e-15
      }
    ],
    "finger_metric_max_difference": 2.1316282072803006e-14,
    "independent_angle_max_difference": 2.842170943040401e-14,
    "rows": 1440,
    "source_preparation_sha256": "68f34e30e1fbcb6cd448fc994e8fe02bbf8946adc2e140e4668538a7f3622402"
  },
  {
    "task": "cube",
    "batch": "1106",
    "status": "passed",
    "eligible_arms": 120,
    "checks": [
      {
        "side": "right",
        "finger_phase_max_difference": 5.662137425588298e-15
      }
    ],
    "finger_metric_max_difference": 4.263256414560601e-14,
    "independent_angle_max_difference": 5.684341886080802e-14,
    "rows": 1440,
    "source_preparation_sha256": "142bbb2edf97ca67c16d8299c26afd645dd3799f07e09fc2ef6b7366e16bf9a6"
  },
  {
    "task": "hanging",
    "batch": "1106",
    "status": "passed",
    "eligible_arms": 120,
    "checks": [
      {
        "side": "right",
        "finger_phase_max_difference": 2.275957200481571e-15
      }
    ],
    "finger_metric_max_difference": 6.750155989720952e-14,
    "independent_angle_max_difference": 2.1316282072803006e-14,
    "rows": 1440,
    "source_preparation_sha256": "5f8b4a614b7f3c2aecfd93eb51222981d45b103ca698c9ca10b84bf16a080f15"
  },
  {
    "task": "cola",
    "batch": "1103",
    "status": "passed",
    "eligible_arms": 235,
    "checks": [
      {
        "side": "left",
        "finger_phase_max_difference": 0.0
      },
      {
        "side": "right",
        "finger_phase_max_difference": 0.0
      }
    ],
    "finger_metric_max_difference": 7.105427357601002e-15,
    "independent_angle_max_difference": 5.684341886080802e-14,
    "rows": 3284,
    "source_preparation_sha256": "307b3e6af19acebe9c172c47727c4a3a7aeaa28e1fb330779267ae8109f8fe96"
  },
  {
    "task": "drawer",
    "batch": "1103",
    "status": "passed",
    "eligible_arms": 232,
    "checks": [
      {
        "side": "left",
        "finger_phase_max_difference": 0.0
      },
      {
        "side": "right",
        "finger_phase_max_difference": 0.0
      }
    ],
    "finger_metric_max_difference": 5.329070518200751e-15,
    "independent_angle_max_difference": 5.684341886080802e-14,
    "rows": 3232,
    "source_preparation_sha256": "c6b809f0547d43af169a54d7ef9db8ed44090b8fe525c893ee6c468e194850f7"
  }
]
```

完整模型、压缩原生轨迹与输入指纹保存在服务器 /mnt/data/xule/TATE/outputs/h2g_comparison_1116/。本地同名outputs目录包含results.json、analysis.json、task_macro_averages.csv、per_arm_summary.csv、per_pair.csv。
