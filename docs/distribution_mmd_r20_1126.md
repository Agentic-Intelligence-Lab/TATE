# ARX / Piper 四任务的 20-reference 混合核联合 MMD

主分数为非负经验 MMD²（V-statistic），无量纲，越小表示在固定特征和核下两批样本越接近。以下表格乘以 1000 便于阅读；CSV 保留原值。不是 DTW、毫米误差、成功率，也不是 formal conditional MMD。

使用 cube、bowl、cola、drawer。ARX 为 cube/bowl_1106、cola/drawer_1103；Piper 为 cube TCP145、bowl_1118、cola_1112、drawer_1122。每个目标机器人、任务、臂恰好使用原随机顺序前 20 条真机拟合。ARX 复用已封存 r20 模型；Piper 新拟合，保持原任务旋转处理方式。

## 任务级场景 × 动作联合 MMD² × 1000

| 机器人 | 任务 | ego / 留出真机 | 原始 ego† | 仅条件均值 | 均值＋原始残差 | 完整 SceneBridge |
|---|---|---:|---:|---:|---:|---:|
| ARX | cube | 100 / 100 | 516.199 | 21.785 | 18.988 | 19.463 |
| ARX | bowl | 100 / 100 | 423.941 | 6.795 | 6.048 | 5.970 |
| ARX | cola | 96 / 96 | 539.305 | 48.203 | 36.323 | 32.965 |
| ARX | drawer | 92 / 92 | 603.414 | 25.350 | 26.770 | 23.523 |
| PIPER | cube | 120 / 80 | 928.283 | 72.637 | 62.713 | 65.702 |
| PIPER | bowl | 120 / 80 | 637.564 | 106.038 | 105.490 | 105.546 |
| PIPER | cola | 115 / 80 | 860.999 | 197.730 | 174.036 | 189.868 |
| PIPER | drawer | 105 / 79 | 920.615 | 270.947 | 235.005 | 248.294 |

† Piper 原始 ego 仍在源坐标系，因此其原始值仅是数值域差异的诊断，不能视为已统一坐标后的物理误差。ARX/Piper 的不同任务也不应按 MMD 绝对值排名。

## 分解与真机参考

完整 SceneBridge 的结果；动作 MMD 不包含场景核，位姿 MMD 还去掉耗时和夹爪块。场景 MMD 在四种变换模式下完全相同。

| 机器人 | 任务 | 动作 MMD²×1000 | 位姿 MMD²×1000 | 场景 MMD²×1000 | 等量每组 n | 等量联合 MMD²×1000 | Real–Real ×1000 |
|---|---|---:|---:|---:|---:|---:|---:|
| ARX | cube | 28.524 | 9.955 | 0.209 | 50 | 29.656 | 20.106 |
| ARX | bowl | 7.012 | 6.360 | 0.546 | 50 | 17.330 | 22.864 |
| ARX | cola | 47.705 | 44.448 | 1.633 | 48 | 43.281 | 22.349 |
| ARX | drawer | 35.704 | 9.332 | 2.244 | 46 | 34.606 | 22.016 |
| PIPER | cube | 77.728 | 17.466 | 11.927 | 40 | 80.507 | 26.921 |
| PIPER | bowl | 82.762 | 50.783 | 89.388 | 40 | 124.420 | 29.336 |
| PIPER | cola | 92.962 | 68.459 | 165.362 | 40 | 201.899 | 26.109 |
| PIPER | drawer | 99.909 | 45.790 | 235.376 | 39 | 260.777 | 27.089 |

Real–Real：从留出真机中抽取两个不重叠的等量集合；方法–Real 使用相同样本量。重复 200 次取均值，不把它当理论下界或接受阈值。具体子集范围见 CSV。

## 固定协议

- 每个 episode 一条样本；双臂任务取两臂健康 episode 的交集并拼接双臂特征，主表不是左右臂 MMD 的平均值。逐臂结果保存在各任务目录。
- 原有任务相位网格上取 21 点：位置尺度 50 mm；姿态使用旋转矩阵，Frobenius 距离除以 sqrt(2)，尺度 30°。前者是明确的物理尺度，后者为 SO(3) 角的小角度近似而不是欧拉角差。
- 耗时取首次 open、close、release 划分的四段原生时间间隔，使用 log(1+秒)/log(2)；夹爪取完整原生时间轴均匀 51 点的二值状态。位置、姿态、耗时、夹爪四块等权；保留 ego 原生时序，TATE 没有变换耗时/夹爪。
- 场景直接采用每任务原有 image-only 特征；标准化和中位距离带宽仅用 20 条拟合真机确定，所有方法共用。Piper 为目标物尺寸归一化图像特征，不是经过标定的跨相机三维场景坐标。
- 每个核是带宽 0.5、1、2 的 RBF 等权混合；联合核 k = k_scene × k_action。主分数为 mean(Kxx)+mean(Kyy)-2mean(Kxy)，包括对角项，因此有有限样本偏差。
- ARX 使用留出真机对应的 ego；Piper 没有逐条对应，用全部健康 ego 和独立的留出真机集合，不使用最近邻真机重复充当样本。全体 ego 参与源域拟合，属于转导设置。
- 500 次 bootstrap：ARX 按场景配对同时重采样；Piper 两域独立重采样。区间仅是固定模型下的描述性百分位区间，不涵盖重新选择 20 条拟合示范的随机性，不报告两样本独立性假设下的 p 值。
- Piper 两域场景分布不一致，联合 MMD 同时受场景覆盖和动作分布影响；不能将其单独解释成纯条件变换误差。场景 MMD 和动作 MMD 必须一起看。
- 双臂位姿使用各臂原有阶段定义；原生耗时和统一录制时间上的夹爪特征保留部分协同信息，但这不是碰撞检测或完整同步执行检验。
- 每组额外保存 200 次场景–动作打乱诊断和带宽 ×0.5/×2 敏感性。打乱是否变差由数据决定，不据此选择指标或更改参数。

## 复现

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /mnt/data/envs/lifego/bin/python scripts/evaluate_distribution_mmd.py \
  --repo /mnt/data/xule/TATE --output outputs/distribution_mmd_r20_1126 --workers 2
```

代码：evaluation/distribution.py、scripts/evaluate_distribution_mmd.py；测试：tests/test_distribution_mmd.py。
结果：task_summary.csv、summary.csv；每组保存 cohort.json、固定特征 NPZ、diagnostics.json；Piper 每臂另保存新 r20 模型、拟合输入和预测。原数据与原变换产物未覆盖。

参考：[Gretton et al., A Kernel Two-Sample Test](https://www.jmlr.org/papers/v13/gretton12a.html)。

## 独立复算与结果解读


独立 dot-product 距离实现复算全部 256 行，与主实现 scipy cdist 的最大绝对差为 4.84e-14。已校验 16 个任务级/逐臂组的输入指纹、20 条拟合集及留出集不相交。6 项单元测试覆盖不等样本量、独立排列不变性、均值坍缩、错误场景对应、配对 bootstrap 及原生时间保留。

当前预先固定主带宽下，完整 SceneBridge 的联合 MMD 点估计在八组中均低于仅均值；ARX bowl、cola、drawer 三组为三种变换模式中最低。均值＋原始残差在 ARX cube 和四个 Piper 任务上的主分数更低。不能据此声称完整方法处处最优。

两个 bowl 任务中完整方法与仅均值的差值 bootstrap 区间跨过零；ARX cube 的完整方法与原始残差版本差异也不明确。这里只报告固定模型下的描述性区间，不将其当成多随机种子或多重比较校正后的显著性结论。

主指标同时包含未被变换的原生耗时/夹爪，以及两域场景分布差异。Piper cola/drawer 的场景 MMD 较大，打乱场景–动作关系后联合分数的变化也较小，说明当前联合分数不能单独证明这两项任务的条件动作对应正确。

## 预先定义的位姿分布分解：MMD² × 1000

此表只保留相位位姿特征，不含场景、耗时和夹爪。它与主表回答不同问题，不能在看过结果后替代主指标。

| 机器人 | 任务 | 仅条件均值 | 均值＋原始残差 | 完整 SceneBridge |
|---|---|---:|---:|---:|
| ARX | cube | 17.655 | 10.239 | 9.955 |
| ARX | bowl | 9.120 | 6.473 | 6.360 |
| ARX | cola | 116.961 | 54.515 | 44.448 |
| ARX | drawer | 21.300 | 24.286 | 9.332 |
| PIPER | cube | 28.674 | 15.730 | 17.466 |
| PIPER | bowl | 51.774 | 51.994 | 50.783 |
| PIPER | cola | 87.320 | 80.020 | 68.459 |
| PIPER | drawer | 94.764 | 35.934 | 45.790 |

位姿分布分解中，完整 SceneBridge 在四个 ARX 任务以及 Piper bowl/cola 上最低；Piper cube/drawer 仍为均值＋原始残差最低。Piper cola 的动作 MMD 也以完整方法最低，但联合指标排序相反，进一步说明场景覆盖差异会影响联合分数。

全部三个变换模式都进行了整体带宽 ×0.5、×1、×2 的敏感性检查。七个任务的最低分方法不变；Piper bowl 在 ×2 时由原始残差版本变为仅均值，三者差异很小。完整结果见 bandwidth_sensitivity.csv。

![联合 MMD 比较](/Users/lexu/Research/Ego/TATE/outputs/distribution_mmd_r20_1126/joint_mmd_comparison.png)

独立验证与绘图：

```bash
/mnt/data/envs/lifego/bin/python -m unittest discover -s tests -p test_distribution_mmd.py -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /mnt/data/envs/lifego/bin/python scripts/validate_distribution_mmd.py \
  --output outputs/distribution_mmd_r20_1126
```

服务器完整产物目录：`/mnt/data/xule/TATE/outputs/distribution_mmd_r20_1126`。本地镜像包含报告、CSV、图表和验证记录；拟合与特征 NPZ、新 Piper r20 模型保存在服务器。
