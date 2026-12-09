# Piper 两域显式归一化后的 MMD 复算

对 ego 与真机逐条从各自初始图像关键点重建 s=[(u_obj-u_target)/w_target, (v_obj-v_target)/h_target]。同时校验拟合输入和评估输入。20 条真机拟合集、留出集、动作特征、核带宽均沿用前次设置；重新拟合所有 Piper r20 模型并复算。

审计发现：上一轮 Piper 两侧均已采用这一归一化方式，并不存在 ego 固定分母 100、真机目标框归一化的混用。所有重建场景特征与缓存完全一致。ARX 的场景规则与 Piper 不同，之前的说明容易引起混淆。

| 任务 | ego / 留出真机 | 仅条件均值 | 完整 SceneBridge | 未变换 ego |
|---|---:|---:|---:|---:|
| cube | 120 / 80 | 72.637 | 65.702 | 928.283 |
| bowl | 120 / 80 | 106.038 | 105.546 | 637.564 |
| cola | 115 / 80 | 197.730 | 189.868 | 860.999 |
| drawer | 105 / 79 | 270.947 | 248.294 | 920.615 |

主表为经验联合 MMD² × 1000，无量纲、越低越好；与上一轮相同条目的最大差为 0。双臂任务按完整双臂 episode 联合计算。

未变换 ego 的动作仍在源坐标系，因此该列反映源域到 Piper 的数值分布差异，不能解释为统一坐标后的物理误差。两侧 s 都已归一化，但真实场景覆盖和相机视角仍可能不同；联合 MMD 不是纯条件动作误差。

全部健康 ego 参与源域拟合，属于转导评估；未参与拟合的是测试真机。仅一次固定 20 条抽样，不是多种子平均。

代码：scripts/recompute_piper_mmd_normalized.py；显式场景公式：evaluation/scene_features.py；回归测试：tests/test_scene_normalization.py。
scene_audit.csv 逐条记录关键点、目标宽高、重建 s、原缓存 s 和固定分母 100 的差异；inputs_*/rebuilt_scenes.npz 保存两侧重建结果。

复现：
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  /mnt/data/envs/lifego/bin/python scripts/recompute_piper_mmd_normalized.py
```

服务器结果目录：`/mnt/data/xule/TATE/outputs/piper_mmd_both_normalized_r20_1126`。本地镜像保留报告、CSV 和验证记录；模型及 NPZ 保存在服务器。
