# Cube / Bowl 1103 cotrain 数据集

已生成并验证 14 个数据集，服务器：`root@8.160.160.64:1014`。输出根目录：`/mnt/data/xule/TATE/outputs/lerobot/`。

| 数据集 | 真机 | Ego | 训练帧数 |
|---|---:|---:|---:|
| cube_1103_r100e0 | 100 | 0 | 30553 |
| cube_1103_r80e20 | 80 | 20 | 30616 |
| cube_1103_r60e40 | 60 | 40 | 30932 |
| cube_1103_r50e50 | 50 | 50 | 30618 |
| cube_1103_r40e60 | 40 | 60 | 30677 |
| cube_1103_r20e80 | 20 | 80 | 30757 |
| cube_1103_r0e100 | 0 | 100 | 31221 |
| bowl_1103_r100e0 | 100 | 0 | 26443 |
| bowl_1103_r80e20 | 80 | 20 | 26520 |
| bowl_1103_r60e40 | 60 | 40 | 27015 |
| bowl_1103_r50e50 | 50 | 50 | 27104 |
| bowl_1103_r40e60 | 40 | 60 | 27282 |
| bowl_1103_r20e80 | 20 | 80 | 26880 |
| bowl_1103_r0e100 | 0 | 100 | 27149 |

每个数据集均为 100 个完整 episode，单一 `train: 0:100` split，no camera dropout。每个目录有 100 个 parquet 和 300 个源视频硬链接（文件系统不支持硬链接时复制）。

- Ego：上一轮 r50 SceneBridge 的位置和姿态联合校正版本，直接保留 EEF，不做 IK/FK 回转。
- 只选择原始检测完整且 open–close–open 事件正常的 ego，不选择任何事件修复样本。Cube 健康池 106 条，排除 episode 43、57、75、85、87、89、91、95、103、105、107、115、125、151；bowl 健康池 120 条。两任务真机健康池均为 120 条。
- 各域沿此前 seed=1103 的 pair 排列筛选，取前 N 条，确保各配方的同域样本嵌套。详见本地 `outputs/cotrain_1103/{cube,bowl}_selection.json`。
- 16 维 state/action：左右臂分别 xyz + xyzw + binary gripper；仅右臂有效，左臂 canonical identity 且 loss mask 为 false。Action 是下一源帧 state，每条源轨迹最后一帧仅作为终点 action target。
- Ego image mask 为 [1,0,0]，真机为 [1,1,1]。原始视频保持不变。
- 真机由实测关节做 FK，cube 夹爪阈值 > -2.6，bowl > -1.65。Ego 夹爪保留未经事件修复的原始 grasp_state。
- 原数据任务文本是“.”，已使用仓库对应任务的描述：cube “pick the cube and stack it on the blue plate”；bowl “pick the yellow bowl and stack it on the pink bowl”。

验证全部通过：配方/样本数量、无漏检/修复样本、r50 模型和 EEF SHA256、导出位置姿态与源数据一致、下一帧 action、单位且符号连续四元数、domain/arm/image masks、帧索引、全局及逐 episode 统计、全部视频来源一致。训练环境的 LeRobotDataset 已实际读取所有 14 个数据集，图像与 3-step action horizon/padding 正常。

每个数据集有 `dataset_manifest.json`、`cotrain_provenance.json`、`validation.json`。服务器汇总和完整抽样记录：`/mnt/data/xule/TATE/outputs/cotrain_1103/`。

实现入口：`training/build_1103_cotrain_recipes.py`；独立验证：`scripts/verify_1103_cotrain_recipes.py`；实际训练加载检查：`scripts/smoke_1103_cotrain_loader.py`。构建器复用原 `build_arx_cotrain_datasets.DatasetWriter`，已存在的目标会拒绝覆盖。
