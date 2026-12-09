# cube_1103 与 bowl_1103 全部 head_only 数据集

范围：两个任务各七种校正数据配方，以及 e50r50_none 对照。每个源数据集追加 `_head_only`。

所有帧（真机与 ego）均为 `policy.image_mask=[true,false,false]`，顺序为 head/left/right。通过 LeRobot 视频加载及 ArxEefInputs 模型输入转换验证：头部图像非零，左右腕部图像张量全零，腕部模型 mask 为 false。

数据集保留三路视频以兼容既有加载器；可用时使用硬链接。样本、状态/动作、相机 mask 以外的数据列、任务文本、划分和归一化统计均与各自源数据集一致。

| 数据集 | 真机 | ego | 帧数 |
|---|---:|---:|---:|
| bowl_1103_e50r50_none_head_only | 50 | 50 | 27104 |
| bowl_1103_r0e100_head_only | 0 | 100 | 27149 |
| bowl_1103_r100e0_head_only | 100 | 0 | 26443 |
| bowl_1103_r20e80_head_only | 20 | 80 | 26880 |
| bowl_1103_r40e60_head_only | 40 | 60 | 27282 |
| bowl_1103_r50e50_head_only | 50 | 50 | 27104 |
| bowl_1103_r60e40_head_only | 60 | 40 | 27015 |
| bowl_1103_r80e20_head_only | 80 | 20 | 26520 |
| cube_1103_e50r50_none_head_only | 50 | 50 | 30618 |
| cube_1103_r0e100_head_only | 0 | 100 | 31221 |
| cube_1103_r100e0_head_only | 100 | 0 | 30553 |
| cube_1103_r20e80_head_only | 20 | 80 | 30757 |
| cube_1103_r40e60_head_only | 40 | 60 | 30677 |
| cube_1103_r50e50_head_only | 50 | 50 | 30618 |
| cube_1103_r60e40_head_only | 60 | 40 | 30932 |
| cube_1103_r80e20_head_only | 80 | 20 | 30616 |

生成位置与各自源数据集同级，本次为 `/mnt/data/xule/TATE/outputs/lerobot/local/`。

每个数据集含 `head_only_validation.json` 与 `head_only_loader_validation.json`；汇总检查记录保存在 `outputs/head_only_1103/`。
