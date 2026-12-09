# e50r50_none 数据集

每个数据集使用对应已校正 r50e50 数据集的同一批 50 条 ego、50 条真机，episode 顺序、视频和所有非位姿数据列一致。ego 的位置和姿态来自原始未校正 eef_raw.json，动作重新取下一帧；真机 parquet 字节完全一致。

全部样本在所有活动臂上全帧有效，沿用原有健康样本选择；单一 train split、无 camera dropout。已重新计算全局和逐 episode 状态/动作统计，并通过实际 LeRobotDataset 加载。

| 数据集 | 真机 | ego | 帧数 |
|---|---:|---:|---:|
| cube_1103_e50r50_none | 50 | 50 | 30618 |
| bowl_1103_e50r50_none | 50 | 50 | 27104 |
| hanging_1103_e50r50_none | 50 | 50 | 36044 |
| drawer_1103_e50r50_none | 50 | 50 | 45210 |
| cola_1103_e50r50_none | 50 | 50 | 44347 |
| cube_1105_e50r50_none | 50 | 50 | 25625 |

服务器输出目录：`/mnt/data/xule/TATE/outputs/lerobot`
