# 五个任务 e80r20_none 数据集

服务器目录：`/mnt/data/xule/TATE/outputs/lerobot/local`。

每个数据集 80 条未校正 ego + 20 条真机，与对应已校正 e80r20 数据集保持完全相同的样本和顺序。ego 位置和姿态恢复自原始 eef_raw.json，action 使用下一帧；真机 parquet 字节一致。

仅采用全帧有效、无事件修复的健康样本；单一 train split，无相机 dropout。ego 仅头部输入，真机三路输入。全局及逐 episode 状态/动作统计已重算，实际 LeRobot 加载通过。

| 数据集 | ego | 真机 | 帧数 |
|---|---:|---:|---:|
| cube_1106_e80r20_none | 80 | 20 | 33555 |
| bowl_1106_e80r20_none | 80 | 20 | 30180 |
| hanging_1106_e80r20_none | 80 | 20 | 30241 |
| drawer_1103_e80r20_none | 80 | 20 | 44622 |
| cola_1103_e80r20_none | 80 | 20 | 42115 |
