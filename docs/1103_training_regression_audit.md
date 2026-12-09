# 1103 数据与旧 random 实验的训练退化排查

核查日期：2026-11-05。数据服务器当前端口为 1021。本次读取既有数据、checkpoint 元数据和 normalization 文件，并重放训练数据变换，没有修改训练数据或启动策略训练。

## 已确认：旧模型输入了左腕相机

用户给出的旧训练数据对应以下已保存运行：

| 旧数据集 | 训练运行 / checkpoint | 全部训练帧 | 相机掩码 |
|---|---|---:|---|
| arx_eef_redcube_random_main_r70_nodropout_train | 1012/arx_eef/cube_random_r70/1629 | 26,106 | 全部 `[1,1,1]` |
| arx_eef_bowl_random_main_r70_nodropout_train | 1012/arx_eef/bowl_random_r70/1275 | 20,432 | 全部 `[1,1,1]` |

掩码顺序为 head / left wrist / right wrist。旧 checkpoint 的 `mask_wrist_images=None`；每条样本有动态 `policy.image_mask`，此动态掩码决定图像是否启用。

实际用旧数据、对应 normalization 和同配置 OpenPI 训练变换处理首帧、中间帧和末帧，三次抽查均得到：

```text
base_0_rgb:        true
left_wrist_0_rgb:  true
right_wrist_0_rgb: true
```

左腕图像是非零的 `224×224×3` 图像。左右臂的动作 loss mask 是 `[0]*8+[1]*8`，这与相机掩码独立：左臂不参与动作 loss，并不代表左腕图像关闭。新 1103 真机数据也是三路图像启用，因此这里没有“以前关闭、现在打开”的开关变化。

复核时使用 PyAV 解码，并保持 OpenPI 的 repack、图像变换、normalization、tokenization 和 action padding；没有加载模型权重执行预测。当前独立 shell 的默认 TorchCodec 解码缺少 FFmpeg 共享库，所以不把本次解码环境解释为旧运行的原始 shell 环境。

证据：`outputs/audit_1103_regression/old_r70_camera_inputs.json`。

## r100 生成链路与资产核查

新旧 cube/bowl r100 共 400 个输出 episodes 检查结果：

- 新旧均为实测关节 FK → 16D xyz+xyzw+binary gripper；源帧 t 的状态对应下一帧状态 action，未给真机应用 SceneBridge。
- 全部数据逐条验证 action 与下一帧 state、域标记、图像掩码、右臂动作掩码，以及夹爪与原始关节阈值对应。cube 阈值 -2.6，bowl -1.65。
- 每组抽查 6 个完整 episodes 重新计算 FK，状态和 action 与导出标签最大元素误差均为 0。
- 全部视频验证与对应源视频相同（同文件或 SHA-256 一致）；每组抽查 3 个 episodes 的三相机视频，均为 30 FPS。原 parquet 的时间步长也约为 1/30 s。
- 每个 checkpoint 内保存的 normalization 文件与其训练资产文件 SHA-256 完全相同。重新计算数据统计后，state 的均值/标准差最大差异小于 8e-7；50 步 action 窗口对应统计最大差异约 3.4e-5，未发现旧资产混用。
- 新旧 r100 均实际抽查了 50 步 LeRobot action 窗口。此前 1103 验收仅检查 3 步窗口，这次补查了训练使用的 50 步。

这是数据与产物一致性检查，不能证明源采集视频与关节在物理时刻上完全同步，也不能替代闭环成功率评估。

证据：`outputs/audit_1103_regression/server_findings.json`。全量逐帧位姿突跳检查还覆盖了 hanging/drawer/cola 的 r100；在所查有效臂中，没有发现超过 50 mm/帧或 30°/帧的突跳。该阈值只是异常筛查标准，并不表示低于阈值就必然适合训练。

## 已确认的实际差异

### 1. 演示更快、单条轨迹更短

以下使用用户指定的旧 r70 对比新 r100。两边采样频率均为 30 Hz。

| 指标 | cube 旧 r70 | cube 新 r100 | bowl 旧 r70 | bowl 新 r100 |
|---|---:|---:|---:|---:|
| 每条源轨迹平均帧数（含终点） | 373.94 | 306.53 | 292.89 | 265.43 |
| 相邻 TCP 位置增量 P90，mm/帧 | 7.93 | 12.01 | 8.93 | 14.05 |
| 相邻 TCP 位置增量 P99，mm/帧 | 12.05 | 18.07 | 16.06 | 21.08 |
| 实际训练 optimizer steps | 1,630 | 1,908 | 1,276 | 1,652 |

位置增量 P90 分别增加约 51% / 57%。这是采集轨迹的变化，可能影响固定执行频率、执行 chunk 长度下的闭环跟随，尤其需要结合“是否过冲、是否来不及闭合”等失败表现确认。尚未验证因果关系。

新旧保存配置的模型、batch size 32、seed 42、50 步 horizon、基础权重路径、学习率峰值 5e-5、全量训练和 state dropout=0 均一致。新旧 r100 都是约两次数据遍历，新 r100 总步数比旧 r100 少；但相对于用户指定旧 r70，新 r100 的总步数反而更多。因此不能用“新模型训练步数少于旧 r70”解释退化。

### 2. 初始场景分布明显改变

按已有审计的 `(物体中心 - 目标中心)/100 pixels` 特征比较旧全部 ego 与新健康 ego 池：

| 任务 | 旧横向范围 | 新横向范围 | 旧纵向范围 | 新纵向范围 |
|---|---|---|---|---|
| cube | 0.642～1.364 | 0.968～1.694 | -0.647～0.530 | -0.110～0.254 |
| bowl | 0.748～2.469 | 0.876～1.849 | -0.615～1.108 | -0.491～0.083 |

新批次位置覆盖更窄并有偏移。这是图像相对位置统计，不能直接换算为世界坐标的覆盖范围，也不能区分摆放变化与相机视角变化；需要与实际部署的初始位置分布对照。这里不是直接对旧 r70 已选真机集合的世界位置做比较。

### 3. 相机取景和左臂停放姿态改变

抽查的新数据左腕视频拍向显示器/键盘，旧视频主要是桌面；头部画面的机械臂可见范围也不同。原始真机关节数据印证了停放姿态变化：cube 左 joint1 的平均值约 0.035→1.488 rad，bowl 约 0.013→1.497 rad。

用户已确认左腕视角变化是预期的。相机输入开关相同，但输入内容改变；这本身不能判定为生成错误，也不能直接认定为退化根因。只有当前部署与训练视野/停放姿态不一致时，才构成明确的分布不匹配。

对照图：`cube_old_cameras.jpg` / `cube_new_cameras.jpg`、`bowl_old_cameras.jpg` / `bowl_new_cameras.jpg`，均在审计输出目录。每张取一个源 episode 的首帧，不代表全数据的所有视角。

### 4. 任务文本改变

- cube：旧 `pick the red cube and place it on the blue plate` → 新 `pick the cube and stack it on the blue plate`。
- bowl：旧 `Stack the yellow bowl on top of the pink bowl.` → 新 `pick the yellow bowl and stack it on the pink bowl`。

保存配置都启用了 `prompt_from_task=True`，训练使用各自数据集任务文本。需要核实部署请求是否发送了新任务对应文本；目前未读取到此次实际部署请求。配置中的默认 `fold the paper boxes.` 在任务文本正常存在时不会代替数据集任务。

### 5. 仅影响 ego/混合配方的变化

- 校正真机预算由旧 20 条变为 50 条；源域由旧 100 条变为新 120 条（双臂按有效臂集合拟合）。核心 SceneBridge 和 scene_transport 的保存代码哈希一致，默认超参数一致。
- 旧训练 ego 子集按 3×3 场景分层抽取；新按 seed=1103 随机排列，筛选完整健康样本后取前缀。小 ego 子集的场景覆盖控制发生变化。
- 旧导出姿态使用相位域 SLERP；新 1103 导出使用 native-time RotationSpline。位置仍为相位 CubicSpline。已在相同 r50 预测节点、相同原始时间轴上，对每任务实际训练选用的 100 条 ego 做全帧比较：cube 姿态差均值 0.192°、P95 0.761°、最大 4.423°；bowl 均值 0.206°、P95 0.853°、最大 3.544°。这是确实存在的标签处理差异，但大部分帧变化较小，而且完全不影响 r100e0。证据见 `rotation_interpolation_difference.json`。
- 旧允许有缺失的 ego 拆为连续片段，新要求完整无漏检并排除事件修复样本。旧 cube E100 的 100 条源演示因此可变成 101 个输出 episodes，新每组恰好 100 个完整 episodes。
- 新双臂任务各臂独立拟合，drawer/cola 的四事件协议与单臂任务三事件协议不同；无法仅凭单臂旧模型成功就推断双臂校正足够。

这些变化可能影响混合模型，但不能单独解释 r100e0 退化，因为真机标签没有经过 ego 校正。

### 6. 路径与 metadata 差异

新数据最初直接输出到 `outputs/lerobot/{name}`，旧习惯为 `.../lerobot/local/{name}`。代码中复现了错误套用 `local/` repo ID 会解析错路径的风险。但当前服务器新数据已在 `outputs/lerobot/local/`，保存的训练 repo ID 对应正确，因此没有证据表明实际运行命中了该问题。

新导出填充逐 episode state/action stats、修正 total_videos；旧主实验有的逐 episode stats 为空。当前 OpenPI 使用独立 normalization 资产；已重算核查这些资产，因此未发现这个 metadata 差异造成归一化错误。

## 当前判断与优先验证

当前没有定位到能同时解释纯真机 r100 与混合配方退化的统一标签生成错误。已核实“左腕图像以前也输入”、FK/下一帧动作/掩码与 normalization 一致；仍应优先核查演示运动速度、部署动作执行频率与 chunk 长度、实际 prompt、训练/部署视野及初始位置覆盖，以及采集时视频和关节的物理同步。

建议先在当前部署环境复测旧 r70 checkpoint，再用新 r100 checkpoint 在相同初始位置、同一执行配置下比较；记录失败阶段。相机消融可对新模型单独训练 `[1,0,1]`，训练与部署同步屏蔽左腕，保留 `[1,1,1]` 为对照。单纯在已有模型推理时关闭一路图像会引入新的输入变化，不能当作等价训练消融。

姿态插值差异已完成定量对照；是否对训练产生实际影响仍需固定其他变量做训练对照。当前没有覆盖或改写任何现有数据集。
