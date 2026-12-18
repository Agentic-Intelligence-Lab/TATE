# EgoAir 头戴相机录制

[English](README.md) · [简体中文](README-zh.md) · [TATE 首页](../../README-zh.md) · [实验结果](#results)

**只重建一条录制**时，完成前两步即可得到相机坐标系下的夹爪位姿和补偿头部运动后的轨迹。第三、四步使用 ARX 与 PiPER-X 各自的遥操作参考示范，复现四任务实验。TATE 变换动作标签，保留原始图像。

## 1. 准备环境和数据

按[环境配置](../../README-zh.md#environment)安装处理工具并准备 WiLoR-mini 和 MANO 权重。在仓库根目录激活支持 CUDA 的 WiLoR 环境，安装 HDF5 读取库。

```bash
source .venv-wilor/bin/activate
python -m pip install h5py
python -m scripts.egoair.test_pipeline
data=data/egoair
run=outputs/egoair_run
weights=models/wilor_mini
```

将 `data` 指向直接包含各个录制目录的文件夹，`run` 指向新的输出目录。以一条录制为例。

```text
data/egoair/episode_001/
├── metadata.json
├── calibration/rgb_left.json
├── data/states.hdf5
└── videos/rgb_left/0001.h264
```

请保留全部左目视频分段。程序会检查录制完成标记、文件大小、帧数和标定分辨率。HDF5 必须包含设备输出的 SLAM 位姿流。当前实现无法单独从加速度和角速度恢复相机轨迹。

## 2. 检查相机运动并重建一条录制

```bash
episode="$data/episode_001"
python -m scripts.egoair.check_motion "$episode"
python -m scripts.egoair.extract "$episode" --weights "$weights" --stride 2 --out "$run/smoke"
```

运动检查会比较不同坐标轴方向和时间偏移下，静态场景预测光流与实际光流的残差。检查原轴向与零偏移的残差是否较小。如果其他组合明显更好，请检查时间戳和外参方向。诊断脚本不会自动修改位姿。

程序按 PDCM 参数对左目图像去畸变，用 WiLoR 估计 21 个手部关节，再通过 FingerCenter 计算夹爪位姿。60 Hz 视频以步长 2 抽帧后约为 30 Hz。程序按 RGB 微秒时间戳对平移做线性插值，对旋转做球面线性插值（SLERP）。本次设备以 500 Hz 输出 SLAM 位姿，平移单位为米，四元数顺序为 xyzw。仅使用跟踪状态为 2、置信度为正的位姿。超过 10 毫秒的插值间隔或需要外推的帧标为无效。

```text
T_world_hand(t) = T_world_body(t) @ T_body_camera @ T_camera_hand(t)
T_initial_hand(t) = inverse(T_world_camera(t0)) @ T_world_hand(t)
```

`T_A_B` 将 B 系中的坐标变换到 A 系。这里假设 RGB 外参将相机光学坐标变换到设备跟踪坐标。第二行使用录制中首个有效相机位姿作为固定参考，消除各段 SLAM 地图原点的影响。不同录制的初始头部姿态仍可能不同。

检查 `$run/smoke/episode_001.npz`。缓存包含 `T_world_camera`、`T_camera_hand`、`T_world_hand`、原始帧号、时间戳、关节位置、有效标记、抓取比值和开合状态。拟合时再计算 `T_initial_hand`。双手顺序为左、右，缺失位姿记为 NaN，缺失开合状态记为 −1。

## 3. 按任务分组

[任务目录](catalog.py)收录了已核对的录制编号。使用新数据时，创建 `labels.json`，内容示例为 `{"episode_001":"cola","episode_002":"bowl","episode_003":"drawer","episode_004":"cube"}`。使用原实验数据时省略 `--extra labels.json`。提取前先查看 `pending.json`，检查未标注或文件不完整的录制。

```bash
python -m scripts.egoair.catalog "$data" "$run/catalog" --extra labels.json
tasks="$run/catalog/tasks.json"
python -m scripts.egoair.extract --root "$data" --manifest "$tasks" --weights "$weights" --stride 2 --out "$run/cache"
python -m scripts.egoair.landmarks "$data" "$tasks" "$run/scene"
cache="$run/cache"
```

检查 `scene/landmarks.jpg` 和 `scene/issues.json`。HSV 检测器取第 0、5、10 帧的物体和目标位置中位数，用目标宽高归一化相对位移。更换道具或照明后应检查[颜色掩码](landmarks.py)。叠碗的事件筛选假设黄色碗向左移到粉色碗。

**仅复现 2026 年 12 月实验时**，执行以下命令，应用人工核对的 Cola 113746 左手抓取标注（原始 RGB 第 440–529 帧）。程序单独写入复核缓存，其余录制通过符号链接指向原始缓存。

```bash
python -m scripts.egoair.review "$run/cache" "$run/reviewed"
cache="$run/reviewed"
```

## 4. 拟合、评估和绘图

[参考数据读取器](experiment.py)需要预处理好的机器人数据。录制、权重和机器人参考数据需要单独准备。`refs` 指向包含下列子目录的根目录。

| 任务 | ARX 目录 | PiPER-X 目录 |
|---|---|---|
| Cola | `scenebridge_1103/cola` | `piper_tasks_1112/cola` |
| Bowl | `scenebridge_1106/bowl` | `piper_tasks_1122/bowl_1118` |
| Drawer | `scenebridge_1103/drawer` | `piper_tasks_1122/drawer` |
| Cube | `scenebridge_1106/cube` | `piper_cube_1106_tcp145` |

ARX 读取 `real_native/episode_*.npz` 和 `scene_audit.json`。PiPER-X 读取 `phase_inputs_<side>.npz`，Cube 使用 `phase_inputs.npz`。每个任务、每台机器人至少准备 24 条独立示范，其中 20 条用于拟合，其余至少 4 条用于等量抽样评估。双臂数据的录制编号和顺序必须一致。

```bash
refs=outputs
final="$run/final"
python -m scripts.egoair.experiment --manifest "$tasks" --cache "$cache" --references "$refs" \
  --landmarks "$run/scene/landmarks.json" --out "$final"
python -m scripts.egoair.evaluate "$final" "$cache" "$refs"
python -m scripts.egoair.preview "$data" "$final/selected.json" "$cache" "$final/summary/preview.jpg"
```

每次拟合使用新的 `final` 目录。程序检查抓取事件，要求保留区间内有效覆盖率至少 80%、内部间隔不超过 250 毫秒、相邻有效观测的位移不超过 20 厘米。取四项任务中最少的有效条数，用种子 1218 从各任务无放回等量抽样。两台机器人使用相同的源录制编号。每项任务至少需要 6 条有效人类演示。只测试部分任务时，清单仅保留相应任务并传入 `--pilot`。

- `selection.json` 记录合格、排除及入选清单，`selected.json` 只包含入选编号。
- `<task>/<robot>/<side>/native/*.npz` 保留时间戳、帧号、有效标记、开合状态和 `T_base_eef`。ARX 使用法兰，PiPER-X 使用夹持中心 TCP。这些离线动作标签未经碰撞与可达性检查。
- `summary/` 包含评估分数、验证统计和 PNG、PDF 叠加图。复现原实验时运行 `python -m scripts.egoair.report "$final"` 生成独立 HTML 报告。报告含视频缩略图，样本统计说明和补标说明仅适用于本批录制。

<a id="results"></a>

## 2026 年 12 月实验结果

83 条任务录制中有一条 Bowl 索引不完整。其余 82 条重建后，Cola、Bowl、Drawer、Cube 分别有 10、26、16、15 条通过检查。**每项任务入选 10 条**，包含上述人工补标的 Cola 录制。入选人类演示参与了变换拟合，留出机器人示范未参与。

**位姿 MMD² × 1000** 使用 21 个阶段采样点，位置和旋转各占一半权重，双臂按同一条录制拼接。数值越低表示分布越接近。变换前的差异包括参考系原点、轴向和手部到工具的位姿定义差异。降幅无法单独反映动作形状的改善，也不能预测真机成功率。

| 任务 | ARX 变换前 | ARX 变换后 | PiPER-X 变换前 | PiPER-X 变换后 |
|---|---:|---:|---:|---:|
| Cola | 1273.89 | 77.11 | 1344.46 | 25.61 |
| Bowl | 967.94 | 30.72 | 1039.11 | 27.72 |
| Drawer | 1405.27 | 15.16 | 1236.24 | 37.99 |
| Cube | 1285.55 | 19.54 | 1224.41 | 17.20 |

[ARX 叠加图](../../docs/egoair/ARX_overlay.png) · [PiPER-X 叠加图](../../docs/egoair/PiPER-X_overlay.png)

紫色为补偿头动后的原始轨迹，参考系固定在初始相机位姿。蓝绿色为 TATE 变换后的轨迹，橙色虚线为留出真机示范，两者均使用机器人基座坐标系。曲线表示均值，阴影表示上下一个标准差。双臂任务中，ARX 用四个开合事件划分阶段，PiPER-X 用三个，因此同一条录制在两张图上的时间采样不同。

<details>
<summary>ARX 三组轨迹同图对比</summary>

![ARX 三组轨迹同图对比](../../docs/egoair/ARX_overlay.png)

</details>

<details>
<summary>PiPER-X 三组轨迹同图对比</summary>

![PiPER-X 三组轨迹同图对比](../../docs/egoair/PiPER-X_overlay.png)

</details>
