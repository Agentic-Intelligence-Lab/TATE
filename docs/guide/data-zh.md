# 准备数据与任务配置

[English](data.md) · [简体中文](data-zh.md) · [TATE 首页](../../README-zh.md)

人类演示选择 **[固定相机单目 RGB](#fixed)** 或 **[EgoAir 头戴相机](#egoair)** 路径。两种路径都需要 **[目标真机示范](#target)**。最后用[任务 YAML](#task)连接两组数据。以下命令在[处理环境](setup-zh.md)中从仓库根目录执行。

扣除留出集后，人类和机器人两组各至少需要 6 条有效演示来拟合变换。两组演示应完成同一任务，夹爪开合事件顺序一致。即使两组文件同名，也不代表演示逐条对应。

<a id="fixed"></a>

## A. 固定相机单目 RGB

录制期间保持相机安装位置和朝向不变。每条演示保存为一段连续、恒定帧率的 RGB 视频。首帧应能看到操作物体和目标位置，抓取和释放时尽量避免遮挡操作手。

```text
data/human/
├── 000.mp4
├── 001.mp4
└── ...
```

1. 在[任务示例](../../examples/new_task.yaml)中将 `ego.video` 设为 `../data/human/{id:03d}.mp4`。从 RGB 开始重建时省略 `ego.eef`。
2. 用 `source_robot` 指定采集装置的适配文件。其 `calibration` 需要匹配解码分辨率、相机内参、畸变和各臂外参。可复制 [D405 示例](../../cfg/preprocess/base/RealSenseD405.yaml)并填入实测参数。改变安装位置后重新检查[相机外参](../../calibration/README.md)。
3. 检查手部到工具中心点（TCP）的变换、输出坐标系和[抓取阈值](../../cfg/preprocess/base/EEFExport.yaml)。`hands` 和 `eef` 两步依次从 RGB 重建手部关节和源端夹爪位姿。该路径无需深度或 IMU 数据。

接下来准备[目标真机示范](#target)。

<a id="egoair"></a>

## B. EgoAir 头戴相机

保留每条录制的原始目录结构和全部左目视频分段。

```text
data/egoair/episode_001/
├── videos/rgb_left/0001.h264
├── calibration/rgb_left.json
├── data/states.hdf5
└── metadata.json
```

[读取器](../../scripts/egoair/geometry.py)使用 PDCM 相机标定，以及 HDF5 中的 RGB 时间戳、跟踪状态、置信度和 SLAM 位姿。仅有原始 IMU 测量值无法完成这一步。[提取器](../../scripts/egoair/extract.py)按采样帧时间戳插值设备位姿，再结合相机外参和手部位姿补偿头部运动。

```bash
.venv-wilor/bin/python -m pip install h5py
.venv-wilor/bin/python -m scripts.egoair.extract data/egoair/episode_* --stride 2 --out outputs/egoair
```

NPZ 保存相机和世界坐标系下的位姿、时间戳、原始帧号及有效标记。末端执行器（EEF）JSON 以每条录制的首个有效相机位姿为固定参考。不同录制的初始头部姿态可能不同。

**接入任务流程时**，还需要为每个 JSON 准备一段对应的 MP4。提取器不会生成这段视频。请按 `frame_index` 选取原始帧，保留未检测到手的帧。以下示例仅适用于单段、连续、60 Hz 的录制，按步长 2 导出 30 Hz 视频。多段视频或存在丢帧时，打包前须核对完整的帧号和时间戳序列。

```bash
ffmpeg -r 60 -i data/egoair/episode_001/videos/rgb_left/0001.h264 \
  -vf "select='not(mod(n,2))',setpts=N/(30*TB)" -r 30 -pix_fmt yuv420p outputs/egoair/episode_001.mp4
```

新建 `cfg/robots/egoair.yaml`，作为读取已有 EEF 文件的源端适配文件。

```yaml
id: egoair
arms:
  left: {eef_frame: egoair_initial_camera}
  right: {eef_frame: egoair_initial_camera}
```

在任务 YAML 中替换以下字段。示例使用纯数字后缀。如果原始目录名包含日期和时间，请为导出的 MP4 与 JSON 分配相同的数字编号。

```yaml
source_robot: ../cfg/robots/egoair.yaml
ego:
  ids: auto
  video: ../outputs/egoair/episode_{id:03d}.mp4
  eef: ../outputs/egoair/episode_{id:03d}.json
```

设置 `ego.eef` 后会跳过手部重建和 EEF 导出。场景检测和数据集打包仍需要 `ego.video`。

<a id="target"></a>

## 目标真机示范

在目标机器人上遥操作完成同一任务。每条示范提供头部相机视频和记录**实测状态**的 Parquet 文件，视频与状态逐帧同步。默认流程只使用头部视角。每个文件只存一条示范，视频和 Parquet 使用相同的编号。

```text
data/robot/
├── meta/info.json
├── data/chunk-000/file-000.parquet
└── videos/observation.images.head/chunk-000/file-000.mp4
```

| 输入 | 需要核对的内容 |
| --- | --- |
| `meta/info.json` | 填写 `fps`、按高宽通道排列的 `features.observation.images.head.shape` 以及状态向量维度。按字段名映射时，按录制顺序提供唯一的状态名称，或在适配文件中设置 `state_names`。 |
| Parquet | 每帧对应一行。默认列 `observation.state` 包含夹爪读数等实测值，不能有 NaN 或无穷值。若有 `episode_index`，须与录制编号一致。若有 `frame_index`，须从 0 连续编号。 |
| 时间戳 | `timestamp` 以秒为单位并严格递增。缺省时按帧率生成。若指定了 `timestamp_column`，表中必须有该列。 |
| 视频 | **人类和机器人两组**视频均须匹配真机元数据中的分辨率与帧率。打包程序检查视频与标签帧数是否一致，时间戳与等间隔采样时间的偏差不能超过半帧。 |

根据真机记录的信号选择适配文件。

- **[ARX](../../cfg/robots/arx.yaml)** 使用实测关节值做正向运动学。将状态字段 `fields` 与模型关节 `joints` 按顺序对应，转动关节使用弧度，移动关节使用米。
- **[PiPER-X](../../cfg/robots/piper.yaml)** 从状态向量读取夹爪值，从 `observation.ee_pose` 读取法兰位姿。每臂包含以米为单位的 XYZ 和以弧度为单位的三个欧拉角。适配器会应用一次 TCP 偏移，若数据已经是 TCP 位姿，须先核对工具偏移配置。

使用其他采集装置、工具或状态布局时，参见[机器人适配文件配置](workflow-zh.md#robot)。

<a id="task"></a>

## 配置单个任务

直接编辑 [examples/new_task.yaml](../../examples/new_task.yaml)，或在 `examples/` 中复制一份。任务文件中的路径相对于 YAML 所在目录，适配文件引用的资源相对于适配文件所在目录。以下为固定相机示例中的数据输入字段。

```yaml
source_robot: ../cfg/robots/arx.yaml
target_robot: ../cfg/robots/arx.yaml
ego:
  ids: auto
  video: ../data/human/{id:03d}.mp4
robot:
  ids: auto
  holdout_ids: []
  info: ../data/robot/meta/info.json
  parquet: ../data/robot/data/chunk-000/file-{id:03d}.parquet
  video: ../data/robot/videos/observation.images.head/chunk-000/file-{id:03d}.mp4
```

- `ids: auto` 会分别按两组视频路径模板发现数字编号。只处理部分录制时可以显式列出编号。同一组内的编号必须唯一。修改目录结构时同步更新相关路径模板。
- 设置任务指令 `prompt`、活动手臂 `sides` 和开合事件 `events`。手臂可选 `[left]`、`[right]` 或 `[left, right]`。夹爪起初闭合，随后张开、抓取、释放，对应 `[open, close, open]`。每只活动手臂都需要对应的 `scene` 配置。
- 如需[留出集评估](evaluation-zh.md#evaluation)，处理前在 `robot.holdout_ids` 指定至少 4 条真机示范，另保留至少 20 条用于拟合。默认空列表适用于只准备训练数据的场景。

接下来[预览场景并运行轨迹变换](workflow-zh.md#scene)。如果预览成功但打包失败，请核对各段视频与标签是否同步，并确认每段至少有两个连续有效帧。
