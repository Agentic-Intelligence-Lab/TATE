# TATE

[English](README.md) · [简体中文](README-zh.md)

TATE 利用目标机器人的遥操作演示，将从第一人称视频中重建的夹爪轨迹变换为该机器人的动作监督信号。人类演示与机器人演示无需逐条配对。每个任务分别指定**源机器人 i** 和**目标机器人 j**。前者定义第一人称采集装置以及从人手到工具中心点（TCP）的映射，后者定义策略使用的动作空间。训练时，变换后的动作标签仍与原始人类视频图像配合使用。

**目录**

1. [配置环境](#environment)
2. [准备数据与任务配置](#data)
   - [EgoAir 头戴相机输入](#egoair)
3. [以 ARX 为例配置新机器人](#robot)
4. [定位操作物体和目标位置](#scene)
5. [变换轨迹并打包数据集](#transform)
6. [评估轨迹变换](#evaluation)
7. [训练 π0.5 策略](#training)

<a id="environment"></a>

## 配置环境

在配有 CUDA GPU 的 Linux x86_64 主机上，准备好 Python 3.11、Git、FFmpeg 共享库和 uv，然后在仓库根目录运行：

```bash
bash setup_environment.sh
source .venv/bin/activate
.venv-wilor/bin/huggingface-cli download IDEA-Research/grounding-dino-tiny \
  --revision a2bb814dd30d776dcf7e30523b00659f4f141c71 \
  --include '*.json' '*.txt' '*.safetensors' --local-dir models/grounding-dino-tiny
```

安装脚本会配置核心处理环境、WiLoR 环境和 OpenPI 环境。如果主机只负责数据处理或策略训练，可分别向脚本传入 `processing` 或 `training`。复用已有的 WiLoR 环境时，文本提示目标检测需要 `transformers==4.53.2`。检测器在处理数据时读取本地权重。如果使用手工标注框或 HSV 颜色掩码，可跳过检测器权重下载。

将 WiLoR-mini 和 MANO 所需的 `detector.pt`、`wilor_final.ckpt`、`MANO_RIGHT.pkl` 和 `mano_mean_params.npz` 放在 `models/wilor_mini/pretrained_models/` 下。训练时，将兼容 OpenPI 的 PyTorch π0.5 权重放在 `models/pi05_base/` 下。

<a id="data"></a>

## 准备数据与任务配置

默认任务使用以下目录结构，路径均相对于仓库根目录：

```text
data/human/000.mp4
data/human/001.mp4
data/robot/meta/info.json
data/robot/data/chunk-000/file-000.parquet
data/robot/videos/observation.images.head/chunk-000/file-000.mp4
cfg/robots/arx.yaml
examples/new_task.yaml
```

每段演示提供一份恒定帧率的头部视角视频；每段机器人演示还需提供一份记录实测状态的 Parquet 文件。人类视频和机器人视频的分辨率、帧率应一致。程序分别从两组视频的文件名识别演示编号。如果目录结构不同，可修改视频和 Parquet 的路径模板；如果只处理部分演示，可显式列出编号。默认流程只使用头部视角图像，最多支持双臂。人类和机器人两组数据各至少需要 6 段有效演示用于拟合。

在[任务配置](examples/new_task.yaml)中填写自然语言任务指令、参与任务的手臂和夹爪状态变化顺序。例如，夹爪起初闭合，随后张开、闭合抓取、再次张开释放。`source_robot` 和 `target_robot` 分别指定，也可以指向同一个适配文件。任务配置中的路径相对于任务 YAML 所在目录；机器人适配文件中的标定、模型和末端执行器（EEF）配置路径相对于适配文件所在目录。

<a id="egoair"></a>

### EgoAir 头戴相机输入

每条录制保留 `videos/rgb_left/`、`metadata.json`、`calibration/rgb_left.json` 和 `data/states.hdf5`。HDF5 需包含带时间戳的设备 SLAM 位姿。配置好 WiLoR 后，在仓库根目录运行以下命令。

```bash
.venv-wilor/bin/python -m pip install h5py
.venv-wilor/bin/python -m scripts.egoair.extract data/egoair/episode_001 --out outputs/egoair
```

默认每两帧采样一次。`episode_001.npz` 保存相机和世界坐标系下的位姿，`episode_001.json` 保存补偿头动后的夹爪轨迹，可作为 `correction.transform` 的人类演示输入。固定参考系取该条录制首个有效相机位姿（`egoair_initial_camera`）。

<a id="robot"></a>

## 以 ARX 为例配置新机器人

复制 [ARX 适配文件](cfg/robots/arx.yaml)及其引用的几何配置文件，为新机器人设置独立的 `id`，然后在任务 YAML 中通过 `source_robot` 或 `target_robot` 选择它。相机安装位姿和工具几何参数需要使用新硬件的实测值。

| 配置项 | 含义与需要修改的内容 |
| --- | --- |
| 源端 `calibration` | 填写采集相机的分辨率、内参和相机相对每只机械臂的外参。指定各臂的输出坐标系，并在 `extra_transforms.T_tcp_in_hand` 中填写 TCP 在人手坐标系中的位姿。 |
| 源端 `eef_config` | 指定 Hand2Gripper 的位姿定义、抓取开合阈值和运动限制。按采集时使用的人手与工具约定核对。 |
| 目标端 `model`、`state_column` | 指定 MJCF/URDF 模型及其引用的网格文件，以及 LeRobot 中记录实测状态的列。如果状态向量各维没有名称，按记录顺序填写 `state_names`。 |
| 目标端 `arms.<side>.joints` 和 `fields` | 按相同顺序列出模型关节和对应的实测状态字段。转动关节使用弧度，移动关节使用米。 |
| 目标端 TCP 和输出坐标系 | 用 `tcp_site` 选择 MJCF 中的 site，或用 `tcp_body` 选择导入后保留的连杆。如果 TCP 偏离该点，填写 `T_tcp_in_tip`。几何文件中的 `eef_frame` 是输出坐标系名称，`T_eef_frame_in_scene` 是该坐标系在模型场景中的位姿。 |
| 目标端 `gripper` | `field` 是实测通道，`open` 和 `closed` 是完全张开和闭合时的读数，`threshold` 是两者之间的开合判定阈值。ARX 示例中三者分别为 −3.4、0.1 和 −2.6。输出标签 0 表示张开，1 表示闭合。 |

仓库也提供 [PiPER-X 的目标机器人配置](cfg/robots/piper.yaml)。

<a id="scene"></a>

## 定位操作物体和目标位置

在任务 YAML 中，为每只活动手臂用英文描述两个在演示首帧可见的地标：操作物体（`object`）和标示目标位置的物体（`target`）。

```yaml
scene:
  method: text
  model: ../models/grounding-dino-tiny
  right: {object: red cube, target: blue plate}
```

运行下面的预览命令，检测每段人类和机器人视频首帧中的两个地标。先检查框是否落在正确物体上，再开始重建轨迹。

```bash
python -m preprocess.new_task preview
```

在 `outputs/task-preview/` 下，打开 `scenes/<ego|robot>/<id>-<side>.jpg` 可查看每个框和中心点。`detections.json` 按请求顺序记录像素坐标；`scenes.json` 按数据来源、演示编号和手臂保存二维场景特征。其计算方式是用操作物中心减去目标物中心，再将水平、垂直分量分别除以目标框的宽和高。两组视频应采用可比较的视角。文本检测器为每个短语选取得分最高的框，`scene.threshold` 的默认值为 0.25。

如果检测器混淆了相似物体，可用 `scene.boxes` 指向一个 JSON 文件，手动覆盖个别检测框。每个框使用像素坐标 `[xmin,ymin,xmax,ymax]`。例如，`{"ego":{"0":{"right":{"object":[130,80,165,115]}}}}` 覆盖第 0 段人类演示中右手操作物体的框。若要完全离线手工标注，设置 `method: boxes`，并为每段演示中的每只活动手臂提供操作物和目标物两个框。也可使用颜色掩码，沿用基于掩码质心的场景特征，见 [HSV 任务示例](examples/cube_hsv.yaml)。

<a id="transform"></a>

## 变换轨迹并打包数据集

**一键处理。** 在仓库根目录运行以下命令，使用任务 YAML 完成从场景提取到训练集打包的全部步骤。程序新建 `outputs/task-prepare/` 作为运行目录，打包后的训练集位于其中的 `local/task/`。

```bash
python -m preprocess.new_task prepare examples/new_task.yaml
```

**逐步处理。** 若需检查中间结果，可改用以下命令。第一步使用新的运行目录，此后各步沿用同一任务文件和目录。最后的打包命令默认使用全部可用演示。

```bash
TASK=examples/new_task.yaml
RUN=outputs/run-steps
python -m preprocess.new_task preview   "$TASK" "$RUN"
python -m preprocess.new_task hands     "$TASK" "$RUN"
python -m preprocess.new_task eef       "$TASK" "$RUN"
python -m preprocess.new_task robot     "$TASK" "$RUN"
python -m preprocess.new_task transform "$TASK" "$RUN"
python -m training.package_trajectories "$RUN/train.json" "$RUN/local/task"
```

| 步骤 | 作用与输出（路径相对于 `$RUN`） |
| --- | --- |
| `preview` | 提取场景特征到 `scenes.json`，并将可视化预览写入 `scenes/`。 |
| `hands` | WiLoR 从人类视频重建手部轨迹，写入 `ego/<id>/preprocess/wilor_hands.json`。 |
| `eef` | Hand2Gripper 将手部缓存转换为源端 TCP 位姿和夹爪标签，写入 `ego/<id>/eef.json`。已有 EEF 文件时，可设置 `ego.eef` 复用它们，跳过两步重建。 |
| `robot` | 目标机器人适配器将实测状态转换为 TCP 轨迹，写入 `robot/<id>/tcp.json`。 |
| `transform` | 用未配对演示为每只活动手臂拟合 `model-<side>.json`，应用到各段人类演示，将目标坐标系下的标签写入 `ego/<id>/<side>.npz`，并生成 `train.json` 和 `evaluation.json`。 |
| 打包 | 将原始图像与连续有效帧的状态、动作组成训练样本，在 `local/task/` 下生成 LeRobot 训练集。 |

**调整训练数据配比。** 例如，下面的命令用 4 段变换后的人类演示和 2 段机器人演示另建一个训练集。程序按清单顺序从两域各取前 N 段输入演示（自动发现时按编号升序），留出的机器人演示不参与打包。更换配比可复用已拟合的变换。一段输入演示若包含多个连续有效片段，打包后可产生多段输出。

```bash
python -m training.package_trajectories "$RUN/train.json" "$RUN/local/task-e4r2" \
  --ego-count 4 --robot-count 2
```

<a id="evaluation"></a>

## 评估轨迹变换

处理前，在任务 YAML 的 `robot.holdout_ids` 中指定留作评估的机器人演示。至少留出 4 段，另保留至少 20 段机器人演示用于拟合。如需评估逐对轨迹差异，在 `pairs` 中按 [人类演示编号, 留出机器人演示编号] 填写实际对应的演示对，每侧编号均须互异。省略 `pairs` 时只计算分布指标。

例如，若留出机器人演示 20–23，且下列两对演示确实对应，可将以下字段合并到任务 YAML，保留已有的其他机器人配置：

```yaml
robot:
  holdout_ids: [20, 21, 22, 23]
pairs: [[0, 20], [1, 21]]
alignment:
  method: position_dtw
  sample_count: 200
  max_invalid_gap_s: 0.25
```

```bash
RUN=outputs/task-prepare
python -m evaluation.heldout "$RUN/evaluation.json" > "$RUN/metrics.json"
```

逐步处理时，将 `RUN` 改为 `outputs/run-steps`。评估使用三个固定随机种子，每次抽取 20 段机器人演示重新拟合。在 `metrics.json` 中，`candidate` 表示待评估轨迹与留出机器人轨迹的位姿分布差异 MMD²，`real_real` 给出留出机器人数据两个不相交子集间的参考值。两者均报告 200 次抽样的均值及第 5、95 百分位数。指定演示对后，`dtw_mm_deg` 给出沿时间对齐路径的平均平移差异（毫米）和旋转差异（度）。源、目标机器人 ID 及坐标系名称相同时，还会报告原始轨迹基线。

逐对比较的参数在任务 YAML 的 `alignment` 下配置。若只想重算评估，可直接调整已生成的 `evaluation.json` 中的同名参数。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `method` | `position_dtw` | 根据位置做 DTW 时间对齐；也可设为 `normalized_time`，按相同的相对进度比较。 |
| `sample_count` | 200 | 比较前每条轨迹在时间轴上的重采样点数。 |
| `dtw_window_ratio` | 不限制 | 按轨迹长度比例限制 DTW 搜索窗口。 |
| `max_invalid_gap_s` | 0.25 | 插值时允许跨越的最大无效时间间隔，单位为秒。 |

<a id="training"></a>

## 训练 π0.5 策略

使用以下默认参数，在一键处理生成的数据集上训练。

```bash
PER_GPU_BS=32 NUM_EPOCHS=10 bash scripts/train_arx_pi05_state.sh
```

可调整 `PER_GPU_BS`（每张 GPU 的批大小）和 `NUM_EPOCHS`（训练轮数）。训练上面的 4:2 数据集时，同时设置 `DATASET=task-e4r2` 和 `DATASET_ROOT=outputs/run-steps/local/task-e4r2`。`WEIGHTS` 指定 π0.5 初始权重，`ASSETS` 指定归一化参数目录，`CHECKPOINTS` 指定训练检查点目录。不同配比使用不同的数据集名称，以便分别计算归一化参数。
