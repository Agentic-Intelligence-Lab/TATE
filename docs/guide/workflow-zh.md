# 配置机器人、变换轨迹与打包

[English](workflow.md) · [简体中文](workflow-zh.md) · [TATE](../../README-zh.md)

从[数据准备](data-zh.md)开始，下面的命令都在仓库根目录的核心环境中执行。

<a id="robot"></a>

## 以 ARX 为例配置新机器人

复制 [ARX 适配文件](../../cfg/robots/arx.yaml)及其引用的几何配置文件，为新机器人设置独立的 `id`，然后在任务 YAML 中通过 `source_robot` 或 `target_robot` 选择它。相机安装位姿和工具几何参数需要使用新硬件的实测值。

| 配置项 | 含义与需要修改的内容 |
| --- | --- |
| 源端 `calibration` | 填写采集相机的分辨率、内参和相机相对每只机械臂的外参。指定各臂的输出坐标系，并在 `extra_transforms.T_tcp_in_hand` 中填写 TCP 在人手坐标系中的位姿。 |
| 源端 `eef_config` | 指定 Hand2Gripper 的位姿定义、抓取开合阈值和运动限制。按采集时使用的人手与工具约定核对。 |
| 目标端 `model`、`state_column` | 指定 MJCF/URDF 模型及其引用的网格文件，以及 LeRobot 中记录实测状态的列。如果状态向量各维没有名称，按记录顺序填写 `state_names`。 |
| 目标端 `arms.<side>.joints` 和 `fields` | 按相同顺序列出模型关节和对应的实测状态字段。转动关节使用弧度，移动关节使用米。 |
| 目标端 TCP 和输出坐标系 | 用 `tcp_site` 选择 MJCF 中的 site，或用 `tcp_body` 选择导入后保留的连杆。如果 TCP 偏离该点，填写 `T_tcp_in_tip`。几何文件中的 `eef_frame` 是输出坐标系名称，`T_eef_frame_in_scene` 是该坐标系在模型场景中的位姿。 |
| 目标端 `gripper` | `field` 是实测通道，`open` 和 `closed` 是完全张开和闭合时的读数，`threshold` 是两者之间的开合判定阈值。ARX 示例中三者分别为 −3.4、0.1 和 −2.6。输出标签 0 表示张开，1 表示闭合。 |

仓库也提供 [PiPER-X 的目标机器人配置](../../cfg/robots/piper.yaml)。

对于 EgoAir 已导出的 EEF，请使用[初始相机坐标系适配文件](data-zh.md#egoair)。下游仍需选择目标真机适配文件。

<a id="scene"></a>

## 定位操作物体和目标位置

在任务 YAML 中，为每只活动手臂用英文描述两个在演示首帧可见的地标，即操作物体（`object`）和标示目标位置的物体（`target`）。

```yaml
scene:
  method: text
  model: ../models/grounding-dino-tiny
  right: {object: red cube, target: blue plate}
```

运行下面的预览命令，检测每段人类和机器人视频首帧中的两个地标。先检查框是否落在正确物体上，再开始重建轨迹。

```bash
python -m preprocess.new_task preview examples/new_task.yaml
```

在 `outputs/task-preview/` 下，打开 `scenes/<ego|robot>/<id>-<side>.jpg` 可查看每个框和中心点。`detections.json` 按请求顺序记录像素坐标。`scenes.json` 按数据来源、演示编号和手臂保存二维场景特征。其计算方式是用操作物中心减去目标物中心，再将水平、垂直分量分别除以目标框的宽和高。两组视频应采用可比较的视角。文本检测器为每个短语选取得分最高的框，`scene.threshold` 的默认值为 0.25。

如果检测器混淆了相似物体，可用 `scene.boxes` 指向一个 JSON 文件，手动覆盖个别检测框。每个框使用像素坐标 `[xmin,ymin,xmax,ymax]`。例如，`{"ego":{"0":{"right":{"object":[130,80,165,115]}}}}` 覆盖第 0 段人类演示中右手操作物体的框。若要完全离线手工标注，设置 `method: boxes`，并为每段演示中的每只活动手臂提供操作物和目标物两个框。也可使用颜色掩码，沿用基于掩码质心的场景特征，见 [HSV 任务示例](../../examples/cube_hsv.yaml)。

<a id="transform"></a>

## 变换轨迹并打包数据集

### 一键处理

在仓库根目录运行以下命令，使用任务 YAML 完成从场景提取到训练集打包的全部步骤。程序新建 `outputs/task-prepare/` 作为运行目录，打包后的训练集位于其中的 `local/task/`。

```bash
python -m preprocess.new_task prepare examples/new_task.yaml
```

### 逐步处理

若需检查中间结果，可改用以下命令。第一步使用新的运行目录，此后各步沿用同一任务文件和目录。最后的打包命令默认使用全部可用演示。

```bash
TASK=examples/new_task.yaml
RUN=outputs/run-steps
python -m preprocess.new_task preview   "$TASK" "$RUN"
# 已设置 ego.eef 时跳过以下 hands 和 eef 两步。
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

### 调整训练数据配比

例如，下面的命令用 4 段变换后的人类演示和 2 段机器人演示另建一个训练集。程序按清单顺序从两域各取前 N 段输入演示（自动发现时按编号升序），留出的机器人演示不参与打包。更换配比可复用已拟合的变换。一段输入演示若包含多个连续有效片段，打包后可产生多段输出。

```bash
python -m training.package_trajectories "$RUN/train.json" "$RUN/local/task-e4r2" \
  --ego-count 4 --robot-count 2
```

[下一步：评估与训练](evaluation-zh.md)
