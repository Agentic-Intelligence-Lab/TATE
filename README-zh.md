# TATE

[English](README.md) · [简体中文](README-zh.md)

**Teleoperation-Anchored Transformation of Egocentric Data for Robot Learning**

TATE 利用目标机器人的遥操作示范，将从第一人称人类视频中重建的夹爪轨迹变换为该机器人的动作监督信号。变换后的标签仍与原始人类图像配合使用。

## 准备数据与任务配置

人类演示从以下两种拍摄方式中任选一种，再准备同一任务的目标真机示范。两组演示无需逐条配对，数量和编号也可以不同。

| 输入 | 需要准备的内容 |
| --- | --- |
| [固定相机单目 RGB](docs/guide/data-zh.md#fixed)（默认） | 每条人类演示一段恒定帧率的 MP4，以及相机内参和固定外参。 |
| [EgoAir 头戴相机](docs/guide/data-zh.md#egoair) | 左目 RGB 视频分段、元数据、相机标定和带时间戳的 SLAM 位姿，用于补偿头部运动。 |
| [目标真机](docs/guide/data-zh.md#target)（必需） | 每条示范的头部相机视频和实测状态、LeRobot 元数据，以及 [ARX](cfg/robots/arx.yaml) 或 [PiPER-X](cfg/robots/piper.yaml) 适配文件。 |

## 快速开始

先[配置环境与模型权重](docs/guide/setup-zh.md)，再按[任务配置说明](docs/guide/data-zh.md#task)修改 [examples/new_task.yaml](examples/new_task.yaml)。默认示例使用固定相机和 ARX。在仓库根目录运行以下命令。

```bash
source .venv/bin/activate
python -m preprocess.new_task preview examples/new_task.yaml
# 检查 outputs/task-preview/scenes/ 中的检测框，确认无误后继续。
python -m preprocess.new_task prepare examples/new_task.yaml
```

生成的 LeRobot 数据集位于 `outputs/task-prepare/local/task/`。再次运行时请使用新的输出目录。

## 使用指南

1. [配置环境与模型权重](docs/guide/setup-zh.md)
2. [准备数据与任务配置](docs/guide/data-zh.md)
3. [配置机器人适配文件](docs/guide/workflow-zh.md#robot)
4. [定位操作物体和目标位置](docs/guide/workflow-zh.md#scene)
5. [变换轨迹并打包数据集](docs/guide/workflow-zh.md#transform)
6. [评估轨迹变换](docs/guide/evaluation-zh.md#evaluation)
7. [训练 π0.5 策略](docs/guide/evaluation-zh.md#training)
