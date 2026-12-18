# TATE

[English](README.md) · [简体中文](README-zh.md)

**Teleoperation-Anchored Transformation of Egocentric Data for Robot Learning**

TATE uses unpaired teleoperated demonstrations from a target robot to transform gripper trajectories reconstructed from egocentric human videos into action supervision for that robot. The transformed labels stay with the original human images.

## Recordings and task configuration

Choose one human recording format and provide target-robot demonstrations of the same task. Episode counts and IDs can differ across the two sets.

| Input | What to prepare |
| --- | --- |
| [Fixed monocular RGB](docs/guide/data.md#fixed) · default | One constant-frame-rate MP4 per human demonstration, camera intrinsics and fixed extrinsics. |
| [EgoAir head-mounted camera](docs/guide/data.md#egoair) | Left RGB segments, metadata, camera calibration and timestamped SLAM poses for head-motion compensation. |
| [Target robot](docs/guide/data.md#target) · required | Head video and measured states per episode, LeRobot metadata and an [ARX](cfg/robots/arx.yaml) or [PiPER-X](cfg/robots/piper.yaml) profile. |

## Quick start

[Set up the environment and weights](docs/guide/setup.md), then [configure the task](docs/guide/data.md#task) in [examples/new_task.yaml](examples/new_task.yaml). The example uses a fixed camera and ARX. Run from the repository root.

```bash
source .venv/bin/activate
python -m preprocess.new_task preview examples/new_task.yaml
# Check outputs/task-preview/scenes/ before continuing.
python -m preprocess.new_task prepare examples/new_task.yaml
```

The LeRobot dataset is written to `outputs/task-prepare/local/task/`. Use fresh output directories for subsequent runs.

## Guides

1. [Environment and model weights](docs/guide/setup.md)
2. [Recordings and task configuration](docs/guide/data.md)
3. [Configure a robot profile](docs/guide/workflow.md#robot)
4. [Locate the object and its destination](docs/guide/workflow.md#scene)
5. [Transform trajectories and package a dataset](docs/guide/workflow.md#transform)
6. [Evaluate the transformation](docs/guide/evaluation.md#evaluation)
7. [Train a π0.5 policy](docs/guide/evaluation.md#training)
