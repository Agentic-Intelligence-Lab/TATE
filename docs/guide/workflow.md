# Robot profiles, trajectory transformation and packaging

[English](workflow.md) · [简体中文](workflow-zh.md) · [TATE](../../README.md)

Start with [data preparation](data.md). Run all commands from the repository root in the core environment.

<a id="robot"></a>

## Configure a new robot using ARX as an example

Copy the [ARX adapter](../../cfg/robots/arx.yaml) and the geometry files it references. Give the copy its own `id`, then select it with `source_robot` or `target_robot` in the task YAML. Measure the geometry for your camera mounting and tool.

| Setting | Meaning and what to change |
| --- | --- |
| Source `calibration` | Camera resolution, intrinsics and per-arm camera extrinsics for the recording rig. Set each arm’s output frame and the hand-to-TCP transform `extra_transforms.T_tcp_in_hand`. |
| Source `eef_config` | Hand2Gripper pose convention, grasp thresholds and motion limits. Check these against the hand and tool convention used for the recordings. |
| Target `model`, `state_column` | Path to the MJCF/URDF and its meshes, and the measured LeRobot state vector. If the vector has no names, provide `state_names` in recording order. |
| Target `arms.<side>.joints` and `fields` | Pair each model joint with its measured state field in the same order. Use radians for rotary joints and metres for linear joints. |
| Target TCP and output frame | Use `tcp_site` for an MJCF site or `tcp_body` for a retained link. Set `T_tcp_in_tip` if the TCP is offset from that point. In the geometry file, `eef_frame` names the output frame and `T_eef_frame_in_scene` gives its pose in the model scene. |
| Target `gripper` | Set `field` to the recorded channel, `open` and `closed` to its measured endpoints, and `threshold` between them. ARX uses −3.4, 0.1 and −2.6 respectively. Labels are 0 for open and 1 for closed. |

A [PiPER-X target profile](../../cfg/robots/piper.yaml) is also included.

For precomputed EgoAir EEF files, use the [initial camera frame profile](data.md#egoair) as the source and choose the target robot separately.

<a id="scene"></a>

## Locate the object and its destination

In the task YAML, name the two landmarks visible in the first frame of each episode. For each active arm, describe the manipulated object and its destination in English.

```yaml
scene:
  method: text
  model: ../models/grounding-dino-tiny
  right: {object: red cube, target: blue plate}
```

Run this preview to detect both landmarks in the first frame of every human and robot video. Check the overlays before reconstructing trajectories.

```bash
python -m preprocess.new_task preview examples/new_task.yaml
```

Under `outputs/task-preview/`, `scenes/<ego|robot>/<id>-<side>.jpg` shows the boxes and centers. `detections.json` records their pixel coordinates in request order. `scenes.json` stores the two-dimensional feature by domain, episode and arm. It is the object center minus the destination center, divided componentwise by the destination box width and height. Use comparable viewpoints across domains. The text detector picks the highest-scoring box per phrase. `scene.threshold` defaults to 0.25.

When the model confuses similar objects, supply `scene.boxes` pointing to a JSON file with pixel `[xmin,ymin,xmax,ymax]` overrides. For example, use `{"ego":{"0":{"right":{"object":[130,80,165,115]}}}}`. Use `method: boxes` with both boxes for every episode for an offline manual workflow. A color-mask alternative retains the original mask-centroid descriptor. See [the HSV task](../../examples/cube_hsv.yaml).

<a id="transform"></a>

## Transform trajectories and package a dataset

### One command

From the repository root, run the complete pipeline on the task YAML. This creates a fresh run under `outputs/task-prepare/`. The training dataset is in `local/task/` inside it.

```bash
python -m preprocess.new_task prepare examples/new_task.yaml
```

### Step by step

To inspect intermediate results, use the sequence below instead. Start with a fresh run directory and keep the same task and directory for every step. The package command uses all eligible episodes by default.

```bash
TASK=examples/new_task.yaml
RUN=outputs/run-steps
python -m preprocess.new_task preview   "$TASK" "$RUN"
# Skip hands and eef when ego.eef is set.
python -m preprocess.new_task hands     "$TASK" "$RUN"
python -m preprocess.new_task eef       "$TASK" "$RUN"
python -m preprocess.new_task robot     "$TASK" "$RUN"
python -m preprocess.new_task transform "$TASK" "$RUN"
python -m training.package_trajectories "$RUN/train.json" "$RUN/local/task"
```

| Step | What it writes under `$RUN` |
| --- | --- |
| `preview` | Scene features in `scenes.json` and visual checks in `scenes/`. |
| `hands` | WiLoR reconstructs hands from ego video into `ego/<id>/preprocess/wilor_hands.json`. |
| `eef` | Hand2Gripper converts the hand cache into source TCP poses and gripper labels in `ego/<id>/eef.json`. Set `ego.eef` to reuse existing EEF files and skip both reconstruction steps. |
| `robot` | The target adapter decodes measured robot states into TCP trajectories in `robot/<id>/tcp.json`. |
| `transform` | Fits `model-<side>.json` from unpaired demonstrations, applies it to each human episode, writes target-frame labels in `ego/<id>/<side>.npz`, and creates `train.json` and `evaluation.json`. |
| Package | Pairs source images with consecutive valid states/actions, and writes a LeRobot training dataset under `local/task/`. |

### Choose the training mix

For example, package four transformed human demonstrations and two robot demonstrations into a second dataset. Counts select the first N input episodes of each domain in manifest order (ascending ID with auto-discovery). Holdout episodes are excluded. This reuses the fitted transformation. Each valid contiguous segment can become a separate output episode.

```bash
python -m training.package_trajectories "$RUN/train.json" "$RUN/local/task-e4r2" \
  --ego-count 4 --robot-count 2
```

[Next · Evaluation and training](evaluation.md)
