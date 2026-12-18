# TATE

[English](README.md) · [简体中文](README-zh.md)

TATE uses unpaired target-robot demonstrations to transform gripper trajectories reconstructed from egocentric videos into action supervision. A task identifies a **source robot i** (the ego recording rig and its hand-to-TCP convention) and a **target robot j** (the action space used by the policy). Original human images accompany the transformed labels.

**Contents**

1. [Environment](#environment)
2. [Recordings and task configuration](#data)
   - [EgoAir head-mounted camera](#egoair)
3. [Configure a new robot using ARX as an example](#robot)
4. [Locate the object and its destination](#scene)
5. [Transform trajectories and package a dataset](#transform)
6. [Evaluate the transformation](#evaluation)
7. [Train a π0.5 policy](#training)

<a id="environment"></a>

## Environment

From the repository root on Linux x86_64 with Python 3.11, Git, FFmpeg shared libraries, uv and a CUDA-capable GPU:

```bash
bash setup_environment.sh
source .venv/bin/activate
.venv-wilor/bin/huggingface-cli download IDEA-Research/grounding-dino-tiny \
  --revision a2bb814dd30d776dcf7e30523b00659f4f141c71 \
  --include '*.json' '*.txt' '*.safetensors' --local-dir models/grounding-dino-tiny
```

The installer prepares the core, WiLoR and OpenPI environments. Select `processing` or `training` as its argument for a single-purpose host. Existing WiLoR installations need `transformers==4.53.2` for text detection. The detector reads local weights during processing. When using manual boxes or HSV you can skip its download.

Place WiLoR-mini and MANO assets in `models/wilor_mini/pretrained_models/` (detector.pt, wilor_final.ckpt, MANO_RIGHT.pkl and mano_mean_params.npz). Put OpenPI-compatible PyTorch π0.5 weights in `models/pi05_base/` for training.

<a id="data"></a>

## Recordings and task configuration

The default task uses this layout, relative to the checkout:

```text
data/human/000.mp4
data/human/001.mp4
data/robot/meta/info.json
data/robot/data/chunk-000/file-000.parquet
data/robot/videos/observation.images.head/chunk-000/file-000.mp4
cfg/robots/arx.yaml
examples/new_task.yaml
```

Provide one constant-FPS head video per demonstration and one measured-state parquet per robot episode. Match video resolution and FPS across domains. Episode IDs are discovered independently from filenames. For other layouts or selected subsets, edit the video/parquet patterns or list IDs explicitly. The packaged recipe uses head-only images and up to two arms. At least six healthy fitting episodes per domain are required.

In [the task YAML](examples/new_task.yaml), set the language prompt, active sides and gripper transitions (for example, an initially closed gripper opens, grasps, then releases). Set `source_robot` and `target_robot` independently. They can be the same profile. Paths in task files resolve relative to the YAML. A profile's calibration, model and EEF configuration paths resolve relative to that profile.

<a id="egoair"></a>

### EgoAir head-mounted camera

Use the [EgoAir workflow](scripts/egoair/README.md) for moving head-camera recordings. Keep each episode's `videos/rgb_left/`, `metadata.json`, `calibration/rgb_left.json` and `data/states.hdf5` together. The extractor combines camera-relative hand poses with timestamped device SLAM poses. Each recording has a fixed reference frame.

The four-task experiment selects the same number of eligible demonstrations per task, fits separate transformations for ARX and PiPER-X, and compares the resulting poses with held-out robot demonstrations. See the [trajectory overlays and pose MMD results](scripts/egoair/README.md#results). The following YAML instructions cover the standard video and Parquet workflow.

<a id="robot"></a>

## Configure a new robot using ARX as an example

Copy the [ARX adapter](cfg/robots/arx.yaml) and the geometry files it references. Give the copy its own `id`, then select it with `source_robot` or `target_robot` in the task YAML. Measure the geometry for your camera mounting and tool.

| Setting | Meaning and what to change |
| --- | --- |
| Source `calibration` | Camera resolution, intrinsics and per-arm camera extrinsics for the recording rig. Set each arm’s output frame and the hand-to-TCP transform `extra_transforms.T_tcp_in_hand`. |
| Source `eef_config` | Hand2Gripper pose convention, grasp thresholds and motion limits. Check these against the hand and tool convention used for the recordings. |
| Target `model`, `state_column` | Path to the MJCF/URDF and its meshes, and the measured LeRobot state vector. If the vector has no names, provide `state_names` in recording order. |
| Target `arms.<side>.joints` and `fields` | Pair each model joint with its measured state field in the same order. Use radians for rotary joints and metres for linear joints. |
| Target TCP and output frame | Use `tcp_site` for an MJCF site or `tcp_body` for a retained link. Set `T_tcp_in_tip` if the TCP is offset from that point. In the geometry file, `eef_frame` names the output frame and `T_eef_frame_in_scene` gives its pose in the model scene. |
| Target `gripper` | Set `field` to the recorded channel, `open` and `closed` to its measured endpoints, and `threshold` between them. ARX uses −3.4, 0.1 and −2.6 respectively. Labels are 0 for open and 1 for closed. |

A [PiPER-X target profile](cfg/robots/piper.yaml) is also included.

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
python -m preprocess.new_task preview
```

Under `outputs/task-preview/`, `scenes/<ego|robot>/<id>-<side>.jpg` shows the boxes and centers. `detections.json` records their pixel coordinates in request order; `scenes.json` stores the two-dimensional feature by domain, episode and arm. It is the object center minus the destination center, divided componentwise by the destination box width and height. Use comparable viewpoints across domains. The text detector picks the highest-scoring box per phrase; `scene.threshold` defaults to 0.25.

When the model confuses similar objects, supply `scene.boxes` pointing to a JSON file with pixel `[xmin,ymin,xmax,ymax]` overrides. Example: `{"ego":{"0":{"right":{"object":[130,80,165,115]}}}}`. Use `method: boxes` with both boxes for every episode for an offline manual workflow. A color-mask alternative retains the original mask-centroid descriptor. See [the HSV task](examples/cube_hsv.yaml).

<a id="transform"></a>

## Transform trajectories and package a dataset

**One command.** From the repository root, run the complete pipeline on the task YAML. This creates a fresh run under `outputs/task-prepare/`; the training dataset is in `local/task/` inside it.

```bash
python -m preprocess.new_task prepare examples/new_task.yaml
```

**Step by step.** To inspect intermediate results, use the sequence below instead. Start with a fresh run directory and keep the same task and directory for every step. The package command uses all eligible episodes by default.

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

| Step | What it writes under `$RUN` |
| --- | --- |
| `preview` | Scene features in `scenes.json` and visual checks in `scenes/`. |
| `hands` | WiLoR reconstructs hands from ego video into `ego/<id>/preprocess/wilor_hands.json`. |
| `eef` | Hand2Gripper converts the hand cache into source TCP poses and gripper labels in `ego/<id>/eef.json`. Set `ego.eef` to reuse existing EEF files and skip both reconstruction steps. |
| `robot` | The target adapter decodes measured robot states into TCP trajectories in `robot/<id>/tcp.json`. |
| `transform` | Fits `model-<side>.json` from unpaired demonstrations, applies it to each human episode, writes target-frame labels in `ego/<id>/<side>.npz`, and creates `train.json` and `evaluation.json`. |
| Package | Pairs source images with consecutive valid states/actions, and writes a LeRobot training dataset under `local/task/`. |

**Choose the training mix.** For example, package four transformed human demonstrations and two robot demonstrations into a second dataset. Counts select the first N input episodes of each domain in manifest order (ascending ID with auto-discovery). Holdout episodes are excluded. This reuses the fitted transformation. Each valid contiguous segment can become a separate output episode.

```bash
python -m training.package_trajectories "$RUN/train.json" "$RUN/local/task-e4r2" \
  --ego-count 4 --robot-count 2
```

<a id="evaluation"></a>

## Evaluate the transformation

Before processing, set `robot.holdout_ids` in the task YAML to robot episodes reserved for evaluation. Keep at least 20 other robot episodes for fitting and at least four in the holdout set. For paired discrepancy, add `pairs` as [ego episode ID, holdout robot episode ID] entries. Use actual corresponding demonstrations and distinct IDs on each side. Without pairs, evaluation reports the distribution metric only.

For example, if robot IDs 20–23 are reserved and the two pairs correspond, merge these fields into the task YAML, keeping the other robot settings:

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

For the step-by-step run, set `RUN=outputs/run-steps`. Each of three seeded fits samples 20 robot demonstrations. In `metrics.json`, `candidate` summarizes pose-distribution MMD² against held-out robot demonstrations; `real_real` compares disjoint subsets of those demonstrations. Both include the mean and 5th/95th percentiles over 200 draws. With pairs, `dtw_mm_deg` reports mean translation discrepancy in millimetres and rotation discrepancy in degrees along the temporal alignment path. The raw baseline is included when source and target robot IDs and frame names match.

For paired comparisons, configure the following under `alignment` in the task YAML. To rerun only the evaluation, change these values in the generated `evaluation.json`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `method` | `position_dtw` | Match positions by DTW, or use `normalized_time` to compare at equal relative times. |
| `sample_count` | 200 | Number of temporal samples per trajectory before comparison. |
| `dtw_window_ratio` | Unrestricted | Limit the DTW search band as a fraction of trajectory length. |
| `max_invalid_gap_s` | 0.25 | Maximum invalid gap, in seconds, allowed during interpolation. |

<a id="training"></a>

## Train a π0.5 policy

Train on the one-command dataset with the following defaults.

```bash
PER_GPU_BS=32 NUM_EPOCHS=10 bash scripts/train_arx_pi05_state.sh
```

Adjust `PER_GPU_BS` (batch size per GPU) and `NUM_EPOCHS` (training epochs). For the 4:2 example, also set `DATASET=task-e4r2` and `DATASET_ROOT=outputs/run-steps/local/task-e4r2`. Set `WEIGHTS` for the initial π0.5 checkpoint, `ASSETS` for normalization assets, and `CHECKPOINTS` for training outputs. Give different dataset mixes distinct dataset names so each gets its own normalization statistics.
