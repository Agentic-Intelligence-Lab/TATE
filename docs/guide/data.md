# Recordings and task configuration

[English](data.md) · [简体中文](data-zh.md) · [TATE](../../README.md)

Choose **[fixed RGB](#fixed) or [EgoAir](#egoair)** for human demonstrations. Both paths also need **[target-robot recordings](#target)**. Finish with [one task YAML](#task). Commands assume the [processing environment](setup.md) and run from the repository root.

For a fit, select at least six valid episodes in each domain after excluding robot holdouts. Human and robot demonstrations should share the task and gripper event sequence. Matching filenames across domains do not imply correspondence.

<a id="fixed"></a>

## A. Fixed monocular RGB

Keep the camera rigidly mounted during recording. Record one continuous, constant-frame-rate RGB video per demonstration. Show the object and its destination in the first frame, and keep the active hand visible through grasp and release.

```text
data/human/
├── 000.mp4
├── 001.mp4
└── ...
```

1. Set `ego.video` to `../data/human/{id:03d}.mp4` in [the example task](../../examples/new_task.yaml). Omit `ego.eef` for RGB reconstruction.
2. Choose a `source_robot` profile for the recording rig. Its `calibration` must match the decoded resolution, intrinsics, distortion and per-arm extrinsics. Copy the [D405 example](../../cfg/preprocess/base/RealSenseD405.yaml) for your own measurements. Recheck [extrinsics](../../calibration/README.md) after moving the camera.
3. Verify the profile's hand-to-TCP transform, output frame and [grasp thresholds](../../cfg/preprocess/base/EEFExport.yaml). The `hands` and `eef` stages convert RGB to hand joints and then to source gripper poses. This path needs no depth or IMU stream.

Continue with [target-robot recordings](#target).

<a id="egoair"></a>

## B. EgoAir head-mounted RGB

Keep the original episode structure and every numbered left-camera segment.

```text
data/egoair/episode_001/
├── videos/rgb_left/0001.h264
├── calibration/rgb_left.json
├── data/states.hdf5
└── metadata.json
```

The [reader](../../scripts/egoair/geometry.py) uses PDCM calibration and the RGB timestamps, tracking status, confidence and SLAM poses in HDF5. Raw IMU measurements alone are insufficient. The [extractor](../../scripts/egoair/extract.py) interpolates the device pose at each sampled frame and composes it with the camera extrinsic and hand pose.

```bash
.venv-wilor/bin/python -m pip install h5py
.venv-wilor/bin/python -m scripts.egoair.extract data/egoair/episode_* --stride 2 --out outputs/egoair
```

The NPZ contains camera-relative and world poses, timestamps, frame indices and validity. The EEF JSON expresses the gripper in the first valid camera frame of each recording. Different recordings can have different initial head poses.

**Using the task CLI.** Prepare a matching MP4 for each JSON. The extractor does not write this video. Select exactly the original frames listed in `frame_index`, including frames with missing detections. For a single uninterrupted 60 Hz segment and stride 2, the following example produces 30 Hz video. For multiple segments or dropped frames, check the full index and timestamp sequence before packaging.

```bash
ffmpeg -r 60 -i data/egoair/episode_001/videos/rgb_left/0001.h264 \
  -vf "select='not(mod(n,2))',setpts=N/(30*TB)" -r 30 -pix_fmt yuv420p outputs/egoair/episode_001.mp4
```

Create `cfg/robots/egoair.yaml` as a source-only profile for the precomputed EEF files.

```yaml
id: egoair
arms:
  left: {eef_frame: egoair_initial_camera}
  right: {eef_frame: egoair_initial_camera}
```

Replace the following fields in the task YAML. The example assumes numeric suffixes. For timestamped folder names, map the exported MP4 and JSON to the same numeric stem for each episode.

```yaml
source_robot: ../cfg/robots/egoair.yaml
ego:
  ids: auto
  video: ../outputs/egoair/episode_{id:03d}.mp4
  eef: ../outputs/egoair/episode_{id:03d}.json
```

Setting `ego.eef` skips hand reconstruction and EEF export. Keep `ego.video` for scene detection and dataset packaging.

<a id="target"></a>

## Target-robot recordings

Record the same task by teleoperation. Each episode needs a head video and a Parquet file of **measured states**, synchronized frame by frame. The default recipe uses only the head view. Export one episode per file and use its ID in both filenames.

```text
data/robot/
├── meta/info.json
├── data/chunk-000/file-000.parquet
└── videos/observation.images.head/chunk-000/file-000.mp4
```

| Input | What to check |
| --- | --- |
| `meta/info.json` | Set `fps`, `features.observation.images.head.shape` in height, width, channels order and the state feature's vector width. For named mappings, provide unique state names in recording order or set `state_names` in the profile. |
| Parquet | Use one row per video frame. The default `observation.state` vector must contain finite measurements including the gripper. If present, `episode_index` must match the file ID and `frame_index` must be contiguous from zero. |
| Timing | Use strictly increasing `timestamp` values in seconds. Without timestamps, the reader uses the frame rate. A custom `timestamp_column` must exist when configured. |
| Video | Match the resolution and FPS in the robot metadata for **both** domains. The packager checks frame counts and requires timestamps within half a frame of the uniform grid. |

Choose the profile that matches the recorded signals.

- **[ARX](../../cfg/robots/arx.yaml)** uses measured joints and forward kinematics. Match `fields` to model `joints` in order. Use radians for rotary joints and metres for prismatic joints.
- **[PiPER-X](../../cfg/robots/piper.yaml)** reads gripper values from the state vector and flange poses from `observation.ee_pose`. Each arm uses XYZ in metres and three Euler angles in radians. The profile applies its TCP offset once. Verify the pose convention before supplying data already expressed at the TCP.

See [robot profiles](workflow.md#robot) for another rig, tool or state layout.

<a id="task"></a>

## Configure one task

Edit [examples/new_task.yaml](../../examples/new_task.yaml) or copy it within `examples/`. Task paths resolve relative to the YAML, and profile assets resolve relative to the profile. The fixed-camera example uses these input fields.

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

- `ids: auto` discovers numeric IDs from each domain's video template. Use explicit lists for subsets. Keep IDs unique within each domain and update all patterns together if the layout changes.
- Set `prompt`, `sides` and `events`. Valid side lists are `[left]`, `[right]` and `[left, right]`. An initially closed gripper that opens, grasps and releases has transitions `[open, close, open]`. Each active side needs a matching `scene` entry.
- For [held-out evaluation](evaluation.md#evaluation), reserve at least four robot IDs in `robot.holdout_ids` before processing and keep at least 20 more for fitting. The default empty list is for training data preparation.

Next, [preview the scene and run the transformation](workflow.md#scene). If preview succeeds but packaging fails, check that every input video matches its labels and contains at least two consecutive valid frames.
