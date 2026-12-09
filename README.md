# TATE

TATE uses unpaired target-robot demonstrations to transform gripper trajectories reconstructed from egocentric videos into action supervision. A task identifies a **source robot i** (the ego recording rig and its hand-to-TCP convention) and a **target robot j** (the action space used by the policy). Original human images accompany the transformed labels.

## 1. Configure the environment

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

## 2. Process a new task

### Place the recordings and select the robots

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

For the original PiPER-X controller recordings, select `target_robot: ../cfg/robots/piper.yaml`. This [second adapter](cfg/robots/piper.yaml) reads measured `observation.ee_pose` values (metres and extrinsic xyz Euler radians), rotates the measured 145 mm local tool offset with the flange, and reads the gripper width from `observation.state`. Verify the gripper threshold against your task: 55 mm is the bowl/drawer setting, while the cube recordings used 80 mm. Select synchronized per-episode videos as above. Using PiPER as a new source camera rig requires that rig's camera calibration.

**Adding hardware.** Copy [the ARX adapter](cfg/robots/arx.yaml) to a new YAML with its own `id`. Supply measured geometry for your robot. The bundled calibration is specific to the original camera mounting and TCP.

| Profile input | How it is used |
| --- | --- |
| Source `calibration`, `eef_config` | Camera intrinsics, camera-to-arm extrinsics, per-arm output frame and `extra_transforms.T_tcp_in_hand` convert WiLoR hand reconstruction to source TCP poses. The EEF config selects the grasp convention and motion limits. |
| Target `model` | MuJoCo-loadable MJCF or URDF, including its meshes. In each active arm list scalar model joints and corresponding measured LeRobot field names in the same order (radians/metres). Select the vector with `state_column`; unnamed vectors need explicit `state_names` in recorded column order. |
| Target TCP and frame | Set one of `tcp_site` (MJCF) or `tcp_body` (named link retained by the URDF importer). Optional rigid 4×4 `T_tcp_in_tip` maps the TCP into that tip's coordinates. In the target calibration set `eef_frame` and `T_eef_frame_in_scene` for each arm. FK computes inverse(output frame in scene) × tip in scene × TCP in tip. |
| Target `gripper` | Give the measured field name, open and closed raw values, and a threshold strictly between them. Either direction of travel is supported. Binary labels are 0 open and 1 closed. |

The transform fits positions and orientations from unpaired trajectories in their respective frames. The resulting model records the source and target robot IDs and frames. Use `ego.eef` with a path pattern to reuse reconstructed source trajectories when tuning a task. Legacy task files with a single `rig` use the original ARX profile for both domains.

### Identify the object and its destination

For the default text detector, name two visible landmarks per arm in ordinary English:

```yaml
scene:
  method: text
  model: ../models/grounding-dino-tiny
  right: {object: red cube, target: blue plate}
```

```bash
python -m preprocess.new_task preview
```

Inspect the first-frame overlays under `outputs/task-preview/scenes/`. The highest-scoring detection for each phrase supplies a pixel box and its center. `detections.json` records both, in the order of `detection-input.json`; `scenes.json` indexes descriptors by domain, episode ID and side. The two values are the horizontal and vertical object-to-target center differences divided by the target box width and height. Use a shared viewpoint convention and comparable scene layouts across domains. Box centers can differ from mask centroids for asymmetric objects.

When the model confuses similar objects, supply `scene.boxes` pointing to a JSON file with pixel `[xmin,ymin,xmax,ymax]` overrides. Example: `{"ego":{"0":{"right":{"object":[130,80,165,115]}}}}`. Use `method: boxes` with both boxes for every episode for an offline manual workflow. A color-mask alternative retains the original mask-centroid descriptor. See [the HSV task](examples/cube_hsv.yaml).

### Transform, evaluate and train

```bash
python -m preprocess.new_task prepare
bash scripts/train_arx_pi05_state.sh
```

Prepare extracts scene features, runs WiLoR and Hand2Gripper with the **source** profile, reads measured flange poses or computes FK with the **target** profile, fits one TATE model per active arm and packages training episodes into `outputs/task-prepare/local/task/`. Policy actions link consecutive valid frames in the target frame. Training reads this directory and writes run-local normalization assets and checkpoints.

For a separate run use `python -m preprocess.new_task prepare examples/new_task.yaml outputs/run-2`. Both preview and prepare require a fresh output directory. Point `DATASET_ROOT`, `ASSETS`, and `CHECKPOINTS` at the corresponding directories for a custom training run.

For evaluation, reserve robot IDs via `robot.holdout_ids` (at least 20 fitting and four holdout robot episodes). Optional `pairs` specify matched ego and holdout IDs for reference DTW. Run `python -m evaluation.heldout outputs/task-prepare/evaluation.json`. Cross-robot evaluations report transformed/target metrics; the raw baseline requires comparable source and target frames.
