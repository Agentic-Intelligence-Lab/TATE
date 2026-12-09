# TATE

**Teleoperation-Anchored Transformation of Egocentric Data for Robot Learning.** TATE uses unpaired demonstrations from a target robot to transform gripper trajectories reconstructed from egocentric human videos into action supervision for that robot. The original videos supply the policy images.

## 1. Set up the environment

On a Linux x86_64 GPU host, install Python 3.11 with venv support, Git, FFmpeg with shared libraries, and uv. The WiLoR environment uses CUDA 12.1 PyTorch wheels. From the repository root, run:

```bash
bash setup_environment.sh
source .venv/bin/activate
```

The [environment setup file](setup_environment.sh) installs the locked processing environment, WiLoR with its MANO compatibility fix, and the pinned OpenPI revision for π0.5. It keeps their Python dependencies in separate environments and selects the WiLoR interpreter during processing. Use `bash setup_environment.sh processing` on a data-processing host, or `bash setup_environment.sh training` on a dedicated training host.

Prepare the WiLoR-mini and MANO assets in a directory containing `pretrained_models/{detector.pt,wilor_final.ckpt,MANO_RIGHT.pkl,mano_mean_params.npz}`. Training also uses an OpenPI-compatible PyTorch π0.5 base checkpoint containing `model.safetensors`.

## 2. Process a new dataset

### Describe the recordings

Copy [examples/new_task.yaml](examples/new_task.yaml) beside your data. Set the task prompt, active arms, input paths and episode IDs. Paths in the YAML resolve relative to that file. The supplied adapter expects ARX X5 recordings:

| Input | Expected format |
| --- | --- |
| Human | One constant-frame-rate head-camera RGB MP4 per episode. |
| Robot | LeRobot metadata, one head-camera MP4 and one parquet per listed episode. The parquet's episode index must match its configured ID. Each measured state contains left six joints and gripper, then right six joints and gripper. |
| Geometry | A rig YAML with camera intrinsics for the recorded resolution, camera-to-arm extrinsics and hand-to-TCP transforms. See the [calibration guide](calibration/README.md). |
| Timing | Use the same FPS and resolution across the head videos. Each robot video must be frame-synchronous with its state rows. For multi-episode video files, [extract the episode intervals](preprocess/BATCH_PREPROCESS.md) first. |

Set `events` to the **transitions** in order. For an arm that starts closed, opens, grasps the cube and releases it, use `[open, close, open]`. The runner fits each active arm independently. Include at least six healthy episodes per domain for fitting, covering comparable initial layouts in both domains. Reserve robot evaluation episodes with `robot.holdout_ids`.

### Define the scene feature for the task

Choose the **manipulated object** and its **placement target** in the initial head-camera view. For stacking a red cube on a blue plate, use the cube and plate. For a bimanual task, define `scene.left` and `scene.right` with the object and target relevant to each arm.

In the YAML, give each landmark one or more inclusive OpenCV HSV intervals. Hue ranges from 0 to 179; saturation and value range from 0 to 255. The red-cube example uses two hue intervals because red crosses the hue boundary. Set `roi: [x, y, width, height]` to the reachable object area in your recordings. The 640 × 480 cube example uses a tabletop ROI to exclude hands entering from below. Set `min_pixels` to reject tiny detections. When camera appearance differs, put separate `object` and `target` rules under `scene.right.ego` and `scene.right.robot`, keeping the landmark identities consistent.

For each episode the runner reads the **first frame**, takes the largest connected component of each mask, and measures their pixel centroids. Its two-dimensional scene feature is:

```text
s = [(object_u − target_u) / target_box_width,
     (object_v − target_v) / target_box_height]
```

For example, a cube 40 pixels right and 10 pixels above the centroid of a 100 × 50 pixel plate gives `[0.4, -0.2]`. Each domain uses its own frame's target bounding box. The descriptor assumes comparable camera viewpoints and target geometry. Tasks with visually inseparable landmarks need a different mask extractor; the [scene extraction module](preprocess/task_scene.py) passes the centroids and target box to the same descriptor calculation.

Preview the masks **before** running WiLoR:

```bash
python -m preprocess.new_task preview /data/cube/task.yaml outputs/cube-preview
```

Inspect the JPEGs under `outputs/cube-preview/scenes/{ego,robot}/`. Green marks the object, blue marks the target, and white dots show their centroids. Check representative near, far, left and right layouts in both domains. Adjust thresholds or ROIs if a mask follows the gripper, table or another object. Each invocation takes a new output directory.

### Reconstruct, transform and package

```bash
python -m preprocess.new_task prepare /data/cube/task.yaml outputs/cube-run
```

This runs WiLoR on human videos, converts hands to EEF trajectories with Hand2Gripper, and computes target-robot TCP references from measured joints using FK. It fits TATE using the scene features and the configured gripper events, applies it to each human episode, and packages the result with the selected robot demonstrations.

If you change only the scene rules, you can reuse the previous Hand2Gripper sidecars. Add an `eef` path pattern under `ego`, such as `/data/previous-run/ego/{id}/eef.json`, and prepare into a new directory.

Under `outputs/cube-run/` you get `scenes.json` and mask previews, per-arm `model-*.json`, native-time transformed labels in `ego/<id>/<side>.npz`, and the training dataset in `local/task/`. The dataset uses the next contiguous frame as the action target, splits at invalid frames, and masks the wrist views.

### Evaluate or train

For pose-distribution MMD, list at least 20 fitting robot episodes and four additional holdout episodes. To also compute DTW position and orientation discrepancy, add explicit matched episode-ID pairs to the task YAML before preparing it, for example `pairs: [[2, 31], [5, 42]]` where 31 and 42 are holdout robot IDs. Run:

```bash
python -m evaluation.heldout outputs/cube-run/evaluation.json > outputs/cube-run/metrics.json
```

To train π0.5 on the packaged dataset, set the base weights and use run-specific normalization and checkpoint directories:

```bash
RUN="$PWD/outputs/cube-run"
DATASET=task DATASET_ROOT="$RUN/local/task" ASSETS="$RUN/assets" CHECKPOINTS="$RUN/checkpoints" \
  WEIGHTS=/models/pi05_base PER_GPU_BS=8 NUM_EPOCHS=10 bash scripts/train_arx_pi05_state.sh
```
