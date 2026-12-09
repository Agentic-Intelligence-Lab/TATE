# TATE
**Teleoperation-Anchored Transformation of Egocentric Data for Robot Learning**

TATE uses unpaired teleoperated demonstrations from a target robot to transform gripper trajectories reconstructed from egocentric human videos into action supervision for that robot. The source video supplies the policy images.

## Reproduce the paper table

From a checkout, run `python3 scripts/paper_table.py`. This standard-library command aggregates the released per-fit measurements in [docs/paper-results](docs/paper-results). For each of three fits it averages over cube, bowl, cola and drawer, then reports the mean and sample standard deviation across fits.

To recompute measurements from the **original experiment caches**, run the following from the repository root on Linux. The first command writes the fitted transformations consumed by the second. Both read the archived task directories under `outputs/`, including native trajectories, scene descriptors, phase arrays and cohort provenance. These experiment inputs are separate from the released CSVs.

```bash
python scripts/evaluate_pose_mmd_resampled.py --repo "$PWD"
python scripts/evaluate_arx_dtw_resampled.py --repo "$PWD"
python scripts/paper_table.py --mmd-dir outputs/distribution_mmd_pose_r20_three_draws \
  --dtw-dir outputs/arx_dtw_r20_three_draws
```

## Process a new dataset

The portable workflow below targets ARX X5. PiPER-X paper experiments have their own TCP geometry and scene-feature preparation, implemented in the PiPER scripts and the original-cache evaluators above.

### Environment

Use Linux x86_64, Python 3.11 and FFmpeg. The core lock file records the exact wheels used in a fresh environment for trajectory processing, package export and evaluation. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements-linux-py311.lock
```

For GPU video reconstruction, use the separate WiLoR environment from the server (Linux x86_64, CUDA 12.1, Python 3.11). This installs the experiment's WiLoR revision and applies its Python 3.11 MANO dependency fix.

```bash
python3.11 -m venv .venv-wilor
(source .venv-wilor/bin/activate && bash scripts/install_wilor.sh)
```

WiLoR reconstruction also requires the WiLoR-mini pretrained assets and MANO model. Supply their directory with `--wilor-pretrained-dir`. For camera intrinsics, hand-to-TCP offsets and camera-to-arm extrinsics, prepare the rig YAML following the [calibration guide](calibration/README.md). Point `CameraCalibration_path` in a copy of `cfg/preprocess/base/Preprocess.yaml` at that file. Run all commands from the repository root.

### Video and robot inputs

Record one constant-frame-rate head-camera RGB MP4 per episode. For the packaging example use the same FPS, image dimensions and video format for human and robot head cameras. Robot LeRobot parquet episodes must contain measured 14-D joint states (left 6 joints and gripper, then right 6 joints and gripper), episode/frame indices and timestamps. Verify the TCP frame, joint ordering and gripper threshold for your arm using the [real-data adapter guide](real_data/README.md). For shared video files with multiple episodes use the [batch episode discovery](preprocess/BATCH_PREPROCESS.md) to extract episode intervals first.

```bash
.venv-wilor/bin/python -m preprocess.reconstruct_wilor --video "$VIDEO" --session "$SESSION" \
  --cfg "$PREPROCESS_YAML" --wilor-pretrained-dir "$WILOR_MODELS"
python -m preprocess.export_eef --hands "$SESSION/preprocess/wilor_hands.json" \
  --camera-calibration "$RIG_YAML" --hand2gripper-mode finger_center \
  --grasp-mode finger_center --arm-mode single_arm --active-sides right \
  --out "$SESSION/eef.json"
python -m real_data.arx_lerobot_adapter --input "$ROBOT_DATASET" --out "$FK_DIR" --calibration "$RIG_YAML"
```

Repeat video reconstruction and Hand2Gripper for each ego episode. For two arms select `--arm-mode bimanual --active-sides left right`.

### Fit and apply the transformation

Create a JSON manifest with the following structure. Paths resolve relative to the manifest. Expand each list with distinct episodes. The method requires at least six episodes per domain; the paper uses 20 robot fitting episodes. Scene coordinates must describe the same task landmark in both domains. For target-relative image coordinates use `evaluation.scene_features.target_relative_scene(object_uv, target_uv, target_bbox_xywh)` on each episode's initial view. Specify the actual sequence of gripper **transitions** for the task.

```json
{
  "side": "right",
  "events": ["open", "close", "open"],
  "ego": [{"path": "human/000/eef.json", "scene": [0.2, -0.3]}],
  "robot": [{"path": "robot_fk/episode_000000.json", "scene": [0.1, 0.2]}]
}
```

```bash
python -m correction.transform fit fit.json right-model.json
python -m correction.transform apply right-model.json human/000/eef.json right-000.npz --scene 0.2 -0.3
```

Fit each active arm separately. Each NPZ stores native timestamps, target-frame position in metres, xyzw quaternion, gripper state (1 closed), validity, side and target frame. Supply the source episode's own scene coordinates when applying a fit.

### Evaluate new episodes

For `python -m evaluation.heldout evaluation.json`, use the same ego list and a robot fitting pool of at least 20. Replace `side` with `"sides":["right"]` or both arms. Add a `holdout` list of robot FK records with the same path field. Use 60 distinct holdout episodes for the paper protocol. For trajectory-reference discrepancy add `"pairs":[[0,2],[1,0]]` etc., indexing ego and holdout lists by matched initial layouts. Only the DTW evaluation consumes these pairs. For the paper DTW segment, set `"alignment":{"segment":{"start_event":"first","end_event":"last"}}` for cube and bowl. Use event indices 0 and 2 for cola, or 0 and 3 for drawer. Other `alignment` settings match the [evaluation interface](evaluation/README.md).

The evaluator samples three 20-demo fits, computes pose MMD² over 200 balanced subsets and reports a disjoint Real–Real reference. Multiply the reported MMD² by 1000 for the table units. For supplied pairs it also reports accumulated DTW position cost in mm divided by average valid sample count, and mean geodesic orientation error in degrees.

### Package and train π0.5

Create a training manifest referring to the original head videos and per-arm transformed labels or robot FK files. Use whole per-episode videos. Set the prompt to the demonstrated task and include all selected training episodes. This recipe masks both wrist views, splits at invalid frames, and uses the next valid contiguous frame as each action target.

```json
{
  "prompt": "pick the cube and stack it on the plate",
  "sides": ["right"],
  "robot_info": "robot/meta/info.json",
  "episodes": [
    {"domain":"ego","id":0,"video":"human/000.mp4","right":"right-000.npz"},
    {"domain":"real","id":0,"video":"robot/head-000.mp4","fk":"robot_fk/episode_000000.json"}
  ]
}
```

```bash
python -m training.package_trajectories train.json outputs/lerobot/local/my_task
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git thirdparty/openpi
(cd thirdparty/openpi && git checkout 215abfb217dbac7d5f1273282331b9b1866c0479 && git submodule update --init --recursive && GIT_LFS_SKIP_SMUDGE=1 uv sync && uv pip install torchcodec==0.5.0)
```

Install the OpenPI transformer files in this dedicated environment:

```bash
(cd thirdparty/openpi && cp -r src/openpi/models_pytorch/transformers_replace/. .venv/lib/python3.11/site-packages/transformers/)
```

Obtain the OpenPI-compatible PyTorch π0.5 base weights. Set `WEIGHTS` to the directory containing `model.safetensors`. On a CUDA host run:

```bash
TATE_ROOT="$PWD" DATASET=my_task WEIGHTS="$WEIGHTS" PER_GPU_BS=8 NUM_EPOCHS=10 \
  bash scripts/train_arx_pi05_state.sh
```

This computes normalization statistics and trains with discrete state inputs. Set batch size, epochs and state inputs to the condition being reproduced. See the [training guide](training/README.md) for other policy configurations and the [ARX workflow](docs/arx-workflow.md) for batch processing, IK and replay.

## Verification

The ARX workflow was exercised on a 374-frame cube head-camera recording and raw robot parquet episodes. All 374 right-arm frames produced EEF labels. A mixed head-only dataset built from one transformed episode and one robot episode supplied 763 state/action rows to the π0.5 loader. A one-step H20 training run completed forward, backward and optimizer update. For this path the OpenPI environment must be able to import `torchcodec.decoders.VideoDecoder`; on Ubuntu 24.04 the tested runtime used FFmpeg 6.1 shared libraries.

The original-cache evaluation was rerun for eight robot/task groups and 2,880 ARX per-side discrepancy records across methods and evaluation segments. Aggregating those newly computed records reproduced every trajectory-table entry to the paper's displayed precision. Reproducing the policy success rates additionally requires the trained policies and the real-robot trial protocol.
