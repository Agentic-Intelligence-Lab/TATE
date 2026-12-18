# EgoAir head-mounted recordings

[English](README.md) · [简体中文](README-zh.md) · [TATE](../../README.md) · [Results](#results)

For a **single recording**, follow steps 1 and 2. The output contains camera-relative and motion-compensated gripper poses. Steps 3 and 4 reproduce the four-task experiment with separate ARX and PiPER-X reference demonstrations. TATE transforms the action labels while retaining the source images.

## 1. Prepare the inputs

Run from the repository root after the [processing setup](../../README.md#environment). Use the WiLoR environment with CUDA, WiLoR-mini and MANO weights. Install the HDF5 reader there.

```bash
source .venv-wilor/bin/activate
python -m pip install h5py
python -m scripts.egoair.test_pipeline
data=data/egoair
run=outputs/egoair_run
weights=models/wilor_mini
```

Set `data` to the directory containing the episode folders. Use a fresh run directory. An example episode has this layout.

```text
data/egoair/episode_001/
├── metadata.json
├── calibration/rgb_left.json
├── data/states.hdf5
└── videos/rgb_left/0001.h264
```

Keep all numbered left-camera segments. The reader checks capture completion, file sizes, frame counts and calibration resolution. It needs the device SLAM stream in HDF5. Raw accelerometer and gyroscope samples alone are insufficient for this implementation.

## 2. Inspect motion and reconstruct one episode

```bash
episode="$data/episode_001"
python -m scripts.egoair.check_motion "$episode"
python -m scripts.egoair.extract "$episode" --weights "$weights" --stride 2 --out "$run/smoke"
```

The motion check compares observed optical flow against static-scene flow under different axis signs and time offsets. Check that the identity signs and zero offset give a low residual. The diagnostic does not apply a correction. Inspect timestamps and extrinsic conventions if another setting fits better.

The extractor rectifies left RGB using the PDCM parameters, runs WiLoR and converts 21 joints into a FingerCenter gripper pose. Stride 2 samples a nominal 60 Hz video at 30 Hz. RGB timestamps in microseconds drive translation interpolation and quaternion SLERP. The tested device recorded SLAM at 500 Hz with translation in metres and quaternion order xyzw. The reader accepts tracking status 2 and positive confidence, rejects interpolation gaps over 10 ms and avoids extrapolation.

```text
T_world_hand(t) = T_world_body(t) @ T_body_camera @ T_camera_hand(t)
T_initial_hand(t) = inverse(T_world_camera(t0)) @ T_world_hand(t)
```

Here `T_A_B` maps B into A. The RGB extrinsic is assumed to map camera coordinates into the tracked body. The second line uses one fixed pose at the first valid camera timestamp. It removes the arbitrary world origin per recording. Initial head poses can still differ across recordings.

Inspect `$run/smoke/episode_001.npz`. The cache stores `T_world_camera`, `T_camera_hand`, `T_world_hand`, original frame indices, timestamps, joints, validity, grasp ratio and state. The fitting code derives `T_initial_hand` on demand. Hand order is left then right. Missing poses use NaN and missing grasp states use −1.

## 3. Build the four task groups

[The catalog](catalog.py) includes reviewed recording IDs. For new IDs, create a JSON file such as `labels.json` containing `{"episode_001":"cola","episode_002":"bowl","episode_003":"drawer","episode_004":"cube"}`. Omit `--extra labels.json` for the original cohort. Inspect `pending.json` for unlabeled or incomplete recordings before extraction.

```bash
python -m scripts.egoair.catalog "$data" "$run/catalog" --extra labels.json
tasks="$run/catalog/tasks.json"
python -m scripts.egoair.extract --root "$data" --manifest "$tasks" --weights "$weights" --stride 2 --out "$run/cache"
python -m scripts.egoair.landmarks "$data" "$tasks" "$run/scene"
cache="$run/cache"
```

Check `scene/landmarks.jpg` and `scene/issues.json`. The HSV detectors use frames 0, 5 and 10. They scale object displacement by the target's width and height. Review [the color masks](landmarks.py) for different props or lighting. The bowl event filter assumes a leftward carry from the yellow bowl to the pink bowl.

For the **December 2026 cohort only**, reproduce the reviewed left-hand closure in Cola 113746 (RGB frames 440–529). This step writes a separate cache and links unchanged episodes to their originals.

```bash
python -m scripts.egoair.review "$run/cache" "$run/reviewed"
cache="$run/reviewed"
```

## 4. Fit, evaluate and plot

The [reference loader](experiment.py) consumes previously processed robot artifacts. Recordings, robot artifacts and weights are external inputs. Point `refs` at their common robot output root. The loader expects these subdirectories.

| Task | ARX directory | PiPER-X directory |
|---|---|---|
| Cola | `scenebridge_1103/cola` | `piper_tasks_1112/cola` |
| Bowl | `scenebridge_1106/bowl` | `piper_tasks_1122/bowl_1118` |
| Drawer | `scenebridge_1103/drawer` | `piper_tasks_1122/drawer` |
| Cube | `scenebridge_1106/cube` | `piper_cube_1106_tcp145` |

ARX uses `real_native/episode_*.npz` and `scene_audit.json`. PiPER-X uses `phase_inputs_<side>.npz` or `phase_inputs.npz` for Cube. Use at least 24 distinct robot episodes per task, including 20 for fitting and at least four for balanced evaluation. Both arms must use consistent robot IDs and ordering.

```bash
refs=outputs
final="$run/final"
python -m scripts.egoair.experiment --manifest "$tasks" --cache "$cache" --references "$refs" \
  --landmarks "$run/scene/landmarks.json" --out "$final"
python -m scripts.egoair.evaluate "$final" "$cache" "$refs"
python -m scripts.egoair.preview "$data" "$final/selected.json" "$cache" "$final/summary/preview.jpg"
```

Use a new `final` directory for each fit. The experiment checks grasp events, at least 80% valid coverage, internal gaps up to 250 ms and steps up to 20 cm between valid observations in the retained window. It selects the smallest eligible task count from every task without replacement, using seed 1218. Both robots use the same selected IDs. A fit requires at least six eligible source recordings per task. For fewer tasks, use a manifest containing only those groups and pass `--pilot`.

- `selection.json` lists eligible, excluded and selected episodes. `selected.json` contains only selected IDs.
- `<task>/<robot>/<side>/native/*.npz` contains timestamps, frame indices, validity, grasp and `T_base_eef`. ARX uses flange poses and PiPER-X uses grasp-center TCP poses. These offline labels have no collision or reachability checks.
- `summary/` contains scores, validation counts and overlay plots in PNG and PDF. For the original cohort, run `python -m scripts.egoair.report "$final"` to generate a standalone HTML report. Its counts and annotation notes are specific to this collection. It embeds video thumbnails.

<a id="results"></a>

## December 2026 results

Of 83 task recordings, one Bowl recording had an incomplete index. The remaining 82 yielded 10 eligible Cola, 26 Bowl, 16 Drawer and 15 Cube recordings. The fit used **10 per task**, including the reviewed Cola recording. The source recordings participated in fitting. The robot holdout was excluded from fitting.

**Pose MMD² × 1000** compares distributions at 21 phase samples with equal weight on position and rotation. Bimanual features concatenate both arms per episode. Lower values indicate closer distributions. The baseline includes differences in frame origin, axes and hand-to-tool convention. The change therefore cannot isolate motion shape or predict robot success.

| Task | ARX without TATE | ARX with TATE | PiPER-X without TATE | PiPER-X with TATE |
|---|---:|---:|---:|---:|
| Cola | 1273.89 | 77.11 | 1344.46 | 25.61 |
| Bowl | 967.94 | 30.72 | 1039.11 | 27.72 |
| Drawer | 1405.27 | 15.16 | 1236.24 | 37.99 |
| Cube | 1285.55 | 19.54 | 1224.41 | 17.20 |

[ARX overlay](../../docs/egoair/ARX_overlay.png) · [PiPER-X overlay](../../docs/egoair/PiPER-X_overlay.png)

Purple shows motion-compensated source poses in the fixed initial camera frame. Teal and dashed orange show TATE-transformed and held-out robot poses in the robot base frame. Lines show means and bands span one standard deviation. For bimanual tasks, ARX uses four gripper events and PiPER-X uses three, so the same source recordings have different phase grids.

<details>
<summary>ARX trajectory comparison</summary>

![ARX trajectory comparison](../../docs/egoair/ARX_overlay.png)

</details>

<details>
<summary>PiPER-X trajectory comparison</summary>

![PiPER-X trajectory comparison](../../docs/egoair/PiPER-X_overlay.png)

</details>
