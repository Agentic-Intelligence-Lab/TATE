# Cube 1021 training datasets — 2026-10-23

## Position + orientation variants added 2026-10-25

Server now uses SSH port **1020**. New sibling datasets, with originals preserved:

| Dataset | Ego | Real | Training rows |
|---|---:|---:|---:|
| cube_expanded_e50r20_tate_all | 50 | 20 | 19,258 |
| cube_overlap_e50r20_tate_all | 50 | 20 | 19,801 |

`_all` means position plus orientation correction; it does **not** denote the
81-knot dense orientation ablation. Both use five event knots and Slerp, with
right multiplication `R_new = R_old @ B(phase)`. Native-frame quaternions and
next-frame action quaternions are updated; statistics are recomputed.

Expanded reuses the evaluated mode-matched bias fitted from ego IDs
0,2,...,48 and the same 20 basis demonstrations, applied to all 50 ego.
Overlap uses its own all-50-ego model: two-cluster grasp separation is only
5.97 degrees, compared with expanded's 44.00 degrees, so no artificial
45-degree mode split is imposed. No paired target GT enters either fit.
Expanded metrics are exploratory development evidence; overlap has no confirmed
paired GT evaluation. Dataset structural checks are not policy-success tests.

Builder: `training/add_cube_phase_orientation.py`. Each output contains
`orientation_validation.json` plus updated provenance and the rotation model.
Aggregate report: `outputs/cube_rotation_20261025/all_datasets_validation.json`.
Verified: originals unchanged; positions/grippers unchanged; real parquet files
byte-identical; unit quaternions; next-frame action alignment; inverse correction
recovers original rotations; 70 episodes and 210 unchanged videos per dataset.

The remainder of this document describes the original position-only datasets.

Server: `root@8.160.160.64`, SSH port `1017`.
All datasets are under `/mnt/data/xule/TATE/outputs/lerobot/local/`.

| Dataset | Ego | Real | Training rows |
|---|---:|---:|---:|
| cube_basis_r20 | 0 | 20 | 5,076 |
| cube_overlap_r70 | 0 | 70 | 17,498 |
| cube_overlap_e50r20_tate | 50 | 20 | 19,801 |
| cube_overlap_e50r20_none | 50 | 20 | 19,801 |
| cube_expanded_e50r20_tate | 50 | 20 | 19,258 |
| cube_expanded_e50r20_none | 50 | 20 | 19,258 |
| cube_expanded_r70 | 0 | 70 | 19,766 |

Basis excludes the 5th, 10th, 15th, 20th and 25th demonstrations, i.e. zero-based
episode IDs `4,9,14,19,24`. Included IDs are
`0,1,2,3,5,6,7,8,10,11,12,13,15,16,17,18,20,21,22,23`.
Overlap sources use all 50 episodes from `cube_ego_overlap` or `cube_arx_overlap`.
Expanded uses even IDs `0,2,...,98` for ego and odd IDs `1,3,...,99` for real
from `/mnt/data/xule/Data_TATE_1021/cube_arxego_expanded`.

## Labels and correction

The dedicated builder reuses `training/build_arx_cotrain_datasets.py`'s
DatasetWriter, real FK, quaternion continuity, video association and masks.
It directly serializes ego EEF, avoiding an IK/FK approximation roundtrip.
Real labels come from measured joints and FK. LeRobot v2.1, train-only,
30 fps, no camera dropout, 16-D EEF state/action, right arm active. Left arm
uses canonical identity pose and false loss masks. Ego images expose head
only; real images expose head/left/right. Real gripper threshold is -2.6;
ego preserves WiLoR/Hand2Gripper binary grasp labels.

Actions are next-source-frame EEF: action[t] = state[t+1]. Each source loses
one final training row; its video retains that frame as the final action target.
All 100 ego episodes had valid observations; no splitting or imputation was
needed, so requested source counts equal output episode counts.

`none` means raw WiLoR EEF, not raw stationary robot-joint labels recorded
during human demonstrations. `tate` means shared phase **coordinate-median**
translation, matching the visualized pilot. Models are independently refitted
for overlap and expanded using only the selected 20 basis demonstrations plus
the respective 50 unpaired ego trajectories. The excluded five basis episodes
and all overlap/expanded robot references do not enter correction fitting.

Five phase boundaries: start/open/close/release/end; 81 phase samples.
Offset = median(real positions) - median(ego positions), per phase and axis.
Linearly interpolate the offset onto each episode's native phase/time axis and
add it to the original native position. Preserve native orientation, gripper,
frame count and videos. This is position-only correction, not the older
position-plus-global-rotation method or SceneBridge.

## Reproduction and provenance

Builder: `training/build_cube_1021_datasets.py`.
Verifier: `scripts/verify_cube_1021_datasets.py`.

```bash
cd /mnt/data/xule/TATE
thirdparty/openpi/.venv/bin/python training/build_cube_1021_datasets.py
thirdparty/openpi/.venv/bin/python scripts/verify_cube_1021_datasets.py
```

The builder uses existing EEF caches, refuses incomplete existing outputs and
does not overwrite raw data. Completed dataset directories contain
`cube_1021_manifest.json` and `cotrain_provenance.json`, with explicit source
roots/IDs, fingerprints and correction parameters. Output is staged in a
`.building` directory before rename. The original cotrain builder's preexisting
gripper-threshold changes were preserved.

Remote audit root: `/mnt/data/xule/TATE/outputs/cube_cotrain_1021/`.
Includes `preflight.json`, `overlap_r20_translation.json`,
`expanded_r20_translation.json`, `datasets_summary.json`, `verification.json`,
preprocessing job records and build/validation logs.

Independent verification passed for all 440 episodes and 1,320 video files:
source cohorts, excluded basis IDs, frame counts, video opening/first-frame
decode/frame-count metadata/fps, t-to-t+1 alignment, binary grippers,
quaternion norms, image and arm masks, and equality of real/rotation/gripper
labels between corrected and uncorrected variants. Video checking does not
decode every frame. An additional native EEF comparison checks raw ego state
and next-frame action positions/gripper labels for all 100 source episodes.

## 81-node continuous orientation datasets (2026-10-25)

Generated on `root@8.160.160.64:1020`, under
`/mnt/data/xule/TATE/outputs/lerobot/local/`:

| Dataset | Ego / real episodes | Training frames |
| --- | --- | --- |
| cube_expanded_e50r20_tate_all81 | 50 / 20 | 19258 |
| cube_overlap_e50r20_tate_all81 | 50 / 20 | 19801 |

Reproduce with `thirdparty/openpi/.venv/bin/python training/add_cube_phase_orientation81.py`
from `/mnt/data/xule/TATE`. The builder refuses existing destinations.

Position corrections are inherited from the position-only `_tate` parents.
Orientation is the product of two RotationSpline curves in physical seconds:
the original 81 phase-resampled source rotations and the 81 right-side bias
rotations. Evaluate the product at original frame timestamps, make quaternion
signs continuous, and rebuild next-frame actions and state/action statistics.
This matches `81_continuous` in the four-way comparison, including source
trajectory interpolation. Continuity describes the generating curve; exported
labels are discrete samples, and angular speed is not explicitly bounded.

Expanded reuses the frozen mode-matched bias (25 edge-aligned ego and 20 basis
real episodes); overlap uses all 50 ego and the same 20 basis episodes.
Expanded paired robot GT is not read during generation. Expanded output curves
match the saved comparison predictions within 6.92e-16 rad.

Both datasets passed source integrity, unchanged positions/grippers, unit
quaternions, next-frame action alignment, and statistics checks. All 20 real
parquet files per dataset remain byte-identical to their parents; all 210
videos per dataset are unchanged. Existing datasets are preserved.
Each output contains `orientation_validation.json` and correction provenance;
the aggregate report is `outputs/cube_rotation_20261025/all81_datasets_validation.json`.
