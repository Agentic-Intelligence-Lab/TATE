# Expanded cube pilot — 2026-10-23

Status: initial diagnostics, not a completed robust calibration method.

Server: root@8.160.160.64 port 1017. Dataset directory is actually
`/mnt/data/xule/Data_TATE_1021/cube_arxego_expanded`.
User confirmed the camera did not move and repository calibration applies.
Metadata: basis 25 episodes/6261 frames; expanded 100 episodes/28972 frames,
640x480 RGB at 30 fps. Joint/gripper motion verifies ego episodes 0,2,...,98
and robot references 1,3,...,99. All 50 ego EEF and 25 basis FK were generated.

Remote artifacts: `/mnt/data/xule/TATE/outputs/expanded_cube_20261023`.
`prepare.py`, `jobs.json`, `pairing_verified.json`, `basis_fk/`, `real_fk/`,
`preprocess/`, and logs preserve preparation evidence. Expanded robot FK is
evaluator-only. No robot was commanded.

The pilot fixes 30 development pair IDs using numpy seed 20261023 and reserves
20 untouched reference pairs in `ray_pilot_v1/protocol.json`. All 50 ego enter
source statistics: this is transductive calibration. Predictions are written
before development reference trajectories are loaded. Basis/ego event checks
accepted all 25/50 in the translation pilot.

## Development results

Mean Euclidean position error, cm, on the 30 development pairs:

| Method | Phase path | Grasp | Release |
|---|---:|---:|---:|
| Raw | 13.785 | 11.936 | 13.325 |
| Calibrated ray + robot phase height prior | 14.153 | 12.462 | 13.603 |
| Shared global translation | 7.549 | 4.169 | 5.829 |
| Shared endpoint-derived translation | 8.998 | 5.711 | 9.542 |
| Shared phase translation | 4.169 | 4.321 | 2.367 |

Translation fit is `median(basis, episode axis) - median(ego, episode axis)`
per phase, with global and endpoint reductions as ablations. It preserves
between-episode position differences at every phase but confounds domain bias
with placement-distribution mean differences. It is a baseline, not evidence
of identified metric correction. Orientation is unchanged in these pilots.

Development-only diagnostic: projecting each paired reference point onto the
raw EEF camera ray still leaves mean error 12.402 cm. This is an oracle bound
for fixed-ray correction under the supplied coordinates, not a trainable method.
It does not establish whether transverse error comes from WiLoR, calibration,
hand-to-gripper geometry or differences between human and robot paths.
Mean development reference-minus-ego displacement is approximately
[0.09027, 0.01843, 0.06389] m.

The ray model uses rays through raw TCP positions, not independently observed
hand pixel keypoints. A full image-constrained method must account for the
hand-to-TCP offset and cannot equate these rays without validation.

## Outstanding work

Audit camera/TCP transforms and hand-to-gripper offsets; derive independent
image reprojection constraints. Implement the full contact-relative task prior
and coupled orientation constraints from `expanded_cube_method_design.md`.
Add SceneBridge/fixed-anchor comparisons on exactly this data and development
cohort, native-frame export and verification, uncertainty/coverage diagnostics.
Only then freeze a final candidate and evaluate untouched references once.
Cross-camera and cross-robot robustness remain untested.
