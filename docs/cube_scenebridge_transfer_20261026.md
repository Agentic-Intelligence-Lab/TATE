# SceneBridge transfer to cube1021

Use original SceneBridge defaults: rank=6, outside_scale=0.25, shrinkage=0.3.
Fit independently on each group's 50 ego and the same 20 basis episodes
(exclude human-numbered 5/10/15/20/25). All source ego participate, transductive.
Scene covariates: initial red centroid minus blue centroid /100, median of
frames 0/5/10; all detections passed 3px within-video jitter threshold.
Fit and seal predictions before reading expanded GT or overlap real references.
Independent source/target permutation check passed (<1e-8); no GT hyperparameter
selection. These remain development experiments on previously inspected data.

All methods use the same 81 event-phase nodes. Current baseline is sampled from
actual `_tate_all81` labels; do not mix this table with prior 801-point scores.

| Group | Method | Path cm | Grasp cm | Release cm | Orientation deg |
| --- | --- | ---: | ---: | ---: | ---: |
| expanded | raw | 13.696 | 11.723 | 13.373 | 23.932 |
| expanded | shared phase all81 | 4.053 | 3.932 | 2.229 | 11.259 |
| expanded | SceneBridge | 3.201 | 2.010 | 2.017 | 13.066 |
| overlap | raw | 13.072 | 11.042 | 12.573 | 22.734 |
| overlap | shared phase all81 | 2.668 | 1.641 | 1.676 | 7.425 |
| overlap | SceneBridge | 2.045 | 0.924 | 1.129 | 6.474 |

Expanded: exact 50 adjacent-reference pairs. SceneBridge path orientation is
8.418deg for aligned25, 17.714deg for rotated45; rotated grasp worsens to
36.990deg (current baseline12.341deg). Basis lacks rotated demonstrations.
Original SceneBridge has no object-yaw covariate and may compress that variation.

Overlap: exact trajectory pairing is not confirmed. Initial images independently
cluster into five placements. Real counts10each; ego counts10/11/10/10/9.
Same-index scene differences0.19--4.04px except episode17 at24.68px. Manual
inspection of both images confirms its red object starts at different positions.
Use all real trajectories in each ego's independently identified placement group,
10 references each, total500 comparisons, then equal ego means. This estimates
same-placement demonstration agreement rather than strict paired reconstruction.
Order is interleaved, not ten consecutive episodes per placement.

Models, sealed phase predictions, scene audit and complete results:
`/mnt/data/xule/TATE/outputs/cube_scenebridge_20261026/` on port1023.
No existing training dataset was replaced. Recommended candidate: SceneBridge
for positions; retain mode-preserving orientation for expanded. Downstream
policy success and cross-camera robustness remain unevaluated.

## Hybrid training datasets

Built with `training/build_cube_bridge_all81.py` under
`/mnt/data/xule/TATE/outputs/lerobot/local/`:

| Name | Ego / real episodes | Training frames |
| --- | --- | ---: |
| cube_expanded_e50r20_bridge_all81 | 50 / 20 | 19258 |
| cube_overlap_e50r20_bridge_all81 | 50 / 20 | 19801 |

Positions use sealed SceneBridge 81-node predictions, interpolated onto original
frame phases with natural CubicSpline, matching the original SceneBridge native
export. Orientations are copied exactly from the `_tate_all81` parents; both the
source and correction RotationSpline in native seconds remain as previously
validated. Gripper states, all auxiliary columns, real parquet files and videos
are unchanged. Next-frame actions and state/action statistics are regenerated.
No paired GT enters this builder. Completed directories contain
`hybrid_validation.json`; the aggregate report is
`outputs/cube_scenebridge_20261026/hybrid_datasets_validation.json`.
Existing outputs are not overwritten; the builder refuses existing destinations.
