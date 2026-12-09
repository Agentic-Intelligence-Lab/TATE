# Bowl 1027 calibration and datasets

Source root: `/mnt/data/xule/Data_TATE_1027`; server SSH port 1017. Task: pick the yellow bowl and stack it on the pink bowl, right arm. Source cohort: basis20; overlap ego50 and real50; expanded ego even IDs 0..98 and adjacent real odd IDs 1..99.

Pipeline: `training/build_bowl_1027.py`, adapted from the established cube1027 pipeline. Scene feature slots retain historical names: red = yellow moving bowl; blue = pink target bowl. Detector: `scripts/paired_bowl_extract.py`, checked on initial images before fitting. No GT EEF error is used to tune detector thresholds.

Robot grip labels use the repository's prior bowl rule `raw > -1.65`, with strict comparison recorded in provenance and metadata. The 20 basis episodes were checked for the expected three open/close/release transitions and successful scene detection. Ego labels preserve finger-center grasp hysteresis from existing WiLoR preprocessing. Real EEF labels come from measured joints and FK; ego EEF is exported directly without an IK round trip.

Position methods: shared-phase coordinate-median translation, original SceneBridge defaults, and calibrated-ray Contact with effective contact heights/offsets fitted on basis20. Contact fixed-height versus heightfit is selected by basis-only leave-one-out error. It uses the repository camera calibration but no supplied object dimensions or independent table plane.

Orientation: original ego orientation for `none` and `tate`; 81-node shared right-multiplicative correction with physical-time RotationSpline for `tate_all81`, `bridge_all81` and `contact_all81`; original SceneBridge orientation transport, interpolated with physical-time RotationSpline, for `bridge_pose`. Means and mode selection are estimated using basis20 and unpaired source ego50 only.

Models and predictions are saved and hashed before reference robot EEF trajectories are read by the evaluator. Expanded uses adjacent paired real references. Overlap uses five independently identified initial placement groups, comparing each ego to the real demonstrations in its group; no exact trajectory pairing is assumed. All methods use the same 81 phase nodes. Results are development evidence, not policy-training success measurements.

Output root: `/mnt/data/xule/TATE/outputs/lerobot/local`.

Three real-only datasets: `bowl_basis_r20`, `bowl_overlap_r70`, `bowl_expanded_r70`.

For each of `overlap` and `expanded`, six mixed datasets use prefix `bowl_{group}_e50r20_` and suffixes `none`, `tate`, `tate_all81`, `bridge_all81`, `contact_all81`, `bridge_pose`. This gives 15 configurations in total. All are train-only, no camera dropout, 16-D EEF labels, next-frame actions, with ego head-only image masks and real head/left/right masks. Real-only cohorts remain measured robot FK without correction. Existing outputs are preserved.

Generated model, evaluation and dataset manifests are under `/mnt/data/xule/TATE/outputs/bowl_1027`. Independent verifier: `scripts/verify_bowl_1027.py`. This document records the protocol; completion and metrics are established by generated reports.

## Missing observations and frame alignment

Overlap has four ego episodes with missing hand reconstructions (3,21,38,44); expanded has six (6,44,50,52,58,60), including a leading missing interval in episode44. Source demonstrations are preserved, but invalid frames and transitions into them are excluded from training. Each valid contiguous run is exported as a separate LeRobot episode. Thus source budgets E50+R20 do not necessarily equal 70 output episodes. Dense calibration trajectories use source-only interpolation; path evaluation excludes source interpolation gaps longer than 0.25 seconds, with the same observation mask for every method. Contact event metrics use the event frames.

Split videos are encoded from exact source-frame intervals on a 30 Hz clock using the existing `exact_video_segment` helper; clips are cached across configurations. Each clip retains the trailing frame that supplies the last next-frame action target. The independent verifier checks clip frame counts and first/last image content against the source in addition to label alignment.
