# Cube phase rotation experiment — 2026-10-25

Server port 1020; artifacts `/mnt/data/xule/TATE/outputs/cube_rotation_20261025`.
Entry point: `scripts/evaluate_cube_phase_rotation.py`.

Fit uses basis IDs 0..24 excluding 4,9,14,19,24, and each group's 50 ego
trajectories. No paired expanded robot references enter fitting. Overlap and
expanded models are independently fitted. Pose convention and phase extraction
are inherited from the existing FK/EEF pilot loader. Rotation means are SciPy
chordal SO(3) means, not coordinate-wise quaternion means.

At phase s, B(s)=mean(E(s))^-1 mean(R(s)); apply R'=R B(s).
The predeclared primary uses only knots 0,20,40,60,80 and Slerp between them.
Global uses the mean of all 81 bias rotations; dense applies all 81 independently
estimated biases. Positions and grippers are unchanged. Output rotations stay
on SO(3), and a shared right multiplication preserves between-episode angular
distances at a given phase. Slerp is continuous but need not have continuous
angular velocity at knots. None of these methods guarantees contact feasibility.

Model/protocol/prediction hashes were saved before reading paired references.
All source ego trajectories enter fitting (transductive). The previous 30/20
reference split is reported separately. After this evaluation the 20 references
have been inspected, so further tuning must not call them a fresh blind test.
Overlap has no confirmed per-episode pairing and is not given paired GT scores.

## Expanded results (degrees, 50 pairs)

| Method | Whole phase path | Grasp | Release | Episodes with improved path |
|---|---:|---:|---:|---:|
| Raw | 23.9316 | 19.1297 | 18.7088 | — |
| Global rotation | 22.6884 | 12.3975 | 19.7531 | 40/50 |
| Five-knot Slerp (primary) | 19.4639 | 24.0356 | 9.5658 | 48/50 |
| Dense phase bias | 14.7828 | 24.0356 | 9.5658 | 50/50 |

The primary mean path improvement has paired episode-bootstrap 95% interval
[3.7792, 5.1012] degrees. Metrics use SO(3) geodesic angle and independent event
phase normalization, not physical frame synchronization. Valid masks are applied.

## Previously reserved 20 references

| Method | Whole phase path | Grasp | Release |
|---|---:|---:|---:|
| Raw | 24.2991 | 20.1577 | 19.2089 |
| Global | 23.0814 | 13.1650 | 20.6778 |
| Five-knot Slerp | 19.7315 | 24.6758 | 10.5545 |
| Dense | 15.3719 | 24.6758 | 10.5545 |

## Interpretation and delivery

Phase correction improves path/release but worsens grasp. Basis-vs-expanded
robot mean orientation gap at grasp is 22.3894 degrees (start: 1.0788; release:
7.2282). Raw ego mean vs expanded GT mean at grasp is 17.9038 degrees. These
diagnostics support a target-distribution mismatch; they do not distinguish
object position, grasp strategy, and event timing as its physical cause.

Do not promote a phase model to the training datasets based on whole-path
improvement alone. No existing dataset was overwritten; models and 81-point
predictions are experimental outputs. Global-at-grasp/dense-elsewhere would be
a new GT-informed candidate requiring new validation, not a prevalidated fix.

Known constant right-bias recovery passed (<1e-8 degree); quaternion artifact
roundtrip and determinant checks passed. Native-frame export, angular-speed
audit, IK and downstream policy success have not been evaluated.

Next methodological requirement: distinguish shared hand/gripper orientation
bias from task-dependent robot grasp orientation. A global local-frame bias
can be calibrated from matched semantic constraints, while contact-dependent
orientation needs task/geometry support and uncertainty, rather than blindly
forcing all grasps toward the local basis distribution.

## Object-orientation mode diagnosis and exploratory correction

User disclosed basis objects are edge-aligned, while half the expanded objects
are rotated 45 degrees. Initial ego image montage confirms a visible change
between ego 48 and 50. GT grasp-rotation clustering independently yields pairs
0..24 and 25..49 (25 each). Relative to basis mean grasp orientation, the two
groups differ by 2.8963 and 42.1944 degrees; the latter is predominantly a
world-Z rotation (relative rotation vector [5.46,-1.51,-41.81] degrees).

New exploratory fit clusters *ego grasp rotations only*, selects the cluster
whose mean is closest to basis mean, and estimates the shared phase bias using
only those 25 ego trajectories and the 20 basis trajectories. It applies the
same right-multiplicative bias to all 50 ego. GT labels are not used to select
the source cluster. This recovers ego 0,2,...,48 without hard-coded episode IDs.
The prototype runs in a diagnostic process that also loads GT; this is a code-
level input dependency distinction, not strict access isolation or blind testing.

| Method | Path deg | Grasp deg | Release deg |
|---|---:|---:|---:|
| Raw | 23.9316 | 19.1297 | 18.7088 |
| Mixed-source five-knot correction | 19.4639 | 24.0356 | 9.5658 |
| Mode-matched global | 20.8565 | 11.0273 | 19.3403 |
| Mode-matched five-knot | 15.8125 | 10.2249 | 7.9740 |
| Mode-matched dense | 11.2632 | 10.2249 | 7.9740 |

Five-knot grasp error by GT diagnostic group: aligned 18.7893 -> 8.1086 deg;
rotated 19.4701 -> 12.3413 deg. Dense path errors: aligned 9.4135 and rotated
13.1128 deg. The new method is GT-informed development after inspecting the
previous results, not a fresh held-out confirmation. Native-frame kinematics,
policy performance and cross-camera generalization remain untested.

Why this preserves yaw: for a world-frame object rotation Q and local tool
bias B, (Q R) B = Q (R B). Matching source/target task modes before estimating B
avoids mistakenly including the source mixture's object-yaw mean in the bias.
This assumes a shared right-multiplicative bias across modes. It may fail for
view-dependent reconstruction error, noncommuting/world-frame bias, occlusion,
overlapping modes, or incorrect nearest-mode identification. A stronger method
uses independently estimated object/task frames to normalize rotations and
reconstruct each episode in its own object frame; cube symmetry must be handled.

Artifacts: `orientation_cluster_diagnostic.json`, `mode_model.json`,
`mode_results.json`, `mode_predictions.npz`, `initial_ego_montage.jpg`, and the
two archived exploratory scripts `rotation_diagnose.py`, `rotation_mode_fit.py`
under the same server output directory. Existing training datasets unchanged.
