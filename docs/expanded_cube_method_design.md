# Expanded cube: geometry-constrained task-prior calibration

Status: proposed method, not yet validated on Data_TATE_1021.

## Data boundary

Fit: 25 cube_arx_basis robot demonstrations and the 50 ego demonstrations in
cube_arx_ego_expanded. Verify episode roles using joint/gripper motion, not just
parity. Adjacent ego/robot pairing supplied by the user is evaluator-only.
Keep expanded robot FK, images and pairing out of fitting and parameter choice.
Any iterations informed by expanded errors are development experiments, not a
blind test. Predeclare a final untouched pair cohort before viewing errors.

## Identifiability and scope

Basis demonstration support is not robot reachability. Do not squeeze expanded
contact positions into its bounding box or match marginal position covariance.
RGB hand reconstruction error may include scale, ray depth, orientation, and
camera calibration bias; audit these separately rather than assuming depth alone.
Cross-camera deployment needs a metric frame bridge: calibrated camera pose and
intrinsics plus a support plane, or equivalent known geometry. Unknown camera
pose/scale cannot be recovered uniquely from unpaired task trajectories alone.
Learning task shape and transferring task placement are separate operations.

## Proposed estimator

1. Recover ego image rays and WiLoR depth/confidence, camera intrinsics, and
   independently calibrated camera-to-table geometry. Do not use expanded robot
   demonstrations to estimate this geometry. If unavailable, report the missing
   gauge and evaluate a clearly labeled same-calibration prototype only.
2. Infer start/open/grasp/release/end and retain timing and observation masks.
   Repeated events and uncertain contact timing require explicit uncertainty or
   exclusion; do not force an ambiguous episode into five boundaries.
3. Fit a task prior to basis FK in a metric table/task frame. Separate per-episode
   grasp/release placement from contact-relative motion. Preserve metric height;
   use regularized phase-wise mean and low-rank residual shape, with leave-one-
   robot-out choice of rank and penalty. Avoid normalizing near-zero transport
   distances. For cube, estimate contact-height distributions and orientation
   priors, with robust losses and uncertainty. Initial implementation is single
   arm, one task; joint position/orientation constraints need explicit modeling.
4. Correct ego with low-dimensional camera-depth variables: positive global depth
   scale, depth offset, and a smooth low-amplitude phase-dependent depth residual.
   Backproject using calibrated rays. Permit small transverse displacement under
   a stronger image reprojection penalty, since WiLoR pixel estimates also err.
   Share systematic parameters across ego episodes; shrink per-episode terms.
5. Optimize robust weighted reprojection, depth-change regularization, contact
   height, contact-relative task-shape likelihood and temporal smoothness.
   Treat per-episode grasp/release XY as free placement variables constrained by
   that episode's independent image/geometry evidence, not the basis XY hull.
   Use physical reachability only if the robot model is available. Include
   contact-relative orientation and position-orientation consistency; an SO(3)
   prior alone does not establish grasp feasibility.
6. Restore native timing and retain original invalid masks. Check contact error,
   reprojection drift, acceleration, IK and collision independently. Do not imply
   that a smooth Cartesian result is executable. Flag unsupported geometry,
   poor conditioning and high uncertainty instead of forcing a correction.

An illustrative objective is

    L = L_reprojection + L_depth_regularization + L_contact_plane
        + L_contact_relative_task_shape + L_orientation_contact
        + L_temporal + L_reachability_if_available.

Weights must use observation/prior uncertainty and basis-only validation, not
expanded robot errors. Check Jacobian conditioning and multiple initializations:
depth scale and offset can otherwise trade off with placement and task shape.

## Validation plan

Audit dataset counts, roles, timestamps, camera profiles/extrinsics, task event
health, existing FK/EEF caches and coordinate conventions before preprocessing.
Freeze training inputs, model, code and predictions with hashes before evaluator
access. Save a manifest identifying all calibration sources and exclusions.

Baselines: raw WiLoR; fixed-anchor correction; current SceneBridge; task-relative
prior without ray constraints; geometry-only depth correction. Ablate shared vs
per-episode correction, contact constraints, task prior and uncertainty weighting.

Report paired grasp/release and phase-path errors, SO(3) angle, per-episode
distributions and bootstrap intervals. Report image reprojection drift, geometry
violations and failure rate alongside errors. Stratify by in-support/out-of-
basis-support contact positions using evaluator-only GT. Measure preservation of
expanded spatial extent and displacement direction, not just mean error.

Use basis leave-one-out to test task prior and held-out synthetic ray-depth
perturbations to test recovery, explicitly labeling synthetic results. Real
cross-camera/cross-robot claims require independently calibrated held-out camera
or robot recordings; this cube experiment alone cannot establish them.

## Main risks

Contact plane alone cannot resolve every trajectory depth; contact timing and
TCP-to-hand offsets may bias constraints. Shape priors can suppress legitimate
new motion. Low-rank priors trained on 25 local examples may not extrapolate.
Occlusion, hand orientation errors and moving cameras require separate treatment.
Metric geometry is a required source of information, not removed by the method.
