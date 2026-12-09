# Rotation interpolation comparison

Frozen expanded mode-matched model: 20 basis and 25 matching-mode ego fit the
bias; all 50 ego are evaluated against adjacent real references. No refitting.
The previously inspected GT mode labels define two reporting strata, not fitting
inputs. These remain development results, not a new blind holdout.

Implementation: `scripts/compare_cube_rotation_interpolation.py`.
Remote output: `/mnt/data/xule/TATE/outputs/cube_rotation_20261025/interpolation_comparison`.

## Controlled protocol

Compare 5/81 correction knots with Slerp/RotationSpline. Each episode's 81 phase
samples are mapped to its physical timestamps. Both source and correction
interpolators operate in seconds, avoiding derivative jumps caused by composing
a phase spline with a piecewise-linear phase-to-time map.

All four arms use a common RotationSpline through the original 81 source
orientations. Final orientation is R_source(t) B(t). When both factors use
RotationSpline the product has continuous angular velocity. This is a continuous
reconstruction through the 81 source samples, not a guarantee that arbitrary
untouched native WiLoR frame sequences already have continuous angular velocity.
It does not impose speed, acceleration, collision or IK limits.

Evaluate 801 equally spaced phase points per episode; GT uses the same Slerp
reference construction for all arms. Episode means are weighted equally and
validity masks applied. At 81 correction knots Slerp and RotationSpline coincide,
so evaluating only the original grid would hide their between-knot differences.
Native-time interpolation and the common source reconstruction explain small
changes from previously reported 81-point results. No existing training dataset
has been replaced by this experiment.

## Mean SO(3) geodesic errors (degrees)

| Method | Aligned path | Aligned grasp | Aligned release | Rotated path | Rotated grasp | Rotated release | All path |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw (common reconstruction) | 23.137 | 18.789 | 17.282 | 24.595 | 19.470 | 20.136 | 23.866 |
| 5 + Slerp | 14.496 | 8.109 | 7.261 | 17.158 | 12.341 | 8.686 | 15.827 |
| 81 + Slerp | 9.388 | 8.109 | 7.261 | 13.104 | 12.341 | 8.686 | 11.246 |
| 5 + continuous | 14.210 | 8.109 | 7.261 | 17.113 | 12.341 | 8.686 | 15.661 |
| 81 + continuous | 9.389 | 8.109 | 7.261 | 13.111 | 12.341 | 8.686 | 11.250 |

Aligned: ego 0,2,...,48 (25); rotated: ego 50,52,...,98 (25).
Grasp/release values match because these are shared interpolation knots.

## Actual-time angular velocity audit

Finite differences of final composed rotations are evaluated on both sides of
every internal source knot; all correction knots are included. Maximum norm of
the difference across all episodes, rad/s:

| Method | epsilon 1e-4 s | epsilon 1e-5 s | Mean of episode speed P95 (rad/s) |
|---|---:|---:|---:|
| 5 + Slerp | 0.332152 | 0.332166 | 0.932564 |
| 81 + Slerp | 1.310438 | 1.310389 | 1.627219 |
| 5 + continuous | 0.005415 | 0.000542 | 0.893131 |
| 81 + continuous | 0.005940 | 0.000595 | 1.707394 |

Continuous-model finite-difference discrepancies shrink approximately tenfold
with a tenfold epsilon reduction. They are numerical estimates, not residual
mathematical jumps. Continuous interpolation does not imply lower speed:
81-knot spline slightly increases this speed summary compared with Slerp.

Recommendation: 81-knot RotationSpline is the current candidate when preserving
81-knot accuracy and angular-velocity continuity is the objective. It has not
been shown to improve downstream policy success or outperform Slerp in accuracy.
