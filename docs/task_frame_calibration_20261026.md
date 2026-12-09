# Scene-free task-frame calibration: evaluated prototype

Primary implementation: `correction/task_frame_calibration.py`.
Runner: `scripts/evaluate_task_frame_calibration.py`.
Server output: `/mnt/data/xule/TATE/outputs/task_frame_calibration_20261026`.

Fit source and target phase centers with geometric medians. Estimate horizontal
task direction from grasp-to-release center displacement using gravity. Map the
source residual by this rigid task-frame rotation, add the target phase center.
No image features, scale normalization, paired fitting or residual compression
in the primary model. Degenerate horizontal spans below2cm are rejected.
This is a proposed retargeting convention, not a recovered physical registration.

Evaluate on the exact existing81 phase grid. Expanded50 uses paired references;
overlap50 uses same-placement10-reference groups; redcube uses the existing100
source fit and20 target fit, reports heldout80 and the selected training50.
Orientation was not refitted; this study tests position only. All datasets were
previously inspected, hence development evaluation. Model/predictions were saved
before evaluator reference loading. No test-driven parameter selection.

| Method | Expanded grasp cm | Overlap grasp cm | Redcube selected50 grasp cm |
| --- | ---: | ---: | ---: |
| Existing SceneBridge with image features | 2.010 | 0.924 | 1.350 |
| Shared geometric-median correction, no frame mapping | 3.472 | 1.577 | 2.111 |
| Task-frame correction, preserve residuals (primary) | 3.836 | 1.631 | 2.072 |
| Task-frame with fixed0.75 residual retention (ablation) | 4.125 | 1.782 | 2.193 |
| Scene-free residual transport (subsequent exploratory ablation) | 5.498 | 1.248 | 1.856 |

Primary mean path errors:4.041/2.680/2.670cm respectively. Scene-free transport
mean path errors:4.080/2.104/2.240cm. The latter reduces expanded grasp spread to
0.430 times the source spread, losing genuine workspace variation. Overlap spread
ratio1.036, redcube0.940. Fixed hyperparameters use existing SceneBridge defaults;
zero scene covariates make means unconditional. This ablation was formulated
after seeing the primary results and is explicitly exploratory.

Independent source/target permutation error <5e-16m. Independent rigid source and
target transforms, with correspondingly transformed gravity, recover predictions
within8e-16m. Pairwise grasp position distances are preserved by the primary.
These are numerical equivariance checks, not camera or robot generalization tests.

Conclusion: no demonstrated improvement over SceneBridge, and no scene-free
method here meets1--2cm expanded grasp goal. Keep current training datasets.
