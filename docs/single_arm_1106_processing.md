# 1106 single-arm processing

Server: `root@8.130.10.129:1021`; repository: `/mnt/data/xule/TATE`.
Sources: `/mnt/data/xule/Data_TATE_1103/{cube,bowl,hanging}_1106`.
Each source has 120 real and 120 ego episodes; active arm is right.

The adjacent cube pair 91 is reversed: original episode 182 is ego and 183
is real. Joint signals and initial head-camera frames confirm this. All
processing reads the explicit IDs in each task's `pairing.json`; source data
is not renamed or modified. Other adjacent pairs have real then ego ordering.

The new server exposes one GPU. The detached preparation supervisor runs four
workers, processing cube, bowl, and hanging in sequence. The independent
pipeline supervisor fits/evaluates and builds datasets as soon as each task's
GPU stage finishes. Both ignore SIGHUP, use detached children and checkpoints,
and continue when the client disconnects or sleeps.

Preparation: `scripts/prepare_single_arm_1106.py`.
Full pipeline: `scripts/finish_single_arm_1106.py`.
Logs and status: `outputs/scenebridge_1106/`; per-task pipeline status is
`{task}/pipeline_status.json`, GPU progress is `{task}/preprocess_status.json`.
After completion the report is `outputs/scenebridge_1106/report.md`.

SceneBridge fits position and SO(3) orientation using nested random real
subsets of 25/50/75 and seed 1106. DTW evaluation uses the repository evaluator
and reports all eligible pairs, per-run real holdout, and a common 45-pair
real holdout. Ego source fitting is transductive. r50 grasp-event error is
computed at corresponding native first-close frames without DTW.

Dataset ego labels use r50, and only fully observed, event-healthy episodes
without recovered ego events are selected. The recipes are prefixes of one
fixed health-filtered random ordering; no examples are duplicated to meet
counts. Task prompts retain the previous exact texts.

Outputs go to `/mnt/data/xule/TATE/outputs/lerobot/local/`:

- `{task}_1106_e100r0`
- `{task}_1106_e80r20`
- `{task}_1106_e60r40`
- `{task}_1106_e50r50`
- `{task}_1106_e40r60`
- `{task}_1106_e20r80`
- `{task}_1106_e0r100`
- `{task}_1106_e50r50_none`
- `{task}_1106_e50r50_head_only`
- `{task}_1106_e0r100_head_only`

All use a single train split and next-frame EEF actions. Standard ego frames
use head-only images; standard real frames use all three cameras. The two
head_only variants disable wrist masks for both domains and validate that
model wrist image tensors are zero. The none control retains the e50r50
sample IDs but uses the original uncorrected ego poses.

Validation includes saved model/export checksums, reloading corrected EEF,
independent DTW path recomputation, explicit GT pairing checks, source-label
comparisons, metadata/video/statistics checks, actual offline LeRobot loading,
and model input camera-mask checks. Per-task recipe records and validations
are in `outputs/cotrain_1106/{task}/`.
