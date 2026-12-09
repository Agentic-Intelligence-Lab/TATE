# Remaining 1103 server pipeline

Server: `root@8.160.160.64`, SSH port `1014`.
Data: `/mnt/data/xule/Data_TATE_1103/{hanging,drawer,cola}1103`.

The server-owned pipeline is running asynchronously. Client sleep or SSH disconnect does not terminate the detached jobs: supervisors have PPID 1, their own session IDs, no controlling terminal, stdin `/dev/null`, and stdout/stderr redirected to server log files. This is not a guarantee against server reboot; completed stage checkpoints and preprocessing caches support restarting after an interruption.

- Hanging: right arm; `hang the cup on the shelf`.
- Drawer: left and right arms independently; `open the drawer and put the object inside`.
- Cola: left and right arms independently; `pick two colas and stack them on the brown box`.

GPU 0 runs hanging, then cola. GPU 1 runs drawer. Each task uses four preprocessing workers. The postprocessing supervisor independently waits for each task to finish, then runs scene/FK extraction, per-arm SceneBridge fitting, native EEF export, paired DTW evaluation, r50 cotrain generation, and offline training-loader validation. Stage failures retry once; preprocessing failures retry twice using the existing cache. Failures and insufficient healthy sample counts are recorded, not silently skipped.

## Processing protocol

- Adjacent real-even / ego-odd pairing verified for all 120 pairs per task.
- Seed 1103, nested 25/50/75 real calibration subsets, default SceneBridge parameters. Every active arm has its own model, phase boundaries and DTW path.
- Left and right corrections are merged into each native-frame EEF JSON. No IK/FK roundtrip for ego.
- Real gripper thresholds: hanging > -1.65, drawer/cola > -2.6. Ten-frame debounce removes transient real gripper runs and is explicitly audited. Cotrain excludes any real episode requiring that debounce.
- Hanging has open–close–open events (81 phase nodes); drawer and new cola recordings have open–close–open–close (101 phase nodes). Cola DTW evaluates from first open through object release (event 2), excluding the terminal fist/close reset. Drawer retains first through last event as in its repository configuration. Every arm is independently aligned and scored.
- Scene features come solely from initial images: hanging cup relative to stand base; drawer green object relative to drawer (shared covariate, independent arm models); cola each arm's can relative to the box. Scene failure on one cola arm does not discard the other arm's valid covariate. No paired reference timing or error is used for scene/phase/model selection.
- Cotrain uses r50 position+orientation corrected ego, complete healthy episodes only, no repaired/invalid ego frames, no camera dropout, one train split. Healthy samples use nested prefixes of the fixed random order. If fewer than 100 healthy ego episodes remain, feasible recipes are completed and the unavailable recipes are marked `needs_attention`; records are never duplicated to meet counts.
- Requested dataset recipes: r100e0, r80e20, r60e40, r50e50, r40e60, r20e80, r0e100. Dataset names: `{hanging,drawer,cola}_1103_r{R}e{E}`.

## Server artifacts and progress

All correction artifacts: `/mnt/data/xule/TATE/outputs/scenebridge_1103/`.
Datasets: `/mnt/data/xule/TATE/outputs/lerobot/`.

- `remaining_pipeline_pid.json`: full pipeline supervisor PID (initially 1904001).
- `remaining_pipeline.log`: supervisor log.
- `remaining_pipeline_summary.json`: final combined status, written once all tasks finish.
- `{task}/preprocess_status.json`, `{task}/pipeline_status.json`: current progress.
- `{task}/geometry.log`, `calibration_evaluation.log`, `cotrain_build.log`, `loader_smoke.log`: stage logs.
- `{task}/{stage}_complete.json`: successful stage checkpoint.
- `{task}/results.json`, `summary.csv`, `per_episode.csv`: per-arm DTW metrics, all-pair / holdout / common-holdout cohorts.
- `{task}/r{25,50,75}/model_{left,right}.json` and `corrected_eef/`: independent-arm models and canonical corrected EEF.
- `{task}/cotrain_selection.json`, `cotrain_summary.json`, `cotrain_status.json`: exact selected IDs, built datasets and any unmet recipes.
- `{task}/independent_validation.json`, `loader_validation.json`: validation results.

Source code: `scripts/prepare_remaining_1103.py`, `scripts/remaining_1103_common.py`, `scripts/extract_remaining_1103.py`, `scripts/run_remaining_1103.py`, `training/build_remaining_1103_cotrain.py`, `scripts/smoke_remaining_1103.py`, `scripts/finish_remaining_1103.py`.

Pre-deployment checks passed on actual completed examples: hanging right, drawer left, and drawer right; each exercised 12 ego / 25 real trajectories through phase sampling, SceneBridge, native interpolation and repository DTW. Scene detection passed all hanging and drawer recordings. Cola episode 183 initially moved/changed appearance within the first ten frames; its affected scene covariate remains explicitly excluded instead of using paired real imagery to replace it.
