# TATE stack-cube ARX deployment

The control panel is a separate user service on the ARX host, listening at
`127.0.0.1:8089`. The existing Fold Box console remains on 8088. Forward the
loopback port over SSH and open `http://127.0.0.1:8089`:

```bash
ssh -L 8089:127.0.0.1:8089 qijun@192.168.2.181
```

Enter the checkpoint **directory on the ARX host** in the page's Checkpoint field.
The default is:

```text
/home/qijun/models/TATE/openpi_checkpoints/arx_eef/stack_cube_cotrain_camdrop_pi05_bs16/2857
```

Place a **completed** `model.safetensors` and `norm_stats.json` directly in that
directory. The previous `assets/local/arx_eef_stack_cube_cotrain_camdrop_train/`
layout remains supported when no flat `norm_stats.json` is present. Other paths
can be selected for checkpoints trained with the same ARX EEF model and asset id.
The page checks the safetensors header against the file length;
OpenPI performs the actual model load. For the default checkpoint, the known
size is 7,473,091,464 bytes and SHA-256 is
`0085595d0582d397737a813da06be505dca8040034397cb578d218c803fb1bc5`.
The PaliGemma tokenizer under `/home/qijun/.cache/openpi/big_vision/` is already
on the ARX host.
An incomplete `model.safetensors.partial` does not count as the model.

The deployment scripts use the repository containing them as `TATE_APP_ROOT` by
default. After cloning TATE to `/home/qijun/TATE`, start the page directly with:

```bash
cd /home/qijun/TATE
./deployment/run_ui.sh
```

The existing OpenPI checkout remains at `/home/qijun/models/TATE/openpi`. It is
separate from the TATE repository and can be reused after cloning. To install or
refresh its isolated inference environment with Python 3.11, matching training,
without changing the ARX SDK environment:

```bash
cd /home/qijun/TATE
TATE_OPENPI_ROOT=/home/qijun/models/TATE/openpi \
  ./deployment/install_openpi_env.sh
```

For a persistent user service, copy `deployment/tate-arx-ui.service` to
`~/.config/systemd/user/`. Its default checkout location is `%h/TATE`, namely
`/home/qijun/TATE` for user `qijun`.

The model-load and dummy-image inference buttons are optional. Preparing a real
session loads the model, observes the live cameras and right-arm state, and
shows the first guarded target. Send `RUN` after reviewing that target.
The preparation phase does not send
joint or gripper motion commands. Hardware execution is right-arm-only, defaults
to an action pacing limit of 5 Hz and 50 actions per inference, and stops after
five minutes. On the training L20Y, dummy-image inference without Torch
compilation took 1.09 seconds, so the actual inference rate is lower than the selected limit.
The console's gripper threshold defaults to `0.5`: a predicted continuous grasp
value greater than this value commands closure; otherwise it commands opening.
An out-of-workspace TCP target is not sent to the robot. The runner logs
`SINGLE_WORKSPACE_SKIPPED` (or `BIMANUAL_WORKSPACE_SKIPPED`), discards the
remaining action chunk, and infers again from a fresh observation. IK no-solution
results still skip individual steps; other safety and hardware errors retain
their existing stop/hold behavior.
The console persists runner and policy output in a timestamped file under
`/home/qijun/TATE/logs/` by default. Set `TATE_LOG_DIR` before starting the
service to store these logs elsewhere.
Pause, stop, and the existing ARX reset wrapper are available on the page. The hardware
wrapper takes the shared arm lock and restores the original ARX data and button
services when the session exits.

The controls remain disabled while the model or OpenPI environment is missing.
The page and camera previews can be inspected before transferring the model.

### Inference camera views

The 8089 console has a **仅使用 HEAD 视角推理（关闭腕部视角）** switch.
It is off by default (HEAD + both wrists). When enabled, single-arm and bimanual
inference read only HEAD; both wrist images are black with `image_mask=[true,
false, false]`. Wrist availability and synchronization do not gate HEAD-only
inference. The camera capture service can still run all cameras; this switch
selects the policy inputs. Collection output is unchanged.

Choose the switch before preparing a session. During execution it is disabled;
after ending the test, change it in the holding state and prepare again to apply
it to the next inference round. The browser remembers the selection. The CLI
equivalent is `deployment/run_policy.sh --execute --head-only`.

### Checkpoints with proprioceptive state tokens

In the 8089 Checkpoint section, **本体感知输入** selects `auto`, `on`, or
`off`. Load the checkpoint again after changing this option. Camera view
selection is independent. Both arm modes keep the same 16-D state contract:
`[left xyz, left qxyzw, left gripper, right xyz, right qxyzw, right gripper]`.
Bimanual execution sends both measured TCP states; right-arm execution uses
`[0,0,0,0,0,0,1,0]` for the left arm. Normalization and state tokenization run
inside the trained policy's input transforms.

`auto` reads `inference_config.json`, or the original training `metadata.pt`
(`config.model`) if no sidecar exists. Without either file it retains the
legacy state-disabled behavior. For a new state-enabled checkpoint copied as
only `model.safetensors` and `norm_stats.json`, select **开启状态 token** or
include this sidecar alongside the weights:

```json
{"pi05": true, "discrete_state_input": true, "max_token_len": 200}
```

Copy `max_token_len` from the training model configuration if it differs. Keep
`metadata.pt` only from your training run. A manual choice conflicting with
saved configuration fails loading instead of silently changing the contract.
Mode/configuration changes invalidate the loaded-policy cache. CLI use:
`python deployment/serve_policy.py --state-input on --mode serve` (or set
`TATE_STATE_INPUT=on`). Old state-free checkpoints should use `auto` or `off`.

### Grasp wait barrier

In the 8089 Run section, **启用抓取等待** is off by default. When enabled,
an open-to-close command event first holds the measured arm joints, closes the
gripper, waits for the configured duration (default 0.5 s, range 0.05–5 s), then
executes the closing step's pose and continues the same action chunk. Persistent
closed commands do not retrigger the delay; a later open-to-close transition
does, including across inference chunks. On startup the current gripper feedback
initializes the open/closed state. Bimanual execution holds both arms whenever
either gripper begins closing. The hold target is captured once and does not
track encoder drift.

**等待后重新推理** is also off by default. Enable it to discard the rest of the
chunk after waiting and infer from a fresh observation instead of executing that
chunk's closing pose. These options apply independently of HEAD-only and state
token settings. Change them before preparing a session or in the holding state,
then prepare again. The CLI equivalents are `--grasp-wait`,
`--grasp-wait-seconds 0.5`, and optionally `--grasp-wait-replan`.

The timed wait does not verify object contact or successful grasping. Stop,
pause, runtime limits and robot faults remain checked while waiting. Resuming
an interrupted wait in the same execution round repeats the full delay before
allowing motion. IK/workspace-rejected steps never initiate a grasp wait.

### Gripper feedback label threshold

The Run section exposes **本体反馈闭爪判定阈值（raw）** and a **闭爪判定比较符**
selector (`>` / `>=`). These encode measured gripper feedback into the model's
binary state, independently of the existing prediction/action threshold (0–1).
Defaults remain `raw >= -2.6` for compatibility. The stated 1103 and calibration
bowl/hanging recipes require `raw > -1.65`; cube/drawer/cola use `-2.6`, with the
comparison taken from the specific export recipe. Calibration-native per-record
debounce exceptions are not reproduced by a scalar threshold alone.

Both single-arm and bimanual observations and per-step TCP feedback use the
selected rule. Single-arm left placeholders remain fixed. Grasp wait's initial
open/closed classification uses the same settings; subsequent events track
actual commands. Comparison uses float32 on both sides, matching the exporters'
float32 joint arrays, including exact-boundary behavior. Settings apply on
Prepare, including Resume from hold. CLI flags: `--gripper-feedback-threshold
-1.65 --gripper-feedback-comparison gt` (or `gte`).

### Evaluation HEAD videos

Every successful Prepare action automatically begins a separate HEAD recording,
including preparation, MOVE/RUN confirmation waits, pauses and grasp waits.
End Test stops and finalizes the video. Preparing again from hold starts a new
file. Checkpoint loading, smoke inference and Reset do not start a recording.
Automatic hold, process exit and console shutdown also finalize an active file.
If recording cannot start, preparation is rejected before motion is authorized.

Default destination (date evaluated in Asia/Shanghai at recording start):
`/home/qijun/TATE_eval/YYYY-MM-DD/<selected-checkpoint-folder>/HHMMSS_microseconds_unique_head.mp4`.
`TATE_EVAL_ROOT` overrides the root. Videos are 640×480 at 30 FPS using MPEG-4
Part 2 in MP4. A JSON sibling records checkpoint, start/end timestamps, frame
count, missing-frame count and errors. The console shows the path and status.
Files use `.partial.mp4` until finalized, so interrupted unfinished files remain
identifiable; abrupt SIGKILL/power loss cannot guarantee an MP4 is finalized.

A separate runner thread continuously publishes HEAD while it owns cameras;
recording does not depend on how frequently the policy infers. The UI recorder
uses this feed or the idle collection feed, never opening another camera owner.
During camera handoff or lost frames (>0.5 s old), a marked unavailable frame
preserves the recording timeline instead of silently trimming those intervals.
