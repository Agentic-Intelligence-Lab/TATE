# Piper TCP deployment

Independent right-arm deployment console, English UI with large fonts. Starting
this web server does not load the model or open CAN/cameras.

## Model and pose contract

`config.json` selects `/home/ps/Documents/tate-ckpts/cube_e0r100_state`.
The checkpoint directory must contain `model.safetensors` and `norm_stats.json` at the root (the supplied layout), or the configured
`assets/<asset_id>/norm_stats.json`. Keep the checkpoint's own normalization assets;
do not reuse the earlier model's normalization. The current adapter expects
Pi0.5, horizon 50, 16 output values: left xyz + quaternion xyzw + gripper,
then right xyz + quaternion xyzw + gripper. Left values are ignored. Right pose
is an absolute TCP pose in the Piper right base frame, in metres.

TCP translation is `[0, 0, 0.145]` metres in the **controller end frame**.
There is no additional orientation offset:

```
p_tcp = p_end + R_end @ [0, 0, 0.145]
p_end_target = p_tcp_target - R_target @ [0, 0, 0.145]
```

Feedback, model state, displayed poses, references and tracking errors all use
TCP. Only the SDK command uses the converted end frame, in 0.001 mm and
0.001 degrees. No policy output is passed to JointCtrl. Hold also converts TCP
back to the end frame, so repeated pauses do not accumulate offset.

## First-time checkpoint registration (disk only)

On the Piper host, after code is installed at the following directory:

```bash
cd /home/ps/Documents/tate_deployment
/usr/bin/python3 register_checkpoint.py
```

This validates 16-D normalization fields, reads/hashes the operator-supplied
files and writes `asset_manifest.json` beside the weights. It does not infer
training semantics from weights. The TCP/coordinate/rotation contract above
must agree with training. A later change to model files requires registration
again. This command neither downloads weights nor opens devices.

## Start

```bash
cd /home/ps/Documents/tate_deployment
./run_ui.sh
```

On the Piper computer open http://127.0.0.1:8091.
For a browser on another computer, use a second terminal:

```bash
ssh -N -L 8091:127.0.0.1:8091 ps@192.168.2.121
```

Then open http://127.0.0.1:8091 on that computer. The server binds loopback;
opening `http://PIPER_IP:8091` directly is not supported. Stop an idle server
with Ctrl+C. Do not terminate another user's server or processes to free a port.

## Operator test sequence

1. Position the arm using your usual tooling. Enable the right arm, then stop
   master teleoperation before model control. The console does not auto-enable
   motors or automatically reset/home either arm.
2. Set **Use Proprioception** to match training, then click **Load Checkpoint**.
   For `cube_e0r100_state`, keep it **ON**. This controls Pi0.5
   `discrete_state_input`: ON encodes the normalized measured TCP/gripper state
   into the prompt tokens; OFF omits those state tokens. It does not zero out
   physical measurements or disable feedback tracking. Changing mode requires
   **Unload**, choosing the mode, then loading again. The loaded mode is shown
   beside model status and recorded in the model log.

    Wait for model loaded, then optionally click
   **Synthetic Inference**. Both steps avoid cameras and CAN.
3. Set the actual training prompt. Start with **Steps per inference = 50**,
   **Action pacing = 30 Hz**, gripper threshold 0.8 (current UI defaults). The frequency is a maximum;
   inference and feedback tracking may make execution slower. Use all three
   cameras unless the model was trained with head-only inputs.
4. Click **Prepare Session**. This acquires the shared hardware lock, opens
   cameras, reads feedback and runs prediction. It scans the full chunk for the first candidate that passes
   the unchanged software guards; if none pass, it retries with fresh inputs up
   to 5 additional times. It sends no motion target. Check camera views and measured/predicted TCP. Preparation stops if all candidates remain blocked after that limit. Passing
   these guards does not prove controller/IK reachability. Run obtains fresh
   predictions and validates each command again.
5. Click **Run / Resume** to
   send Cartesian commands. **Pause** holds measured current pose. **Stop &
   Release** holds after motion and closes this session's devices. Closing the
   browser or losing its heartbeat triggers stopping after 4 seconds; keep the
   page in the foreground to avoid browser timer throttling.
The workspace uses controller end-frame X/Y (x 0–0.49 m, y -0.11–0.41 m),
and TCP Z (0.01–0.39 m), all expressed in the right-arm base frame. Its base frame and tool axis differ from ARX;
ARX's TCP box and joint limits are not interchangeable with Piper's coordinates.
The underlying `arx_streaming` sender has no per-target translation/rotation
rejection cap. The enabled tracking governor sends the original model pose unchanged and
adapts the delay before advancing to the next target according to measured error. Low-level subcommands
require fresh normal feedback, without the old 2 s per-subcommand arrival wait.
Piper speed remains 10%, session limit 300 s and inference latency watchdog 5 s.
Reference restore retains small interpolated segments and blocking arrival
checks (10 mm / 5 degrees, 2 s timeout); joint-zero retains its own low-speed
procedure. Controller hardware faults and stale feedback still stop execution.
Stop/hold is a software command, not a hardware emergency stop.

## Runtime and troubleshooting

Model Python: `/home/ps/miniconda3/envs/openpi/bin/python`.
Robot Python: `/home/ps/miniconda3/envs/lerobot/bin/python`.
Training adapters and OpenPI/Transformers snapshots live under `runtime/`;
retain these existing files when syncing code. No package installation into
other users' environments is needed.

- `Checkpoint not ready`: check weights, checkpoint-local normalization,
  tokenizer under `runtime/cache/openpi/big_vision/`, and registration output.
- No `model.safetensors` at the configured root: select the actual step folder
  containing weights in `config.json`, register, then restart the console.
- Camera owned / hardware lock busy: close the owning application yourself;
  this console never kills other applications or resets USB.
- External master/joint commands: stop teleoperation before retrying policy
  control. CAN adapters are identified by USB serial via `/etc/piper/can-map.json`.
- CAN interface DOWN: the right USB adapter is present but its network interface
  has not been started (for example after reconnecting USB). Confirm its USB
  serial against `/etc/piper/can-map.json`, then start only that interface at
  1000000 bps using operator tooling. Interface names can change; do not blindly
  reset both adapters.
- `TARGET_POS_EXCEEDS_LIMIT (0x04)`: controller rejected a full Cartesian
  target. A small TCP step and XYZ box do not establish joint-limit reachability.
  Inspect the raw command, current joints and controller fault with operator
  tooling; use the demonstrated initial pose away from joint limits before
  retrying. The console does not automatically clear controller errors.
- Feedback stale / arm disabled: check the normal operator setup. This console
  does not remap CAN, auto-enable, or perform a joint reset.
- Session logs and resolved settings are in `runs/<timestamp>/`.

The update is intended for operator-led testing. It has not been validated by
physical robot motion merely by installing or checking syntax.

## Rejected target recovery

During Run, only controller `TARGET_POS_EXCEEDS_LIMIT (0x04)` is treated as
a rejected candidate. Software-guard failures are also skipped without sending
them. The runner searches the full 50-target prediction chunk, stopping after
the configured number of successfully sent targets (fresh normal feedback in
streaming mode). Rejections do not count
as completed steps. Gripper commands follow a fresh normal controller status, without waiting
for full Cartesian arrival in streaming mode. A rejected target skips its
gripper action. A chunk with zero successfully sent targets triggers fresh camera
and measured TCP input for reinference, with at most **5 additional** inferences
after the original one. A chunk with successfully sent targets resets this failure budget.
Pause/Stop and browser heartbeat checks remain active throughout the search.

Other faults, stale feedback, reference-restore tracking timeout, camera/model failures and
master commands still abort. Restore Reference does not use target skipping.
The runner waits for post-command feedback and 150 ms of persistent 0x04 before
skipping, to avoid immediately misreading the previous rejected status. It
never sends a controller error clear, resets limits or changes the model target
to force acceptance. If firmware latches 0x04, recovery can exhaust its budget
and require the normal operator fault recovery procedure. This is not a
guarantee that another target is reachable.

## Reset button after Stop

After **Stop & Release** finishes, click **Reset Right Arm to Zero**. This is an
explicit motion command: all six right-arm joints go to 0° using the tested
joint-zero procedure, with 10% speed tapering to 5% near zero and a 30 s motion timeout. It preserves
the gripper, never opens cameras and never constructs a left-arm controller.
The right adapter is resolved by USB serial and the same shared hardware lock
is held throughout reset. Reset can enable the selected right arm if needed;
it does not clear controller errors or modify zero calibration.

The page displays joint feedback and completion. **Stop & Release** interrupts
reset with a measured-joint hold request. Browser heartbeat loss or server
shutdown also requests cancellation. A fault, stale feedback or timeout aborts
with a hold request when feedback permits. Reset and policy sessions cannot
run together. Clear the return path before clicking the button. This reset is
different from **Restore Reference EEF**, which restores a captured session
TCP reference. A joint zero pose need not match the policy's training start pose.

## Live camera preview before Prepare

Opening the page automatically attempts **Start Live Preview** when no robot
session is active. You can also start/stop it using the buttons under **Camera
Preview**, without loading a model or clicking Prepare. It opens only the three
RGB cameras at 640×480, with no crop or rotation, and serves live frames to the
browser. It never opens CAN or imports the robot SDK, and never enables or
commands an arm. It does not freeze or substitute any training video frame.

The preview uses the shared ownership lock and respects other camera users.
Prepare and Reset stop preview and wait for all pipelines to release before
proceeding. Stop & Release also stops standalone preview; Stop Preview leaves
the model loaded. Lost browser heartbeat closes the preview. During a policy
session the images remain the most recent inference inputs, as before, and
independent preview cannot start. Preview state and stopped/stale-image status
are displayed above the camera images. Adjust the left arm with your normal
operator method while viewing; this page's preview sends no arm commands.

## Session settings validation

Current defaults are 30 Hz, 50 steps per inference and gripper threshold 0.8.
The supported pacing range is 1–50 Hz, steps are integer 1–50, and threshold
is 0–1. These are shared checks in the server and runner. Invalid fields are
reported by name and rejected before stopping an active live camera preview.
The frequency is an upper bound; fresh-feedback waiting and inference can
reduce actual frequency. Only a persistent rejected status (0x04) waits 150 ms
before skipping; normal streaming targets do not wait 150 ms or wait for
arrival. Motor speed remains 10%.

## ARX execution-profile comparison (2026-11-12)

Reference was read from `qijun@192.168.2.181:/home/qijun/TATE/deployment`.
See `reference/arx_limits_20261112.json` for the exact source paths and values.
ARX applies workspace/quaternion and IK/FK residual guards, then sends targets
without per-target distance/angle or arrival gating. Piper now follows that
streaming policy execution pattern using native controller Cartesian IK. ARX
IK/FK residual tolerances are 10 mm / 5 degrees; these are NOT measured-arrival
timeout thresholds. Piper's corresponding reference-arrival values are 10 mm /
5 degrees, while policy execution uses them for monitoring only.

The physical envelope, native firmware limits, 10% motor speed, shared lock,
master-command conflict checks, browser watchdog, and five-reinference cap are
retained for Piper. These are device-specific protections, not ARX's removed
software step caps. No ARX encoder/gripper codes or TCP offsets are copied.

## Tracking-aware pacing only

Trajectory smoothing has been removed: no cross-chunk blending, interpolated
poses, speed/acceleration shaping or inference-time braking. Each decoded policy
pose is sent directly, preserving the model target. The remaining tracking
governor changes only the wait before sending the next target. At 10 mm / 3°
error it begins reducing progression; at 40 mm / 12° it waits for feedback to
catch up. Persistent near-hold lag times out after 8 s; maximum wait for a goal
is 30 s. It remains interruptible by Stop/Pause and all hardware/freshness
checks. Original movement and controller limits are unchanged. Parameters are
in `config.json` under `tracking_governor`. No real motion test was performed
while making this removal.

## Current page and recording workflow

- **Reset Right Arm to Zero** uses 10% speed until the terminal part of the
  move, then tapers smoothly to 5%. The terminal segment is the last 20% of
  the initial maximum joint error, capped at 10 degrees. Stop/freshness/timeout
  checks and gripper preservation remain.
- After **Unload** finishes, the checkpoint input becomes editable. Enter a
  folder on the Piper host and click **Load Checkpoint**. The folder must contain
  `model.safetensors` plus its own `norm_stats.json` or one normalization asset
  under `assets/`. The same Pi0.5 16-D right-arm TCP contract is required.
  Metadata/state-input mode are checked. If the folder has no deployment asset
  manifest yet, the explicit load registers and hashes the supplied assets; an
  existing manifest is verified, not silently overwritten. The selected path
  persists in `config.json`.
- **Save inference head video (30 FPS)** is on by default. On the first Run,
  a background worker writes continuous head frames already acquired by the
  hardware adapter; it never opens another camera. Pause remains in the same
  recording. Stop/error closes the video and saves metadata. Video I/O errors
  are reported separately from robot control errors.
- Each session's `runs/<checkpoint-folder>/<timestamp>/` contains `session.log` and
  `resolved_config.json`, plus `head.mp4` and `head.json` when recording runs.
  The page shows the directory and offers video/log download links after save.
  A `.partial.mp4` may remain if the process is forcibly killed or power is lost.
- The EEF Feedback & Reference page block has been removed. Camera preview,
  reset, tracking-aware pacing status and session logs remain.

Recording follows the off-control-loop head-video approach of the ARX
`deployment/evaluation_video.py`, using direct in-memory RGB frames here.

## TCP Z workspace (updated)

The Z guard checks the model TCP height directly in the Piper right-base frame:
**10 mm ≤ TCP.Z ≤ 390 mm**, inclusive. It does not subtract the orientation-
dependent 145 mm tool offset for this Z check. X and Y continue checking the
converted controller end-frame position against their existing bounds. The
Cartesian SDK command still removes the full tool offset on all axes. Firmware
reachability/joint limits remain independent of this software envelope.

## Recording directory grouping

New policy sessions use:

```text
runs/<checkpoint-folder>/<YYYYMMDD_HHMMSS_microseconds>/
    head.mp4
    head.json
    session.log
    resolved_config.json
```

The checkpoint directory contains `checkpoint.json` identifying the absolute
model folder. If two model paths share the same folder name (such as the same
training step), a short path hash is appended to prevent mixing their tests.
The page displays the actual test directory and download links still work.
Existing records are preserved at their original locations; explicit joint-zero
operation logs retain their existing layout.

## Single / bimanual tasks

Choose **Arm Mode** before Prepare: **Single Arm (Right)** keeps the existing
right-only behavior and canonical masked left state. **Bimanual (Left + Right)**
feeds the measured left 8-D TCP/gripper and measured right 8-D TCP/gripper in
that order; both halves of the model action are decoded and executed. For cola,
unload the old model and select `/home/ps/Documents/tate-ckpts/cola_state_e0r100`,
choose the state-input mode used for training, and supply its actual task prompt.
Then select Bimanual before Prepare. The mode is locked during a session.

Each pose is expressed in that arm's own Piper base frame, with the existing
local +Z 145 mm TCP offset by default. `tcp_offset_by_side` can override a side.
Right workspace stays unchanged; left defaults to the mirrored Y interval
[-0.41, 0.11] m, with the same X interval and TCP Z 10–390 mm.
`workspace_by_side.left/right` can explicitly override each side's workspace.
These assumptions must match the training exporter. The downloaded cola folder
currently has weights and normalization only, no saved training configuration.

Both targets are validated before either pose write. Both controllers must have
fresh feedback and already enabled motors; Prepare never auto-enables or moves
an arm. Only one shared owner opens the cameras/lock. A communication failure or
persistent target rejection requests holds on both arms. Dual CAN writes are
sequential, not an atomic or synchronized hardware transaction. The tracking
governor uses the worse of the two position/rotation errors. Rejected pairs are
skipped together and keep the existing five-reinference limit. No collision
avoidance between the two arms is implemented; workspace checks are not collision
checks. Stop/hold attempts both sides even if one reports an error.

Existing head-video recording and per-checkpoint output directories work for
both modes. **Reset** follows the currently selected UI mode: right only in Single, both
arms in Bimanual. Both arms are checked before either reset movement starts. Reference restore APIs are disabled
in bimanual mode. No robot motion was performed while adding this feature.

Reset mode is passed explicitly from the current selector even if no policy
session has been prepared. Both-arm reset uses the same shared lock and
separate USB serial identities, checks both feedback/enabled states first,
then returns both arms concurrently at 10% tapering to 5%. A fault/cancel stops
both reset workers and attempts measured-position holds; grippers are not
commanded. Completion is reported only after both workers finish.

## Confirmed camera-owner termination

Prepare and manually clicked Start Live Preview first inspect owners of the
configured RealSense devices. A browser confirmation lists PID, command and
video nodes. Cancel sends no termination request. Confirm authorizes only that
short-lived server-side snapshot (90 s), not an arbitrary PID supplied by the
browser. The backend revalidates ownership, process start time and command,
uses pidfd-bound signals, sends SIGTERM and escalates to SIGKILL after two
seconds only if the same process still owns a target camera. Only same-account
processes are supported; permission failures require manual action.

The console excludes its own active children and forbids termination while a
robot session is active. Prepare releases its own preview normally first, then
starts a new camera session. Confirmation never invokes Run or resets an arm.
Automatic preview on page load does not terminate or automatically prompt to
terminate processes; manually click Start Live Preview or Prepare to confirm.
If another process or service restarts the owner, a new confirmation is required.

## Proprioception encoding

Each arm maintains an independent quaternion sign history. The first feedback
quaternion is aligned to that arm's mean quaternion in the selected checkpoint's
state normalization statistics; subsequent samples are flipped only when their
dot product with the previous aligned sample is negative. History is reset on
connection. This changes representation only, preserving rotation and TCP offset.
The measured gripper is closed iff width < 0.065 m, matching Piper Cola training;
the predicted gripper command threshold remains independently configurable.

## Motor enable after power cycling

Explicit Run/resume checks feedback and enables all six motors on the selected
arm(s), retrying at 10 Hz for up to five seconds and verifying fresh motor
feedback. Single mode enables only the right arm; bimanual mode verifies both
arms before any target is sent. Stop, heartbeat expiry, external teleoperation
or a controller fault cancels startup. Prepare and preview do not enable motors.
Loss of enable during execution stops the session; it does not auto resume.

## Rejected-target diagnostics

Each command_target has a session-local target_id. Controller 0x04 rejection,
stale feedback or tracking timeout emits target_diagnostic in session.log before
the rejection hold. It includes pre-send and failure snapshots per arm: actual
joint degrees, angle-limit/communication flags, motor enable/fault flags, control
and movement modes, SDK feedback timestamps/ages, passive CAN ages, measured and
target TCP/controller poses, pose errors and observed status-code transitions.
Getters read asynchronous caches; a fresh status is not a target acknowledgement.
Missing/failed fields are recorded as null/errors rather than stopping motion.

## Bounded controller rejection recovery

Run checks for an existing 0x04 before sending each target. A pre-existing or
newly persistent 0x04 retires the chunk: one measured-pose hold is requested,
then no more targets/gripper commands are sent while waiting for fresh feedback
to remain NORMAL on every active arm for 100 ms. Recovery waits at most two
seconds, observes Stop/heartbeat, and never issues emergency-resume/fault-clear
commands. Success discards remaining targets and re-infers from fresh cameras
and feedback. Up to five consecutive recovery replans are allowed; partial
chunk execution does not reset that budget. A normally completed chunk with
progress resets it. Persistent 0x04 stops the session and saves diagnostics.
The hold itself can be rejected; recovery is not assumed from proximity alone.

## Local IK and joint execution

Select **IK / Execution → Local IK · Joint trajectories** before Prepare.
Controller IK remains available and is the default. This setting is persisted
in browser preferences and stored in each session's resolved_config.json.

Prepare uses official SDK modified-DH parameters, selects the matching 2-degree
joint-offset convention from measured feedback, and queries actual controller
joint angle/speed limits. FK must match live TCP within 3 mm / 1.5 degrees.
This check runs again at every solve. TCP remains local tool +Z 145 mm, rotated
by orientation. Single mode controls right only; bimanual solves both before
either arm receives a policy target. Prepare never enables or moves an arm.

Bounded SciPy least-squares IK starts from measured/previous joint solutions,
uses nearby wrist seeds, a 180 ms per-arm deadline, 0.2-degree joint-limit
margin, maximum 45-degree single-target joint change, and FK acceptance within
2 mm / 2 degrees including quantization. Failure skips the target and logs
local_ik_rejected; the existing five-reinference budget remains active.
A failed numerical solve is not proof of global geometric unreachability.

Run enables selected motors, requests a measured-joint MOVE_J hold and requires
fresh NORMAL feedback in MOVE_J before continuing. It sends 50 Hz quintic joint
trajectories with velocity capped by queried controller speed (and 30 deg/s),
acceleration capped at 60 deg/s². Large feedback lag pauses trajectory advance;
arrival requires measured joints and TCP to match, then applies the gripper.
Stop/Pause interrupt trajectory/dwell; hold and final cleanup use measured
JointCtrl, never Cartesian IK in local mode. Controller faults/timeout stop.
The speed-percentage setting still applies at the controller. Motion can be
slower than the model's nominal action pacing; actions are not sent in bursts.

This is a local IK/tracking path, not a collision planner. Kinematic checks do
not establish clearance from objects or between the two arms. Inspect logs
local_ik_ready, local_ik_solution, local_ik_rejected, local_ik_trajectory,
local_ik_controller_fault and local_ik_tracking_timeout for diagnosis.

The SDK sender socket disables only its own SocketCAN local loopback, so its
JointCtrl/hold frames are not mistaken for external teleoperation. Other local
senders and physical master frames are still detected on the selected arm's
CAN interface. Single mode opens only right CAN; left teleoperation on left
CAN remains independent. External-command errors include arm, interface, CAN
ID and local-process versus bus origin. No global CAN setting is changed.

### Continuous local execution

Local policy runs plan a whole chunk using the previous planned solution as
the next IK reference, then stream joint commands at the selected action rate
(default 30 Hz). Monotone PCHIP slopes and cubic Hermite segments connect the
waypoints with continuous velocity, with zero endpoint velocities only at the
chunk boundary and at a gripper open/close transition. Intermediate waypoints
do not wait for arrival. Each boundary requires confirmed joints/TCP before
applying the gripper (and optional 0.5 s dwell). Joint velocity/acceleration
extrema are checked analytically and the segment is time-scaled as necessary;
thus 30 Hz command sampling does not promise 30 model waypoints/s when limits
require slower motion. Stop/Pause cancel planning and execution; excessive
tracking lag freezes progression and timeout stops the session.
local_ik_batch_planned reports planning time; local_ik_stream_segment reports
time scaling; local_ik_stream_complete reports actual command Hz/late ticks.
This replaces the per-target rest-to-rest quintic/arrival loop described above.

Local timing now stretches individual violating intervals instead of multiplying
the duration of the whole segment. Neighboring Hermite slopes are recomputed
and all joint speed/acceleration extrema rechecked until compliant; failure
stops rather than bypassing limits. Bimanual arms share the same interval times.
local_ik_timing_constraints identifies the limiting arm/joint/constraint;
local_ik_retimed logs interval durations and the old uniform-scaling estimate
for the same waypoints. Streaming still samples at the selected rate, with
arrival confirmation only at gripper transitions and batch end.
IK first tries stronger continuity regularization, compares nearby candidates
for large joint changes within its existing deadline, and falls back to weak
regularization if needed. Pose/quantization tolerances remain unchanged.

Latest operator-requested timing mode: `nominal_unlimited`. Local software
velocity/acceleration caps, interval time stretching, forced zero endpoint
velocities, and lag-dependent progression pauses are removed. Waypoints use
the selected action interval and stream on wall-clock time without bursts of
missed commands. Controller speed percentage and physical controller limits
remain in effect. FK/IK acceptance, joint-position/workspace guards, Stop/Pause,
controller fault/feedback timeout checks, and arrival at batch/gripper boundaries
remain. Lag is logged only; it does not slow the local timeline.

## Optional adaptive joint filter

The Local IK-only Adaptive joint filter checkbox is ON by default and stored
with session options/browser preferences. A per-joint One-Euro-style filter
uses 3 Hz minimum cutoff, beta 0.8 (radian derivative units), 1 Hz derivative
cutoff. It suppresses small rapid command variations and raises cutoff during
fast movement. It changes command values, not the nominal timeline, and adds
no speed/acceleration caps. Small lag is inherent; large unreachable/late
targets are not solved by filtering. Filters start from measured joints on
Run/resume and retain state across batch/gripper boundaries. IK/FK acceptance
is unchanged; arrival checks still use the original target before gripper
commands. tracking records filter_adjustment_deg and unfiltered_joint_lag_deg
to distinguish filter lag from controller lag. Disable before Prepare for A/B.

## 20 Hz and required boundary arrival

Default action pacing is 20 Hz. A one-time browser preference migration updates
old stored pacing without clearing other settings. Local execution confirms
the original boundary TCP within 4 mm / 3 degrees and joints within 1 degree,
stable for 100 ms, before gripper action and again afterwards using new feedback.
If displaced, the same validated joint goal is resent at the selected rate;
no new target or gripper change is issued by correction. A 10 s failure stops
the session. Gripper transitions use their own waypoint, not a future frame 50.
For full 50-frame chunks, frame 50 must have accepted IK; otherwise the batch
is not executed and the existing bounded reinference path is used. A prior
valid waypoint is never silently treated as the requested final frame.

## Session speed and gripper dwell

Motion speed (%) selects an integer controller speed from 1 to 100, independently of action pacing (Hz). The initial value comes from `limits.speed_percent` (default 20). The selection applies to the prepared policy session on either arm; zero reset retains its existing speed schedule. Settings lock while the session is active.

The optional **Wait 0.5 s after gripper opens or closes** is off by default. After a successfully accepted target sends a changed gripper command, subsequent targets wait 0.5 seconds. The first command is compared with measured gripper state; subsequent commands are compared with the last sent command, so identical repeated commands do not cause repeated waits. Either arm changing in bimanual mode produces one shared wait. Pause/Stop, controller faults and stale feedback interrupt the wait. A rejected target does not send its gripper command or start a wait. The wait is a fixed dwell, not confirmation of a successful grasp. Session options/effective speed are saved in `resolved_config.json`; `gripper_wait` events record dwell start/completion/interruption.

The control page remembers model-path drafts and all session settings in this browser using localStorage, including speed and gripper dwell. Saved selections override defaults; an already loaded model retains its actual path/state-input mode. An untouched browser starts at 20% motion speed. Storage is scoped to the page origin, so another browser or address has its own settings.
