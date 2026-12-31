# Hardware guide

> **December 31, 2026:** the paddle was remounted and the camera pose measured
> again. Old level recordings and every "unchanged mount" step below no longer apply.
> Do not run `launch/balance.sh`: its policy was trained for the previous mount. See
> the [plan](plan.md#1-mount-and-calibration-done-except-the-checks-below). This guide describes the earlier five-joint controller. The new one
> will use two wrist joints.

## Five-joint controller dry run

**Only MuJoCo receives policy actions.** Dry runs never enable torque, write
positions or home the arm. The gripper (ID 6) is excluded. A software
stop ends inference; it cannot stop an externally powered arm. These checks
do not replace a physical emergency stop or establish safe hardware limits.
The separate powered session is described under [powered balancing](#powered-balancing).

## Supervised wrist test

`hardware.wrist_test` is separate from `hardware.dry_run`. It is read-only
unless `--pulse` is specified and confirmed in an attended terminal. **Do not
hold the robot.** With motor power disconnected, secure the base and support
the entire assembly independently of torque. Remove the ball and keep the
wrist, taped jaw and cables clear. Close other motor programs. Do not proceed
without a tested physical motor-power cutoff within reach. Keep everyone clear
of the mechanism during power-up, the test and shutdown.

```sh
uv run --locked --extra hardware python -m hardware.wrist_test --serial USB_SERIAL --pulse
```

After confirmation, the tool verifies the five motors and samples the new
pose for about two seconds. It never targets a saved pose. Only ID 5 gets
writes: RAM torque limit capped at 50/1000, acceleration and speed registers
set to 1, then one goal equal to the freshly read wrist position. **Writing
the goal can itself energize the servo.** Zero requested displacement does
not guarantee no motion. The tool checks all five positions and torque states
for roughly 250 ms, then requests and verifies wrist torque off. These limits
are provisional, not measured force, speed or stopping guarantees.

Cut motor power immediately for unexpected motion, a fault or an unresponsive
terminal. Ctrl+C requests cleanup but cannot guarantee release after a crash,
disconnect or stalled bus. Disconnect motor power after the test; the program
does not write higher limits back. This is not a holding mode, direction
measurement or clearance for powered policy control.

## Run without devices

From the repository root, run a randomized closed-loop episode or reprocess a
local [raw wrist recording](history/phase2.md). Neither command opens a camera or port.

```sh
uv run --locked --extra vision python -m hardware.dry_run sim --seed 81000 --dashboard
uv run --locked --extra vision python -m hardware.dry_run sim --seed 81000 --encoder-grid
uv run --locked --extra vision python -m hardware.dry_run sim --home-first
uv run --locked --extra vision python -m hardware.dry_run replay outputs/tracking/20261222-133950-165052 --start-frame 99
```

`--dashboard` is optional offline. **Q**, **Esc**, closing the window or
**Ctrl+C** ends a run. `--seconds` sets a budget of 1–10 seconds at 30 ticks/s
(default 300 ticks). Simulation and replay use simulated or recorded time,
not wall-clock pacing. A short time limit is not a full balance result.

`sim --dashboard` includes `--home-first`. Click **Return to start** to run
the simulated return. **Start** stays locked until the simulated arm settles
and the blade is clear. Simulation pauses at this point until you click
**Start** to place the virtual ball. No real device is opened.

`sim --home-first` starts near **model** home, not from a folded arm. It
enables the encoder grid, moves at most two ticks per joint per step and
corrects simulated sag after delayed commands settle. It requires five stable
samples within two ticks of home and two degrees of level, then checks ten
empty-blade frames before placing the virtual ball. Startup times out after
three simulated seconds. `placement_tick` marks the start of the normal
episode budget. The policy waits for three detections and inherits the held
target without resetting the arm. This mode neither measures physical home
nor provides a powered deployment path.

- **Sim:** render the wrist view from the retaped model, detect the ball,
  estimate its state, read simulated joints, then apply the limited PPO action
  in MuJoCo. Ground-truth ball state is for rendering and scoring only.
- **Replay:** re-detect the saved images at their original host timestamps.
  These recordings have no synchronized encoders, so joints are fixed at
  synthetic home. Hands can occlude or move the ball. This checks perception
  and stop behavior, not closed-loop balancing on the real arm.
- **Shadow:** use live camera frames and torque-off encoder reads. As in replay,
  each proposal starts from measured position with zero prior command rate and
  empty action history. Unsent actions never become simulated motor motion.

`--encoder-grid` quantizes simulated feedback and targets to 4,096 ticks per
turn. The controller chooses an integer tick **inside** the feasible speed,
acceleration and braking interval, or stops if none exists. Shadow always uses
this grid and requires angular resolution register 1 on every motor. Shadow
logs the signed model offsets (`proposed_offset_ticks`) and corresponding
absolute encoder targets (`proposed_ticks`) using the measured home and
verified direction evidence. Targets inside the 60-tick exclusion zone are
rejected, never wrapped or sent. Neither mode is a powered control path.

Each run creates `outputs/dry-run/<timestamp>-<mode>/`. `summary.json` records
settings, checkpoint hashes, counts and the exit reason. `ticks.jsonl` records
measurements, tracking, timing, policy inputs and raw/limited proposals when
available. No new images are saved. A stop exits with code 2 and requires a new
run. A normal exit with zero proposals means the policy never became active.

## Limits and timing

`hardware/control.py` checks joint order, model checksums and timing, and waits
for three consecutive accepted ball detections. It uses the same observation
scaling as the camera evaluation and the last three applied actions in simulation.
The following limits are **provisional software screens**, not servo ratings:

| Check | Limit |
|---|---|
| Proposed offset from home / measured offset | ±0.10 / ±0.12 rad per joint |
| Proposed speed / acceleration | 0.6 rad/s / 12 rad/s², with room for braking |
| Measured speed / acceleration | 2 rad/s / 60 rad/s² |
| Proposed vs measured position | 0.08 rad per joint |
| Ball distance from center / speed | under 63 mm / at most 0.8 m/s |
| Frame and encoder intervals | 16.7–50 ms; maximum age 50 ms. Powered `deploy` only, after activation: one interval up to 75 ms per second ([late frames](#late-camera-frames)) |
| Sensor skew / live processing deadline | one 33.3 ms period each |

Loss after acquisition, invalid data, unsafe measurements, infeasible targets
and timing faults end the run. Live capture uses a one-frame queue and stops on
overrun or timeout. Camera time is host read completion, **not exposure time**;
encoder time is the start of the five-joint read. The live deadline includes
encoder reads, inference and dashboard work. This is not a hard real-time system.

### Offline checks, December 23, 2026

An initial run reached 0.12017 rad measured with a 0.12 rad target limit. After
reserving 0.02 rad for overshoot, seeds 81000–81010 each balanced for all 300
ticks. These are development runs, not an independent success-rate estimate.
The replay above stopped on a 66.1 ms frame gap at frame 110, as intended.
A mock camera and bus exercised normal shutdown, disconnect, unexpected torque
and camera timeout. None of these checks measured real servo response or timing.

The encoder-grid run at seed 81000 completed 300 simulated ticks with 298
proposals. A separate read-only wrist precheck found zero elbow margin in the
resting pose. No pulse was attempted. After repositioning with power off,
secure the assembly on an independent support away from the joint ends and
restart the incomplete wrist-roll baseline with `--before wrist_roll --restart`.
Do not pair the old baseline with a different supported pose.

### Read-only sensor timing, December 23, 2026

With the arm supported, the five calibrations matched and torque was off.
The stationary observation `outputs/hardware/20261223-005658-149107-observation.json`
had at most 2 ticks of spread and at least 1,013 ticks of margin. It has no
two-axis level measurement. The following diagnostics did not run the policy,
send motor commands, save camera images or create reference evidence.

| 150 samples per run | Result | Log under `outputs/hardware/` |
|---|---|---|
| Paced torque and position reads, IDs 1–5 | 29.97 Hz; median 3.38 ms, max 3.79 ms per set; no missed periods | `20261223-005742-390881-encoder-timing.json` |
| Native-size wrist frames, encoder reads and empty-blade detection | 29.50 Hz; four frame intervals over 50 ms; post-read processing max 10.18 ms | `20261223-005811-792855-sensor-timing.json` |
| OpenCV wrist capture alone, 1920 × 1080 | 29.51 Hz; four intervals of 64.5–65.8 ms | `20261223-005830-316639-camera-timing.json` |

An independent native AVFoundation callback check without OpenCV also saw
65.7–67.1 ms host gaps at zero-based frames 34, 71, 108 and 145. No dropped
sample callbacks were reported. The [earlier 36–37 frame pattern](history/phase2.md#first-live-stationary-trial)
therefore reproduces without the motor bus, detector or display. This does
not identify the cause or establish exposure timing. **The current capture
path would trip the 50 ms watchdog.** Resolve the capture gaps and repeat the
combined timing check before relying on sustained shadow runs. Keep the stop
threshold and physical evidence requirements unchanged.

### Comparing USB connections on macOS

Close other camera programs and run `swift vision/check_cadence.swift` on the
capture Mac. This selects exactly one `Innomaker-U20CAM-1080p-S1` by name,
not by a potentially stale index. It opens no serial port and saves no images.
It compares callback delivery intervals with sample presentation intervals,
**not exposure time**. Exit 1 indicates a setup or capture failure. Exit 2
indicates an interval outside 16.7–50 ms or a reported drop, including startup.
The first 10 intervals are reported separately from the following 150.
Even a clean result is not a substitute for checking the combined sensor loop.

On December 23, with the wrist camera behind a USB 2.0 hub, two startup
intervals were irregular. The next 150 intervals averaged 29.50 Hz. Callbacks
32, 69, 105 and 142 arrived 64.31–66.73 ms apart from their predecessors,
while each corresponding presentation interval was 34.00 ms. There were no
reported drops or post-startup presentation faults. A direct CoreMediaIO queue
test also saw four 65–66 ms gaps. Presentation timestamps alone would hide
the host stalls and cannot make fresh data available earlier.

Forcing nominal 30 Hz at 1080p, 720p and 360p (including uncompressed `yuvs`
at 360p) did not eliminate the gaps. Neither did fixed 10 ms or 5 ms exposure
or disabling flicker compensation at 5 ms. Original camera controls were
restored and verified. Keep the calibrated 1080p mode and the existing USB-C
adapter. A different USB path is an optional diagnostic, not a prerequisite
for read-only measurements. The logs do not establish that the hub is at fault.
Recheck the camera index if the USB connection changes.

Later on December 23 the camera was moved to a different USB-C adapter, directly
on its own USB 3.1 bus (480 Mb/s link) with no hub, separate from the motor
adapter. `check_cadence.swift` still reported four delivery faults of
63.5–66.7 ms at frames 30, 67, 104 and 141, with presentation intervals of
34.00 ms. The same rhythm occurred in `ghostpath`, which tolerates one isolated
gap every two seconds. The hub and adapter are therefore ruled out.

The camera stamps frames 34 ms apart (29.4 fps), while delivery mostly
follows a ~33 ms cadence, so the host waits one extra slot about every 37
frames. No drop is reported, and the next image follows its predecessor by
one 34 ms frame. This explanation is consistent with the logs but unproven.

### Late camera frames

`hardware.deploy` accepts one camera interval of 50–75 ms after the policy is
active, at most once per second (`LATE_FRAME_S`, `LATE_SPACING_S` in
`hardware/control.py`). During the late interval no goal is sent, and the servos
hold the last one. The tracker keeps its estimator window and computes velocity
over the actual elapsed time. A second late frame within one second, any
interval over 75 ms, or the same gap before activation still stops the session
or restarts acquisition. Shadow and dry runs keep the 50 ms limit.
`summary.json` counts `late_frames`, and `ticks.jsonl` marks `late_frame_ms`.

The saved 148-frame hand-assisted recording had four timing gaps. Splitting
at those gaps **offline only** gave five independent clips (frames 1–36,
37–72, 73–109, 110–146 and 147–148). With synthetic stationary joints and a
fresh controller per clip, the clips produced 0, 0, 9, 5 and 0 proposals.
The fourth stopped at frame 117 on the ball distance limit. The longest
uninterrupted span was only 1.19 s. These are short inference checks, not
continuous control. Live stops remain latched; do not interpolate missing
frames or automatically restart after a gap. Powered control accepts the
single isolated [late frame](#late-camera-frames) described below.

## Arm verification handoff

**Next physical step, not yet complete:** support the arm mechanically, without
a ball, and follow the [level measurement](calibration.md#recording-a-level-candidate)
and [direction checks](calibration.md#offline-direction-check). The earlier stable
observation lacks a synchronized two-axis reading. Do not substitute a single
phone reading, simulated pose or guessed direction. Reuse the existing LeRobot
calibration; no range sweep or gripper calibration is needed.

### Guided read-only collection

Run `uv run --locked python -m hardware.reference` for **offline status**.
It opens no devices. To take a snapshot, first identify the follower adapter
with `uv run --locked --extra hardware python -m serial.tools.list_ports -v`.
Check its serial against the physical setup. Close other motor programs,
remove the ball, support the assembly mechanically and keep the jaw clear.
**Disconnect power before every repositioning.** Restore power for readback
only once the support is secure, with torque off. Stop if an axis cannot be
isolated safely. Each command reads one stationary pose and closes the bus.

The level measurement can come **before or after the direction checks**. Finish
each started joint before switching to a different measurement. Record the
[two signed level readings](calibration.md#recording-a-level-candidate) without
changing the pose. Replace the placeholders with actual measurements:

```sh
uv run --locked --extra hardware python -m hardware.reference --serial USB_SERIAL --level-deg ACROSS_DEG ALONG_DEG
```

For direction checks, take **three separate snapshots per joint**. Start
with a supported stationary pose:

```sh
uv run --locked --extra hardware python -m hardware.reference --serial USB_SERIAL --before JOINT
```

After an isolated physical displacement, label `DIRECTION` as `positive` or
`negative` from the [observed model direction](calibration.md#offline-direction-check),
not from the encoders. With the new pose supported and still:

```sh
uv run --locked --extra hardware python -m hardware.reference --serial USB_SERIAL --displaced JOINT --direction DIRECTION
```

After returning to the supported start pose:

```sh
uv run --locked --extra hardware python -m hardware.reference --serial USB_SERIAL --returned JOINT
```

Use the joint names printed by offline status. Accepted snapshots update
`outputs/hardware/reference.pending.json`; rejected readings do not advance
the session. To redo an incomplete joint, use `--before JOINT --restart` at
a new supported start. Original reports are preserved. Use a fresh `--folder`
on every command if the assembly changes or a completed session needs replacing.
Only a measured level and all five completed directions together produce
`reference.json` in the session folder. A direction snapshot is never a home.
Run [offline preflight](#preflight-and-shadow) next; nothing starts automatically.

### Default start and arm snapshot

Select a session with a measured level candidate, even if its direction
checks are still pending. The selection stores the adapter, original file
path and checksum locally in `outputs/hardware/default-start.json`.

```sh
uv run --locked python -m hardware.reference --folder SESSION_DIR --serial USB_SERIAL --set-default
uv run --locked --extra vision --extra hardware python -m hardware.dry_run pose --serial USB_SERIAL --dashboard
```

`pose` takes one torque-off snapshot, closes the port and compares the five
medians with the selected level recording. **Read arm again** requests another
snapshot. A rejected reading can be displayed but cannot be used as a target.
No camera, policy or motor writes are involved. The panel is not a live monitor.
Disconnect motor power before repositioning. Keep the arm independently supported.

Add `--snapshot PATH` to `pose` to check a saved report without opening any
devices. The return check is independent of the two-tick start test. It samples
the direct joint-space segment to the recorded level pose in MuJoCo at intervals
of at most one encoder tick per joint. It uses the leveled midpoint proxy from
`sim.check_pose`, assuming direct signs and 4,096 ticks per turn for relative
travel. Model contacts and joint-range conflicts are warnings, not measurements
of physical contact. A clear result does not validate a route or enable motion.

`hardware.reference` uses the selected directory unless `--folder` is supplied.
`preflight` and `shadow` use the selected session unless `--reference` is supplied;
they still require all five direction checks. Selecting a pose does not enable
powered return or authorize moving from a folded position.

### Manual manifest alternative

If you already collected the original reports with `hardware.check_arm`, create
a local `outputs/hardware/reference.json`. This deliberately incomplete example
shows the shape of one direction entry. Provide all five keys:
`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`.
Replace the direction placeholder with `positive` or `negative` based on the
observed model direction. Paths are relative to the manifest and refer to the
original `hardware.check_arm` reports, not the direction-check output.

```json
{
  "home": "level-candidate.json",
  "directions": {
    "shoulder_pan": {
      "direction": "<observed direction>",
      "reports": ["before.json", "displaced.json", "returned.json"]
    }
  }
}
```

### Preflight and shadow

Validate the reports against the saved calibration and the same adapter serial
**offline**. This checks consistency, not the operator's physical observations.

```sh
uv run --locked --extra vision python -m hardware.dry_run preflight --serial USB_SERIAL --reference outputs/hardware/reference.json
```

Only after physical verification, with the assembly supported near the measured
reference, torque off, other motor software closed and wrist camera identified,
the following opt-in command opens devices for **read-only** shadow inference:

```sh
uv run --locked --extra vision --extra hardware python -m hardware.dry_run shadow \
  --serial USB_SERIAL --reference outputs/hardware/reference.json --camera CAMERA_INDEX --seconds 2
```

By default the start target is the verified level recording in the manifest.
To select a separate `hardware.check_arm` recording, pass `--start-pose PATH`
to both `preflight` and `shadow`. It must match the adapter and calibration,
pass the report checks, and agree with measured home within four ticks on
every axis. An observation cannot replace the level or direction evidence.

Shadow repeats preflight before opening either device. It checks the saved motor
configuration and reads torque status and position individually on IDs 1–5,
requiring at least 60 ticks of range margin. It never changes torque, even on
failure. Check the log for timing and tracking faults before any further work.
Actual clearances, load response, travel limits, stopping hardware and powered
control remain separate, unverified work.

The read-only panel shows current, recorded and difference ticks. **Return to
start** is disabled on physical hardware. **Start** requires five consecutive
readbacks within two ticks on all axes and a fresh recheck after the click.
Only then does the camera open. Leaving the pose before the first policy
proposal stops the session. The camera watchdog is unchanged.

## Powered balancing

`hardware.deploy` is the only command that sends policy goals to motors. It
is separate from `hardware.dry_run`. Four balancing runs on December 23 sent
11–29 policy commands each and all ended with "Ball lost".
Rehearse first. `sim` runs the same session code against MuJoCo stand-ins
for the bus, wrist camera, clock and operator. It uses virtual time and opens
no devices:

```sh
uv run --locked --extra vision python -m hardware.deploy sim --seed 81000 --dashboard
uv run --locked --extra vision python -m hardware.deploy sim --seed 81000 --correct-sag --seconds 1
uv run --locked --extra vision python -m hardware.deploy sim --seed 81000 --camera-gaps
uv run --locked --extra vision python -m hardware.deploy sim --seed 81000 --flip wrist_flex
```

`--dashboard` shows the panels used on the arm; click through them. Without
it, a scripted operator confirms each step. `--camera-gaps` drops one frame
in 37 from frame 30, as in the [logged capture path](#read-only-sensor-timing-december-23-2026).
`--flip` simulates a wrong direction label on one joint. The stand-ins share
the model's servo, latency and camera assumptions. They do not measure
response, signs, sag or clearance on the real arm.

### Guided start without recreating a pose

For an unchanged assembly with a [selected level session](#default-start-and-arm-snapshot),
run `./launch/balance.sh` on macOS. It uses the project's `.venv`,
the selected adapter, camera 0 and a one-second control budget. The English
desktop guide requires Tk. Keep the launching terminal open throughout the run.
For another camera or adapter, use the following command in a local terminal:

```sh
uv run --locked --extra vision --extra hardware python -m hardware.deploy arm --guided --serial USB_SERIAL --camera CAMERA_INDEX --seconds 1
```

Secure the base, remove the ball and support the arm independently of motor
torque. Keep the paddle face up with the elbow bent, not at full reach.
Leave clearance for the paddle to tilt and for support removal.
Disconnect motor power before repositioning; restore it only after supporting
the stationary arm and withdrawing your hands. The guide opens the bus for
readback only. It never drives to an earlier pose.

The guide reuses the saved LeRobot offsets and ranges. The separate direction
checks map physical motion to the simulation's axes. If a motor read times out,
the USB adapter may be visible even though the servos have no power. With the
arm supported and hands clear, restore motor power for readback. Choose **Retry
reading** only if the pose is unchanged; otherwise choose **Back to step**.
Disconnect motor power before inspecting the three-pin cable to the base motor.

After a shoulder response timeout with verified torque release, **Check reach**
compares the last supported pose with the training model. **Read reach** takes
a torque-off observation and compares its estimated shoulder gravity moment
with the last stop. Disconnect motor power before adjusting the support. The
comparison assumes a level paddle and the midpoint model in `sim.check_pose`;
it does not diagnose a jam, measure actual torque or certify clearance. It
never sets a goal, changes calibration or replaces the level measurement.

- Completed direction checks are reused. For each remaining joint, mark the
  two sides of the joint with aligned tape, record the baseline, move just
  that joint slightly, label the observed direction and return approximately
  to the mark. The mark is local to that check, not a saved five-axis pose.
  Use **New baseline** to redo an unfinished joint or **Exit** to quit setup.
  Accepted steps persist. A flagged reading does not advance the guide.
- Support the paddle level, measure across and along with an inclinometer,
  remove it without disturbing the paddle, and enter the two actual readings.
  Each must be within ±0.5°. A new 21-sample recording supplies this run's
  home. The selected default is unchanged. The run-specific `.reference.json`
  is saved beside the measurement and validated again before the powered session.
- Leave the arm on the support and click **Continue to torque check**.
  Motor writes still require a separate click on **Enable torque**.
  Continue with the session below. If the arm has shifted,
  exit and measure again rather than trying to match encoder values by hand.

### Session

The arm command repeats every [shadow](#preflight-and-shadow) requirement:
a measured level recording and all five direction checks for the selected
start, matching calibration and adapter, and single-turn encoders. It also
requires an attended terminal. Without `--guided`, type `BALANCE` in the
terminal before opening the powered session. Have a tested physical
motor-power cutoff within reach.

```sh
uv run --locked --extra vision --extra hardware python -m hardware.deploy arm \
  --serial USB_SERIAL --camera CAMERA_INDEX --seconds 2
```

1. **Torque off.** With the arm supported and the ball removed, **Enable torque**
   unlocks after five readbacks within 4 ticks of the fresh guided measurement
   (20 ticks for a regular `arm` session using the selected recording).
2. **Hold the current position.** Movement is possible. On IDs 1–5 only, RAM writes set the torque limit to
   at most 700/1000 (never raised), acceleration 254 and goal speed 977. On
   shoulder lift, elbow flex and wrist flex the position gain is raised to
   P=32 (see [position gain](#position-gain)). Each goal
   equals the freshly read position, then torque is enabled. For 0.5 s,
   the supported arm must stay within 4 ticks. A failure here releases torque
   at once, because the support still carries the arm.
3. **Remove the support.** Keep the ball off and clear your hands. In guided
   mode click **Check & correct sag** only after the arm stops settling. This
   authorizes a short movement *before* the camera opens. See below. The arm
   must return within 20 ticks of the original hold goal before activation.
   For a first no-ball check, choose **Exit** instead of **Open camera** and
   follow step 6. Otherwise, confirm the blade looks level and click **Open camera**.
4. **Place the ball** near the centre, withdraw, and press **Space** in the
   camera window once the ball is detected. Three fresh consecutive detections
   must follow within the 20 s acquisition budget. Losing the ball before
   activation requires another Space press. Before activation, the servos hold
   one fixed goal, so a frame up to 0.2 s late only restarts acquisition.
   Leaving the hold tolerance stops the session.
5. **Control.** All [dry-run limits](#limits-and-timing) apply unchanged.
   Goals are sent only before the period deadline and acknowledged
   per motor. The controller accumulates them only after all five succeed.
   Late frames stop the session, apart from one isolated [late frame](#late-camera-frames) per second.
6. **Stop.** On any stop, operator key or the time budget (default 2 s,
   at most 10), no further goals are sent and the servos hold their last goal.
   Once the support carries the arm, click **Release torque** in the guide
   and check the final status. In terminal mode or if the release window
   fails to open, type `RELEASE` at the terminal prompt or cut motor power.
   Ctrl+C at that prompt, an unverified release or a failed bus leaves torque
   on: cut motor power.

The goal speed (steps/s) and acceleration (100 steps/s²) units follow the
Feetech STS convention and are unverified on these servos. The resulting
backstops are 1.5 rad/s and 39 rad/s². The model needs about 0.86 Nm at the
elbow to hold the start pose. Apart from the position gain, RAM settings are
not restored; disconnect motor power after each session. Each run creates `outputs/deploy/<timestamp>-<mode>/`.
`summary.json` records settings, register values, the hold goal, the first
stop and the final torque state. `ticks.jsonl` adds `hold_error_ticks`,
`goal_ticks` and send timing to the dry-run fields.

### Position gain

LeRobot configures every SO-101 servo with P=16, I=0, D=32
(`outputs/hardware/20261223-120922-122703-servo-gains.json`, read with
`hardware.servo_gains`). At P=16 the four guided runs on December 23 sagged
13–22 ticks on shoulder lift at about 10% load. A further 8-tick goal change
then moved the joint 0–1 ticks: the position loop has no integral action, and
gearbox friction holds a small error.

With torque still off, the session sets the EEPROM lock register to 1 (values
are not saved at power-off) and writes P=32, the Feetech factory default, to
the three gravity-loaded joints only. Pan and roll keep their gain. Readback is
verified before torque is enabled. No gain is ever lowered or raised above 32.
After torque-off is verified, the original P and lock values are restored and
`summary.json` records `gains_restored`. If restoring fails, power-cycle the motors.
After the first session, power-cycle and run `hardware.servo_gains` to
confirm P=16 was not saved.

### Guided sag check

The guide uses the new measured level recording, not the previous run or a
hard-coded correction. After the operator click, it samples 15 readings and
rejects unstable or excessive shifts. The 26-tick intake limit applies only
to the check, not to starting the policy. Pan or roll shifts abort.

The correction is a closed loop on shoulder lift, elbow flex and wrist flex.
Every third 30 Hz period (longer than the modelled command latency), it moves
each stuck goal by one tick toward level. It waits while a joint is already
moving and leaves a joint once it is within one tick of level from its sag
side. It pushes back only after an overshoot of more than three ticks, or to
reduce a combined signed pitch error above two ticks. Smaller reversals make
the stuck joints hunt. The correction ends after eight consecutive still
periods with every joint within three ticks and at most two ticks of combined pitch.

Each joint's goal changes by at most 26 ticks in total, and the target-to-encoder
gap stays at or below 30 ticks. Motion is limited to 8 ticks per period
toward level and 4 ticks otherwise. Sag increase, overshoot, missed deadlines,
stale reads and unacknowledged goals all abort. The budget is 4 s.
On hardware, `ticks.jsonl` includes raw load, current, voltage, temperature
and status for the pitch motor with the largest error.

Afterwards, 15 readings must lie within four ticks per joint of measured level,
with at most four ticks of combined signed pitch error. Encoder agreement does
not measure paddle flex or a slipped mount. The policy inherits the corrected
goal, without changing its level reference. The support-removal and
camera-ready panels each time out after 30 seconds; as with **Exit**, this
requests operator-assisted release, not torque off. `trim_steps` counts sag
goal writes, separately from policy commands.

### Rehearsal results, December 23, 2026

Seeds 81000–81009, 10 s budget. These are development runs on the stand-ins,
not a hardware success estimate:

| Condition | Result |
|---|---|
| Nominal | 10/10 balanced for 300 commands; ball within 25.5 mm of centre, joints within 0.076 rad |
| `--camera-gaps` | Gap before activation tolerated; all 10 stopped at the next dropped frame after 33 commands (1.1 s), ball still on the paddle |
| `--flip`, each joint at seed 81000 | Ball driven off within 21–62 commands; stopped at the ball limit; joints within 0.112 rad |

All 25 runs ended with torque off verified. Injected faults behaved as follows:
- A rejected torque enable released the still-supported arm at once.
- An overload trip, Ctrl+C, and a 30 ms bus glitch each stopped and released.
- A permanently dead bus reported that torque-off could not be verified.
- An arm off the recorded start, or one too weak to hold, never started.

### Measured-servo rehearsal, December 23, 2026

`--servo measured` replaces the training servo on the pitch joints with a soft
P-only loop plus gearbox dry friction. It was fitted to the logged P=16 runs:
median sag of 18, 7 and 3 ticks, and the stuck shoulder. Stiffness scales with
the P register written by the session, while friction does not. This is a rough
two-parameter fit to four runs, not a servo identification.

```sh
uv run --locked --extra vision python -m hardware.deploy sim --seed 81000 --servo measured --correct-sag --seconds 10
```

| Condition | Result |
|---|---|
| P=16 (previous behaviour), seeds 81000–81019 | 20/20 sag sessions stopped with shoulder lift moved +0 ticks, as on the arm |
| P=32, sag correction only, seeds 81000–81039 | 40/40 corrected to within 1 tick per joint (sag before: 9–11, 4, 2 ticks) |
| P=32, friction 3–10 ticks × sag 0.7–1.3, 10 seeds each | 90/90 corrected |
| P=32, full guided path, seeds 81000–81019 | 19/20 balanced for 300 commands, ball within 19.8 mm; seed 81009 (4-period latency) stopped at the following-error limit after 138 commands, ball on the paddle |
| Training servo, full guided path, seeds 81000–81004 | 5/5 balanced for 300 commands |

With `--camera-gaps` on the full guided path (seeds 81000–81019), 19/20 balanced
for 300 commands through eight late frames each, ball within 19.8 mm. Seed
81009 again stopped at the following-error limit, after 172 commands. Late frames
0.67 s apart stopped at the second one. A 100 ms gap stopped immediately.

All runs released torque and restored the gains. The friction and stiffness
fit says nothing about pan and roll, backlash or real latency.

### Before the first powered run

- Direction checks: all five complete.
- After the first session with the raised gain, power-cycle and confirm
  P=16 with `hardware.servo_gains`.
- Camera gaps: handled by the [late-frame rule](#late-camera-frames). Check
  `late_frames` and the first stop in `summary.json` after each run.
- The selected level recording stores tilt readings of exactly 0.0 and 0.0.
  Confirm that both were measured, not entered as placeholders.
