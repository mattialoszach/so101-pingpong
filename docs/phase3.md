# Phase 3 — five-joint controller dry run

**Only MuJoCo receives actions.** There is no actuator writer, torque switch,
automatic homing or powered mode. The gripper (ID 6) is excluded. A software
stop ends inference; it cannot stop an externally powered arm. These checks
do not replace a physical emergency stop or establish safe hardware limits.

## Run without devices

From the repository root, run a randomized closed-loop episode or reprocess a
local [raw wrist recording](phase2.md). Neither command opens a camera or port.

```sh
uv run --locked --extra vision python -m hardware.dry_run sim --seed 81000 --dashboard
uv run --locked --extra vision python -m hardware.dry_run replay outputs/tracking/20261222-133950-165052 --start-frame 99
```

`--dashboard` is optional offline. **Q**, **Esc**, closing the window or
**Ctrl+C** ends a run. `--seconds` sets a budget of 1–10 seconds at 30 ticks/s
(default 300 ticks). Simulation and replay use simulated or recorded time,
not wall-clock pacing. A short time limit is not a full balance result.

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
| Frame and encoder intervals | 16.7–50 ms; maximum age 50 ms |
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

## Arm verification handoff

**Next physical step, not yet complete:** support the arm mechanically, without
a ball, and follow the [level measurement](calibration.md#recording-a-level-candidate)
and [direction checks](calibration.md#offline-direction-check). The earlier stable
observation lacks a synchronized two-axis reading. Do not substitute a single
phone reading, simulated pose or guessed direction. Reuse the existing LeRobot
calibration; no range sweep or gripper calibration is needed.

Create a local `outputs/hardware/reference.json`. This deliberately incomplete
example shows the shape of one direction entry. Provide all five keys:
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

Shadow repeats preflight before opening either device. It checks the saved motor
configuration and reads torque status and position individually on IDs 1–5,
requiring at least 60 ticks of range margin. It never changes torque, even on
failure. Check the log for timing and tracking faults before any further work.
Actual clearances, load response, travel limits, stopping hardware and powered
control remain separate, unverified work.
