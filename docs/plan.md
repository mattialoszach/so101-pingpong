# Current plan: balance with two wrist joints

Updated December 31, 2026. This replaces the five-joint plan. Earlier work is in
[history](history/).

**Goal:** keep a gently placed ball on the paddle for 10 s, without pushes.
After that, 60 s in at least 3 of 5 tries. Bouncing comes later.

## Why the plan changed

- The servos look healthy. With a fixed goal at P=96, the encoders stood
  completely still in 8 of 9 logged runs. There were no servo alarms, and
  temperatures stayed at 30–37 °C.
- The jerky motion came mostly from control. In the four balancing runs of
  December 23, the policy reversed joint goals about 2–11 times per second.
  All four ended with "Ball lost" after 11–29 commands (under 1 s).
- At P=96 the wrist overshoots a step by 18% (flex) and 33% (roll). At P=64,
  D=32, the test showed no overshoot. Pan and shoulder ring at about 3–4 Hz.
- The policy depends on a level paddle. In simulation (60 episodes of 10 s):

| Paddle lean | Five-joint policy `real-retaped-1500` | Two wrist joints, lean unknown | Two wrist joints, lean known to 0.5° |
|---|---:|---:|---:|
| 0° | 45 | 49 | 48 |
| 1° | 11 | 43 | 47 |
| 2° | 1 | 25 | 45 |

Measured on the December 31 mount profile. The prototype is untuned and this
simulation has no paddle wobble. Use the table to compare the two, not to predict
results on the arm. The code is in `outputs/prototypes/` (local, not in Git).

**The paddle probably was not level in earlier runs.** All level recordings say
exactly 0.0/0.0, but on one unchanged mount (December 23 afternoon to 24) their
encoder pitch varies by about 5°. That alone could explain the lost balls.

## Design

| Part | Decision |
|---|---|
| Joints | Wrist flex and wrist roll balance. Pan, shoulder and elbow hold still. |
| Controller | Spring/damper on ball position and speed. No trained policy. |
| Ball detection | Keep it. It now ignores the thin orange edge of the rubber. The shape check ended 3 of the 4 old runs; test it on a rolling ball before loosening it. |
| Position | Keep the neural estimator, retrained for the new mount (`weights/mount-20261231-estimator.pt`). |
| Speed | Replace the smoothed frame difference with a motion filter. It estimates position, speed and paddle lean, allows for camera delay, and predicts through missed frames. |
| Servo gain | Start at P=64, D=32 on the wrist. |
| Tilt range | Start at ±5.7°. If faster balls are lost, try ±8–10° before adding joints. |
| Old policy | Keep `weights/real-retaped-1500.pt` for comparison. |

## Steps

### 1. Mount and calibration (done except the checks below)

- [x] **Camera pose:** session `20261231-192400`, three placements, agreeing within
      0.6 mm across and 1.3 mm along the paddle.
- [x] **Mount profile:** `configs/mount-20261231.json`. The same with measured servo
      response, delay and late frames: `configs/real-20261231.json`.
- [x] **Position estimator** retrained: 0.27 / 2.36 mm error in simulation.
- [x] **Camera settings:** 10 ms shutter, fixed gain and white balance, applied by
      every program that opens the camera (`vision/camera.py`). A resting ball was
      found in 90 of 90 live frames with 0.03 / 0.2 mm jitter.

| Value | Old mount | New mount | Source |
|---|---:|---:|---|
| Paddle angle in the gripper | 0° (assumed) | −3° | Jaw edge in the wrist photo, about ±1° |
| Handle width between the jaws | 34 mm | 23 mm | Gripper angle fitted to the photo; the neck measures 24 mm |
| Weight | 112 g | 95 g | Reported 90–100 g |
| Balance point from butt | 140 mm | 147 mm | Calculated, not measured |
| Handle length | 105 mm | 95 mm | Estimated: the blade sits about 10 mm closer |

Still open, none of it blocks the simulation work:

- [ ] With motor power off, press on the paddle tip and sides. The bare-wood neck is
      thin and notched. If it flexes, brace it and calibrate again.
- [ ] With the arm connected, run `uv run --locked --extra hardware python -m hardware.read_gripper`
      (reads only) and compare with `gripper_rad` 0.10 in the mount profile.

Lens calibration and the LeRobot motor calibration are unchanged. Correcting the
weight or gripper angle does not require retraining the estimator; a new camera
pose does.

**Do not run `launch/balance.sh`.** It still uses the old five-joint policy, which
was trained for the previous mount.

### 2. Simulation

- [ ] Start from `configs/real-20261231.json` and add what the real arm showed: paddle lean and slow droop, wrist overshoot,
      3–4 Hz wobble, play in the grip, missed detections, ball sticking slightly.
- [ ] Replay the recorded wrist tests to check that the simulated wrist responds
      like the real one.
- [ ] Build and tune the motion filter and the two-joint controller together.

**Pass:** at least 90% of tries last 10 s, with leans up to 2°, varying delay
and missed detections.

### 3. Arm without a ball

- [ ] Measure the actual paddle lean in both directions with an inclinometer. Do not
      enter 0.0/0.0 unless that is the reading.
- [ ] Measure the camera delay with a small wrist wiggle (test to be written).
- [ ] Check that the wrist moves smoothly at P=64, D=32.

### 4. Arm with a ball

- [ ] Short runs first, then 10 s, then 60 s in 3 of 5.

## Reference

[FelixW1020/so101-ball-balance](https://github.com/FelixW1020/so101-ball-balance)
balances with the same two joints and no trained model (best run 72 s). It has
no license file, so we use the ideas and write our own code.
