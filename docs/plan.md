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

| Unknown paddle lean | Five-joint policy `real-retaped-1500` | Wrist-only prototype |
|---|---:|---:|
| 0° | 53 | 50–54 |
| 0.5° | 28 | 49 |
| 1° | 13 | 44 |
| 2° | 0 | 25 (48 if the lean is known) |

The prototype is untuned and this simulation has no paddle wobble. Use the
table to compare the two, not to predict results on the arm.

## Design

| Part | Decision |
|---|---|
| Joints | Wrist flex and wrist roll balance. Pan, shoulder and elbow hold still. |
| Controller | Spring/damper on ball position and speed. No trained policy. |
| Ball detection | Keep it, with a less strict shape check (it ended 3 of the 4 runs). |
| Position | Keep the neural estimator, retrained for the new camera pose. |
| Speed | Replace the smoothed frame difference with a motion filter. It estimates position, speed and paddle lean, allows for camera delay, and predicts through missed frames. |
| Servo gain | Start at P=64, D=32 on the wrist. |
| Tilt range | Start at ±5.7°. If faster balls are lost, try ±8–10° before adding joints. |
| Old policy | Keep `weights/real-retaped-1500.pt` for comparison. |

## Steps

### 1. Mount and calibration (in progress)

The paddle was remounted. Photos from December 31 show tape around the handle
and gripper, a narrowed bare-wood neck with ragged notches, and packing at the butt.

- [ ] With motor power off, press on the paddle tip and sides. Brace the neck
      and handle if anything flexes or shifts. Do this **before** calibrating.
- [ ] Measure the paddle again:

| Measurement | Old profile | New mount |
|---|---:|---|
| Weight | 112 g | 90–100 g (reported; exact value needed) |
| Balance point from butt | 140 mm | |
| Total length | 251 mm (from handle + blade) | |
| Handle length | 105 mm | |
| Handle width × thickness | 34 × 20 mm | |
| Butt to jaw tips | 69 mm | |

- [ ] Run the [camera-to-paddle calibration](calibration.md#camera-to-paddle-pose)
      with three PADDLE-1 placements.
- [ ] Create a new profile in `configs/` from both, then retrain the estimator.

Lens calibration and the LeRobot motor calibration stay valid as long as the
lens, motors and horns were not changed.

**Until this step is done, do not run `launch/balance.sh`.** It still uses the
camera pose of the previous mount.

### 2. Simulation

- [ ] Add what the real arm showed: paddle lean and slow droop, wrist overshoot,
      3–4 Hz wobble, play in the grip, missed detections, ball sticking slightly.
- [ ] Replay the recorded wrist tests to check that the simulated wrist responds
      like the real one.
- [ ] Build and tune the motion filter and the two-joint controller together.

**Pass:** at least 90% of tries last 10 s, with leans up to 2°, varying delay
and missed detections.

### 3. Arm without a ball

- [ ] Measure the actual paddle lean in both directions. Every earlier level
      recording says exactly 0.0/0.0; confirm whether those were measured.
- [ ] Measure the camera delay with a small wrist wiggle (test to be written).
- [ ] Check that the wrist moves smoothly at P=64, D=32.

### 4. Arm with a ball

- [ ] Short runs first, then 10 s, then 60 s in 3 of 5.

## Reference

[FelixW1020/so101-ball-balance](https://github.com/FelixW1020/so101-ball-balance)
balances with the same two joints and no trained model (best run 72 s). It has
no license file, so we use the ideas and write our own code.
