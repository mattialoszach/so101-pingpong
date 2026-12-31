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

- [x] **Imperfections:** `configs/balance-20261231.json` and `sim/wrist_env.py` add lean,
      droop, wrist overshoot, 3–4 Hz wobble, grip play, missed detections and a sticking ball.
- [x] **Wrist response:** fitted to the recorded P=64, D=32 step tests. The replay
      (`sim.replay_servo`) is within 0.4 encoder ticks RMS.
- [x] **Filter and controller:** `hardware/wrist_control.py`, tuned gains in
      `configs/wrist-gains.json`.

**Pass:** at least 90% of tries last 10 s, with leans up to 2°, varying delay
and missed detections. **Reached** in simulation, on starts not used for tuning:

| Lasted 10 s (600 runs each) | 0° | 1° | 2° | Wrist travel at 2° |
|---|---:|---:|---:|---:|
| Classic, lean known to 0.5° | 100.0% | 100.0% | 99.7% | 5°/s |
| Classic, lean unknown | 99.8% | 98.5% | 92.8% | 7°/s |
| RL on the filter, lean unknown | 99.8% | 99.7% | 95.8% | 8°/s |
| RL on raw history, lean unknown | 90.7% | 86.0% | 64.2% | 17°/s |

- Without a lean measurement, almost every lost ball is lost in the first second, before
  the filter knows the lean. A lean known to 0.5° nearly removes these losses.
- 60 s at 1° of lean: 60 of 60 runs.
- **Classic first on the arm.** RL trained on assumed values and cannot be adjusted by hand.
  RL on the filter stays as the challenger (`sim/wrist_policy.py`, weights in
  `outputs/wrist-policy/`, local, one training run each).
- One push: 97% kept at 0.15 m/s, 39% at 0.25 m/s (classic, 1° of lean).
- A sudden 2° grip slip mid-run drops success to 63%; tilt directions wrong by 15° still
  give 94%.
- Position noise and a longer camera delay hurt most (at 1.5° of lean, 92.5% with 1.5×
  noise and 91% at 167 ms). Wobble, misses and overshoot matter less than expected.

- **Full session rehearsal** (`hardware.deploy sim --controller wrist`), with rendered images,
  the real detector and position estimator, levelling and 5% dropped detections: 40 of 40
  runs lasted 10 s at 1° and 2° of lean (10 different starts). The filter found the lean to
  about 0.1°.

Assumed, not measured: background wobble, miss rate, grip play, rolling friction. The
three held joints start within 0.6° of level; the older simulation used 1.7°.

```sh
uv run --locked python -m sim.eval_wrist                      # classic controller, 0/1/2 degrees
uv run --locked python -m sim.eval_wrist --lean-known 0.5     # lean measured beforehand
uv run --locked python -m sim.tune_wrist --start configs/wrist-gains.json --seed 3
```

### 3. Arm without a ball

Done December 31: camera delay 43 ms (`--camera-delay-periods 1`), both directions correct.
The neck check below is still open.

Run `./launch/wiggle.sh`. After the guided setup it levels the arm, moves each wrist joint
by ±1.4° and prints the camera delay. In simulation it is within 3 ms of the true delay.
If a wrist joint moves opposite to its direction check it ends with "DO NOT BALANCE".
Keep still, detailed objects (books, a printed page) behind the paddle.

- [ ] With motor power off, check that the neck does not flex.
- [ ] While the arm still holds level after the wiggle, before releasing, measure the actual paddle lean in both directions with an inclinometer. Do not
      enter 0.0/0.0 unless that is the reading. Give it to the filter (`--right-low`, `--tip-low`, seen from the
      handle with the black face up): within 0.5° is enough. A wrong reading is worse than none.
- [ ] Note the camera delay. The filter assumes 100 ms (3 periods).
- [ ] Check that the wrist moves smoothly at P=64, D=32: about 10 reversals per joint.

### 4. Arm with a ball

First runs, December 31 (118 s of balancing): longest stretch 19.1 s with `rl-filter`, 8.3 s with
the classic controller. A covered or lost ball now pauses the run instead of ending it. Open problems:

- The classic controller shakes the wrist flex at about 3 Hz, mostly with the ball near the front. Fast flex
  motion shifts the measured ball along the handle by about 12 mm per 100 rad/s², about 30 mm near the front:
  the paddle probably flexes on its neck.
- Balls faster than about 0.1 m/s often roll off. The wrist goals then sit at their ±0.1 rad limit.

`configs/balance-neck.json` adds the flexing neck, 43 ms camera delay and rolls up to 0.25 m/s to the
simulation. Kept 5 s after a roll started within 45 mm of the centre in any direction (240 runs each,
about ±6 points; the classic rows 160 runs):

| Controller | 10 cm/s | 15 cm/s | 20 cm/s | Wrist shake above 2.4 Hz |
|---|---|---|---|---|
| `rl-filter` (used December 31) | 76% | 41% | 8% | 0.15° |
| `rl-smooth` (new, ±0.10 rad) | 77% | 44% | 9% | 0.08° |
| `rl-fast` (new, ±0.16 rad, twice the speed) | 84% | 55% | 15% | 0.09° |
| `wrist`, gains of December 31 | 76% | 41% | 9% | 0.18° |
| `wrist`, retuned (`configs/wrist-gains-neck.json`, now the default) | 78% | 44% | 10% | 0.10° |

900 more training rounds changed nothing, so the limit is wrist range, speed and delay rather than
training.

Runs on the arm, January 1, with hand-placed and mostly slow balls. The runs differ in length, so this is
not a fair ranking:

| Controller | Balancing time | Longest stretch | Median distance from centre |
|---|---|---|---|
| `wrist`, retuned | 34 s | 12.4 s | 20 mm |
| `rl-smooth` | 42 s | 10.8 s | 11 mm |
| `rl-fast` | 640 s | 347 s | 7 mm |

In the `rl-fast` run the warmest motor rose from 36 to 50 °C in about 11 minutes. The run stops at 55 °C.

- [ ] Short runs first, then 10 s, then 60 s in 3 of 5. Add `--seconds 10` for longer runs:

```sh
./launch/wrist-balance.sh --camera-delay-periods 3 --right-low 0.4 --tip-low -0.8   # your readings
```

## Reference

[FelixW1020/so101-ball-balance](https://github.com/FelixW1020/so101-ball-balance)
balances with the same two joints and no trained model (best run 72 s). It has
no license file, so we use the ideas and write our own code.
