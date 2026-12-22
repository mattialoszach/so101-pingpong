# SO-101 ball balancing

![The same paddle calibration target seen by the real wrist camera and rendered in MuJoCo](assets/report/phase2-wrist-pair.jpg)

The real wrist camera (left) and its MuJoCo counterpart (right) see the same
printed target. [See the setup, simulation and calibration gallery](docs/gallery.md).

## Phase 2 — wrist camera and perception

**[Neural estimator and closed-loop results](docs/phase2.md#neural-estimator-and-camera-feedback).**
`weights/retaped-estimator.pt` was trained from scratch on simulated detections,
not on real images or upstream weights. In 20 paired simulation runs, the frozen
controller balanced for 10 s in 20 with neural estimates and 17 with geometry.
These are four starts at five command delays, **not** a hardware success rate.
Try both with rendered wrist images, without a camera or robot:

```sh
uv run --locked --extra vision python -m sim.eval_camera --episodes 1
```

**Interactive MuJoCo demo** (macOS; use `python` instead of `mjpython` elsewhere):

```sh
uv run --locked --extra vision mjpython -m sim.live_camera
```

Focus the window and press **Enter** for a new randomized 10-second episode,
**Space** to pause/resume, **N** for an extra simulated push, **Q** to exit.
The inset shows the rendered wrist input. The retaped model uses the neural
estimator and frozen PPO, not true ball state. Each episode samples 0–4 ticks
of command delay, physics and starting state. Two pushes are scheduled by
default; use `--nudges 0` for undisturbed trials or `--seed 42` to repeat a
sequence. Restarting mid-run skips it without counting a failure.

**[Read-only tracking trials](docs/phase2.md#read-only-tracking).** With the
retaped mount unchanged, support the arm level, **power it off**, remove the
paper and start with the empty black face. Confirm the wrist view, then press
**Space** to log each trial. **Q** exits early. Use the second command with
the ball stationary. The tracker never opens a robot interface or loads a
policy. Add `--estimator weights/retaped-estimator.pt` for neural XY; the
default remains geometry. Raw image recording is opt-in.

```sh
uv run --locked --extra vision python -m vision.track_ball --camera 0 --trial empty --seconds 5
uv run --locked --extra vision python -m vision.track_ball --camera 0 --trial stationary
```

Review `outputs/tracking/` before slow rolls. XY and velocity assume contact
with the rubber. The [5.93% size gap](docs/phase2.md#diameter-investigation)
persists without the renderer. No scale correction was applied. The stationary
trial detected 591/591 frames. The [first roll](docs/phase2.md#first-live-roll)
located periodic waits inside camera reads. Latency and physical accuracy remain unverified.
For a camera-free check:

```sh
uv run --locked --extra vision python -m sim.check_tracking
```

**Wrist camera pose:** the retaped grip passed three-placement repeatability
in session `20261222-125323`. This is a candidate, not a measured ball-accuracy
result. After any remount, start a fresh session. Use
[PADDLE-1](output/pdf/so101-paddle-1-a4.pdf) at actual size and follow the
[paddle calibration procedure](docs/calibration.md#camera-to-paddle-pose).
Keep the arm supported and powered off. Replace `HEIGHT_MM` with the measured
height from black rubber to printed surface:

```sh
uv run --locked --extra vision python -m vision.calibrate_paddle --camera 0 --thickness-mm HEIGHT_MM
```

The tool uses the [selected InnoMaker fit](configs/vision/innomaker-1920x1080.json).
No ball is needed to fit the pose. Use `--preview outputs/extrinsics/SESSION`
to check free ball motion on an unchanged mount. Absolute ball accuracy is
unverified. The [retaped MuJoCo wrist profile](configs/wrist-retaped.json)
is opt-in. Render a distorted target and ball offline, without a camera or robot:

```sh
uv run --locked --extra vision python -m sim.wrist --profile configs/wrist-retaped.json --output outputs/wrist-retaped
```

See [real vs simulated views](docs/phase2.md#real-vs-simulated-wrist-views)
for the comparison workflow. Phase 1 defaults and the frozen policy are unchanged.

### Recalibrating the lens (optional)

Use the printed **PRINT-1 ChArUco** board, not a plain checkerboard. Run from the
repository root, confirm the wrist camera in the preview, then press **A** for
guided capture. If necessary, change `--camera 0` to `--camera 1`.

```sh
uv run --locked --extra vision python -m vision.calibrate --camera 0
```

See [camera calibration](docs/calibration.md) for print checks, controls, results
and resuming. This optional tool opens a camera, never the robot.

## Phase 3 — controller dry run and follower calibration

Run the [30 Hz controller dry run](docs/phase3.md) with the retaped wrist
camera rendered in MuJoCo, the trained estimator, frozen PPO and provisional
joint limits. No physical devices are opened. Omit `--dashboard` for headless use.

```sh
uv run --locked --extra vision python -m hardware.dry_run sim --seed 81000 --dashboard
```

Only MuJoCo receives actions. Recording replay and read-only shadow mode
log one-step proposals. Live shadow requires a measured two-axis level pose
and direction evidence for all five joints. No hardware actuation is implemented.

Run `uv run --locked python -m hardware.calibration` to inspect the saved
LeRobot `my_awesome_follower_arm` calibration **offline**. The loader uses
only the five arm joints (IDs 1–5), never the gripper (ID 6). It does not
open a port, write calibration or move motors.

The [read-only hardware check](docs/calibration.md#read-only-arm-check) matched
all five motors on December 22. The second supported pose was stable and away
from saved range boundaries. The [offline pose comparison](docs/calibration.md#offline-comparison-with-the-retaped-model)
tests a hypothetical leveled version in simulation only. The observation is
not a verified level pose or a motion target. [Direction checks](docs/calibration.md#offline-direction-check)
are offline. No hardware motion or policy deployment is enabled.

## Phase 1 — simulation

Headless MuJoCo simulation and state-based PPO. Training uses no rendering, OpenCV,
camera, robot drivers or hardware access. New training runs use the **measured wooden paddle**
and the reference arm dynamics. The latter are not calibrated to the target 12 V
follower. Do not send simulator targets or joint limits to a robot.

Based on [zecice/so101-pingpong-balance](https://github.com/zecice/so101-pingpong-balance/tree/a2e6f88b50e97b93e492debe4279d6047add6716).
The released `weights/controller.pt` is included unchanged as `weights/reference.pt`
for regression checks, not used to initialize training. Its SHA-256 is
`a7019d5d1d1bc8911a4aed9bf2dfe80d758daa3b81554ec95c6d6acdca603c43`.
See `LICENSE.reference` for upstream code and weights, and `assets/so101/README.md`
for model provenance and modifications.

### Simulation quick start

Phase 1 is complete in simulation. The selected policy balances on the measured
paddle using noisy simulated positions, **not** camera images. It is not a hardware
controller. Run from the repository root with Python 3.12 and `uv`:

```sh
uv sync --locked
uv run --locked python -m sim.eval_policy --controller weights/taped-recovery-100.pt --episodes 2 --seed 63000
```

This local smoke check runs ten episodes (two starts × five command delays), not
training. Omit `--episodes 2` for 200 trials. To avoid local simulation, use the
[Modal workflow](docs/training.md#modal). Without `--controller`, evaluation runs
the upstream regression policy, **not** the selected taped-paddle model.

### Simulation results and navigation

| Held-out simulation | Baseline 1,050 | Recovery 100 |
|---|---:|---:|
| 10 seconds | 97.5% | 97.0% |
| 60 seconds | 97.0% | 96.5% |
| One scheduled push | 75.5% | 78.0% |
| Two scheduled pushes | 67.5% | 75.5% |

Each cell uses 40 matched starts at five delays. The recovery policy trades one
normal success out of 200 for better push recovery and lower sampled joint motion.
A simulated +1.5° mounting error dropped its success to 62%; correcting the wrist
home pose restored 97%. The actual mounting angle is unknown.

- [Simulation](docs/simulation.md): measurements, mount diagram, control loop, noise and profile conventions.
- [Training](docs/training.md): local and Modal commands, checkpoint handling, recovery curriculum and snapshots.
- [Experiments](docs/experiments.md): run history, seed sets, benchmark results, limitations and handoff.
- [Checkpoint hashes](weights/SHA256SUMS): verify with `shasum -a 256 -c weights/SHA256SUMS` from the repository root.

`outputs/` contains local logs, checkpoints, raw calibration images and evaluation
records. These are not versioned; keep the calibration sessions for offline refitting.
They are not required to evaluate the four versioned policies. Phase 1 does not
consume camera images or control hardware.
