# SO-101 ball balancing

## Phase 2 — wrist camera and perception

**Start here:** [Phase 2 handoff](docs/phase2.md). Lens calibration is complete.
The next task is to measure the camera pose relative to the paddle, **not** to
retrain the controller or repeat lens calibration. The [selected InnoMaker fit](configs/vision/innomaker-1920x1080.json)
is versioned; the rotated physical grip is not yet the default simulation profile.

### Recalibrating the lens (optional)

Use the printed **PRINT-1 ChArUco** board, not a plain checkerboard. Run from the
repository root, confirm the wrist camera in the preview, then press **A** for
guided capture. If necessary, change `--camera 0` to `--camera 1`.

```sh
uv run --locked --extra vision python -m vision.calibrate --camera 0
```

See [camera calibration](docs/calibration.md) for print checks, controls, results
and resuming. This optional tool opens a camera, never the robot.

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
