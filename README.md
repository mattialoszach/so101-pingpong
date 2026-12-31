# SO-101 ball balancing

![The same paddle calibration target seen by the real wrist camera and rendered in MuJoCo](assets/report/phase2-wrist-pair.jpg)

An SO-101 arm with a taped ping-pong paddle and a wrist camera, learning to keep
a ball on the paddle. Above: the real wrist camera (left, previous mount) and its
MuJoCo counterpart (right).

**Status, December 31, 2026:** slow balls balance on the real arm, using two wrist
joints. The longest stretch without losing the ball was 19 s with a learned policy and
8 s with the classic controller. Faster balls and the front of the paddle are still
hard: quick wrist motion makes the paddle shake at about 3 Hz. **[Read the current plan](docs/plan.md).**

## Setup

Python 3.12 and `uv`, from the repository root:

```sh
uv sync --locked
```

## Calibrate the paddle camera

Needed after every remount. This opens the camera only, never the motors. Support
the arm, switch motor power off, and print
[PADDLE-1](output/pdf/so101-paddle-1-a4.pdf) at actual size.

```sh
uv run --locked --extra vision python -m vision.calibrate_paddle --camera 0 --thickness-mm 0.1
```

`0.1` is plain paper directly on the rubber; otherwise use the measured height from
rubber to print. Put the cross 73 mm back from the paddle tip, arrow toward the tip.
Press **Space** once per placement and place the paper three times. **Q** exits.
See the [full procedure](docs/calibration.md#camera-to-paddle-pose). The
[lens calibration](docs/calibration.md#lens-calibration-optional) is separate and
only needed if the lens was touched.

The shutter, gain and color are set automatically from
[camera-settings.json](configs/vision/camera-settings.json) (needs `brew install libusb`).
Run `uv run --locked --extra vision python -m vision.camera` to show them, `--apply` or `--reset` to change them.

## Simulation

No camera or robot needed:

```sh
uv run --locked --extra vision mjpython -m sim.live_camera             # interactive demo (macOS)
uv run --locked --extra vision python -m sim.eval_camera --episodes 1  # short check
```

On other systems, use `python` instead of `mjpython`. In the demo, **Enter** starts
a new episode, **Space** pauses, **N** pushes the ball and **Q** exits. Both still
use the earlier five-joint policy, on the current mount.

## Real arm

Read the [hardware guide](docs/hardware.md) first. The scripts below **power the arm**.

| Script | Purpose |
|---|---|
| `launch/gain-test.sh` | Hold still at different servo gains |
| `launch/servo-test.sh` | Small steps on each joint |
| `launch/motion-test.sh` | Slow sine motion on each joint |
| `launch/wiggle.sh` | No ball: level the arm, wiggle the wrist, measure the camera delay |
| `launch/wrist-balance.sh` | Two-wrist balancing, 2 s with the classic controller by default. `--controller rl-filter` or `rl-history` picks a learned one, `--seconds 0` runs until **Q** |
| `launch/balance.sh` | Earlier five-joint balancing. **Do not run**: its policy was trained for the previous mount. |

## Where things are

| Folder | Contents |
|---|---|
| `vision/` | Calibration, ball detection and position estimate |
| `sim/` | MuJoCo model, training and evaluation |
| `hardware/` | Motor checks, tests and powered sessions |
| `configs/` | Paddle, camera and servo profiles. Current: `mount-20261231.json`, `real-20261231.json`, `balance-20261231.json` (two-wrist simulation) |
| `weights/` | Trained models; check with `shasum -a 256 -c weights/SHA256SUMS` |
| `outputs/` | Local logs and raw calibration images, not in Git. Keep the calibration sessions. |

| Document | Contents |
|---|---|
| [Plan](docs/plan.md) | Current goal, design and next steps |
| [Calibration](docs/calibration.md) | Camera, lens and motor calibration |
| [Hardware](docs/hardware.md) | Tests, limits and powered sessions |
| [Simulation](docs/simulation.md) | Measurements, control loop and noise |
| [History](docs/history/) | Earlier work: [camera and perception](docs/history/phase2.md), [gallery](docs/history/gallery.md), [training](docs/history/training.md), [experiments](docs/history/experiments.md) |

## Credits

Based on [zecice/so101-pingpong-balance](https://github.com/zecice/so101-pingpong-balance/tree/a2e6f88b50e97b93e492debe4279d6047add6716).
Its released `weights/controller.pt` is included unchanged as `weights/reference.pt`
for regression checks, not as a starting point for training. SHA-256:
`a7019d5d1d1bc8911a4aed9bf2dfe80d758daa3b81554ec95c6d6acdca603c43`.
See `LICENSE.reference` for upstream code and weights, and `assets/so101/README.md`
for model provenance and modifications.
