# Balancing a ping-pong ball with an SO-101 arm

A 3D-printed robot arm holds a ping-pong paddle and keeps a ball on it, using only the small
camera on its wrist. We tried two ways of controlling it: a classic controller (motion filter plus
spring and damper) and policies trained with reinforcement learning in MuJoCo. Both work on the real
arm. In our longest run the ball stayed on the paddle for almost six minutes in one go.

| Rolling the ball on | Pushing it with a finger |
|---|---|
| ![A ball is rolled onto the paddle and the arm brings it to the centre](assets/readme/roll.gif) | ![A finger pushes the ball and the arm catches it again](assets/readme/push.gif) |

If nobody touches the ball, it comes to rest and just stands there:

![The ball standing still on the paddle, with a timer](assets/readme/standing-still.gif)

## Setup

![The real arm with paddle and wrist camera, and the same arm in simulation](assets/readme/setup.jpg)

- SO-101 follower arm with STS3215 servos
- a normal paddle with a shortened handle, clamped in the gripper and wrapped in tape
- an InnoMaker 1080p USB camera on the wrist, looking along the paddle at 30 images per second
- a laptop, everything runs on its CPU

The camera moves together with the paddle. That is handy because the ball position comes out directly
in paddle coordinates, but the camera cannot tell if the paddle is level. So we level it once with a
phone before a run, and the controller estimates the remaining lean while balancing.

## How it works

![From the camera image to the wrist goals, and the two networks](assets/readme/pipeline.png)

1. **Find the ball.** Orange colour plus a check that the outline is round and has the right size.
2. **Position net.** A small network turns the last three detections into a position on the paddle. It
   was trained only on simulated detections. In simulation it is off by about 0.3 mm across the paddle
   and 2.4 mm along the handle, where the camera looks at a very flat angle.
3. **Motion filter.** A Kalman filter estimates position, speed and paddle lean. It also makes up for
   the age of the image (we measured 43 ms) and carries on when the ball is missed for a few images.
4. **Controller.** Gives new goals for the two wrist joints, 30 times per second.

These are the controllers we compared:

| Name | What it does |
|---|---|
| `classic` | Spring and damper on the filter output, gains tuned automatically in simulation |
| `rl-filter` | Policy that sees the filter output |
| `rl-history` | Policy without the filter, sees the last 10 raw measurements and has to figure out speed and delay itself |
| `rl-smooth` | Filter output and the last 6 raw measurements, pays a penalty for jerky motion |
| `rl-fast` | Like `rl-smooth`, but may tilt the wrist further (9° instead of 6°) and twice as fast |

All policies are small MLPs with two hidden layers of 256, trained with our own PPO code.

## From five joints to two

At first we trained a policy that moves all five arm joints (the sixth motor is only the gripper). It
worked nicely in simulation. On the real arm it lost the ball within a second, in all four attempts.
Shoulder and elbow have to carry the weight of the whole arm, so they need a lot of torque, sag a bit and
react late. The policy tried to correct that, and the arm started to swing at 3 to 4 Hz.

![Joint angles with five joints and with two joints](assets/readme/five-vs-two.png)

So now pan, shoulder and elbow only hold their position, and the two wrist joints do the balancing. They
carry almost no weight, and two joints are enough to tilt the paddle in every direction. This made a big
difference. The old five-joint code is still in the
[history](https://github.com/mattialoszach/so101-pingpong/tree/901ae12).

## Simulation and training

The MuJoCo model uses the measured size and weight of our paddle, and the camera pose comes from a
printed marker sheet. This is the wrist camera next to its simulated version, with the ball at the
same spot:

![Real wrist camera image next to the simulated one](assets/readme/wrist-view.jpg)

A clean simulation was not enough, so we kept adding what we saw in the logs of the real arm: slow servos
with friction, camera delay, missed detections, a paddle that is not quite level and wobbles, and a handle
that bends a little. Most of this is random in every episode, and so are the ball's starting speed and the
pushes. One policy takes about 7 million steps, which is roughly 15 minutes on the laptop.

Here is the same kind of push on the real arm and in simulation, both with `rl-fast`:

![A push on the real arm and in simulation](assets/readme/real-vs-sim.gif)

## Results

In simulation, we roll the ball once from near the middle and check if it is still on the paddle after 10
seconds (400 runs per point, paddle leaning by 1°):

![Success rate of all controllers against the speed of the ball](assets/readme/benchmark.png)

In this test the tuned classic controller is about as good as `rl-smooth`. `rl-fast` is clearly
better, mostly because it is allowed to move more. Without the filter (`rl-history`) it gets a lot worse.

On the real arm we tried different things with each controller (rolling the ball on, pushing it, just letting
it stand), so we don't compare times there. The longest run was with `rl-fast`, 5 min 52 s without losing
the ball:

![Distance of the ball from the centre during two long runs](assets/readme/long-run.png)

In the calmest run the ball stayed within 3 mm for almost a minute while the wrist hardly moved.
Once it stands still there is nothing left to correct, so in principle it can stay there forever. In
practice the motors get warm from holding the arm up, and we stop at 55 °C.

What doesn't work well yet are fast balls. Above roughly 15 cm/s most of them roll off before the wrist
has tilted far enough.

## Running it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --extra vision --extra hardware

uv run mjpython -m sim.demo                        # watch it in simulation (python instead of mjpython on Linux)
uv run python -m sim.eval_wrist --speed 0.1        # compare all controllers
uv run python -m sim.wrist_policy hybrid --fast --smooth 0.1 --iters 1000    # train rl-fast
uv run python -m hardware.deploy sim --controller rl-fast    # the full arm program, without an arm
```

On the real arm, after the [calibration](docs/calibration.md) and after reading the
[safety notes](docs/hardware.md):

```sh
./launch/wiggle.sh                                            # no ball, checks camera delay and directions
./launch/wrist-balance.sh --controller rl-fast --seconds 0    # balance until Q is pressed
```

| Folder | |
|---|---|
| `sim/` | MuJoCo model, training, evaluation |
| `vision/` | camera calibration, ball detection, position net |
| `hardware/` | motor access, limits, operator windows, the balancing session |
| `configs/`, `weights/` | measured setup, simulation settings, trained networks |

## Credits

The project started from [zecice/so101-pingpong-balance](https://github.com/zecice/so101-pingpong-balance),
which solves the same task with a learned policy on all five joints. We still use parts of its simulation
([license](LICENSE.reference), [model files](assets/so101/README.md)). The idea to use only the wrist joints came from
[FelixW1020/so101-ball-balance](https://github.com/FelixW1020/so101-ball-balance).
