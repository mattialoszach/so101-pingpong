# Running the real arm

**The software has no emergency stop.** Q, Esc and Ctrl+C end the program, but they cannot help if it hangs.
Keep the switch of the motor power supply within reach and never run the arm unattended.

Before a run:

- The base is clamped to the table, and cables and people are out of the way.
- The arm rests on something solid, for example a stack of books. It falls down when the torque goes off.
- The ball is off the paddle and no other program uses the motors or the camera.

## A run

`launch/wiggle.sh` and `launch/wrist-balance.sh` open a window that leads through these steps:

1. Measure the level position with the torque off.
2. **Enable torque.** The motors hold the arm where it is.
3. Take the support away. The program lifts the arm by the few ticks it sagged.
4. The camera opens. Put the ball near the centre, take your hands away and press **Space**.
5. Afterwards, put the support back *before* clicking **Release torque**.

If the ball falls off, the arm holds its pose and continues when the ball is back (`--lost-ball stop` ends the
run instead). Do the wiggle test after every change to the mount. It moves the wrist by 1.4° and compares the
camera image with the joint angles. It should report a delay of about 43 ms, and it warns if a joint turns the
wrong way.

Useful options of `wrist-balance.sh`:

| Option | |
|---|---|
| `--controller` | `classic` (default), `rl-filter`, `rl-history`, `rl-smooth`, `rl-fast` |
| `--seconds` | time limit, 2 by default, 0 for none |
| `--right-low`, `--tip-low` | remaining lean of the paddle in degrees, if you measured it |
| `--camera-delay-periods` | age of the image in steps of 33 ms, 1 by default |

## Limits

These are checked in every step, and breaking one ends the run with the arm holding its position:

| | normal | `rl-fast` (wrist only) |
|---|---|---|
| goal, from level | ±0.10 rad | ±0.16 rad |
| goal speed | 0.6 rad/s | 1.2 rad/s |
| goal to measured angle | 0.08 rad | 0.14 rad |
| measured angle, from level | ±0.12 rad | ±0.20 rad |
| measured speed | 2 rad/s | 2 rad/s |
| motor temperature | 55 °C | 55 °C |

The run also ends if an image or a motor reading arrives too late. One late image per second is allowed,
because macOS delivers about every 37th one late.

The servo gains are only changed in RAM and put back after the torque is released. If the program crashes,
switching the motor power off and on resets them. Logs of every run go to `outputs/deploy/`.
