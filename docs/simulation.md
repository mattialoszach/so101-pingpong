# Simulation and measurements

## Taped paddle

This is the **Phase 1** grip used for training. The [new physical grip](phase2.md#physical-setup)
rotates the paddle relative to the jaws and uses a reported 69 mm contact mark.
Do not treat the diagram or the 66 mm profile below as the current hardware pose.

`configs/taped.json` contains the approximate measurements in mm and g. It inherits the
reference servo, friction, home, grip rotation and randomization settings without copying
them. `sim/model.py` resolves the values into SI units before compiling the model.

![Top view of the nominal taped mount with the handle butt as the origin](../assets/taped-mount.png)

- The 147 × 146 × 9.5 mm face uses the reference flat cylinder, radius 73 mm (half
  the smaller dimension). This does not model the straight rubber edge near the neck.
  The 40 mm, 2.7 g ball has thin-shell inertia. The handle affects mass, not contact.
- The 105 mm handle puts the blade center 178 mm from the butt, 112 mm beyond the
  66 mm jaw-tip mark. The 140 mm balance point puts COM 38 mm toward the handle.
- Inertia is **estimated**, not measured: uniform elliptical blade and uniform oval
  34 × 20 mm handle. Their masses are solved from 112 g total and longitudinal COM,
  then combined about the COM using the parallel-axis theorem. Symmetry is assumed.
- The stock jaw meshes extend about 104–105 mm along gripper −Z. With a 105 mm tip
  depth and the fixed inner surface at X = −7.9 mm, the estimated blade center is
  `[2.1, 0, -217]` mm in the gripper frame. The 66 mm measurement is at the tip,
  **not** the reference's mid-jaw anchor. The centered mount is rigid and level at home.
  No tape mass, joint slippage, or twist was measured or simulated. Confirm alignment
  after taping. The 35 g reference wrist load is a proxy, not an InnoMaker measurement.

## Control loop

1. `sim/model.py` builds the arm from collision MJCF and a JSON profile. The paddle is a
   jointless child of `gripper`, with an explicit assembly inertia and flat circular
   contact surface. The gripper command stays zero. The ball is a free hollow sphere.
2. `sim/env.py` runs 16 physics steps at 480 Hz per 30 Hz command. Reset perturbs home
   by ±0.03 rad, samples a position uniformly within a 20 mm disk, starts 3 mm above
   contact and adds up to ±0.03 m/s along each world axis.
3. Observe **29 floats**: blade-plane position divided by radius (2), EMA velocity
   divided by 0.5 m/s (2), joint offsets from home divided by 0.2 rad (5), joint
   velocities multiplied by 0.1 (5), and three clipped commands, newest first (15).
   `FdVel` consumes positions in metres exactly once per tick, starts at zero and uses
   `v = 0.5 * v_previous + 0.5 * (p - p_previous) * 30`. It never reads ball velocity,
   even with observation noise disabled. Reset clears the filter, history and delay queue.
4. Five clipped actions in `[-1, 1]` increment **previous targets** by up to 0.04 rad
   after the command delay. Clamp targets to joint limits. Joint order: shoulder pan,
   shoulder lift, elbow flex, wrist flex, wrist roll.
5. Reward uses true state: `1 - min(distance/radius, 1) - 0.05*world_speed
   - 0.01*sum((action-previous_action)^2) - 0.1*sum(((q-home)/0.349)^2)`.
   Subtract 5 and terminate beyond `radius - ball_radius/2`, outside a blade-frame
   height of −10 to 80 mm, or on a bad-acceleration warning. A time limit alone is a
   truncation; GAE bootstraps from the last observation, not the next reset.

`configs/reference.json` holds the upstream training profile. Both profiles sample 0–4
extra command frames (0–133 ms), log-uniform stiffness, uniform damping and uniform torque limits per
joint, ball mass with proportional inertia, and independent ball/blade sliding friction.
Position errors include bias, slowly correlated drift, gain error and frame jitter,
scaled per episode. These are the reference estimator's **simulation** error scales, not
measurements of a wrist camera. There is no additional observation-delay queue.

| Parameter | Randomization per episode |
|---|---|
| Servo stiffness / damping / torque limit | 0.03–1× / 0.3–1.5× / 0.6–1× nominal per joint |
| Ball mass and inertia | Same multiplier, 0.85–1.2× |
| Ball and blade sliding friction | Independent multipliers, 0.6–1.4× |
| Position bias / drift / jitter | Axis scales in mm: (3, 12) / (1.5, 5) / (0.3, 0.6) |
| Noise strength | 0.5–1.5× profile strength; gain error up to ±10% times that strength |

The drift is correlated over 60 control ticks. Sensor noise is applied before the
velocity filter; the reward and success criteria use the true state. Paddle mass,
mount and inertial tensor stay fixed in normal training. Mount pitch is a separate
stress test. A push changes horizontal velocity instantaneously, not by applying a
continuous force. Neither spin nor bouncing is a training objective.

## Custom profile conventions

Copy `configs/reference.json` to `configs/my_arm.json`. Replace the `source` text with
measurement provenance and explicitly label remaining assumptions. The reference
90 g, 80 mm radius and 16 mm thickness are **not** your paddle. The profile encodes
the upstream −90° grip directly in the mount and compensated home. Do not rotate it twice.

- Blade origin: center of the blade **mid-plane**. Local X is width, Y runs from handle
  to tip, Z is the upward playing-face normal. `com_m` is in this frame.
- `center_in_gripper_m` and `quat_in_gripper_wxyz` place this frame in the MJCF
  `gripper` body, **not** the `gripperframe` site or jaw tip. At the reference mount,
  blade X maps to gripper −Y, blade Y to −Z and blade Z to +X.
- `inertia_kg_m2` is the symmetric tensor **about the COM**, in blade axes, ordered
  `Ixx Iyy Izz Ixy Ixz Iyz` (matrix entries, not unsigned products). The builder checks
  physical moments and a unit quaternion. The environment rejects a home tilt over 2°.
- `include_reference_wrist_payload` retains only the upstream 20 g + 15 g inertial
  loads, not a simulated camera. Set false for a bare wrist or when accounting for
  those loads in combined assembly mass properties. Never count a payload twice.
- The `servo` arrays are MuJoCo model parameters, not hardware register values.
  The reference profile is not a voltage-specific servo model.

First evaluate transfer with `uv run python -m sim.eval_policy --profile configs/my_arm.json`.
Then start a fresh run with `--profile configs/my_arm.json` locally or `--profile my_arm`
on Modal. Evaluation uses the checkpoint's embedded profile unless explicitly overridden.
