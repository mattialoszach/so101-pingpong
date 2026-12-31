"""MuJoCo stand-ins for the follower bus, wrist camera, clock and operator.

`hardware.deploy sim` runs the powered session code against them. Time is
virtual and advances only when the session sleeps, waits for a frame or uses
the bus, so results do not depend on host speed. While supported (torque off,
or before the operator removes the support) the arm stays still. The stand-ins
share the model's servo, latency and camera assumptions; they say nothing about
the real arm's response, signs or clearances.
"""
from collections import deque
from contextlib import contextmanager

import mujoco
import numpy as np

from hardware.calibration import ARM_JOINTS, MotorCalibration
from hardware.control import PERIOD, TICK_RAD, Stop
from hardware.deploy import HOLD_TICKS, START_TICKS, Operator
from hardware.shadow import Reference
from hardware.start_panel import STABLE_SAMPLES, at_start, errors
from sim.env import BalanceEnv
from sim.model import CONTROL_HZ, JOINTS, PHYSICS_HZ, ROOT, load_profile
from sim.wrist import distortion_map, render, scene
from vision.tracking import PROFILE


HOME_TICKS = 2048
SIGNS = dict(zip(ARM_JOINTS, (1, -1, 1, -1, 1)))  # mixed, so both conversions are exercised
BUS_S = 0.00035                                   # one register transaction, as timed on the follower
TIMEOUT_S = 0.02                                  # the session's bus timeout
FIRST_GAP, GAP_PERIOD = 30, 37                    # dropped wrist frames, December 23 camera log
PLACE_AFTER_S = 1.0
BALANCE = ROOT / "configs/balance-20261231.json"
RENDER_SIZE = (3200, 1800)
LEROBOT_GAIN = 16
# `--servo measured`: STS3215 position loop and gearbox friction on IDs 1-5,
# from the December 23 powered logs. Present load rose ~0.27 units (per mille of
# output) per tick of error per unit of P (P=16: 68-104 units at 14-22 ticks; P=32:
# 112-248 units at 13-30 ticks), i.e. 0.52 Nm/rad per P with a 2.94 Nm stall rating.
# Dry friction: what the model's gravity load leaves after the logged holding load
# (shoulder 0.56 Nm gravity, held at 0.33 Nm; elbow 0.79 Nm, held at ~0.1 Nm) and
# no breakaway at 248 units. Wrist: ~2-tick sag at P=32 under 0.36 Nm. Not a servo identification.
STALL_NM = 2.94
LOAD_PER_TICK_PER_GAIN = 0.27
FRICTION_NM = dict(shoulder_pan=0.10, shoulder_lift=0.30, elbow_flex=0.68, wrist_flex=0.31,
                   wrist_roll=0.10)     # pan and roll: unmeasured guesses, same servo stiffness
# Seconds per camera frame for detection and control, and how much a sleep overshoots (log of December 31).
LOOP_S = (0.0045, 0.0005)


def evidence():
    arm = {joint: MotorCalibration(motor_id, 0, 0, 600, 3500) for motor_id, joint in enumerate(ARM_JOINTS, 1)}
    return Reference(arm, dict.fromkeys(ARM_JOINTS, HOME_TICKS), dict(SIGNS), "SIMULATED")


class World:
    """Arm, ball and virtual time. Also serves as the session clock."""

    def __init__(self, seed, *, flip=None, camera_gaps=False, bus_fails_at=None, reject_torque=None, level_start=False,
                 servo="model", camera_delay_s=0.0, detection_drop=0.0, lean_deg=0.0, moving_view=False):
        self.seed, self.flip, self.camera_gaps, self.servo = seed, flip, camera_gaps, servo
        self.camera_delay_s = camera_delay_s
        self.detection_drop = detection_drop             # chance a frame shows no detectable ball (blur)
        self.drop_rng = np.random.default_rng(seed + 7)
        self.moving_view = moving_view                   # render the background as seen from the moving wrist
        self.arm_history = deque(maxlen=200)             # (physics time, joint angles)
        self.ball_history = deque(maxlen=200)          # (physics time, blade xy m, height m)
        self.bus_fails_at, self.reject_torque = bus_fails_at, reject_torque
        self.profile = load_profile(PROFILE)
        self.env = env = BalanceEnv(self.profile)
        env.reset(seed=seed)
        self.latency_s = env.latency * PERIOD
        self.compute_s, self.oversleep_s = LOOP_S if servo == "measured" else (0.0, 0.0)
        direction, lean = np.random.default_rng(seed + 3).uniform(0, 2 * np.pi), np.deg2rad(lean_deg)
        env.model.opt.gravity[:] = 9.81 * np.array([np.sin(lean) * np.cos(direction), np.sin(lean) * np.sin(direction),
                                                    -np.cos(lean)])
        self.lean_deg = lean_deg
        start = env.data.qpos.copy()                               # what a level reading at home would show
        env.data.qpos[env.joints] = env.home
        mujoco.mj_forward(env.model, env.data)
        blade = env.rotation.T @ env.model.opt.gravity / 9.81
        env.data.qpos[:] = start
        self.right_low_deg, self.tip_low_deg = np.degrees(np.arcsin(blade[:2])).tolist()
        self.base_force = env.model.actuator_forcerange[env.actuators].copy()
        spread = 0 if level_start else 15
        env.data.qpos[env.joints] = env.home + env.np_random.integers(-spread, spread + 1, 5) * TICK_RAD
        env.data.qvel[:] = 0
        self.ball = env.data.joint("ball_joint")
        self.parked = np.array([2, 2, env.ball_radius])
        self.ball.qpos[:3] = self.parked
        mujoco.mj_forward(env.model, env.data)
        self.signs = dict(SIGNS)
        if flip:
            self.signs[flip] *= -1
        self.time = self.physics_time = 0.0
        self.torque = [0] * 5
        self.applied = [self.ticks(index) for index in range(5)]
        self.registers = [dict(torque_limit=1000, acceleration=0, goal_speed=0, goal_position=goal,
                               p_coefficient=LEROBOT_GAIN, d_coefficient=32, lock=0) for goal in self.applied]
        self.base_damping = self.env.model.actuator_biasprm[self.env.actuators, 2].copy()
        self.stiffness_per_gain = {}
        if servo == "measured":
            self.measured_servo()
        self.pending = deque()
        self.supported = True
        self.place_at = None
        self.placed = False
        self.lost = None
        self.max_distance = 0.0
        self.max_offset = np.zeros(5)

    def measured_servo(self):
        """Soft P-only position loop plus gearbox dry friction on the gravity-loaded joints."""
        env, data = self.env, self.env.data
        saved = data.qpos.copy()
        data.qpos[env.joints] = env.home
        mujoco.mj_forward(env.model, data)
        gravity = data.qfrc_bias[env.dofs].copy()
        data.qpos[:] = saved
        mujoco.mj_forward(env.model, data)
        per_gain = LOAD_PER_TICK_PER_GAIN / 1000 * STALL_NM / TICK_RAD
        for index, joint in enumerate(ARM_JOINTS):
            if joint not in FRICTION_NM:
                continue
            self.stiffness_per_gain[index] = per_gain
            env.model.dof_frictionloss[env.dofs[index]] = FRICTION_NM[joint]
            env.model.dof_solref[env.dofs[index], 0] = 2 / PHYSICS_HZ   # stiff enough to hold without creep,
            env.model.dof_solimp[env.dofs[index], :2] = 0.999            # as the logged arm did over 15 samples
            self.set_gain(index, LEROBOT_GAIN)
        fitted = load_profile(BALANCE)["balance"]["wrist_servo"]       # step tests of December 24, P=64 and D=32
        for wrist, index in enumerate((3, 4)):
            dof = env.dofs[index]
            self.stiffness_per_gain[index] = fitted["kp"][wrist] / 64
            env.model.dof_frictionloss[dof], env.model.dof_armature[dof] = fitted["friction_nm"][wrist], fitted["armature"][wrist]
            env.model.dof_damping[dof] = 0
            env.model.actuator_biasprm[env.actuators[index], 2] = self.base_damping[index] = -fitted["kv"][wrist]
            self.set_gain(index, LEROBOT_GAIN)
        strength = np.random.default_rng(self.seed + 12).uniform(0.85, 1.0, 5) * STALL_NM     # as in real-20261231.json
        self.base_force = np.column_stack((-strength, strength))
        env.model.actuator_forcerange[env.actuators] = self.base_force
        # Step tests: 24 ms from goal write to motion. Up to one more period, as in sim.wrist_env.
        delays = np.random.default_rng(self.seed + 11)
        self.latency_s = fitted["dead_time_s"] * delays.uniform(*fitted["dead_time_scale"]) + delays.uniform(0, PERIOD)
        self.gravity_nm = dict(zip(ARM_JOINTS, gravity.round(3).tolist()))

    def set_gain(self, index, gain):
        if index in self.stiffness_per_gain:
            stiffness = self.stiffness_per_gain[index] * gain
            actuator = self.env.actuators[index]
            self.env.model.actuator_gainprm[actuator, 0] = stiffness
            self.env.model.actuator_biasprm[actuator, 1] = -stiffness

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.advance(self.time + max(0.0, seconds) + (self.oversleep_s if seconds > 0 else 0.0))

    def ticks(self, index):
        angle = self.env.data.qpos[self.env.joints[index]] - self.env.home[index]
        return HOME_TICKS + self.signs[ARM_JOINTS[index]] * int(np.rint(angle / TICK_RAD))

    def remove_ball(self):
        """The operator lifts the ball off before the arm returns to level."""
        self.ball.qpos[:3] = self.parked
        self.ball.qvel[:] = 0
        self.placed, self.lost = False, None

    def place_ball(self):
        """The operator sets the ball near the blade centre, as in training resets."""
        env, data = self.env, self.env.data
        mujoco.mj_forward(env.model, data)
        rng = env.np_random
        angle, radius = rng.uniform(0, 2 * np.pi), 0.02 * np.sqrt(rng.uniform())
        offset = [radius * np.cos(angle), radius * np.sin(angle), env.half_thickness + env.ball_radius + 0.003]
        self.ball.qpos[:3] = data.geom_xpos[env.blade] + env.rotation @ offset
        self.ball.qpos[3:] = [1, 0, 0, 0]
        self.ball.qvel[:] = 0
        self.ball.qvel[:3] = rng.uniform(-0.03, 0.03, 3)
        mujoco.mj_forward(env.model, data)
        self.placed, self.place_at = True, None

    def advance(self, until):
        env, data = self.env, self.env.data
        step = 1 / PHYSICS_HZ
        while self.physics_time + step <= until + 1e-12:
            self.physics_time += step
            if self.place_at is not None and self.physics_time >= self.place_at:
                self.place_ball()
            while self.pending and self.pending[0][0] <= self.physics_time:
                _, index, goal = self.pending.popleft()
                self.applied[index] = goal
            if self.supported:
                continue
            for index, joint in enumerate(ARM_JOINTS):
                if self.torque[index]:
                    target = env.home[index] + self.signs[joint] * (self.applied[index] - HOME_TICKS) * TICK_RAD
                else:
                    target = data.qpos[env.joints[index]]
                data.ctrl[env.actuators[index]] = target
            if not self.placed:
                self.ball.qpos[:3] = self.parked
                self.ball.qvel[:] = 0
            mujoco.mj_step(env.model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                raise Stop("Simulation unstable")
            self.arm_history.append((self.physics_time, data.qpos[env.joints].copy()))
            self.max_offset = np.maximum(self.max_offset, np.abs(data.qpos[env.joints] - env.home))
            if self.placed:
                position, height, _ = env.ball_state()
                self.ball_history.append((self.physics_time, position.copy(), height))
            if self.placed and self.lost is None:
                position, height, _ = env.ball_state()
                distance = np.linalg.norm(position)
                self.max_distance = max(self.max_distance, distance)
                if distance > env.radius - 0.5 * env.ball_radius or height < -0.01 or height > 0.08:
                    self.lost = self.physics_time
        self.time = max(self.time, until)

    def summary(self):
        return dict(seed=self.seed, command_latency_ticks=int(self.env.latency), command_latency_ms=1000 * self.latency_s, flipped_joint=self.flip,
                    camera_gaps=self.camera_gaps, servo=self.servo, camera_delay_ms=1000 * self.camera_delay_s,
                    lean_deg=self.lean_deg, right_low_deg=self.right_low_deg, tip_low_deg=self.tip_low_deg, ball_placed=self.placed, ball_lost_at_s=self.lost,
                    ball_on_paddle=self.placed and self.lost is None,
                    max_ball_distance_mm=1000 * self.max_distance,
                    max_joint_offset_rad=dict(zip(ARM_JOINTS, self.max_offset.round(4).tolist())),
                    torque_on_at_end=list(self.torque), elapsed_s=self.time)


def with_compute_time(make_controller, world):
    """Detection and control take real time on the arm; without it the rehearsal hides a loop that falls behind."""
    def make():
        controller = make_controller()
        update = controller.update

        def timed(*args, **options):
            command = update(*args, **options)
            world.advance(world.time + world.compute_s)
            return command

        controller.update = timed
        return controller
    return make


class Bus:
    """Register-level stand-in for `rustypot.Bus` on IDs 1-5."""

    FIXED = dict(model_number=777, operating_mode=0, angular_resolution=1, status=0, present_temperature=32)
    WRITABLE = ("torque_limit", "acceleration", "goal_speed", "goal_position", "lock", "p_coefficient", "d_coefficient")

    def __init__(self, world, arm):
        self.world, self.arm = world, arm

    def transact(self, motor_id):
        world = self.world
        if world.bus_fails_at is not None and world.time >= world.bus_fails_at:
            world.advance(world.time + TIMEOUT_S)
            raise OSError("simulated bus timeout")
        world.advance(world.time + BUS_S)
        if motor_id not in range(1, 6):
            raise ValueError("Simulated follower has IDs 1-5 only")
        return motor_id - 1

    def read_register_with_error(self, motor_id, register, retries=0):
        index = self.transact(motor_id)
        motor = self.arm[ARM_JOINTS[index]]
        saved = dict(id=motor_id, homing_offset=motor.homing_offset, min_position_limit=motor.range_min,
                     max_position_limit=motor.range_max, **self.FIXED)
        if register in saved:
            return saved[register], 0
        if register == "torque_enable":
            return self.world.torque[index], 0
        if register == "present_position":
            return self.world.ticks(index), 0
        return self.world.registers[index][register], 0

    def write_register_with_error(self, motor_id, register, value, retries=0):
        world = self.world
        index = self.transact(motor_id)
        if register == "torque_enable":
            if value and motor_id == world.reject_torque:
                return 0x20
            world.torque[index] = int(value)
            return 0
        if register not in self.WRITABLE:
            raise ValueError(f"Simulated follower does not accept {register}")
        world.registers[index][register] = int(value)
        if register == "goal_position":
            world.pending.append((world.time + world.latency_s, index, int(value)))
            world.torque[index] = 1
        elif register == "p_coefficient":
            world.set_gain(index, int(value))
        elif register == "d_coefficient":
            world.env.model.actuator_biasprm[world.env.actuators[index], 2] = world.base_damping[index] * value / 32
        elif register == "torque_limit":
            world.env.model.actuator_forcerange[world.env.actuators[index]] = world.base_force[index] * value / 1000
        return 0


class Camera:
    """Rendered wrist frames on a 30 Hz grid, optionally dropping frames like the real capture path."""

    def __init__(self, world):
        self.world = world
        self.model, self.data = scene(world.profile, RENDER_SIZE)
        if world.moving_view:                # a desk with visible detail instead of the plain floor
            texture = self.model.texture("grid")
            size, start = int(self.model.tex_width[texture.id]), int(self.model.tex_adr[texture.id])
            blocks = np.random.default_rng(1).integers(70, 200, (size // 32, size // 32, 1))
            pattern = np.repeat(np.repeat(np.repeat(blocks, 32, 0), 32, 1), 3, 2).astype(np.uint8)
            self.model.tex_data[start:start + pattern.size] = pattern.ravel()
        self.mapping = distortion_map(RENDER_SIZE)
        self.renderer = mujoco.Renderer(self.model, width=RENDER_SIZE[0], height=RENDER_SIZE[1])
        self.start = world.time + PERIOD
        self.index = 0
        self.previous = None
        if not world.supported:              # the camera check before torque gets no ball
            world.place_at = world.time + PLACE_AFTER_S

    def due(self, index):
        return self.start + index * PERIOD

    def next_index(self, index):
        while self.world.camera_gaps and index >= FIRST_GAP and (index - FIRST_GAP) % GAP_PERIOD == 0:
            index += 1
        return index

    def get(self, timeout):
        world = self.world
        now = world.time
        index = self.next_index(self.index)
        if self.due(self.next_index(index + 1)) <= now:
            raise Stop("Camera queue overrun; discarded run")
        if self.due(index) - now > timeout:
            world.advance(now + timeout)
            raise Stop("Camera watchdog expired")
        world.advance(self.due(index))
        self.index = index + 1
        captured = self.due(index)
        duration = PERIOD if self.previous is None else captured - self.previous
        self.previous = captured
        xy = height = None
        if world.placed:
            position, height, _ = world.env.ball_state()
            if world.camera_delay_s and world.ball_history:
                exposed = captured - world.camera_delay_s      # image shows the ball as it was then
                past = [item for item in world.ball_history if item[0] <= exposed]
                if past:
                    _, position, height = past[-1]
            xy = position * 1000
            if world.detection_drop and world.drop_rng.random() < world.detection_drop:
                xy = height = None
        if world.moving_view:
            past = [item for item in world.arm_history if item[0] <= captured - world.camera_delay_s]
            for joint, angle in zip(JOINTS, past[-1][1] if past else world.env.data.qpos[world.env.joints]):
                self.data.joint(joint).qpos[0] = angle
            mujoco.mj_forward(self.model, self.data)
        frame = render(self.renderer, self.data, self.mapping, xy, height_m=height, show_target=False)
        return frame, captured, duration

    def close(self):
        self.renderer.close()


@contextmanager
def open_camera(world):
    camera = Camera(world)
    try:
        yield camera
    finally:
        camera.close()


class SimOperator(Operator):
    """Scripted operator; with a display, the real panels drive a paced simulation instead."""

    def __init__(self, world, display, attempts=1):
        self.world, self.display, self.attempts_left = world, display, attempts

    def paced(self, read):
        def sample():
            self.world.sleep(PERIOD)
            return read()
        return sample

    def scripted(self, read, target, tolerance, settle_ticks):
        stable = 0
        for tick in range(3 * CONTROL_HZ):
            self.world.sleep(PERIOD)
            stable = stable + 1 if at_start(errors(read(), target), tolerance) else 0
            if tick >= settle_ticks and stable >= STABLE_SAMPLES:
                return
        raise Stop("Arm did not settle within tolerance; the operator would not start")

    def at_start(self, read, start):
        if self.display:
            return super().at_start(self.paced(read), start)
        self.scripted(read, start, START_TICKS, 0)

    def prepare_trim(self, read, home):
        self.world.supported = False
        if self.display:
            return super().prepare_trim(self.paced(read), home)
        self.world.sleep(1.0)

    def hold(self, read, goal, *, corrected=False, label="Open camera"):
        self.world.supported = False
        if self.display:
            return super().hold(self.paced(read), goal, corrected=corrected, label=label)
        self.scripted(read, goal, HOLD_TICKS, CONTROL_HZ)

    def after_run(self, reason, retry, problem):
        if self.display:
            choice = super().after_run(reason, retry, problem)
        else:
            self.attempts_left -= 1
            choice = "again" if retry and self.attempts_left > 0 else "release"
        if choice == "release":
            self.world.supported = True
        else:
            self.world.remove_ball()
        return choice

    def again_after_release(self):
        return super().again_after_release() if self.display else False

    def release(self, follower, reason):
        self.world.supported = True
        follower.release()
