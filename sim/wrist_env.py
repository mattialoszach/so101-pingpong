"""Two-wrist balancing with the imperfections of the real arm (configs/balance-20261231.json).

The controller sees what the real one would: a delayed, noisy ball position that is
sometimes missing, and encoder ticks. Pan, shoulder and elbow hold their goals. Commands
pass through the powered session's `bounded_step`, and its stop rules end the episode.
"""
from collections import deque
from typing import NamedTuple

import mujoco
import numpy as np

from hardware.control import FAST_LIMITS, LIMITS, Stop, bounded_step
from sim.env import (ACTION_DIM, BIAS_M, DRIFT_DECAY, DRIFT_M, JITTER_M, TICK_RAD, BalanceEnv)
from sim.model import CONTROL_HZ, PHYSICS_HZ, ROOT, load_profile

PROFILE = ROOT / "configs/balance-20261231.json"
WRIST = slice(3, 5)
CHUNK = 4                       # physics steps between disturbance updates (120 Hz)
DT = 1 / CONTROL_HZ


class Sample(NamedTuple):
    fresh: bool                 # False: the camera brought no image this period
    ball_m: np.ndarray | None   # None: image without a detected ball
    angles: np.ndarray          # five encoder offsets from home (rad)
    target: np.ndarray          # five goals the servos currently hold (rad from home)


class WristEnv(BalanceEnv):
    def __init__(self, profile=None, seconds=10, lean_deg=None, fast=False, launch_m_s=None):
        """`fast`: wider motion limits. `launch_m_s`: one ball speed for every launch instead of the profile's range."""
        super().__init__(load_profile(PROFILE) if profile is None else profile)
        self.max_steps = round(seconds * CONTROL_HZ)
        self.real = self.profile["balance"]
        self.limits = FAST_LIMITS if fast else LIMITS
        self.launch_m_s = launch_m_s
        self.lean_range = self.real["lean_deg"] if lean_deg is None else [lean_deg, lean_deg]
        self.tilt = tilt_matrix(self)
        self.wrist_dofs, self.wrist_actuators = self.dofs[WRIST], self.actuators[WRIST]
        self.model.geom_condim[self.ball_geom] = 6
        self.ball_radius_m = float(self.ball_radius)

    def _randomize(self):
        super()._randomize()
        model, rng, real = self.model, self.np_random, self.real
        servo = real["wrist_servo"]
        kp = np.array(servo["kp"]) * np.exp(rng.uniform(*np.log(servo["kp_scale"]), 2))
        kv = np.array(servo["kv"]) * rng.uniform(*servo["kv_scale"], 2)
        model.actuator_gainprm[self.wrist_actuators, 0] = kp
        model.actuator_biasprm[self.wrist_actuators, 1] = -kp
        model.actuator_biasprm[self.wrist_actuators, 2] = -kv
        model.dof_frictionloss[self.wrist_dofs] = np.array(servo["friction_nm"]) * rng.uniform(*servo["friction_scale"], 2)
        model.dof_armature[self.wrist_dofs] = servo["armature"]
        model.dof_damping[self.wrist_dofs] = 0                    # contained in the fitted kv
        self.latency = int(rng.integers(servo["max_latency"] + 1))
        self.dead_substeps = round(servo["dead_time_s"] * rng.uniform(*servo["dead_time_scale"]) * PHYSICS_HZ)
        rolling = rng.uniform(*real["rolling_friction_m"])
        model.geom_friction[[self.ball_geom, self.blade], 2] = rolling
        mujoco.mj_setConst(model, self.data)

        self.lean = np.deg2rad(rng.uniform(*self.lean_range))
        self.lean_direction = rng.uniform(0, 2 * np.pi)
        self.droop = np.deg2rad(real["droop_deg"]) * rng.uniform(-1, 1, 2)        # reached after 10 s
        wobble = real["wobble"]
        self.wobble_w = 2 * np.pi * rng.uniform(*wobble["hz"], 2)
        self.wobble_z = rng.uniform(*wobble["damping"], 2)
        self.wobble_gain = rng.uniform(*wobble["coupling_m_rad"], 2) * rng.choice([-1, 1], 2)
        background = rng.uniform(*wobble["background_mm"], 2) / 1000
        self.wobble_noise = background * np.sqrt(4 * self.wobble_z * self.wobble_w**3)
        self.play = np.deg2rad(rng.uniform(*real["play_deg"], 2)) / 2
        self.neck = None
        if "neck" in real:
            neck = real["neck"]
            self.neck_w = 2 * np.pi * np.array([rng.uniform(*neck["flex_hz"]), rng.uniform(*neck["roll_hz"])])
            self.neck_z = rng.uniform(*neck["damping"], 2)
            self.neck_drive = rng.uniform(*neck["drive"], 2)
            self.neck_shift = rng.uniform(*neck["view_shift"])
            self.neck = np.zeros((2, 2))                           # angle, speed; columns flex and roll
        misses = real["misses"]
        self.miss_rate = rng.uniform(*misses["rate"])

    def _set_gravity(self):
        tilt = self.lean * np.array([np.cos(self.lean_direction), np.sin(self.lean_direction)])
        tilt = tilt + self.droop * self.steps / (10 * CONTROL_HZ)
        g = 9.81
        self.model.opt.gravity[:] = g * np.array([np.sin(tilt[0]), np.sin(tilt[1]),
                                                  -np.sqrt(1 - np.sin(tilt[0])**2 - np.sin(tilt[1])**2)])

    def reset(self, *, seed=None, options=None):
        # Draws every random quantity first; BalanceEnv.reset then places arm and ball.
        self.steps = 0
        super().reset(seed=seed, options=options)
        rng, data = self.np_random, self.data
        start = np.rint(rng.uniform(-1, 1, ACTION_DIM) * self.real["start_offset_rad"] / TICK_RAD) * TICK_RAD
        self.command_offset, self.command_rate = start.copy(), np.zeros(ACTION_DIM)
        relative = self.rotation.T @ (data.xpos[self.ball] - data.geom_xpos[self.blade])
        velocity = data.joint("ball_joint").qvel.copy()
        launch = self.real.get("launch")
        self.pushes = {}
        if launch:                                              # rolled by hand, onto a paddle that held some tilt
            start[WRIST] += np.rint(rng.uniform(-1, 1, 2) * launch["start_tilt_rad"] / TICK_RAD) * TICK_RAD
            self.command_offset = start.copy()
            place, heading = rng.uniform(0, 2 * np.pi, 2)
            relative[:2] = launch["within_m"] * np.sqrt(rng.uniform()) * np.array([np.cos(place), np.sin(place)])
            speed = rng.uniform(*launch["speed_m_s"]) if self.launch_m_s is None else self.launch_m_s
            velocity[:] = 0
            rolling = speed * np.array([np.cos(heading), np.sin(heading)])
            if self.launch_m_s is None:
                tick = int(rng.integers(*launch["push_ticks"]))
                while tick < self.max_steps:
                    heading = rng.uniform(0, 2 * np.pi)
                    self.pushes[tick] = rng.uniform(*launch["speed_m_s"]) * np.array([np.cos(heading), np.sin(heading)])
                    tick += int(rng.integers(*launch["push_ticks"]))
        self.target = self.home + start
        data.qpos[self.joints] = self.target
        data.qvel[:] = 0
        data.ctrl[self.actuators] = self.target
        mujoco.mj_forward(self.model, data)
        ball = data.joint("ball_joint")
        ball.qpos[:3] = data.geom_xpos[self.blade] + self.rotation @ relative
        ball.qvel[:] = velocity
        self._set_gravity()
        mujoco.mj_forward(self.model, data)
        if launch:
            self._roll(rolling)
        self.goal_queue = deque([self.target.copy()] * (self.latency + 1))
        self.applied = deque([self.target.copy()] * (self.dead_substeps // CHUNK + 1))
        self.wobble = np.zeros((2, 2))                             # displacement, speed
        self.wrist_speed = np.zeros(2)
        self.slack = np.zeros(2)                                   # paddle minus gripper angle inside the play
        self.wrist_seen = self._angles()[WRIST]
        self.ball_history = deque([self.ball_state()[0].copy()] * (self.obs_delay + 1), maxlen=self.obs_delay + 1)
        self.seen_history = self.ball_history.copy()               # with the shift from a flexing neck
        self.speed_history = deque([0.0] * (self.obs_delay + 1), maxlen=self.obs_delay + 1)
        self.missing = False
        self.encoder = self._encoder()
        self.encoder_speed = np.zeros(ACTION_DIM)
        self.stale = False
        return self.sense(), {}

    def true_lean(self):
        """What a perfect level reading would give the filter: rolling acceleration with the arm at home."""
        data = mujoco.MjData(self.model)
        data.qpos[self.joints] = self.home
        mujoco.mj_forward(self.model, data)
        return 0.6 * (data.geom_xmat[self.blade].reshape(3, 3).T @ self.model.opt.gravity)[:2]

    def _roll(self, velocity):
        """Add a rolling motion in the blade plane: speed plus matching spin, as from a hand; sliding would lose 40%."""
        across, along = self.rotation[:, 0], self.rotation[:, 1]
        ball = self.data.joint("ball_joint")
        ball.qvel[:3] += velocity[0] * across + velocity[1] * along
        spin = (velocity[0] * along - velocity[1] * across) / self.ball_radius_m
        turned = np.zeros(9)
        mujoco.mju_quat2Mat(turned, ball.qpos[3:7])
        ball.qvel[3:] += turned.reshape(3, 3).T @ spin

    def _angles(self):
        return self.data.qpos[self.joints] - self.home

    def _encoder(self):
        return np.rint(self._angles() / TICK_RAD) * TICK_RAD

    def sense(self):
        """One control period of sensor data. Call once per tick (`step` does)."""
        if self.stale:
            return Sample(False, None, self.encoder.copy(), self.command_offset.copy())
        misses, rng = self.real["misses"], self.np_random
        low, high = misses["fast_speed_m_s"]
        rate = self.miss_rate + misses["fast_rate"] * np.clip((self.speed_history[0] - low) / (high - low), 0, 1)
        self.missing = bool(rng.random() < (max(rate, misses["repeat"]) if self.missing else rate))
        ball = None
        if not self.missing:
            jitter = rng.normal(size=2) * JITTER_M * self.noise
            ball = self.seen_history[0] * self.gain + self.bias + self.drift + jitter
        return Sample(True, ball, self.encoder.copy(), self.command_offset.copy())

    def _disturb(self, dt):
        """Unseen paddle motion as an equivalent force on the ball: wobble and grip play."""
        speed = self.data.qvel[self.wrist_dofs].copy()
        jerkless = (speed - self.wrist_speed) / dt
        self.wrist_speed = speed
        position, rate = self.wobble
        noise = self.wobble_noise * self.np_random.normal(size=2) / np.sqrt(dt)
        acceleration = (-self.wobble_w**2 * position - 2 * self.wobble_z * self.wobble_w * rate
                        + self.wobble_gain * jerkless[::-1] + noise)
        rate = rate + acceleration * dt
        self.wobble = np.array([position + rate * dt, rate])
        angle = self._angles()[WRIST]
        self.slack = np.clip(self.slack - (angle - self.wrist_seen), -self.play, self.play)
        self.wrist_seen = angle
        slope = self.tilt[:, WRIST] @ self.slack
        if self.neck is not None:                                  # the paddle lags on its neck like on a spring
            angle, rate = self.neck
            rate = rate + dt * (-self.neck_w**2 * angle - 2 * self.neck_z * self.neck_w * rate - self.neck_drive * jerkless)
            self.neck = np.array([angle + rate * dt, rate])
            slope = slope + self.tilt[:, WRIST] @ self.neck[0]
        # tilt_matrix is rolling acceleration (0.6 g sin); a force on the ball needs the full m g sin.
        push = slope / 0.6 - acceleration
        mass = self.model.body_mass[self.ball]
        self.data.xfrc_applied[self.ball, :3] = self.rotation[:, :2] @ (mass * push)

    def step(self, action):
        """`action`: five goal changes as in BalanceEnv, or two for the wrist."""
        action = np.asarray(action, dtype=float)
        if action.shape == (2,):
            action = np.r_[0.0, 0.0, 0.0, action]
        stopped = False
        if not self.stale:
            try:
                target, rate, _ = bounded_step(action, self.command_offset, self.command_rate, DT, encoder_grid=True,
                                               limits=self.limits)
                stopped = bool(np.any(np.abs(target - self.encoder) > self.limits.following_error_rad))
                if not stopped:
                    self.command_offset, self.command_rate = target, rate
            except Stop:
                stopped = True
        self.goal_queue.append(self.home + self.command_offset)
        self.goal_queue.popleft()
        self._set_gravity()
        if self.steps in self.pushes:
            self._roll(self.pushes[self.steps])
        for _ in range(self.n_substeps // CHUNK):
            self.applied.append(self.goal_queue[0])
            self.data.ctrl[self.actuators] = self.applied.popleft()
            self._disturb(CHUNK / PHYSICS_HZ)
            mujoco.mj_step(self.model, self.data, nstep=CHUNK)
        self.steps += 1
        position, height, _ = self.ball_state()
        self.speed_history.append(float(np.linalg.norm(position - self.ball_history[-1]) / DT))
        self.ball_history.append(position.copy())
        seen = position.copy()
        if self.neck is not None:                                  # a dipping tip looks closer to the camera
            seen[1] += self.neck_shift * self.neck[0, 0] * (0.1 + position[1])
        self.seen_history.append(seen)
        self.drift *= DRIFT_DECAY
        self.drift += np.sqrt(1 - DRIFT_DECAY**2) * self.np_random.normal(size=2) * DRIFT_M * self.noise
        encoder = self._encoder()
        speed = (encoder - self.encoder) / DT
        stopped |= bool(np.any(np.abs(encoder) > self.limits.offset_rad)
                        or np.any(np.abs(speed) > self.limits.measured_speed_rad_s)
                        or np.any(np.abs(speed - self.encoder_speed) / DT > self.limits.measured_accel_rad_s2))
        self.encoder, self.encoder_speed = encoder, speed
        distance = float(np.linalg.norm(position))
        fell = distance > self.radius - 0.5 * self.ball_radius or height < -0.01 or height > 0.08
        unstable = bool(self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        terminated = bool(fell or stopped or unstable)
        truncated = self.steps >= self.max_steps
        self.stale = self.late_frame()
        info = dict(dist=distance, latency=self.latency, bad_qacc=unstable, safety_stop=stopped,
                    is_success=truncated and not terminated)
        return self.sense(), 0.0, terminated, truncated, info


def tilt_matrix(env):
    """Rolling-ball acceleration in the blade plane per radian of each joint, at home (m/s^2/rad)."""
    data = mujoco.MjData(env.model)

    def acceleration(offset):
        mujoco.mj_resetData(env.model, data)
        data.qpos[env.joints] = env.home + offset
        mujoco.mj_forward(env.model, data)
        return 0.6 * 9.81 * (data.geom_xmat[env.blade].reshape(3, 3).T @ [0, 0, -1.0])[:2]

    step = 1e-4
    return np.column_stack([(acceleration(step * axis) - acceleration(-step * axis)) / (2 * step)
                            for axis in np.eye(ACTION_DIM)])
