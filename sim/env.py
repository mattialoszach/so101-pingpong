"""State-only SO-101 balancing, adapted from zecice's controller environment."""
from collections import deque

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim.model import CONTROL_HZ, JOINTS, PHYSICS_HZ, build_model, load_profile, set_gripper_home

BIAS_M = np.array([0.003, 0.012])
DRIFT_M = np.array([0.0015, 0.005])
JITTER_M = np.array([0.0003, 0.0006])
DRIFT_DECAY = np.exp(-1 / 60)
OBS_DIM = 29
ACTION_DIM = 5


class FdVel:
    """Blade-plane positions in metres in, EMA velocity in m/s out, once per control tick."""

    def __init__(self, dt=1 / CONTROL_HZ, alpha=0.5):
        self.dt, self.alpha = dt, alpha
        self.reset()

    def reset(self):
        self.previous = None
        self.velocity = np.zeros(2)

    def update(self, position):
        position = np.asarray(position, dtype=float)
        if self.previous is not None:
            difference = (position - self.previous) / self.dt
            self.velocity += self.alpha * (difference - self.velocity)
        self.previous = position.copy()
        return self.velocity.copy()


class BalanceEnv(gym.Env):
    max_steps = 300
    action_scale = 0.04
    n_substeps = PHYSICS_HZ // CONTROL_HZ

    def __init__(self, profile=None, domain_rand=True, push_ramp_steps=0, initial_steps=0):
        super().__init__()
        self.push_ramp_steps = push_ramp_steps
        self.training_steps = initial_steps
        self.profile = load_profile() if profile is None else profile
        self.domain_rand = domain_rand
        self.model = model = build_model(self.profile)
        self.data = mujoco.MjData(model)
        self.home = np.asarray(self.profile["home_rad"])
        self.joints = np.array([model.joint(name).qposadr[0] for name in JOINTS])
        self.dofs = np.array([model.joint(name).dofadr[0] for name in JOINTS])
        self.actuators = np.array([model.actuator(name).id for name in JOINTS])
        self.lower, self.upper = np.array([model.joint(name).range for name in JOINTS]).T
        self.blade = model.geom("paddle_blade").id
        self.radius, self.half_thickness = model.geom_size[self.blade, :2]
        self.ball = model.body("ball").id
        self.ball_geom = model.geom("ball_geom").id
        self.ball_radius = model.geom_size[self.ball_geom, 0]
        self.ball_mass = model.body_mass[self.ball]
        self.ball_inertia = model.body_inertia[self.ball].copy()
        self.friction = model.geom_friction[[self.ball_geom, self.blade], 0].copy()
        self.filter = FdVel()
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), np.float32)
        if np.any(self.home - 0.03 < self.lower) or np.any(self.home + 0.03 > self.upper):
            raise ValueError("home plus reset jitter exceeds joint limits")
        self.data.qpos[self.joints] = self.home
        set_gripper_home(model, self.data, self.profile)
        mujoco.mj_forward(model, self.data)
        if self.rotation[2, 2] < np.cos(np.deg2rad(2)):
            raise ValueError("paddle not level at home (check mount quaternion and home_rad)")

    @property
    def rotation(self):
        return self.data.geom_xmat[self.blade].reshape(3, 3)

    def ball_state(self):
        relative = self.data.xpos[self.ball] - self.data.geom_xpos[self.blade]
        local = self.rotation.T @ relative
        speed = np.linalg.norm(self.data.joint("ball_joint").qvel[:3])
        return local[:2], local[2], speed

    def _randomize(self):
        model, rng = self.model, self.np_random
        ranges, servo = self.profile["randomization"], self.profile["servo"]
        scale = rng.uniform(*ranges["ball_mass_scale"])
        model.body_mass[self.ball] = self.ball_mass * scale
        model.body_inertia[self.ball] = self.ball_inertia * scale
        model.geom_friction[[self.ball_geom, self.blade], 0] = self.friction * rng.uniform(*ranges["friction_scale"], 2)
        self.latency = int(rng.integers(ranges["max_latency"] + 1))
        stiffness = servo["kp"] * np.exp(rng.uniform(*np.log(ranges["kp_scale"]), ACTION_DIM))
        damping = servo["kv"] * rng.uniform(*ranges["kv_scale"], ACTION_DIM)
        limits = servo["torque_limit_nm"] * rng.uniform(*ranges["torque_scale"], ACTION_DIM)
        model.actuator_gainprm[self.actuators, 0] = stiffness
        model.actuator_biasprm[self.actuators, 1] = -stiffness
        model.actuator_biasprm[self.actuators, 2] = -damping
        model.actuator_forcerange[self.actuators] = np.column_stack((-limits, limits))
        mujoco.mj_setConst(model, self.data)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, data = self.np_random, self.data
        self.latency = 0
        if self.domain_rand:
            self._randomize()
        if options and "latency" in options:
            self.latency = options["latency"]
            if not isinstance(self.latency, int) or self.latency < 0:
                raise ValueError("latency must be a nonnegative integer")
        self.pending = deque(np.zeros(ACTION_DIM) for _ in range(self.latency))
        self.history = np.zeros((3, ACTION_DIM))
        self.steps = 0
        self.pushes = {}
        if self.push_ramp_steps and rng.random() < 0.5:
            scale = min(1, self.training_steps / self.push_ramp_steps)
            self.pushes = push_schedule(rng, int(rng.integers(1, 3)), scale * rng.uniform(0.10, 0.25))
        mujoco.mj_resetData(self.model, data)
        set_gripper_home(self.model, data, self.profile)
        self.target = self.home + rng.uniform(-0.03, 0.03, ACTION_DIM)
        data.qpos[self.joints] = self.target
        data.ctrl[self.actuators] = self.target
        mujoco.mj_forward(self.model, data)
        angle = rng.uniform(0, 2 * np.pi)
        radius = 0.02 * np.sqrt(rng.uniform())
        offset = [radius * np.cos(angle), radius * np.sin(angle), self.half_thickness + self.ball_radius + 0.003]
        ball = data.joint("ball_joint")
        ball.qpos[:3] = data.geom_xpos[self.blade] + self.rotation @ offset
        ball.qvel[:3] = rng.uniform(-0.03, 0.03, 3)
        mujoco.mj_forward(self.model, data)
        self.noise = rng.uniform(0.5, 1.5) * self.profile["randomization"]["ball_noise"] if self.domain_rand else 0
        self.bias = rng.normal(size=2) * BIAS_M * self.noise
        self.drift = rng.normal(size=2) * DRIFT_M * self.noise
        self.gain = 1 + rng.uniform(-0.1, 0.1, 2) * self.noise
        self.filter.reset()
        position, _, _ = self.ball_state()
        return self._observe(position), {"latency": self.latency}

    def _observe(self, position):
        jitter = self.np_random.normal(size=2) * JITTER_M * self.noise
        measured = position * self.gain + self.bias + self.drift + jitter
        velocity = self.filter.update(measured)
        angles = self.data.qpos[self.joints] - self.home
        speeds = self.data.qvel[self.dofs]
        return np.concatenate((measured / self.radius, velocity / 0.5, angles / 0.2,
                               speeds * 0.1, self.history.ravel())).astype(np.float32)

    def step(self, action):
        command = np.clip(np.asarray(action, dtype=float), -1, 1)
        if command.shape != (ACTION_DIM,) or not np.isfinite(command).all():
            raise ValueError("expected five finite joint commands")
        self.pending.append(command)
        self.target = np.clip(self.target + self.pending.popleft() * self.action_scale, self.lower, self.upper)
        self.data.ctrl[self.actuators] = self.target
        if self.steps in self.pushes:
            self.data.joint("ball_joint").qvel[:2] += self.pushes[self.steps]
        self.training_steps += 1
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
        self.steps += 1
        position, height, speed = self.ball_state()
        distance = np.linalg.norm(position)
        reward = 1 - min(distance / self.radius, 1) - 0.05 * speed
        reward -= 0.01 * np.sum((command - self.history[0]) ** 2)
        reward -= 0.1 * np.sum(((self.data.qpos[self.joints] - self.home) / 0.349) ** 2)
        self.history[1:] = self.history[:-1]
        self.history[0] = command
        self.drift *= DRIFT_DECAY
        self.drift += np.sqrt(1 - DRIFT_DECAY**2) * self.np_random.normal(size=2) * DRIFT_M * self.noise
        fell = distance > self.radius - 0.5 * self.ball_radius or height < -0.01 or height > 0.08
        unstable = bool(self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        terminated = bool(fell or unstable)
        truncated = self.steps >= self.max_steps
        info = {"dist": float(distance), "latency": self.latency, "bad_qacc": unstable,
                "is_success": bool(truncated and not terminated and distance < 0.06)}
        return self._observe(position), float(reward - 5 * terminated), terminated, truncated, info


def push_schedule(rng, count, speed=0.25):
    schedule = {}
    for tick in rng.integers(30, 280, count):
        angle = rng.uniform(0, 2 * np.pi)
        schedule[int(tick)] = speed * np.array([np.cos(angle), np.sin(angle)])
    return schedule
