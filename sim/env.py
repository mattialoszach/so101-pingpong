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
TICK_RAD = 2 * np.pi / 4096


class FdVel:
    """Blade-plane positions in metres in, EMA velocity in m/s out, once per control tick."""

    def __init__(self, dt=1 / CONTROL_HZ, alpha=0.5):
        self.dt, self.alpha = dt, alpha
        self.reset()

    def reset(self):
        self.previous = None
        self.velocity = np.zeros(2)

    def update(self, position, dt=None):
        """`dt` other than one tick (a late camera frame) keeps the same EMA half-life, as the tracker does."""
        position = np.asarray(position, dtype=float)
        if self.previous is not None:
            dt = self.dt if dt is None else dt
            difference = (position - self.previous) / dt
            alpha = 1 - (1 - self.alpha) ** (dt / self.dt)
            self.velocity += alpha * (difference - self.velocity)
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
        self.dof_friction = model.dof_frictionloss[self.dofs].copy()
        self.dof_solref = model.dof_solref[self.dofs].copy()
        self.dof_solimp = model.dof_solimp[self.dofs].copy()
        # Optional measured-hardware realism (configs/real-20261231.json). Absent keys keep
        # the original behaviour: stiff servos, fresh ball observations, exact joint state.
        self.sts = self.profile.get("sts_servo")
        self.sensing = self.profile.get("sensing", {})
        self.obs_delay = 0
        self.late_period = 0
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
        if self.sts:
            # STS3215 position loop: stiffness from the P register, gearbox dry friction.
            sts = self.sts
            stiffness = sts["kp_per_p_nm_rad"] * sts["p"] * np.exp(rng.uniform(*np.log(sts["kp_scale"]), ACTION_DIM))
            limits = np.full(ACTION_DIM, sts["torque_limit_nm"]) * rng.uniform(*sts["torque_scale"], ACTION_DIM)
            model.dof_frictionloss[self.dofs] = np.asarray(sts["friction_nm"]) * rng.uniform(*sts["friction_scale"], ACTION_DIM)
            model.dof_solref[self.dofs, 0] = 2 / PHYSICS_HZ     # holds without creep, as the logged arm did
            model.dof_solimp[self.dofs, :2] = 0.999
        else:
            stiffness = servo["kp"] * np.exp(rng.uniform(*np.log(ranges["kp_scale"]), ACTION_DIM))
            limits = servo["torque_limit_nm"] * rng.uniform(*ranges["torque_scale"], ACTION_DIM)
            model.dof_frictionloss[self.dofs] = self.dof_friction
            model.dof_solref[self.dofs] = self.dof_solref
            model.dof_solimp[self.dofs] = self.dof_solimp
        damping = servo["kv"] * rng.uniform(*ranges["kv_scale"], ACTION_DIM)
        sensing = self.sensing
        self.obs_delay = int(rng.integers(sensing.get("ball_delay_ticks", [0, 0])[0], sensing.get("ball_delay_ticks", [0, 0])[1] + 1))
        period = sensing.get("late_frame_period", [0, 0])
        self.late_period = int(rng.integers(period[0], period[1] + 1)) if period[1] else 0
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
        start = rng.uniform(-0.03, 0.03, ACTION_DIM)
        if self.sensing.get("deploy_limits"):
            start = np.rint(start / TICK_RAD) * TICK_RAD     # the hold goal is a read encoder position
        self.target = self.home + start
        self.command_offset = start.copy()                   # the controller's accumulated target
        self.command_rate = np.zeros(ACTION_DIM)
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
        self.ball_history = deque([position.copy()] * (self.obs_delay + 1), maxlen=self.obs_delay + 1)
        self.late_phase = int(rng.integers(self.late_period)) if self.late_period else 0
        self.since_frame = 1
        self.stale = False
        self.previous_angles = None
        self.last_observation = self._observe(position)
        return self.last_observation, {"latency": self.latency, "ball_delay": self.obs_delay}

    def _observe(self, position):
        self.ball_history.append(position.copy())
        seen = self.ball_history[0]                      # the camera image is obs_delay ticks old
        jitter = self.np_random.normal(size=2) * JITTER_M * self.noise
        measured = seen * self.gain + self.bias + self.drift + jitter
        velocity = self.filter.update(measured, self.since_frame / CONTROL_HZ)
        self.since_frame = 1
        angles = self.data.qpos[self.joints] - self.home
        if self.sensing.get("encoder_ticks"):
            angles = np.rint(angles / TICK_RAD) * TICK_RAD    # measured, like the follower's encoders
            previous = angles if self.previous_angles is None else self.previous_angles
            speeds = (angles - previous) * CONTROL_HZ
            self.previous_angles = angles
        else:
            speeds = self.data.qvel[self.dofs]
        return np.concatenate((measured / self.radius, velocity / 0.5, angles / 0.2,
                               speeds * 0.1, self.history.ravel())).astype(np.float32)

    def advance_arm(self, action, *, push=None):
        """Advance the delayed actuators and physics without scoring a ball episode."""
        command = np.clip(np.asarray(action, dtype=float), -1, 1)
        if command.shape != (ACTION_DIM,) or not np.isfinite(command).all():
            raise ValueError("expected five finite joint commands")
        self.pending.append(command)
        self.target = np.clip(self.target + self.pending.popleft() * self.action_scale, self.lower, self.upper)
        self.data.ctrl[self.actuators] = self.target
        if push is not None:
            self.data.joint("ball_joint").qvel[:2] += push
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
        return command

    def late_frame(self):
        return bool(self.late_period) and (self.steps + self.late_phase) % self.late_period == 0 and self.steps > 0

    def deploy_step(self, action):
        """The powered session's command path: bounded_step plus its stop rules. None means the session stops."""
        from hardware.control import LIMITS, Stop, bounded_step
        try:
            proposal, rate, command = bounded_step(action, self.command_offset, self.command_rate,
                                                   1 / CONTROL_HZ, encoder_grid=True)
        except Stop:
            return None
        measured = self.data.qpos[self.joints] - self.home
        if np.any(np.abs(proposal - measured) > LIMITS.following_error_rad):
            return None
        self.command_offset, self.command_rate = proposal, rate
        return command

    def step(self, action):
        stale = self.stale
        stopped = False
        if stale:
            # The last period brought no image: the real controller sent nothing, the servos held.
            action = np.zeros(ACTION_DIM)
        elif self.sensing.get("deploy_limits"):
            bounded = self.deploy_step(action)
            stopped = bounded is None
            action = np.zeros(ACTION_DIM) if stopped else bounded
        command = self.advance_arm(action, push=self.pushes.get(self.steps))
        self.training_steps += 1
        self.steps += 1
        position, height, speed = self.ball_state()
        distance = np.linalg.norm(position)
        reward = 1 - min(distance / self.radius, 1) - 0.05 * speed
        reward -= 0.01 * np.sum((command - self.history[0]) ** 2)
        reward -= 0.1 * np.sum(((self.data.qpos[self.joints] - self.home) / 0.349) ** 2)
        if not stale:
            self.history[1:] = self.history[:-1]
            self.history[0] = command
        self.drift *= DRIFT_DECAY
        self.drift += np.sqrt(1 - DRIFT_DECAY**2) * self.np_random.normal(size=2) * DRIFT_M * self.noise
        fell = distance > self.radius - 0.5 * self.ball_radius or height < -0.01 or height > 0.08
        if self.sensing.get("deploy_limits"):
            from hardware.control import LIMITS
            offsets = self.data.qpos[self.joints] - self.home
            stopped = stopped or bool(np.any(np.abs(offsets) > LIMITS.offset_rad))
            fell = fell or stopped                         # a safety stop ends the real run like a fall
        unstable = bool(self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        terminated = bool(fell or unstable)
        truncated = self.steps >= self.max_steps
        info = {"dist": float(distance), "latency": self.latency, "bad_qacc": unstable, "safety_stop": stopped,
                "is_success": bool(truncated and not terminated and distance < 0.06)}
        self.stale = self.late_frame()
        if self.stale:
            self.ball_history.append(position.copy())
            self.since_frame += 1
            observation = self.last_observation          # no new frame: the next action is discarded
        else:
            observation = self._observe(position)
        self.last_observation = observation
        return observation, float(reward - 5 * terminated), terminated, truncated, info


def push_schedule(rng, count, speed=0.25):
    schedule = {}
    for tick in rng.integers(30, 280, count):
        angle = rng.uniform(0, 2 * np.pi)
        schedule[int(tick)] = speed * np.array([np.cos(angle), np.sin(angle)])
    return schedule
