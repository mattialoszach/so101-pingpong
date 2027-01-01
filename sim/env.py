"""Arm, paddle and ball with randomized physics. Adapted from zecice's controller environment."""
import gymnasium as gym
import mujoco
import numpy as np

from sim.model import CONTROL_HZ, JOINTS, PHYSICS_HZ, build_model, load_profile, set_gripper_home

# Error of the ball position estimate across and along the handle: fixed offset, slow drift, jitter per image.
BIAS_M = np.array([0.003, 0.012])
DRIFT_M = np.array([0.0015, 0.005])
JITTER_M = np.array([0.0003, 0.0006])
DRIFT_DECAY = np.exp(-1 / 60)
ACTION_DIM = 5
ACTION_SCALE = 0.04             # rad per control period for a full action
TICK_RAD = 2 * np.pi / 4096


class BalanceEnv(gym.Env):
    """Places arm and ball; `sim.wrist_env` adds sensing, control and the faults of the real arm."""

    n_substeps = PHYSICS_HZ // CONTROL_HZ

    def __init__(self, profile=None):
        super().__init__()
        self.profile = load_profile() if profile is None else profile
        self.model = model = build_model(self.profile)
        self.data = mujoco.MjData(model)
        self.home = np.asarray(self.profile["home_rad"])
        self.joints = np.array([model.joint(name).qposadr[0] for name in JOINTS])
        self.dofs = np.array([model.joint(name).dofadr[0] for name in JOINTS])
        self.actuators = np.array([model.actuator(name).id for name in JOINTS])
        self.blade = model.geom("paddle_blade").id
        self.radius, self.half_thickness = model.geom_size[self.blade, :2]
        self.ball = model.body("ball").id
        self.ball_geom = model.geom("ball_geom").id
        self.ball_radius = model.geom_size[self.ball_geom, 0]
        self.ball_mass = model.body_mass[self.ball]
        self.ball_inertia = model.body_inertia[self.ball].copy()
        self.friction = model.geom_friction[[self.ball_geom, self.blade], 0].copy()
        self.data.qpos[self.joints] = self.home
        set_gripper_home(self.data, self.profile)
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
        model, rng, profile = self.model, self.np_random, self.profile
        ranges, servo, sensing = profile["randomization"], profile["sts_servo"], profile["sensing"]
        scale = rng.uniform(*ranges["ball_mass_scale"])
        model.body_mass[self.ball] = self.ball_mass * scale
        model.body_inertia[self.ball] = self.ball_inertia * scale
        model.geom_friction[[self.ball_geom, self.blade], 0] = self.friction * rng.uniform(*ranges["friction_scale"], 2)
        # STS3215 position loop: stiffness from the P register, gearbox dry friction.
        stiffness = servo["kp_per_p_nm_rad"] * servo["p"] * np.exp(rng.uniform(*np.log(servo["kp_scale"]), ACTION_DIM))
        limits = np.full(ACTION_DIM, servo["torque_limit_nm"]) * rng.uniform(*servo["torque_scale"], ACTION_DIM)
        model.dof_frictionloss[self.dofs] = np.asarray(servo["friction_nm"]) * rng.uniform(*servo["friction_scale"], ACTION_DIM)
        model.dof_solref[self.dofs, 0] = 2 / PHYSICS_HZ     # holds without creep, as the logged arm did
        model.dof_solimp[self.dofs, :2] = 0.999
        damping = profile["servo"]["kv"] * rng.uniform(*ranges["kv_scale"], ACTION_DIM)
        first, last = sensing["ball_delay_ticks"]
        self.obs_delay = int(rng.integers(first, last + 1))
        first, last = sensing["late_frame_period"]
        self.late_period = int(rng.integers(first, last + 1))
        model.actuator_gainprm[self.actuators, 0] = stiffness
        model.actuator_biasprm[self.actuators, 1] = -stiffness
        model.actuator_biasprm[self.actuators, 2] = -damping
        model.actuator_forcerange[self.actuators] = np.column_stack((-limits, limits))
        mujoco.mj_setConst(model, self.data)

    def reset(self, *, seed=None, options=None):
        """Arm within ±0.03 rad of home, ball within 20 mm of the centre, almost at rest."""
        super().reset(seed=seed)
        rng, data = self.np_random, self.data
        self._randomize()
        mujoco.mj_resetData(self.model, data)
        set_gripper_home(data, self.profile)
        data.qpos[self.joints] = data.ctrl[self.actuators] = self.home + rng.uniform(-0.03, 0.03, ACTION_DIM)
        mujoco.mj_forward(self.model, data)
        angle = rng.uniform(0, 2 * np.pi)
        radius = 0.02 * np.sqrt(rng.uniform())
        offset = [radius * np.cos(angle), radius * np.sin(angle), self.half_thickness + self.ball_radius + 0.003]
        ball = data.joint("ball_joint")
        ball.qpos[:3] = data.geom_xpos[self.blade] + self.rotation @ offset
        ball.qvel[:3] = rng.uniform(-0.03, 0.03, 3)
        mujoco.mj_forward(self.model, data)
        self.noise = rng.uniform(0.5, 1.5) * self.profile["randomization"]["ball_noise"]
        self.bias = rng.normal(size=2) * BIAS_M * self.noise
        self.drift = rng.normal(size=2) * DRIFT_M * self.noise
        self.gain = 1 + rng.uniform(-0.1, 0.1, 2) * self.noise
        self.late_phase = int(rng.integers(self.late_period))
