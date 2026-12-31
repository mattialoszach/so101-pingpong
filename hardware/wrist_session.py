"""The two-wrist controllers, classic and learned, behind the powered session's checks. No device interface.

Reuses every check of `hardware.control.Controller` (clocks, joint envelope, speed,
bounded goals). Pan, shoulder and elbow keep their held goals. A missed detection does
not end the run: the motion filter predicts through it.
"""
import numpy as np

from hardware.control import FAST_LIMITS, HISTORY, LIMITS, Controller, Stop, checked_digest
from hardware.wrist_control import WristController

WRIST_P, WRIST_D = 64, 32
RESUME_MM, RESUME_M_S = 55.0, 0.3        # after a lost ball: seen this close and this slow for HISTORY images in a row
# name: (file in weights/, observation, wide limits); None is the classic controller
CONTROLLERS = {"wrist": None, "rl-filter": ("wrist-rl-filter.pt", "filter", False),
               "rl-history": ("wrist-rl-history.pt", "history", False),
               "rl-smooth": ("wrist-rl-smooth.pt", "hybrid", False), "rl-fast": ("wrist-rl-fast.pt", "hybrid", True)}


def load_actor(name):
    """Session options of a learned wrist policy, its filter gains and hashes; empty for the classic controller."""
    if CONTROLLERS[name] is None:
        return {}, None, {}
    import torch

    from sim.model import ROOT
    from sim.ppo import ActorCritic
    from sim.wrist_policy import size

    file, mode, fast = CONTROLLERS[name]
    path = ROOT / "weights" / file
    digest = checked_digest(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["mode"], saved.get("fast", False)) != (mode, fast):
        raise Stop(f"{path.name} does not hold the expected policy")
    model = ActorCritic(size(saved["mode"]), 2)
    model.load_state_dict(saved["model"])
    return dict(actor=model.eval().actor, mode=mode, fast=fast), saved["gains"], {path.name: digest}


def lean_acceleration(right_low_deg, tip_low_deg):
    """Rolling acceleration from two level readings, seen from the handle with the black face up."""
    lean = np.deg2rad([right_low_deg, tip_low_deg])
    if not np.isfinite(lean).all() or np.any(np.abs(lean) > np.deg2rad(5)):
        raise Stop("Lean readings must lie within ±5°")
    return 0.6 * 9.81 * np.sin(lean)


class WristSession(Controller):
    max_coast = 8                       # periods without a detection (0.27 s) before the ball counts as lost
    coast_per_s = 20

    def __init__(self, estimator, tilt, gains, *, lean=None, lean_error=None, actor=None, mode=None, fast=False, wait_for_ball=False,
                 **options):
        super().__init__(None, estimator, **options)
        self.wrist = WristController(tilt, gains, lean, lean_error)
        self.actor, self.mode, self.fast = actor, mode, fast
        if fast:                                             # only the two wrist joints get more room
            self.limits = FAST_LIMITS
            self.offset_limits = np.array([LIMITS.offset_rad] * 3 + [FAST_LIMITS.offset_rad] * 2)
        self.wait_for_ball = wait_for_ball
        self.holding, self.back, self.holds = None, 0, 0     # why it waits, good images since, number of waits
        self.start_learned()
        self.last_angles = None

    def start_learned(self):
        self.learned = None
        if self.actor is not None:
            from sim.wrist_policy import FAST_SCALE, SCALE, LearnedController
            self.learned = LearnedController(self.actor, self.mode, self.wrist, FAST_SCALE if self.fast else SCALE)

    def lost(self, row):
        if row["status"] not in ("acquired", "tracking", "coasting"):
            return row["rejection"] or row["status"]
        try:
            self.check_ball(row)
        except Stop as reason:
            return str(reason)
        return None

    def hold_without_ball(self, row, record):
        """A covered or fallen ball pauses the run: goals stay put until the ball is back. Arm checks go on."""
        if not self.wait_for_ball:
            return False
        if self.holding is None:
            self.holding, self.back = self.lost(row), 0
            if self.holding is None:
                return False
            self.holds += 1
            self.rate[:] = 0
            self.history[:] = 0
        else:
            ready = (row["status"] == "tracking" and np.hypot(row["x_mm"], row["y_mm"]) < RESUME_MM
                     and np.hypot(row["vx_m_s"], row["vy_m_s"]) < RESUME_M_S)
            self.back = self.back + 1 if ready else 0
            if self.back >= HISTORY:
                self.holding, self.streak = None, HISTORY
                self.wrist.restart()
                self.start_learned()
                self.last_angles = None
                return False
        if np.any(np.abs(self.target - self.previous) > self.limits.following_error_rad):
            raise Stop("Arm pushed away from its held pose")
        record["holding"] = self.holding
        return True

    def check_ball(self, row):
        if row["status"] == "coasting" and self.active and self.wrist.filter.state is not None:
            position = self.wrist.filter.predict(self.target)[0]
            if np.hypot(*position) * 1000 >= LIMITS.ball_distance_mm:
                raise Stop("Ball lost: predicted outside the paddle while not detected")
            return
        super().check_ball(row)

    def raw_action(self, row, record):
        if self.late and self.last_angles is not None:      # the period without an image still passed
            self.decide(None, self.last_angles, fresh=False)
        self.last_angles = self.previous.copy()
        seen = row["status"] != "coasting"
        ball = np.array([row["x_mm"], row["y_mm"]]) / 1000 if seen else None
        raw = self.decide(ball, self.previous)
        if self.wrist.filter.state is not None:
            position, speed, lean = self.wrist.filter.predict(self.target)
            record["filter"] = dict(xy_mm=(1000 * position).tolist(), speed_m_s=speed.tolist(),
                                    lean_deg=np.degrees(np.arcsin(np.clip(lean / (0.6 * 9.81), -1, 1))).tolist())
        return raw

    def decide(self, ball, angles, fresh=True):
        """Five goal changes. The learned policies also run the motion filter, for the log and the lost-ball check."""
        controller = self.wrist if self.learned is None else self.learned
        return controller.act(ball, angles, self.target, fresh)
