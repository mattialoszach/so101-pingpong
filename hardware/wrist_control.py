"""Motion filter and two-joint balancing controller. No device or actuator interface.

The filter is a Kalman filter on ball position, speed and an unknown constant
acceleration (paddle lean, bias) in the blade plane. It runs at the time the image was
taken, using the wrist angles measured back then, so camera delay costs no accuracy. A
missed ball or frame only skips the correction. The controller predicts the ball to the
moment a new goal takes effect and applies a spring/damper there.
"""
from collections import deque
from dataclasses import dataclass, fields

import numpy as np

from sim.model import CONTROL_HZ

DT = 1 / CONTROL_HZ
STEP_RAD = 0.04                 # largest goal change per period, as BalanceEnv.action_scale


@dataclass(frozen=True)
class Gains:
    delay: int = 3                  # periods between image and command (camera age)
    lead: float = 2.0               # periods until a new goal has moved the paddle
    frequency: float = 2.5          # spring, rad/s
    damping: float = 0.9            # ratio
    position_noise_m: float = 0.002         # across the handle
    along_noise_m: float = 0.004            # along the handle, where the camera sees less
    accel_noise: float = 0.3        # m/s^2, unmodelled motion per period
    lean_drift: float = 0.05        # m/s^2 per sqrt(s)
    lean_start: float = 0.25        # m/s^2, initial uncertainty (2 deg of lean is 0.2)
    trim: float = 0.05              # how fast a steady servo error is corrected, per period
    limit_rad: float = 0.098        # wrist goal range from home


class MotionFilter:
    """`lean` is the rolling acceleration (m/s^2, x and y) expected with the wrist at home, from a
    measurement or an earlier run; `lean_error` its uncertainty."""

    def __init__(self, tilt, gains, lean=None, lean_error=None):
        self.tilt, self.gains = tilt, gains
        self.lean = np.zeros(2) if lean is None else np.asarray(lean, dtype=float)
        self.angles = deque(maxlen=gains.delay + 1)
        self.state = None                                    # rows: position, speed, lean; columns: x, y
        g = gains
        self.F = np.array([[1, DT, DT * DT / 2], [0, 1, DT], [0, 0, 1]])
        kick = np.array([DT * DT / 2, DT, 0]) * g.accel_noise
        self.Q = np.outer(kick, kick) + np.diag([0, 0, g.lean_drift**2 * DT])
        self.noise = np.array([g.position_noise_m, g.along_noise_m]) ** 2
        start = g.lean_start if lean_error is None else lean_error
        self.P = np.array([np.diag([noise, 0.05**2, start**2]) for noise in self.noise])     # one per axis

    def restart(self, max_lean=0.3):
        """The ball was away: forget its position and speed, keep the lean (at most 3 degrees) and its uncertainty."""
        if self.state is not None:
            self.lean = np.clip(self.state[2], -max_lean, max_lean)
        self.P = np.array([np.diag([noise, 0.1**2, P[2, 2]]) for noise, P in zip(self.noise, self.P)])
        self.state = None
        self.angles.clear()

    def update(self, ball_m, angles):
        """Call every period. `ball_m` is None without a detection."""
        self.angles.append(np.array(angles, dtype=float))
        if self.state is not None:
            self.state = self._advance(self.state, self.angles[0])
            self.P = self.F @ self.P @ self.F.T + self.Q
        if ball_m is None:
            return
        ball_m = np.asarray(ball_m, dtype=float)
        if self.state is None:
            self.state = np.array([ball_m, np.zeros(2), self.lean])
            return
        gain = self.P[:, :, 0] / (self.P[:, 0, 0] + self.noise)[:, None]
        self.state = self.state + gain.T * (ball_m - self.state[0])
        self.P = self.P - gain[:, :, None] * self.P[:, :1, :]

    def _advance(self, state, angles, dt=DT):
        position, speed, lean = state
        acceleration = self.tilt @ angles + lean
        return np.array([position + speed * dt + acceleration * dt * dt / 2, speed + acceleration * dt, lean])

    def predict(self, target):
        """Ball position, speed and lean when a goal sent now takes effect."""
        state = self.state
        for angles in list(self.angles)[1:]:
            state = self._advance(state, angles)
        lead = self.gains.lead
        if lead > 0:                                         # the wrist closes in on its present goal
            state = self._advance(state, (self.angles[-1] + np.asarray(target)) / 2, lead * DT)
        return state


class WristController:
    def __init__(self, tilt, gains=Gains(), lean=None, lean_error=None):
        self.gains, self.tilt = gains, np.asarray(tilt)
        self.inverse = np.linalg.inv(self.tilt[:, 3:5])
        self.filter = MotionFilter(self.tilt, gains, lean, lean_error)
        self.targets = deque(maxlen=4)
        self.offset = None

    def restart(self):
        self.filter.restart()
        self.targets.clear()

    def act(self, ball_m, angles, target, fresh=True):
        """Five goal changes in units of STEP_RAD. `target` is the goal the servos hold (rad from home)."""
        g = self.gains
        self.filter.update(ball_m if fresh else None, angles)
        self.targets.append(np.array(target[3:5]))
        # Goal minus angle, three periods apart: servo sag and friction that the encoders can see.
        gap = self.targets[0] - angles[3:5]
        self.offset = np.clip(gap if self.offset is None else self.offset + g.trim * (gap - self.offset), -0.01, 0.01)
        if self.filter.state is None or not fresh:
            return np.zeros(5)
        position, speed, lean = self.filter.predict(target)
        wanted = -g.frequency**2 * position - 2 * g.damping * g.frequency * speed - lean
        goal = self.inverse @ (wanted - self.tilt[:, :3] @ angles[:3]) + self.offset
        goal = np.clip(goal, -g.limit_rad, g.limit_rad)
        action = np.zeros(5)
        action[3:5] = np.clip((goal - target[3:5]) / STEP_RAD, -1, 1)
        return action


def gains_from(values):
    names = {field.name for field in fields(Gains)}
    return Gains(**{key: value for key, value in values.items() if key in names})
