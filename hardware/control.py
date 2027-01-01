"""Motion limits and checks between a controller and the motors. No device interface."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from hardware.calibration import ARM_JOINTS
from sim.env import ACTION_DIM, ACTION_SCALE, TICK_RAD
from sim.model import CONTROL_HZ, ROOT
from vision.tracking import MAX_DT


PERIOD = 1 / CONTROL_HZ
START_TICKS = 20        # placed by hand near the recorded start; torque holds wherever it rests
HOLD_TICKS = 20         # ~0.03 rad around the held goal


@dataclass(frozen=True)
class MotionLimits:
    """Chosen in simulation, not physical travel or servo ratings. Offsets are from the level pose."""

    offset_rad: float = 0.12
    target_offset_rad: float = 0.10
    target_speed_rad_s: float = 0.6
    target_accel_rad_s2: float = 12.0
    measured_speed_rad_s: float = 2.0
    measured_accel_rad_s2: float = 60.0
    following_error_rad: float = 0.08
    ball_distance_mm: float = 63.0
    ball_speed_m_s: float = 0.8
    max_age_s: float = MAX_DT
    max_skew_s: float = PERIOD


LIMITS = MotionLimits()
# Wider wrist motion for faster balls, only on request: twice the goal speed, 9 instead of 6 degrees.
# The servos lag about 90 ms, so the allowed following error grows with the speed.
FAST_LIMITS = MotionLimits(offset_rad=0.20, target_offset_rad=0.16, target_speed_rad_s=1.2,
                           target_accel_rad_s2=24.0, following_error_rad=0.14)


# SPACE starts a run only with the ball near the centre and nearly at rest.
ARM_SPEED_M_S = 0.05
ARM_RADIUS_MM = 35.0


def ball_ready(row):
    """(ready, reason) for arming: tracked, near centre and nearly at rest."""
    if row is None or row.get("status") not in ("acquired", "tracking"):
        return False, None
    if row["status"] != "tracking":
        return False, "Ball found: measuring its speed"
    distance = np.hypot(row["x_mm"], row["y_mm"])
    speed = np.hypot(row["vx_m_s"], row["vy_m_s"])
    if distance > ARM_RADIUS_MM:
        return False, f"Move the ball closer to the centre ({distance:.0f} mm, max {ARM_RADIUS_MM:.0f})"
    if speed > ARM_SPEED_M_S:
        return False, f"Ball rolling {speed:.2f} m/s: wait until it rests"
    return True, None


class Stop(RuntimeError):
    """Terminate this run, with no implicit reset or resumption."""


def errors(ticks, target):
    return np.array([ticks[joint] - target[joint] for joint in ARM_JOINTS])


def within(delta, tolerance):
    return delta.shape == (ACTION_DIM,) and np.all(np.abs(delta) <= tolerance)


def five(values, label):
    values = np.asarray(values, dtype=float)
    if values.shape != (ACTION_DIM,) or not np.isfinite(values).all():
        raise Stop(f"Invalid {label}: expected five finite values")
    return values


def check_time(now, frame_time, encoder_time):
    if not np.isfinite([now, frame_time, encoder_time]).all() or max(frame_time, encoder_time) > now:
        raise Stop("Invalid sensor clock")
    if now - frame_time > LIMITS.max_age_s:
        raise Stop("Stale camera frame")
    if now - encoder_time > LIMITS.max_age_s:
        raise Stop("Stale encoder sample")
    if abs(frame_time - encoder_time) > LIMITS.max_skew_s:
        raise Stop("Camera and encoder samples too far apart")


def bounded_step(raw, target, rate, limits=LIMITS):
    """The next goal on the encoder grid, in radians from level, within speed, acceleration and travel limits."""
    wanted = np.clip(five(raw, "controller output"), -1, 1) * ACTION_SCALE / PERIOD
    acceleration = limits.target_accel_rad_s2
    change = acceleration * PERIOD

    def speed_cap(remaining):                       # slow enough to brake before the end of the range
        braking = np.sqrt(change**2 + 2 * acceleration * np.maximum(remaining, 0)) - change
        return np.minimum(braking, limits.target_speed_rad_s)

    lower = np.maximum(rate - change, -speed_cap(limits.target_offset_rad + target))
    upper = np.minimum(rate + change, speed_cap(limits.target_offset_rad - target))
    if np.any(lower > upper + 1e-10):
        raise Stop("No feasible target within acceleration and travel limits")
    first = np.ceil((target + lower * PERIOD) / TICK_RAD - 1e-10)
    last = np.floor((target + upper * PERIOD) / TICK_RAD + 1e-10)
    if np.any(first > last):
        raise Stop("No encoder tick satisfies the motion limits")
    proposal = target + np.clip(wanted, lower, upper) * PERIOD
    proposal = np.clip(np.rint(proposal / TICK_RAD), first, last) * TICK_RAD
    increment = proposal - target
    if (not np.isfinite(proposal).all() or np.any(np.abs(proposal) > limits.target_offset_rad + 1e-10)
            or np.any(np.abs(increment) > ACTION_SCALE + 1e-10)):
        raise Stop("Proposed target outside the target envelope")
    return proposal, increment / PERIOD, increment / ACTION_SCALE


def checked_digest(path):
    digest = sha256(path.read_bytes()).hexdigest()
    if f"{digest}  weights/{path.name}" not in (ROOT / "weights/SHA256SUMS").read_text().splitlines():
        raise Stop(f"Checkpoint checksum mismatch: {path.name}")
    return digest
