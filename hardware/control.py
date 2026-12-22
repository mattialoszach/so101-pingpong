"""Five-axis policy inference and dry-run limits. No device or actuator interface."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from hardware.calibration import ARM_JOINTS
from sim.env import ACTION_DIM, BalanceEnv
from sim.eval_camera import camera_observation
from sim.model import CONTROL_HZ, JOINTS, ROOT
from sim.train_estimator import POLICY, frozen_actor
from vision.estimator import CHECKPOINT, HISTORY, POSITION_SCALE, load_estimator
from vision.tracking import HZ, MAX_DT, Tracker, retaped_pose


PERIOD = 1 / CONTROL_HZ


@dataclass(frozen=True)
class PreviewLimits:
    """Provisional simulation screens, not physical travel or servo ratings."""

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


LIMITS = PreviewLimits()


class Stop(RuntimeError):
    """Terminate this run, with no implicit reset or resumption."""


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


def bounded_step(raw, target, rate, dt):
    """Limit the next target in radians relative to home; reserve braking distance."""
    desired = np.clip(five(raw, "policy output"), -1, 1) * BalanceEnv.action_scale / dt
    acceleration = LIMITS.target_accel_rad_s2
    change = acceleration * dt

    def speed_cap(remaining):
        braking = np.sqrt(change**2 + 2 * acceleration * np.maximum(remaining, 0)) - change
        return np.minimum(braking, LIMITS.target_speed_rad_s)

    lower = np.maximum(rate - change, -speed_cap(LIMITS.target_offset_rad + target))
    upper = np.minimum(rate + change, speed_cap(LIMITS.target_offset_rad - target))
    if np.any(lower > upper + 1e-10):
        raise Stop("No feasible target within acceleration and travel limits")
    next_rate = np.clip(desired, lower, upper)
    increment = next_rate * dt
    proposal = target + increment
    if (not np.isfinite(proposal).all() or np.any(np.abs(proposal) > LIMITS.target_offset_rad + 1e-10)
            or np.any(np.abs(increment) > BalanceEnv.action_scale + 1e-10)):
        raise Stop("Proposed target outside preview envelope")
    return proposal, next_rate, increment / BalanceEnv.action_scale


def load_models():
    if JOINTS != ARM_JOINTS or ACTION_DIM != 5 or HZ != CONTROL_HZ:
        raise Stop("Policy and sensor conventions disagree")
    manifest = (ROOT / "weights/SHA256SUMS").read_text().splitlines()
    hashes = {}
    for path in (POLICY, CHECKPOINT):
        digest = sha256(path.read_bytes()).hexdigest()
        if f"{digest}  weights/{path.name}" not in manifest:
            raise Stop(f"Checkpoint checksum mismatch: {path.name}")
        hashes[path.name] = digest
    torch.set_num_threads(1)
    return frozen_actor(), load_estimator(), hashes


class Controller:
    def __init__(self, actor, estimator, *, simulated=False):
        self.actor = actor
        self.simulated = simulated
        self.tracker = Tracker(retaped_pose(), estimator)
        self.history = np.zeros((3, ACTION_DIM))
        self.previous = self.previous_time = self.speed = None
        self.target = None
        self.rate = np.zeros(ACTION_DIM)
        self.streak = 0
        self.active = False
        self.stopped = None

    def stop(self, reason):
        self.stopped = self.stopped or reason

    def update(self, frame, frame_time, angles, encoder_time, clock, record):
        if self.stopped:
            raise Stop(self.stopped)
        try:
            check_time(clock(), frame_time, encoder_time)
            if self.tracker.last_time is not None:
                interval = frame_time - self.tracker.last_time
                if not PERIOD / 2 <= interval <= LIMITS.max_age_s:
                    raise Stop(f"Camera timestamp discontinuity: {interval * 1000:.1f} ms")
            self._measure(angles, encoder_time, record)
            if frame is None:
                raise Stop("Camera read failed")
            _, row = self.tracker.observe(frame, frame_time)
            record["ball"] = row
            if row["status"] not in ("acquired", "tracking"):
                self.streak = 0
                if self.active:
                    raise Stop(f"Ball lost: {row['rejection'] or row['status']}")
            else:
                if not np.isfinite([row[key] for key in ("x_mm", "y_mm", "vx_m_s", "vy_m_s")]).all():
                    raise Stop("Nonfinite ball estimate")
                if np.hypot(row["x_mm"], row["y_mm"]) >= LIMITS.ball_distance_mm:
                    raise Stop("Ball outside preview envelope")
                if np.hypot(row["vx_m_s"], row["vy_m_s"]) > LIMITS.ball_speed_m_s:
                    raise Stop("Implausible ball speed")
                self.streak += 1
            if self.streak < HISTORY:
                record["state"] = "waiting"
                check_time(clock(), frame_time, encoder_time)
                return None
            if not self.simulated:
                self.target = self.previous.copy()
            self.active = True
            proposal = self._propose(row, record)
            check_time(clock(), frame_time, encoder_time)
            record["state"] = "preview"
            if self.simulated:
                self._advance_simulation(proposal)
            return proposal
        except Exception as error:
            self.stop(str(error) or type(error).__name__)
            raise

    def _measure(self, angles, timestamp, record):
        angles = five(angles, "encoder sample")
        record["offset_rad"] = angles.tolist()
        if np.any(np.abs(angles) > LIMITS.offset_rad):
            raise Stop("Measured position outside preview envelope")
        if self.previous_time is None:
            self.target = angles.copy()
        else:
            elapsed = timestamp - self.previous_time
            if not PERIOD / 2 <= elapsed <= LIMITS.max_age_s:
                raise Stop("Encoder timestamp discontinuity")
            speed = (angles - self.previous) / elapsed
            record["speed_rad_s"] = speed.tolist()
            if np.any(np.abs(speed) > LIMITS.measured_speed_rad_s):
                raise Stop("Measured joint speed too high")
            if self.speed is not None:
                acceleration = (speed - self.speed) / elapsed
                record["accel_rad_s2"] = acceleration.tolist()
                if np.any(np.abs(acceleration) > LIMITS.measured_accel_rad_s2):
                    raise Stop("Measured joint acceleration too high")
            self.speed = speed
        self.previous, self.previous_time = angles.copy(), timestamp

    @torch.inference_mode()
    def _propose(self, row, record):
        proprioception = np.concatenate((self.previous / 0.2, self.speed * 0.1, self.history.ravel()))
        observation = camera_observation(row, proprioception, POSITION_SCALE)
        raw = five(self.actor(torch.from_numpy(observation)).numpy(), "policy output")
        record.update(observation=observation.tolist(), raw_action=raw.tolist())
        target, rate, command = bounded_step(raw, self.target, self.rate, PERIOD)
        if np.any(np.abs(target - self.previous) > LIMITS.following_error_rad):
            raise Stop("Proposed target too far from measured joints")
        record.update(proposed_offset_rad=target.tolist(), proposed_speed_rad_s=rate.tolist(),
                      bounded_action=command.tolist(), limited=not np.allclose(raw, command))
        return command

    def _advance_simulation(self, command):
        """Only the simulator consumes commands. Never accumulate unsent shadow actions."""
        increment = command * BalanceEnv.action_scale
        self.target += increment
        self.rate = increment / PERIOD
        self.history[1:] = self.history[:-1]
        self.history[0] = command
