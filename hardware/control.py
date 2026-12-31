"""Five-axis policy inference and motion limits. No device or actuator interface."""
from collections import deque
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
from vision.tracking import HZ, MAX_DT, Tracker, wrist_pose


PERIOD = 1 / CONTROL_HZ
TICK_RAD = 2 * np.pi / 4096
# Before a powered policy activates, the servos hold one fixed goal. A late frame
# then only restarts ball acquisition. After activation the normal limits apply.
IDLE_GAP_S = 0.2
# The wrist camera stamps frames 34 ms apart (29.4 fps) while macOS delivers on a
# ~33 ms cadence, so one interval in ~37 is ~66 ms (December 23 logs, hub and
# direct port alike; ghostpath saw the same). Active powered control rides
# through one such interval at most once per second; anything else still stops.
LATE_FRAME_S = 0.075
LATE_SPACING_S = 1.0
# A moving ball sometimes fails the detector's roundness check (motion blur). Active
# powered control coasts on the track's prediction for at most two frames in a row and
# six per second; more ends the run as before.
MAX_COAST = 2
COAST_PER_S = 6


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
# Wider wrist motion for faster balls, only on request: twice the goal speed, 9 instead of 6 degrees.
# The servos lag about 90 ms, so the allowed following error grows with the speed.
FAST_LIMITS = PreviewLimits(offset_rad=0.20, target_offset_rad=0.16, target_speed_rad_s=1.2,
                            target_accel_rad_s2=24.0, following_error_rad=0.14)


# Space arms powered control only for a ball like those the policy started from in
# training (placed within 20 mm of centre, at most ~0.03 m/s). On December 23 the
# first real activation began at 0.16 m/s and the ball reached the rim in 0.37 s.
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


def bounded_step(raw, target, rate, dt, *, encoder_grid=False, limits=LIMITS):
    """Limit the next target in radians relative to home; reserve braking distance."""
    desired = np.clip(five(raw, "policy output"), -1, 1) * BalanceEnv.action_scale / dt
    acceleration = limits.target_accel_rad_s2
    change = acceleration * dt

    def speed_cap(remaining):
        braking = np.sqrt(change**2 + 2 * acceleration * np.maximum(remaining, 0)) - change
        return np.minimum(braking, limits.target_speed_rad_s)

    lower = np.maximum(rate - change, -speed_cap(limits.target_offset_rad + target))
    upper = np.minimum(rate + change, speed_cap(limits.target_offset_rad - target))
    if np.any(lower > upper + 1e-10):
        raise Stop("No feasible target within acceleration and travel limits")
    next_rate = np.clip(desired, lower, upper)
    increment = next_rate * dt
    proposal = target + increment
    if encoder_grid:
        first = np.ceil((target + lower * dt) / TICK_RAD - 1e-10)
        last = np.floor((target + upper * dt) / TICK_RAD + 1e-10)
        if np.any(first > last):
            raise Stop("No encoder tick satisfies the motion limits")
        proposal = np.clip(np.rint(proposal / TICK_RAD), first, last) * TICK_RAD
        increment = proposal - target
        next_rate = increment / dt
    if (not np.isfinite(proposal).all() or np.any(np.abs(proposal) > limits.target_offset_rad + 1e-10)
            or np.any(np.abs(increment) > BalanceEnv.action_scale + 1e-10)):
        raise Stop("Proposed target outside preview envelope")
    return proposal, next_rate, increment / BalanceEnv.action_scale


def checked_digest(path):
    digest = sha256(path.read_bytes()).hexdigest()
    if f"{digest}  weights/{path.name}" not in (ROOT / "weights/SHA256SUMS").read_text().splitlines():
        raise Stop(f"Checkpoint checksum mismatch: {path.name}")
    return digest


def load_models(policy=POLICY):
    """`policy` None: only the position estimator, for a controller without a trained policy."""
    if JOINTS != ARM_JOINTS or ACTION_DIM != 5 or HZ != CONTROL_HZ:
        raise Stop("Policy and sensor conventions disagree")
    hashes = {path.name: checked_digest(path) for path in ((CHECKPOINT,) if policy is None else (policy, CHECKPOINT))}
    torch.set_num_threads(1)
    return None if policy is None else frozen_actor(policy), load_estimator(), hashes


class Controller:
    max_coast = MAX_COAST
    coast_per_s = COAST_PER_S
    limits = LIMITS
    offset_limits = np.full(ACTION_DIM, LIMITS.offset_rad)

    def __init__(self, actor, estimator, *, simulated=False, encoder_grid=False, powered=False, predict_s=0.0):
        if powered and (simulated or not encoder_grid):
            raise Stop("Powered control requires encoder-grid feedback from the follower")
        if not 0 <= predict_s <= 0.2:
            raise Stop("Ball prediction must lie within 0-200 ms")
        self.actor = actor
        # The policy was trained on fresh ball positions; the wrist camera delivers
        # images ~100 ms old (December 23, vision.check_delay). Extrapolate by that age.
        self.predict_s = predict_s
        self.simulated = simulated
        self.powered = powered
        self.encoder_grid = encoder_grid
        self.tracker = Tracker(wrist_pose(), estimator)
        self.history = np.zeros((3, ACTION_DIM))
        self.previous = self.previous_time = self.speed = None
        self.target = self.hold = None
        self.rate = np.zeros(ACTION_DIM)
        self.streak = 0
        self.steady = True
        self.active = False
        self.stopped = None
        self.last_late = None
        self.late = False
        self.late_frames = 0
        self.coasting = 0
        self.coast_times = deque()
        self.coasted_frames = 0

    def stop(self, reason):
        self.stopped = self.stopped or reason

    def late_allowed(self, frame_time=None):
        """One late frame per LATE_SPACING_S, only while a powered policy is active."""
        if not (self.powered and self.active):
            return False
        reference = self.tracker.last_time if frame_time is None else frame_time
        return self.last_late is None or (reference is not None and reference - self.last_late >= LATE_SPACING_S)

    def gap_limit(self):
        if self.powered and not self.active:
            return IDLE_GAP_S
        return LATE_FRAME_S if self.late_allowed() else LIMITS.max_age_s

    def hold_at(self, offsets):
        """Start from the goal the servos already hold, never from a sagging measurement."""
        offsets = five(offsets, "hold goal")
        if not self.powered or self.previous_time is not None:
            raise Stop("Set the hold goal before the first powered sample")
        if np.any(np.abs(offsets) > LIMITS.target_offset_rad):          # wide limits never widen the start
            raise Stop("Hold goal outside the target envelope")
        self.hold = offsets

    def commit(self, command):
        """Accumulate a command only after every motor acknowledged its goal."""
        if not self.powered or not self.active or self.stopped:
            raise Stop(self.stopped or "No active powered session")
        self._advance(five(command, "committed command"))

    def home_step(self, angles, timestamp, record, goal):
        """Approach model zero from nearby, before simulated camera acquisition."""
        if self.stopped:
            raise Stop(self.stopped)
        try:
            if not self.simulated or not self.encoder_grid or self.tracker.last_time is not None:
                raise Stop("Homing requires a fresh encoder-grid simulation")
            if not np.isfinite(timestamp):
                raise Stop("Invalid homing clock")
            self._measure(angles, timestamp, record)
            if np.any(np.abs(self.target) > LIMITS.target_offset_rad):
                raise Stop("Start too far from model home")
            goal = five(goal, "simulated home correction")
            if np.any(np.abs(goal) > 0.04):
                raise Stop("Excessive simulated home correction")
            increment = np.clip(goal - self.target, -2 * TICK_RAD, 2 * TICK_RAD)
            target, rate, command = bounded_step(increment / BalanceEnv.action_scale, self.target,
                                                 self.rate, PERIOD, encoder_grid=True)
            if np.any(np.abs(target - self.previous) > LIMITS.following_error_rad):
                raise Stop("Homing following error")
            self.target, self.rate = target, rate
            record.update(state="homing", proposed_offset_rad=target.tolist(), proposed_speed_rad_s=rate.tolist())
            return command
        except Exception as error:
            self.stop(str(error) or type(error).__name__)
            raise

    def update(self, frame, frame_time, angles, encoder_time, clock, record, *, armed=True):
        if self.stopped:
            raise Stop(self.stopped)
        try:
            check_time(clock(), frame_time, encoder_time)
            self.late = False
            if self.tracker.last_time is not None:
                interval = frame_time - self.tracker.last_time
                if interval > LIMITS.max_age_s and interval <= LATE_FRAME_S and self.late_allowed(frame_time):
                    self.late = True
                elif not PERIOD / 2 <= interval <= self.gap_limit() or (self.active and interval > LIMITS.max_age_s):
                    if self.active and interval <= LATE_FRAME_S:
                        raise Stop(f"Repeated late camera frame: {interval * 1000:.1f} ms "
                                   f"within {LATE_SPACING_S:.0f} s of the last")
                    raise Stop(f"Camera timestamp discontinuity: {interval * 1000:.1f} ms")
            self._measure(angles, encoder_time, record)
            if frame is None:
                raise Stop("Camera read failed")
            while self.coast_times and frame_time - self.coast_times[0] > 1.0:
                self.coast_times.popleft()
            coast = (self.powered and self.active and self.coasting < self.max_coast
                     and len(self.coast_times) < self.coast_per_s)
            _, row = self.tracker.observe(frame, frame_time, max_dt=LATE_FRAME_S if self.late else MAX_DT, coast=coast)
            if row["status"] == "coasting":
                self.coasting += 1
                self.coasted_frames += 1
                self.coast_times.append(frame_time)
                record["coast_reason"] = row["rejection"]
            else:
                self.coasting = 0
            if self.late:
                self.last_late = frame_time
                self.late_frames += 1
                record["late_frame_ms"] = 1000 * interval
            record["ball"] = row
            if not armed:
                if self.active:
                    raise Stop("Operator authorization withdrawn")
                self.streak = 0
                record["state"] = "place ball"
                check_time(clock(), frame_time, encoder_time)
                return None
            if self.active and self.hold_without_ball(row, record):
                record["state"] = "holding"
                check_time(clock(), frame_time, encoder_time)
                return None
            if row["status"] not in ("acquired", "tracking", "coasting"):
                self.streak = 0
                if self.active:
                    raise Stop(f"Ball lost: {row['rejection'] or row['status']}")
            else:
                self.check_ball(row)
                self.streak = self.streak + 1 if self.steady else 0
            if self.streak < HISTORY:
                record["state"] = "waiting"
                check_time(clock(), frame_time, encoder_time)
                return None
            if not self.simulated and not self.powered:
                self.target = self.previous.copy()
            self.active = True
            proposal = self._propose(row, record)
            check_time(clock(), frame_time, encoder_time)
            record["state"] = "preview"
            if self.simulated:
                self._advance(proposal)
            return proposal
        except Exception as error:
            self.stop(str(error) or type(error).__name__)
            raise

    def hold_without_ball(self, row, record):
        """True: send nothing this period, the servos keep their goals. Here a lost ball ends the run instead."""
        return False

    def check_ball(self, row):
        if not np.isfinite([row[key] for key in ("x_mm", "y_mm", "vx_m_s", "vy_m_s")]).all():
            raise Stop("Nonfinite ball estimate")
        if np.hypot(row["x_mm"], row["y_mm"]) >= LIMITS.ball_distance_mm:
            raise Stop("Ball outside preview envelope")
        if np.hypot(row["vx_m_s"], row["vy_m_s"]) > LIMITS.ball_speed_m_s:
            raise Stop("Implausible ball speed")

    def _measure(self, angles, timestamp, record):
        angles = five(angles, "encoder sample")
        record["offset_rad"] = angles.tolist()
        if np.any(np.abs(angles) > self.offset_limits):
            raise Stop("Measured position outside preview envelope")
        if self.previous_time is None:
            if self.powered and self.hold is None:
                raise Stop("Powered control needs the held goal first")
            self.target = angles.copy() if self.hold is None else self.hold.copy()
        else:
            elapsed = timestamp - self.previous_time
            limit = LATE_FRAME_S if self.late else self.gap_limit()
            if not PERIOD / 2 <= elapsed <= limit:
                raise Stop("Encoder timestamp discontinuity")
            self.steady = elapsed <= (LATE_FRAME_S if self.late else LIMITS.max_age_s)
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
    def raw_action(self, row, record):
        proprioception = np.concatenate((self.previous / 0.2, self.speed * 0.1, self.history.ravel()))
        if self.predict_s:
            row = dict(row, x_mm=row["x_mm"] + 1000 * row["vx_m_s"] * self.predict_s,
                       y_mm=row["y_mm"] + 1000 * row["vy_m_s"] * self.predict_s)
            record["predicted_xy_mm"] = [row["x_mm"], row["y_mm"]]
        observation = camera_observation(row, proprioception, POSITION_SCALE)
        record["observation"] = observation.tolist()
        return self.actor(torch.from_numpy(observation)).numpy()

    def _propose(self, row, record):
        raw = five(self.raw_action(row, record), "policy output")
        record["raw_action"] = raw.tolist()
        target, rate, command = bounded_step(raw, self.target, self.rate, PERIOD, encoder_grid=self.encoder_grid,
                                             limits=self.limits)
        if np.any(np.abs(target - self.previous) > self.limits.following_error_rad):
            raise Stop("Proposed target too far from measured joints")
        record.update(proposed_offset_rad=target.tolist(), proposed_speed_rad_s=rate.tolist(),
                      bounded_action=command.tolist(), limited=not np.allclose(raw, command))
        if self.encoder_grid:
            record["proposed_offset_ticks"] = np.rint(target / TICK_RAD).astype(int).tolist()
        return command

    def _advance(self, command):
        """Accumulate only consumed commands: simulated steps or acknowledged motor goals.
        Shadow never accumulates unsent actions."""
        increment = command * BalanceEnv.action_scale
        self.target += increment
        self.rate = increment / PERIOD
        self.history[1:] = self.history[:-1]
        self.history[0] = command
