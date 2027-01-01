"""One balancing run: camera image and encoders in, checked wrist goals out. No device interface.

Pan, shoulder and elbow keep their held goals. Every sample passes clock, position, speed
and ball checks first. A missed detection does not end the run: the motion filter predicts
through it.
"""
from collections import deque

import numpy as np

from hardware.control import (FAST_LIMITS, LIMITS, PERIOD, Stop, bounded_step, check_time, checked_digest, five)
from hardware.wrist_control import WristController
from sim.env import ACTION_DIM, ACTION_SCALE, TICK_RAD
from sim.model import ROOT
from sim.wrist_policy import FAST_SCALE, SCALE, LearnedController, load_actor
from vision.estimator import HISTORY
from vision.tracking import MAX_DT, Tracker, wrist_pose

# name: (file in weights/, observation, wide limits); None is the classic controller
CONTROLLERS = {"classic": None,
               "rl-filter": ("rl-filter.pt", "filter", False),
               "rl-history": ("rl-history.pt", "history", False),
               "rl-smooth": ("rl-smooth.pt", "hybrid", False),
               "rl-fast": ("rl-fast.pt", "hybrid", True)}
# Before the controller starts, the servos hold one fixed goal. A late frame then only
# restarts the ball search. After that the normal limits apply.
IDLE_GAP_S = 0.2
# The camera stamps frames 34 ms apart while macOS delivers every 33 ms, so about one
# interval in 37 is twice as long. One such interval per second is fine, more stop the run.
LATE_FRAME_S = 0.075
LATE_SPACING_S = 1.0
# A fast ball is blurred and sometimes not recognised.
MAX_COAST = 8                            # periods in a row (0.27 s) before the ball counts as lost
COAST_PER_S = 20
RESUME_MM, RESUME_M_S = 55.0, 0.3        # after a lost ball: seen this close and this slow for HISTORY images in a row


def load_policy(name):
    """Session options of a learned policy, its filter gains and hashes; empty for the classic controller."""
    if CONTROLLERS[name] is None:
        return {}, None, {}
    file, mode, fast = CONTROLLERS[name]
    path = ROOT / "weights" / file
    digest = checked_digest(path)
    actor, trained = load_actor(path)
    if (trained["mode"], trained["fast"]) != (mode, fast):
        raise Stop(f"{path.name} does not hold the expected policy")
    return dict(actor=actor, mode=mode, fast=fast), trained["gains"], {path.name: digest}


def lean_acceleration(right_low_deg, tip_low_deg):
    """Rolling acceleration from two level readings, seen from the handle with the black face up."""
    lean = np.deg2rad([right_low_deg, tip_low_deg])
    if not np.isfinite(lean).all() or np.any(np.abs(lean) > np.deg2rad(5)):
        raise Stop("Lean readings must lie within ±5°")
    return 0.6 * 9.81 * np.sin(lean)


class WristSession:
    def __init__(self, estimator, tilt, gains, *, lean=None, lean_error=None, actor=None, mode=None, fast=False,
                 wait_for_ball=False):
        self.tracker = Tracker(wrist_pose(), estimator)
        self.wrist = WristController(tilt, gains, lean, lean_error)
        self.actor, self.mode, self.fast = actor, mode, fast
        self.limits = FAST_LIMITS if fast else LIMITS        # only the two wrist joints get more room
        self.offset_limits = np.array([LIMITS.offset_rad] * 3 + [self.limits.offset_rad] * 2)
        self.wait_for_ball = wait_for_ball
        self.holding, self.back, self.holds = None, 0, 0     # why it waits, good images since, number of waits
        self.start_learned()
        self.previous = self.previous_time = self.speed = self.last_angles = None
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

    def start_learned(self):
        self.learned = None
        if self.actor is not None:
            self.learned = LearnedController(self.actor, self.mode, self.wrist, FAST_SCALE if self.fast else SCALE)

    def stop(self, reason):
        self.stopped = self.stopped or reason

    def late_allowed(self, frame_time=None):
        """One late frame per LATE_SPACING_S, only while balancing."""
        if not self.active:
            return False
        reference = self.tracker.last_time if frame_time is None else frame_time
        return self.last_late is None or (reference is not None and reference - self.last_late >= LATE_SPACING_S)

    def gap_limit(self):
        if not self.active:
            return IDLE_GAP_S
        return LATE_FRAME_S if self.late_allowed() else LIMITS.max_age_s

    def hold_at(self, offsets):
        """Start from the goal the servos already hold, never from a sagging measurement."""
        offsets = five(offsets, "hold goal")
        if self.previous_time is not None:
            raise Stop("Set the hold goal before the first sample")
        if np.any(np.abs(offsets) > LIMITS.target_offset_rad):          # wide limits never widen the start
            raise Stop("Hold goal outside the target envelope")
        self.hold = offsets

    def commit(self, command):
        """Accumulate a command only after every motor acknowledged its goal."""
        if not self.active or self.stopped:
            raise Stop(self.stopped or "No active session")
        increment = five(command, "committed command") * ACTION_SCALE
        self.target += increment
        self.rate = increment / PERIOD

    def update(self, frame, frame_time, angles, encoder_time, clock, record, *, armed=True):
        """One control period. Returns five goal changes, or None while there is nothing to send."""
        if self.stopped:
            raise Stop(self.stopped)
        try:
            check_time(clock(), frame_time, encoder_time)
            self.check_interval(frame_time, record)
            self.measure(angles, encoder_time, record)
            if frame is None:
                raise Stop("Camera read failed")
            row = self.observe(frame, frame_time, record)
            command = self.decide(row, record, armed)
            check_time(clock(), frame_time, encoder_time)
            return command
        except Exception as error:
            self.stop(str(error) or type(error).__name__)
            raise

    def check_interval(self, frame_time, record):
        self.late = False
        if self.tracker.last_time is None:
            return
        interval = frame_time - self.tracker.last_time
        if LIMITS.max_age_s < interval <= LATE_FRAME_S and self.late_allowed(frame_time):
            self.late = True
            self.last_late = frame_time
            self.late_frames += 1
            record["late_frame_ms"] = 1000 * interval
        elif not PERIOD / 2 <= interval <= self.gap_limit() or (self.active and interval > LIMITS.max_age_s):
            if self.active and interval <= LATE_FRAME_S:
                raise Stop(f"Repeated late camera frame: {interval * 1000:.1f} ms "
                           f"within {LATE_SPACING_S:.0f} s of the last")
            raise Stop(f"Camera timestamp discontinuity: {interval * 1000:.1f} ms")

    def measure(self, angles, timestamp, record):
        angles = five(angles, "encoder sample")
        record["offset_rad"] = angles.tolist()
        if np.any(np.abs(angles) > self.offset_limits):
            raise Stop("Measured position outside the joint envelope")
        if self.previous_time is None:
            if self.hold is None:
                raise Stop("Balancing needs the held goal first")
            self.target = self.hold.copy()
        else:
            elapsed = timestamp - self.previous_time
            if not PERIOD / 2 <= elapsed <= (LATE_FRAME_S if self.late else self.gap_limit()):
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

    def observe(self, frame, frame_time, record):
        while self.coast_times and frame_time - self.coast_times[0] > 1.0:
            self.coast_times.popleft()
        coast = self.active and self.coasting < MAX_COAST and len(self.coast_times) < COAST_PER_S
        _, row = self.tracker.observe(frame, frame_time, max_dt=LATE_FRAME_S if self.late else MAX_DT, coast=coast)
        if row["status"] == "coasting":
            self.coasting += 1
            self.coasted_frames += 1
            self.coast_times.append(frame_time)
            record["coast_reason"] = row["rejection"]
        else:
            self.coasting = 0
        record["ball"] = row
        return row

    def decide(self, row, record, armed):
        if not armed:
            if self.active:
                raise Stop("Operator authorization withdrawn")
            self.streak = 0
            record["state"] = "place ball"
            return None
        if self.active and self.hold_without_ball(row, record):
            record["state"] = "holding"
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
            return None
        self.active = True
        command = self.propose(row, record)
        record["state"] = "preview"
        return command

    def check_ball(self, row):
        if row["status"] == "coasting" and self.active and self.wrist.filter.state is not None:
            position = self.wrist.filter.predict(self.target)[0]
            if np.hypot(*position) * 1000 >= LIMITS.ball_distance_mm:
                raise Stop("Ball lost: predicted outside the paddle while not detected")
            return
        if not np.isfinite([row[key] for key in ("x_mm", "y_mm", "vx_m_s", "vy_m_s")]).all():
            raise Stop("Nonfinite ball estimate")
        if np.hypot(row["x_mm"], row["y_mm"]) >= LIMITS.ball_distance_mm:
            raise Stop("Ball at the edge of the paddle")
        if np.hypot(row["vx_m_s"], row["vy_m_s"]) > LIMITS.ball_speed_m_s:
            raise Stop("Implausible ball speed")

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

    def propose(self, row, record):
        """The controller's wish, cut down to what the limits allow."""
        # A learned policy also runs the motion filter, for the log and the lost-ball check.
        controller = self.wrist if self.learned is None else self.learned
        if self.late and self.last_angles is not None:      # the period without an image still passed
            controller.act(None, self.last_angles, self.target, False)
        self.last_angles = self.previous.copy()
        ball = None if row["status"] == "coasting" else np.array([row["x_mm"], row["y_mm"]]) / 1000
        raw = five(controller.act(ball, self.previous, self.target, True), "controller output")
        if self.wrist.filter.state is not None:
            position, speed, lean = self.wrist.filter.predict(self.target)
            record["filter"] = dict(xy_mm=(1000 * position).tolist(), speed_m_s=speed.tolist(),
                                    lean_deg=np.degrees(np.arcsin(np.clip(lean / (0.6 * 9.81), -1, 1))).tolist())
        record["raw_action"] = raw.tolist()
        target, rate, command = bounded_step(raw, self.target, self.rate, self.limits)
        if np.any(np.abs(target - self.previous) > self.limits.following_error_rad):
            raise Stop("Proposed target too far from measured joints")
        record.update(proposed_offset_rad=target.tolist(), proposed_speed_rad_s=rate.tolist(),
                      bounded_action=command.tolist(), limited=not np.allclose(raw, command),
                      proposed_offset_ticks=np.rint(target / TICK_RAD).astype(int).tolist())
        return command
