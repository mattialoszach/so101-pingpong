"""Read-only resting-ball estimates in the retaped blade frame."""
from collections import Counter
import json

import numpy as np

from vision.extrinsics import BALL_Z, FACE, LENS, RADIUS, SIZE, Pose, inspect_ball


PROFILE = LENS.parents[1] / "wrist-retaped.json"
SESSION = "20261223-140228"
HZ = 30
MAX_DT = 1.5 / HZ


def retaped_pose():
    profile = json.loads(PROFILE.read_text())
    camera = profile["wrist_camera"]
    measured = profile["measurements"]
    if (camera["session"] != SESSION or camera["lens"] != LENS.name
            or camera["status"] not in ("candidate", "validated")
            or measured["blade_thickness_mm"] != 2000 * FACE
            or measured["ball_diameter_mm"] != 2000 * RADIUS):
        raise ValueError("Expected the retaped wrist profile, selected lens and resting plane")
    pose = Pose(np.array(camera["R"]), np.array(camera["t_m"]), camera["rms_px"], None)
    if (not np.allclose(pose.rotation.T @ pose.rotation, np.eye(3))
            or not np.isclose(np.linalg.det(pose.rotation), 1)
            or not np.isfinite(pose.center).all() or pose.center[2] <= BALL_Z or pose.center[1] >= 0):
        raise ValueError("Invalid retaped wrist transform")
    return pose


class Tracker:
    """Match FdVel at 30 Hz; use elapsed seconds and the same EMA half-life off cadence."""

    def __init__(self, pose, model=None):
        self.pose = pose
        self.estimator = None
        if model is not None:
            from vision.estimator import Estimator
            self.estimator = Estimator(model)
        self.last_time = None
        self.previous_m = None
        self.velocity = np.zeros(2)

    def observe(self, frame, timestamp, *, max_dt=MAX_DT, coast=False):
        """`coast` (powered control only): a missed detection keeps the track and reports a prediction."""
        if not np.isfinite(timestamp):
            raise ValueError("Expected a finite monotonic timestamp")
        elapsed = None if self.last_time is None else timestamp - self.last_time
        self.last_time = timestamp
        ball = None
        rejection = None
        status = "read_failed"
        if frame is not None:
            if frame.shape[1::-1] != SIZE:
                raise ValueError(f"Expected native {SIZE[0]} x {SIZE[1]} frames, not a crop or resize")
            try:
                ball, rejection = inspect_ball(frame, self.pose)
                status = "missing" if ball is None else "acquired"
            except ValueError:
                status = "ambiguous"
        if self.estimator is not None:
            if self.previous_m is None or not 0 < elapsed <= max_dt:
                self.estimator.reset()
            if ball is not None:
                position = self.estimator.position(ball)
                if not np.isfinite(position).all() or np.linalg.norm(position) >= 0.075:
                    ball, status, rejection = None, "missing", "estimator_range"
                else:
                    ball.xy_mm = position * 1000
            if ball is None and not (coast and self.previous_m is not None):
                self.estimator.reset()
        row = dict(timestamp_s=timestamp, dt_s=elapsed, status=status, rejection=rejection, x_mm=None, y_mm=None,
                   vx_m_s=None, vy_m_s=None, diameter_mm=None)
        if ball is None and coast and self.previous_m is not None and 0 < elapsed <= max_dt:
            self.previous_m = self.previous_m + self.velocity * elapsed      # constant-velocity prediction
            row.update(status="coasting", x_mm=1000 * self.previous_m[0], y_mm=1000 * self.previous_m[1],
                       vx_m_s=self.velocity[0], vy_m_s=self.velocity[1])
        elif ball is None:
            self.previous_m = None
            self.velocity.fill(0)
        else:
            position = ball.xy_mm / 1000
            if self.previous_m is not None and 0 < elapsed <= max_dt:
                difference = (position - self.previous_m) / elapsed
                self.velocity += (1 - 0.5 ** (HZ * elapsed)) * (difference - self.velocity)
                row["status"] = "tracking"
            else:
                if self.previous_m is not None:
                    row["status"] = "gap" if elapsed > max_dt else "clock_reset"
                self.velocity.fill(0)
            self.previous_m = position
            row.update(x_mm=ball.xy_mm[0], y_mm=ball.xy_mm[1], diameter_mm=ball.inferred_diameter_mm,
                       vx_m_s=self.velocity[0], vy_m_s=self.velocity[1])
        return ball, row


def summarize(rows, trial):
    detected = [row for row in rows if row["x_mm"] is not None]
    tracked = [row for row in rows if row["status"] == "tracking"]
    intervals = [row["dt_s"] for row in rows if row["dt_s"] is not None]
    longest = streak = 0
    for row in rows:
        streak = streak + 1 if row["x_mm"] is None else 0
        longest = max(longest, streak)
    counts = Counter(row["status"] for row in rows)
    rejections = Counter(row["rejection"] for row in rows if row.get("rejection"))
    result = dict(frames=len(rows), detections=len(detected), velocity_samples=len(tracked), statuses=dict(counts),
                  rejections=dict(rejections),
                  gaps=sum(delta > MAX_DT for delta in intervals),
                  nonpositive_intervals=sum(delta <= 0 for delta in intervals))
    if trial == "empty":
        received = len(rows) - counts["read_failed"]
        result["false_positive_pct"] = 100 * len(detected) / received if received else None
    else:
        missed = len(rows) - len(detected)
        result.update(missed=missed, longest_miss_frames=longest,
                      dropout_pct=100 * missed / len(rows) if rows else None)
    if intervals and min(intervals) > 0:
        result.update(fps=1 / np.mean(intervals),
                      interval_ms_p50_p95=np.percentile(np.array(intervals) * 1000, [50, 95]).tolist())
    for label, gap in (("regular", False), ("gap", True)):
        timings = [[row["read_ms"], row["between_reads_ms"]] for row in rows
                   if row.get("between_reads_ms") is not None and (row["dt_s"] > MAX_DT) == gap]
        if timings:
            read, between = np.median(timings, axis=0)
            result[label + "_median_ms"] = dict(read=read, between_reads=between)
    if rows:
        result["processing_ms_p50_p95"] = np.percentile([row["processing_ms"] for row in rows], [50, 95]).tolist()
    if detected:
        positions = np.array([[row["x_mm"], row["y_mm"]] for row in detected])
        result.update(mean_xy_mm=positions.mean(axis=0).tolist(), std_xy_mm=positions.std(axis=0).tolist(),
                      median_diameter_mm=np.median([row["diameter_mm"] for row in detected]))
    if tracked:
        velocities = np.array([[row["vx_m_s"], row["vy_m_s"]] for row in tracked])
        result.update(rms_velocity_m_s=np.sqrt(np.mean(velocities**2, axis=0)).tolist(),
                      speed_p95_m_s=np.percentile(np.linalg.norm(velocities, axis=1), 95))
    return result
