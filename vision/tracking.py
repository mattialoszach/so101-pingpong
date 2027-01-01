"""Ball position and speed in the blade frame, from one image to the next."""
import json

import numpy as np

from sim.model import CONTROL_HZ as HZ, MOUNT
from vision.extrinsics import BALL_Z, FACE, LENS, RADIUS, SIZE, Pose, inspect_ball


MAX_DT = 1.5 / HZ


def wrist_pose():
    profile = json.loads(MOUNT.read_text())
    camera = profile["wrist_camera"]
    measured = profile["measurements"]
    if (camera["lens"] != LENS.name
            or camera["status"] not in ("candidate", "validated")
            or measured["blade_thickness_mm"] != 2000 * FACE
            or measured["ball_diameter_mm"] != 2000 * RADIUS):
        raise ValueError("Expected the selected mount profile, selected lens and resting plane")
    pose = Pose(np.array(camera["R"]), np.array(camera["t_m"]), camera["rms_px"], None)
    if (not np.allclose(pose.rotation.T @ pose.rotation, np.eye(3))
            or not np.isclose(np.linalg.det(pose.rotation), 1)
            or not np.isfinite(pose.center).all() or pose.center[2] <= BALL_Z or pose.center[1] >= 0):
        raise ValueError("Invalid wrist transform")
    return pose


class Tracker:
    """Speed is a smoothed difference of positions; a late image does not distort it."""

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
        """`coast`: a missed detection keeps the track and reports a prediction."""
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
