"""Audit the retaped resting-ball comparison without changing the fit or detector."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vision.calibrate_paddle import Session
from vision.extrinsics import BALL_Z, FACE, RADIUS, SIZE, detect_ball, silhouette_cone
from vision.tracking import PROFILE, SESSION, retaped_pose


def diameter(pixels):
    return float(np.mean(cv2.fitEllipse(pixels.astype(np.float32))[1]))


def projected_diameter(pose, xy_mm):
    """Project the tangent circle of a nominal sphere, independently of MuJoCo."""
    direction = np.r_[xy_mm / 1000, BALL_Z] - pose.center
    distance = np.linalg.norm(direction)
    direction /= distance
    side = np.cross(direction, [0, 0, 1])
    side /= np.linalg.norm(side)
    theta = np.deg2rad(np.arange(360))[:, None]
    rim = np.cos(theta) * side + np.sin(theta) * np.cross(direction, side)
    angle = np.arcsin(RADIUS / distance)
    rays = np.cos(angle) * direction + np.sin(angle) * rim
    return diameter(pose.project(pose.center + rays))


def gradient_outline(frame, contour):
    """Sensitivity check only: strongest local colour change along each ellipse radius."""
    center, axes, angle = cv2.fitEllipse(contour)
    theta = np.deg2rad(np.arange(360))
    ellipse = np.column_stack((np.cos(theta), np.sin(theta))) * axes / 2
    vectors = ellipse @ cv2.getRotationMatrix2D((0, 0), -angle, 1)[:, :2].T
    directions = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    offsets = np.arange(-10, 11)
    samples = center + vectors[:, None, :] + offsets[None, :, None] * directions[:, None, :]
    colors = cv2.remap(frame, samples.astype(np.float32), None, cv2.INTER_LINEAR).astype(float)
    gradient = np.linalg.norm(colors[:, 2:] - colors[:, :-2], axis=2)
    shift = offsets[1:-1][gradient.argmax(axis=1)]
    return center + vectors + shift[:, None] * directions


def infer(pose, axis, sine):
    position = pose.ball_xy(axis)
    distance = np.linalg.norm(np.r_[position, BALL_Z] - pose.center)
    return position * 1000, 2000 * distance * sine


def inspect_pair(frame, pair, pose, seats):
    ball = detect_ball(frame, pose)
    if (ball is None or not pair.get("rendered_detected")
            or not np.allclose(ball.xy_mm, pair["estimated_mm"], atol=0.001)
            or not np.isclose(diameter(ball.contour), pair["observed_px"], atol=0.001)):
        raise ValueError(f"Missing match or inconsistent raw input: {pair['frame']}")
    expected = projected_diameter(pose, ball.xy_mm)
    axis, angles = silhouette_cone(ball.contour.reshape(-1, 2).astype(float))
    sine = np.sin(angles.mean())
    edge = gradient_outline(frame, ball.contour)
    edge_axis, edge_angles = silhouette_cone(edge)
    edge_xy, edge_mm = infer(pose, edge_axis, np.sin(edge_angles.mean()))
    downward = -(axis @ pose.rotation)[2]
    height = pose.center[2] - FACE
    radius = height * sine / (downward + sine)
    shift = (RADIUS - radius) / downward * (axis @ pose.rotation)[:2]
    return dict(frame=pair["frame"], apparent_mm=ball.inferred_diameter_mm,
                rendered_vs_real_pct=100 * (pair["rendered_px"] / pair["observed_px"] - 1),
                rendered_vs_analytic_pct=100 * (pair["rendered_px"] / expected - 1),
                analytic_vs_real_pct=100 * (expected / pair["observed_px"] - 1),
                per_seat_mm=[infer(seat.pose, axis, sine)[1] for seat in seats],
                edge_delta_px=diameter(edge) - pair["observed_px"], edge_apparent_mm=edge_mm,
                edge_delta_xy_mm=(edge_xy - ball.xy_mm).tolist(),
                analytic_vs_edge_pct=100 * (projected_diameter(pose, edge_xy) / diameter(edge) - 1),
                conditional_resting_diameter_mm=2000 * radius, conditional_shift_mm=(1000 * shift).tolist(),
                extra_height_if_40mm=1000 * (RADIUS * (1 + downward / sine) - height))


def audit(comparison, frames, session):
    report = json.loads(comparison.read_text())
    pose = retaped_pose()
    if report["session"] != SESSION or report["profile"] != PROFILE.name or not report["balls"]:
        raise ValueError("Expected matched balls from the retaped comparison")
    saved = Session.load(session)
    if (saved.collecting_target or not np.allclose(saved.pose.rotation, pose.rotation)
            or not np.allclose(saved.pose.translation, pose.translation)):
        raise ValueError("Target frames do not reproduce the retaped profile")
    rows = []
    for pair in report["balls"]:
        path = frames / pair["frame"]
        frame = cv2.imread(str(path))
        if frame is None or frame.shape[1::-1] != SIZE:
            raise ValueError(f"Expected a native raw frame: {path}")
        rows.append(inspect_pair(frame, pair, pose, saved.seats))
    medians = {key: np.median([row[key] for row in rows], axis=0).tolist() for key in rows[0] if key != "frame"}
    return dict(session=SESSION, pairs=len(rows), medians=medians, frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=Path("outputs/wrist-ball-check-retaped/comparison.json"))
    parser.add_argument("--frames", type=Path, default=Path("outputs/wrist-balls-retaped"))
    parser.add_argument("--session", type=Path, default=Path("outputs/extrinsics") / SESSION)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.comparison, args.frames, args.session), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, cv2.error) as error:
        parser.exit(1, f"Size comparison: {error}\n")


if __name__ == "__main__":
    main()
