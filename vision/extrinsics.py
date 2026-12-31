"""PADDLE-1 pose and independent resting-ball checks in blade coordinates (metres)."""
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from vision.paddle_target import CENTERS_MM, DICTIONARY, corners_mm


LENS = Path(__file__).resolve().parents[1] / "configs/vision/innomaker-1920x1080.json"
INTRINSICS = json.loads(LENS.read_text())
SIZE = tuple(INTRINSICS["size"])
MATRIX = np.array(INTRINSICS["matrix"])
DISTORTION = np.array(INTRINSICS["distortion"])
FACE = 0.00475
RADIUS = 0.020
BALL_Z = FACE + RADIUS
SEATS = 3
THIN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
GOALS_MM = np.array([3., 5.])
AXES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])


@dataclass
class Pose:
    rotation: np.ndarray
    translation: np.ndarray
    rms: float
    worst: float

    @property
    def center(self):
        return -self.rotation.T @ self.translation

    def project(self, points):
        pixels, _ = cv2.projectPoints(np.asarray(points, float), cv2.Rodrigues(self.rotation)[0],
                                      self.translation, MATRIX, DISTORTION)
        return pixels.reshape(-1, 2)

    def ball_xy(self, rays):
        directions = rays @ self.rotation
        if np.any(directions[..., 2] >= -1e-4):
            raise ValueError("Ball ray misses the resting plane")
        depth = (BALL_Z - self.center[2]) / directions[..., 2:3]
        return self.center[:2] + depth * directions[..., :2]

    def record(self):
        return dict(R=self.rotation.tolist(), t_m=self.translation.tolist(),
                    camera_center_blade_m=self.center.tolist(), rms_px=self.rms, max_px=self.worst)


@dataclass
class Seat:
    ids: list
    points: np.ndarray
    pixels: np.ndarray
    pose: Pose

    @property
    def issue(self):
        if self.pose.rms > 1.5 or self.pose.worst > 3:
            return f"Fit error: RMS {self.pose.rms:.2f} / 1.50, max {self.pose.worst:.2f} / 3.00 px"
        return ""


def solve(points, pixels, height):
    plane = points.copy()
    plane[:, 2] = 0
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        plane, pixels, MATRIX, DISTORTION, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    for vector, offset in zip(rotations, translations):
        vector, offset = cv2.solvePnPRefineLM(plane, pixels, MATRIX, DISTORTION, vector, offset)
        rotation = cv2.Rodrigues(vector)[0]
        translation = offset.ravel() - height * rotation[:, 2]
        pose = Pose(rotation, translation, 0, 0)
        if not np.isfinite(pose.center).all():
            continue
        if np.min(points @ rotation[2] + translation[2]) <= 0:
            continue
        errors = np.linalg.norm(pose.project(points) - pixels, axis=1)
        pose.rms = float(np.sqrt(np.mean(errors**2)))
        pose.worst = float(errors.max())
        if np.isfinite(pose.rms):
            candidates.append(pose)
    if not candidates:
        raise ValueError("No finite pose with all markers in front of the lens")
    best = min(candidates, key=lambda pose: pose.rms)
    if best.center[2] <= max(BALL_Z, height) or best.center[1] >= -0.073:
        raise ValueError("Check black face, tip direction and camera side")
    return best


def detect_target(frame, thickness_mm):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = np.array([0.75, 2.5])
    stretched = cv2.resize(gray, None, fx=scale[0], fy=scale[1], interpolation=cv2.INTER_LINEAR)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY, parameters).detectMarkers(stretched)
    found = {}
    if ids is not None:
        for marker, quad in zip(ids.ravel().tolist(), corners):
            if marker not in CENTERS_MM:
                continue
            if marker in found:
                raise ValueError("Duplicate marker ID")
            found[marker] = (quad[0] + 0.5) / scale - 0.5
    if not found:
        return None
    ids = sorted(found)
    span = np.ptp([CENTERS_MM[marker] for marker in ids], axis=0)
    if len(ids) < 5 or span[0] < 66 or span[1] < 70:
        raise ValueError(f"{len(ids)}/8 IDs - show both sides and both ends")
    height = FACE + thickness_mm / 1000
    planar = np.vstack([corners_mm(marker) for marker in ids]) / 1000
    points = np.column_stack((planar, np.full(len(planar), height)))
    initial = np.vstack([found[marker] for marker in ids]).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.001)
    pixels = cv2.cornerSubPix(gray, initial, (5, 3), (-1, -1), criteria).astype(float)
    return Seat(ids, points, pixels, solve(points, pixels, height))


def combine(seats):
    points = np.vstack([seat.points for seat in seats])
    pixels = np.vstack([seat.pixels for seat in seats])
    pose = solve(points, pixels, points[0, 2])
    probes = np.column_stack((AXES * 0.050, np.full(len(AXES), BALL_Z)))
    rays = probes @ pose.rotation.T + pose.translation
    positions = [seat.pose.ball_xy(rays) for seat in seats]
    spread = np.ptp(positions, axis=0).max(axis=0) * 1000
    if np.any(spread > [2, 3]):
        raise ValueError(f"Reseat spread X {spread[0]:.1f} Y {spread[1]:.1f} mm - realign")
    centers = [seat.pose.center for seat in seats]
    baseline = max(np.linalg.norm(first - second) for first, second in combinations(centers, 2))
    return pose, dict(max_xy_spread_mm=spread.tolist(), max_center_shift_mm=float(baseline * 1000))


@dataclass
class Ball:
    contour: np.ndarray
    xy_mm: np.ndarray
    inferred_diameter_mm: float
    axis: np.ndarray
    sine: float


def silhouette_cone(pixels):
    normalized = cv2.undistortPoints(pixels, MATRIX, DISTORTION).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(len(normalized))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(np.cov(rays.T))
    axis = vectors[:, 0] * np.sign(vectors[2, 0])
    angles = np.arccos(np.clip(np.sum(rays * axis, axis=1), -1, 1))
    return axis, angles


def detect_ball(frame, pose):
    ball, _ = inspect_ball(frame, pose)
    return ball


def inspect_ball(frame, pose):
    """Return the accepted ball or the largest candidate's first failed check."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (3, 45, 70), (33, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # The rubber's thin orange sponge edge has the ball's color and joins it near the handle.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, THIN)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    balls = []
    rejected = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 5000:
            continue
        left, top, width, height = cv2.boundingRect(contour)
        if min(left, top, SIZE[0] - left - width, SIZE[1] - top - height) < 2:
            rejected.append((area, "clipped"))
            continue
        patch = hsv[top:top + height, left:left + width]
        orange = cv2.inRange(patch, (3, 60, 70), (33, 255, 255))
        inside = np.zeros_like(orange)
        cv2.drawContours(inside, [contour], -1, 255, cv2.FILLED, offset=(-left, -top))
        orange = cv2.bitwise_and(orange, inside)
        if cv2.countNonZero(orange) < 0.2 * area:
            rejected.append((area, "weak_color"))
            continue
        pixels = contour.reshape(-1, 2).astype(float)
        axis, angles = silhouette_cone(pixels)
        if np.std(angles) > 0.04 * np.mean(angles):
            rejected.append((area, "shape"))
            continue
        try:
            position = pose.ball_xy(axis)
        except ValueError:
            rejected.append((area, "plane"))
            continue
        distance = np.linalg.norm(np.r_[position, BALL_Z] - pose.center)
        sine = float(np.sin(angles.mean()))
        radius = distance * sine
        if not abs(radius - RADIUS) < 0.003:
            rejected.append((area, "diameter"))
        elif not np.linalg.norm(position) < 0.075:
            rejected.append((area, "outside"))
        else:
            balls.append(Ball(contour, position * 1000, 2000 * radius, axis, sine))
    if len(balls) > 1:
        raise ValueError("Multiple balls - remove distractors")
    if balls:
        return balls[0], None
    return None, max(rejected, default=(0, "no_candidate"))[1]


def validation(balls, targets):
    measured = np.array([ball.xy_mm for ball in balls])
    errors = measured - targets
    worst = np.abs(errors).max(axis=0)
    return dict(expected_mm=targets.tolist(), measured_mm=measured.tolist(),
                bias_mm=errors.mean(axis=0).tolist(), std_mm=errors.std(axis=0).tolist(),
                worst_abs_mm=worst.tolist(), goals_mm=GOALS_MM.tolist(), passed=bool(np.all(worst < GOALS_MM)))
