"""Camera delay from a small wrist motion, without a ball.

The camera moves with the paddle, so a wrist wiggle shifts the background in the image.
Comparing that shift with the encoders gives the age of an image when the controller
gets it. Runs inside a powered session after the sag check: support removed, ball off.
"""
import json

import cv2
import numpy as np

from hardware.calibration import ARM_JOINTS
from hardware.check_arm import MIN_MARGIN, read
from hardware.control import IDLE_GAP_S, LIMITS, PERIOD, TICK_RAD, Stop
from vision.extrinsics import FACE, SIZE
from vision.tracking import wrist_pose

JOINTS = ("wrist_flex", "wrist_roll")
AMPLITUDE = 16                # ticks, 1.4 degrees; the same as the December 24 step tests
FREQUENCY = 1.0
SECONDS = 5.0
MAX_GAP = 30                  # moving joint: ticks beyond its resting distance from the goal
MAX_DRIFT = 8                 # other joints
MIN_POINTS = 25
MAX_DELAY_S = 0.3
# Which way the background moves for a positive joint angle: down is positive (px/rad), clockwise
# is positive (rad/rad). From the calibrated camera pose; the opposite sign means a wrong direction check.
DIRECTIONS = dict(wrist_flex=-1, wrist_roll=1)


def background_mask():
    """Everything except the paddle, the jaws and the handle, which move with the camera."""
    angles = np.linspace(0, 2 * np.pi, 72)
    rim = np.column_stack((np.cos(angles), np.sin(angles))) * 0.073 * 1.15
    pose = wrist_pose()
    points = np.vstack([pose.project(np.column_stack((rim, np.full(len(rim), height))))
                        for height in (-4 * FACE, 2 * FACE)])
    mask = np.full(SIZE[::-1], 255, np.uint8)
    hull = cv2.convexHull(points.astype(np.float32)).astype(int)
    cv2.fillConvexPoly(mask, hull, 0)
    bottom = hull[:, 0, 1].max() - 60
    cv2.fillConvexPoly(mask, np.array([[620, bottom], [1300, bottom], [1700, SIZE[1]], [380, SIZE[1]]]), 0)
    return cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)


class BackgroundMotion:
    """Shift (px) and rotation (rad) of the background against the first frame."""

    def __init__(self):
        self.mask = background_mask()
        self.first = self.points = self.last = None

    def measure(self, frame):
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.first is None:
            lit = cv2.erode((gray > 3).astype(np.uint8), np.ones((15, 15), np.uint8))     # no black image borders
            points = cv2.goodFeaturesToTrack(gray, 200, 0.01, 12, mask=self.mask * lit)
            if points is None or len(points) < MIN_POINTS:
                raise Stop("Too little background detail for the camera; put a book or printed page behind the paddle")
            self.first, self.points, self.last = gray, points, points.copy()
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.first, gray, self.points, self.last.copy(), winSize=(21, 21),
                                                    maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        good = status.ravel() == 1
        if good.sum() < MIN_POINTS:
            raise Stop("Lost sight of the background during the wiggle")
        center = np.array([[SIZE[0] / 4, SIZE[1] / 4]], np.float32)
        fit, inliers = cv2.estimateAffinePartial2D(self.points[good] - center, moved[good] - center,
                                                   method=cv2.RANSAC, ransacReprojThreshold=1.0)
        if fit is None or inliers.sum() < MIN_POINTS // 2:
            raise Stop("Background motion is inconsistent; keep people and cables still")
        self.last[good] = moved[good]
        return np.array([2 * fit[0, 2], 2 * fit[1, 2], np.arctan2(fit[1, 0], fit[0, 0])])


def fit_delay(image_times, image, encoder_times, angles):
    """Least-squares image(t) = a * angle(t - delay) + b + c t. Returns seconds, correlation and scale."""
    def residual(delay):
        design = np.column_stack((np.interp(image_times - delay, encoder_times, angles),
                                  np.ones(len(image)), image_times - image_times[0]))
        solution, *_ = np.linalg.lstsq(design, image, rcond=None)
        return np.sum((image - design @ solution) ** 2), solution[0]

    grid = np.arange(-0.05, MAX_DELAY_S, 0.002)
    errors = np.array([residual(delay)[0] for delay in grid])
    best = int(np.clip(errors.argmin(), 1, len(grid) - 2))
    left, middle, right = errors[best - 1:best + 2]
    curve = left - 2 * middle + right
    delay = grid[best] + (0.002 * 0.5 * (left - right) / curve if curve > 0 else 0)
    detrended = image - np.polyval(np.polyfit(image_times, image, 1), image_times)
    return float(delay), float(np.sqrt(max(0.0, 1 - errors[best] / np.sum(detrended**2)))), float(residual(delay)[1])


def analyse(image_times, images, encoder_times, angles, joint):
    """The best-moving image component of one wiggle, with a spread from its two halves."""
    keep = image_times >= image_times[0] + 0.3
    image_times, images = image_times[keep], images[keep]
    component = 1 if joint == "wrist_flex" else 2
    values = images[:, component]
    delay, correlation, scale = fit_delay(image_times, values, encoder_times, angles)
    middle = image_times[len(image_times) // 2]
    halves = [fit_delay(image_times[part], values[part], encoder_times, angles)[0]
              for part in (image_times < middle, image_times >= middle)]
    return dict(delay_ms=1000 * delay, halves_ms=[1000 * value for value in halves], correlation=correlation,
                scale=scale, frames=len(values))


def wiggle_test(follower, camera, goal, clock, log, substeps, first_frame_s):
    """Returns the unchanged goal and a summary per joint."""
    motion = BackgroundMotion()
    summary = {}
    frame_wait = first_frame_s
    for joint in JOINTS:
        result, frame_wait = wiggle(follower, camera, goal, clock, log, substeps, joint, motion, frame_wait)
        summary[joint] = result
    good = [item for item in summary.values() if item["correlation"] > 0.95]
    if good:
        delay = float(np.mean([item["delay_ms"] for item in good]))
        summary.update(delay_ms=delay, delay_periods=round(delay / 1000 / PERIOD, 2))
    else:
        summary.update(delay_ms=None, problem="Background motion did not match the encoders; check the view and repeat")
    reversed_joints = [joint for joint in JOINTS if summary[joint]["correlation"] > 0.95
                       and np.sign(summary[joint]["scale"]) != DIRECTIONS[joint]]
    if reversed_joints:
        summary["problem"] = f"DO NOT BALANCE: {', '.join(reversed_joints)} moves opposite to its direction check"
    return goal, summary


def wiggle(follower, camera, goal, clock, log, substeps, joint, motion, frame_wait):
    from hardware.deploy import glide

    evidence, index = follower.evidence, ARM_JOINTS.index(joint)
    motor_id, base, limits = index + 1, goal[joint], evidence.arm[joint]
    if not limits.range_min + MIN_MARGIN <= base - AMPLITUDE < base + AMPLITUDE <= limits.range_max - MIN_MARGIN:
        raise Stop(f"{joint}: wiggle would leave the range margin")
    rest, _ = follower.sample(1)
    resting = rest[joint] - base
    current, started = base, None
    image_times, images, encoder_times, angles, gaps = [], [], [], [], []

    def sample():
        now = clock.now()
        ticks, offsets = follower.sample(1)
        if abs(ticks[joint] - current - resting) > MAX_GAP:
            raise Stop(f"{joint}: not following the wiggle")
        for other in ARM_JOINTS:
            if other != joint and abs(ticks[other] - rest[other]) > MAX_DRIFT:
                raise Stop(f"{other}: moved during the {joint} wiggle")
        if np.any(np.abs(offsets) > LIMITS.offset_rad):
            raise Stop("Outside the joint envelope during the wiggle")
        encoder_times.append((now + clock.now()) / 2)
        angles.append(offsets[index])
        gaps.append(abs(ticks[joint] - current - resting))
        return ticks

    while True:
        frame, captured, _ = camera.get(frame_wait)
        frame_wait = IDLE_GAP_S
        started = captured if started is None else started
        elapsed = captured - started
        ticks = sample()
        shift = motion.measure(frame)
        image_times.append(captured)
        images.append(shift)
        log.write(json.dumps(dict(state="Wiggle", joint=joint, frame_s=captured, encoder_s=encoder_times[-1], ticks=ticks,
                                  goal_ticks={**goal, joint: current}, background=shift.tolist())) + "\n")
        if elapsed >= SECONDS + 0.4:
            break
        phase = min(elapsed + PERIOD, SECONDS)
        target = base + round(AMPLITUDE * np.sin(np.pi * phase / SECONDS) ** 2 * np.sin(2 * np.pi * FREQUENCY * phase))
        now = clock.now()
        for step, part in enumerate(glide({joint: current}, {joint: target}, substeps)):
            due = now + 0.8 * step * (PERIOD - (now - captured)) / substeps     # done before the next image is due
            clock.sleep(max(0.0, due - clock.now()))
            if part[joint] != current:
                follower.write(motor_id, "goal_position", part[joint])
                current = part[joint]
            if step:
                sample()
    if current != base:
        follower.write(motor_id, "goal_position", base)
    if read(follower.bus, motor_id, "torque_enable", retries=0) != 1:
        raise Stop(f"{joint}: torque changed during the wiggle")
    result = analyse(np.array(image_times), np.array(images), np.array(encoder_times), np.array(angles), joint)
    moves = np.sign([step for step in np.diff(np.rint(np.array(angles) / TICK_RAD)) if step])
    result.update(largest_gap_ticks=int(max(gaps)), reversals=int((np.diff(moves) != 0).sum()),
                  expected_reversals=round(2 * FREQUENCY * SECONDS))
    return result, IDLE_GAP_S
