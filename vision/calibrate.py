"""Guided camera-only calibration using the 9 x 6 PRINT-1 ChArUco board."""
import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from vision.calibration import GOAL, GRID, Session, Target, coverage


TITLE = "SO-101  |  Wrist camera calibration"
INK = (36, 28, 21)
MUTED = (189, 176, 157)
WHITE = (247, 247, 245)
MINT = (182, 228, 87)
AMBER = (110, 195, 255)
HOLD = 0.45


class SteadyShot:
    def __init__(self):
        self.anchor = None
        self.started = 0

    def check(self, view, session, now):
        width = session.size[0]
        issue = view.issue
        if not issue and any(view.distance(saved) < width * 0.022 for saved in session.views):
            issue = "Similar view: move or tilt"
        if issue:
            self.anchor = None
            return issue, 0
        if self.anchor is None or view.distance(self.anchor) > width * 0.004:
            self.anchor, self.started = view, now
        progress = min(1, (now - self.started) / HOLD)
        return ("Ready to capture" if progress == 1 else "Hold still"), progress


def guidance(grid, count):
    if count < 3:
        return "Start centered. Vary distance."
    if count < 8:
        return "Tilt left, then right (20-40 deg)."
    if count < 13:
        return "Tilt up, then down (20-40 deg)."
    for row, vertical in [(0, "top"), (-1, "bottom")]:
        for column, horizontal in [(0, "left"), (-1, "right")]:
            if not grid[row, column]:
                return f"Reach the {vertical} {horizontal} corner."
    return "Mix close, far and tilted views."


def dashboard(frame, session, view, auto, message, progress, result=None):
    canvas = np.full((632, 1160, 3), INK, np.uint8)

    def text(left, baseline, value, color=WHITE, scale=0.53, weight=1):
        cv2.putText(canvas, value, (left, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, weight, cv2.LINE_AA)

    width, height = session.size
    count = len(session.views)
    grid = coverage(session.views, session.size)
    text(22, 36, "SO-101   /   LENS CALIBRATION", MINT, 0.62, 2)
    text(557, 35, f"CAM {session.settings['camera']}     {width} x {height}     PRINT-1", MUTED)
    scale = min(816 / width, 459 / height)
    preview = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    if view is not None:
        for point in view.points:
            pixel = tuple(np.rint(point * scale).astype(int))
            cv2.circle(preview, pixel, 5, INK, 2, cv2.LINE_AA)
            cv2.circle(preview, pixel, 4, AMBER if view.issue else MINT, 2, cv2.LINE_AA)
    top = 58 + (459 - preview.shape[0]) // 2
    left = 22 + (816 - preview.shape[1]) // 2
    canvas[top:top + preview.shape[0], left:left + preview.shape[1]] = preview
    status = "RESULT" if result else ("AUTO" if auto else "MANUAL")
    text(866, 36, status, MINT if auto or result else AMBER, 0.6, 2)
    text(866, 87, f"{count:02d} / {GOAL} views", WHITE, 0.84, 2)
    canvas[104:110, 866:1136] = (76, 65, 52)
    canvas[104:110, 866:866 + min(270, 270 * count // GOAL)] = MINT
    text(866, 151, f"COVERAGE     {np.count_nonzero(grid)} / {grid.size}", MUTED)
    for row, column in np.ndindex(GRID):
        left, top = 866 + column * 46, 170 + row * 34
        hits = grid[row, column]
        canvas[top:top + 29, left:left + 41] = MINT if hits >= 3 else ((126, 142, 59) if hits else (76, 65, 52))
    text(866, 327, "Darker cells need more views", MUTED, 0.48)
    if result:
        warnings = result["warnings"]
        text(866, 382, f"RMS  {result['rms_px']:.3f} px", AMBER if warnings else MINT, 0.74, 2)
        for index, warning in enumerate(warnings or ["Fit saved to intrinsics.json"]):
            text(866, 412 + index * 23, warning, AMBER if warnings else WHITE, 0.46)
        text(22, 555, "Undistorted preview   /   " + ("Review warnings before use" if warnings else "Fit saved"), WHITE, 0.68)
        controls = "R   Return to capture          Q   Finish"
    else:
        text(866, 379, f"Corners    {len(view.ids)} / 40")
        text(866, 409, f"Sharpness    {view.sharpness:.0f}")
        text(866, 469, "NEXT VIEW", MINT, 0.48, 2)
        text(866, 500, guidance(grid, count), WHITE, 0.48)
        text(22, 555, message, MINT if progress == 1 else WHITE, 0.66)
        canvas[541:549, 610:838] = (76, 65, 52)
        canvas[541:549, 610:610 + round(228 * progress)] = MINT
        controls = "A   Auto on/off       SPACE   Capture       U   Undo last       C   Calibrate       Q   Exit"
    canvas[577:578, 22:1136] = (76, 65, 52)
    text(22, 611, controls, MUTED, 0.56)
    return canvas


def live(session):
    index = session.settings["camera"]
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise ValueError(f"Cannot open camera {index}. Check camera permission and --camera index.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, session.size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, session.size[1])
        for _ in range(5):
            camera.grab()
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        steady = SteadyShot()
        auto = False
        result = None
        notice = "Check the camera, then press A for auto capture"
        until = time.monotonic() + 4
        while True:
            success, frame = camera.read()
            if not success:
                raise ValueError("No camera frame. Close other camera apps and check the USB connection.")
            if frame.shape[1::-1] != session.size:
                raise ValueError(f"Camera delivered {frame.shape[1::-1]}, expected {session.size}. "
                                 "Select the correct camera or start a new session with --size WIDTH HEIGHT.")
            if result:
                preview = cv2.undistort(frame, np.array(result["matrix"]), np.array(result["distortion"]))
                screen = dashboard(preview, session, None, False, "", 0, result)
            else:
                view = session.target.detect(frame)
                now = time.monotonic()
                message, progress = steady.check(view, session, now)
                screen = dashboard(frame, session, view, auto, notice if now < until else message, progress)
            cv2.imshow(TITLE, screen)
            key = chr(cv2.waitKey(10) & 255).lower()
            if key in ("\x1b", "q") or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) == 0:
                break
            if result:
                if key == "r":
                    result = None
                    steady = SteadyShot()
                    until = 0
                continue
            if key == "a":
                auto = not auto
                steady = SteadyShot()
                until = 0
                continue
            if key == "u":
                auto = False
                session.undo()
                steady = SteadyShot()
                notice = "Auto paused. Press A to continue."
                until = now + 1.5
                continue
            if key != "c":
                if not (auto or key == " ") or progress < 1:
                    continue
                session.capture(frame, view)
                steady = SteadyShot()
                notice, until = "Captured. Move to a new angle.", now + 0.7
                if not auto or len(session.views) != GOAL:
                    continue
            auto = False
            try:
                result = session.solve()
            except (ValueError, cv2.error) as error:
                print(error)
                notice = "Fit failed: add tilted views" if isinstance(error, cv2.error) else str(error)
                until = now + 3
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="camera index (default: 0)")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), help="default: 1920 1080")
    parser.add_argument("--square-mm", type=float, help="measured printed square pitch (default: 28)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="new session directory (default: timestamped under outputs/calibration)")
    mode.add_argument("--resume", type=Path, help="continue a saved session using the same camera and settings")
    mode.add_argument("--solve", type=Path, help="refit saved PNGs without opening a camera")
    args = parser.parse_args()
    try:
        if args.resume or args.solve:
            if any(value is not None for value in (args.camera, args.size, args.square_mm)):
                parser.error("--resume and --solve use the saved settings; omit camera, size and square overrides")
            session = Session.load(args.resume or args.solve)
        else:
            folder = args.output or Path("outputs/calibration") / datetime.now().strftime("%Y%m%d-%H%M%S")
            if folder.exists():
                parser.error("--output must be a new folder; use --resume to continue")
            if (args.camera or 0) < 0 or (args.size and min(args.size) <= 0):
                parser.error("camera index must be nonnegative and dimensions must be positive")
            target = Target(28.0 if args.square_mm is None else args.square_mm)
            session = Session(folder, args.camera or 0, args.size or (1920, 1080), target)
        print(f"Session: {session.folder}", flush=True)
        if args.solve:
            session.solve()
        else:
            live(session)
    except (ValueError, OSError, KeyError, cv2.error) as error:
        parser.exit(1, f"Calibration: {error}\n")


if __name__ == "__main__":
    main()
