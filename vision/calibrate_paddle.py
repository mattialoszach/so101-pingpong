"""Fit the wrist camera from PADDLE-1. Free preview and measured ball checks are separate."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

from vision.calibrate import AMBER, HOLD, INK, MINT, MUTED, WHITE
from vision.calibration import save_json
from vision.extrinsics import (
    AXES, BALL_Z, FACE, INTRINSICS, LENS, SEATS, SIZE, Ball, Seat, combine,
    detect_ball, detect_target, validation,
)
from vision.paddle_target import NAME


TITLE = "SO-101  |  Paddle calibration"
MAX_SAMPLES = 16


class BallSamples:
    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise ValueError(f"Recording folder is not empty: {folder}. Choose a new folder.")
        self.folder = folder
        self.positions = []
        self.anchor = None

    def observe(self, frame, ball, now):
        if ball is None or len(self.positions) == MAX_SAMPLES:
            self.anchor = None
            return
        if self.anchor is None or np.linalg.norm(ball.xy_mm - self.anchor) > 1.5:
            self.anchor, self.started = ball.xy_mm, now
        if now - self.started < HOLD or any(np.linalg.norm(ball.xy_mm - point) < 15 for point in self.positions):
            return
        path = self.folder / f"ball-{len(self.positions) + 1:02d}.png"
        ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError(f"Cannot encode {path}")
        with path.open("xb") as output:
            output.write(encoded)
        self.positions.append(ball.xy_mm)
        print(f"Saved {path}: estimated diameter {ball.inferred_diameter_mm:.1f} mm", flush=True)


class Session:
    def __init__(self, folder, camera, thickness_mm, offset_mm):
        if camera < 0 or not 0 < thickness_mm <= 10 or not 20 <= offset_mm <= 50:
            raise ValueError("Require camera >= 0, target thickness (0, 10] mm and offset 20-50 mm")
        self.folder = folder
        self.settings = dict(target=NAME, thickness_mm=thickness_mm, offset_mm=offset_mm,
                             camera=camera, lens=LENS.name, size=list(SIZE),
                             matrix=INTRINSICS["matrix"], distortion=INTRINSICS["distortion"])
        self.targets = np.tile(AXES * offset_mm, (2, 1))
        self.seats = []
        self.balls = []
        self.pose = self.repeatability = None

    @property
    def count(self):
        return len(self.seats) + len(self.balls)

    @property
    def done(self):
        return len(self.balls) == len(self.targets)

    @property
    def collecting_target(self):
        return len(self.seats) < SEATS

    def path(self, index):
        return self.folder / f"capture-{index:02d}.png"

    @classmethod
    def load(cls, folder):
        settings = json.loads((folder / "session.json").read_text())
        session = cls(folder, settings["camera"], settings["thickness_mm"], settings["offset_mm"])
        if settings != session.settings:
            raise ValueError("Target or selected lens differs from the saved session")
        for path in sorted(folder.glob("capture-*.png")):
            if session.done or path != session.path(session.count + 1):
                raise ValueError(f"Unexpected frame or missing earlier capture: {path}")
            observation = session.observe(cv2.imread(str(path)))
            if observation is None:
                raise ValueError(f"No usable observation in {path}")
            session.add(observation)
        return session

    def observe(self, frame):
        if frame is None or frame.shape[1::-1] != SIZE:
            raise ValueError(f"Require an unscaled {SIZE[0]} x {SIZE[1]} frame")
        target = detect_target(frame, self.settings["thickness_mm"])
        if self.collecting_target:
            return target
        if target is not None:
            raise ValueError("Remove PADDLE-1 before ball checks")
        return detect_ball(frame, self.pose)

    def add(self, observation):
        if isinstance(observation, Seat):
            if observation.issue:
                raise ValueError(observation.issue)
            if self.seats:
                self.pose, self.repeatability = combine(self.seats + [observation])
            self.seats.append(observation)
        else:
            self.balls.append(observation)

    def report(self):
        result = dict(**self.settings, opencv=cv2.__version__, status="incomplete",
                      transform="p_camera_m = R @ p_blade_m + t_m",
                      blade="mid-plane center; +X right, +Y tip, +Z out of black face",
                      camera_axes="OpenCV: right, down, forward", face_z_m=FACE, ball_z_m=BALL_Z,
                      seats=[dict(ids=seat.ids, **seat.pose.record()) for seat in self.seats])
        if self.pose is not None:
            status = "provisional" if self.collecting_target else "candidate"
            result.update(status=status, **self.pose.record(), repeatability=self.repeatability)
        if self.balls:
            checks = validation(self.balls, self.targets[:len(self.balls)])
            if self.done:
                result["status"] = "validated" if checks["passed"] else "failed"
            else:
                checks["passed"] = None
            result["validation"] = checks
        return result

    def save(self):
        result = self.report()
        save_json(self.folder / "extrinsics.json", result)
        print(f"{self.count} saved  |  {result['status']}", flush=True)
        if self.pose is not None and not self.balls:
            print(f"Camera center in blade mm: {(self.pose.center * 1000).round(2)}; "
                  f"pooled RMS {self.pose.rms:.2f} px; reseating: {self.repeatability}", flush=True)
        if self.done:
            print(json.dumps(result["validation"], indent=2), flush=True)

    def capture(self, frame, observation):
        path = self.path(self.count + 1)
        if path.exists():
            raise OSError(f"Refusing to replace {path}")
        self.add(observation)
        temporary = self.folder / "capture.tmp.png"
        if not cv2.imwrite(str(temporary), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Cannot write {path}")
        temporary.replace(path)
        self.save()

    def undo(self):
        if not self.count:
            return
        (self.folder / "extrinsics.json").unlink(missing_ok=True)
        self.path(self.count).unlink()
        if self.balls:
            self.balls.pop()
        else:
            self.seats.pop()
            if len(self.seats) >= 2:
                self.pose, self.repeatability = combine(self.seats)
            else:
                self.pose = self.repeatability = None
        self.save()


def overlay(frame, pose, observation):
    image = frame.copy()

    def caption(label, position, color):
        for stroke, width in [(INK, 6), (color, 2)]:
            cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.85, stroke, width, cv2.LINE_AA)

    if pose is not None:
        angles = np.linspace(0, 2 * np.pi, 120)
        ring = np.column_stack((0.073 * np.cos(angles), 0.073 * np.sin(angles), np.full(len(angles), FACE)))
        cv2.polylines(image, [np.rint(pose.project(ring)).astype(np.int32)], True, MINT, 2, cv2.LINE_AA)
        axes = pose.project([[0, 0, FACE], [0.057, 0, FACE], [0, 0.057, FACE], [0, 0, BALL_Z]])
        origin, *ends = np.rint(axes).astype(int)
        for end, label, color in zip(ends, ["+X", "+Y", "+Z"], [AMBER, MINT, WHITE]):
            for stroke, width in [(INK, 7), (color, 3)]:
                cv2.arrowedLine(image, origin, end, stroke, width, cv2.LINE_AA, tipLength=0.12)
            caption(label, end + ([12, 10] if label == "+Y" else [8, -6]), color)
    if isinstance(observation, Seat):
        for marker, quad in zip(observation.ids, observation.pixels.reshape(-1, 4, 2)):
            cv2.polylines(image, [np.rint(quad).astype(np.int32)], True, AMBER, 3, cv2.LINE_AA)
            caption(str(marker), np.rint(quad.mean(axis=0)).astype(int) - [18, -8], AMBER)
    elif isinstance(observation, Ball):
        cv2.drawContours(image, [observation.contour], -1, AMBER, 3, cv2.LINE_AA)
        center = pose.project([np.r_[observation.xy_mm / 1000, BALL_Z]])[0]
        cv2.drawMarker(image, tuple(np.rint(center).astype(int)), WHITE, cv2.MARKER_CROSS, 30, 3)
    return cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)


def dashboard(frame, session, observation, message, preview=False, samples=None):
    canvas = np.full((734, 1000, 3), INK, np.uint8)

    def text(left, bottom, label, color=WHITE, scale=0.58):
        cv2.putText(canvas, label, (left, bottom), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    pose = session.pose if preview or not session.collecting_target else None
    if isinstance(observation, Seat):
        pose = observation.pose
    canvas[53:593, 20:980] = overlay(frame, pose, observation)
    text(20, 33, f"SO-101   /   PADDLE-1      CAM {session.settings['camera']}     1920 x 1080", MINT)
    if preview:
        text(750, 33, f"SAVED   {len(samples.positions)} / {MAX_SAMPLES}" if samples else "FREE PREVIEW", MINT)
        across, along, above = pose.center * 1000
        text(20, 626, f"Camera XYZ (mm):  {across:+.1f}   {along:+.1f}   {above:+.1f}     |     {len(session.seats)} target placements")
        text(20, 666, message, MINT if observation is not None else AMBER)
        mode = "Auto-save: pause at new spots   D: diagnostic" if samples else "Read only"
        text(20, 710, f"{mode}   /   Not an accuracy test         Q / ESC   Exit", MUTED)
        center = np.array([875, 475])
        cv2.circle(canvas, center, 92, INK, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, 73, MINT, 2, cv2.LINE_AA)
        cv2.line(canvas, center - [73, 0], center + [73, 0], MUTED, 1)
        cv2.line(canvas, center - [0, 73], center + [0, 73], MUTED, 1)
        text(864, 400, "TIP", MINT, 0.42)
        if observation is not None:
            pixel = center + np.rint(observation.xy_mm * [1, -1]).astype(int)
            cv2.circle(canvas, pixel, 20, AMBER, -1, cv2.LINE_AA)
            cv2.circle(canvas, pixel, 3, INK, -1, cv2.LINE_AA)
        return canvas
    if session.done:
        checks = session.report()["validation"]
        text(750, 33, "PASSED" if checks["passed"] else "FAILED", MINT if checks["passed"] else AMBER)
        stats = [f"{key}: {checks[key][0]:.2f} / {checks[key][1]:.2f}" for key in ("bias_mm", "std_mm", "worst_abs_mm")]
        text(20, 626, "X / Y      " + "      ".join(stats))
    elif session.collecting_target:
        text(750, 33, f"TARGET   {len(session.seats) + 1} / {SEATS}", MINT)
        text(20, 626, "Align +Y to tip and cross to blade center. Check side ticks and overlay.")
        if pose is not None:
            text(730, 626, f"{len(observation.ids)}/8 IDs   {pose.rms:.2f} px RMS", AMBER if observation.issue else MINT)
    else:
        index = len(session.balls)
        across, along = session.targets[index]
        text(750, 33, f"BALL   {index + 1} / {len(session.targets)}", MINT)
        text(20, 626, f"Measure on bare rubber:   X {across:+g} mm    Y {along:+g} mm    ( +Y tip, -Y handle )")
    text(20, 666, message, AMBER)
    text(20, 710, "SPACE   Queue one shot      C   Cancel      D   Diagnostic      U   Undo      Q / ESC   Exit", MUTED)
    return canvas


def preview_frame(frame, session, samples=None, notice=""):
    ball = None
    try:
        if detect_target(frame, session.settings["thickness_mm"]) is not None:
            message = "Remove the paper. No more target captures needed for preview."
        else:
            ball = detect_ball(frame, session.pose)
            message = "No ball detected. Show the whole orange ball on bare rubber."
            if ball is not None:
                across, along = ball.xy_mm
                message = (f"X {across:+.1f} mm   Y {along:+.1f} mm     |     "
                           f"Apparent diameter {ball.inferred_diameter_mm:.1f} mm (expected 40)")
    except ValueError as error:
        message = str(error)
    if samples:
        samples.observe(frame, ball, time.monotonic())
    return dashboard(frame, session, ball, notice or message, preview=True, samples=samples)


def save_diagnostic(folder, frame):
    path = folder / datetime.now().strftime("diagnostic-%H%M%S-%f.png")
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Cannot write {path}")
    print(f"Diagnostic only: {path}", flush=True)
    return f"Saved {path.name} (not a capture)"


def live(session, *, preview=False, check_ball=False, record_balls=None):
    if preview and session.pose is None:
        raise ValueError("Preview needs at least two accepted PADDLE-1 placements")
    samples = BallSamples(record_balls) if record_balls else None
    camera = cv2.VideoCapture(session.settings["camera"])
    try:
        if not camera.isOpened():
            raise ValueError("Cannot open camera. Check index and camera permission.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        for _ in range(5):
            camera.grab()
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        clear = session.count > 0
        queued = False
        anchor = None
        notice_until = 0
        while True:
            ok, frame = camera.read()
            if not ok or frame.shape[1::-1] != SIZE:
                raise ValueError("No 1920 x 1080 frame. Check the camera and capture mode.")
            if preview or (not session.collecting_target and not check_ball):
                message = notice if time.monotonic() < notice_until else ""
                cv2.imshow(TITLE, preview_frame(frame, session, samples, message))
                key = chr(cv2.waitKey(10) & 255).lower()
                if key in ("\x1b", "q") or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) == 0:
                    break
                if key == "d" and samples:
                    notice, notice_until = save_diagnostic(samples.folder, frame), time.monotonic() + 1.5
                continue
            now = time.monotonic()
            ready = False
            observation = None
            try:
                if session.done:
                    message = "Review extrinsics.json. No simulation or controller changes."
                elif clear:
                    message = f"{session.count} saved. Remove target and ball until the blade is clear."
                    try:
                        empty = session.observe(frame) is None
                    except ValueError:
                        empty = False
                    if not empty:
                        anchor = None
                    elif anchor is None:
                        anchor, started = True, now
                    elif now - started >= HOLD:
                        clear, anchor = False, None
                        message = "Blade clear. Set up the next placement, then press SPACE."
                else:
                    observation = session.observe(frame)
                    if observation is None:
                        anchor = None
                        message = "Place PADDLE-1 flat on the black face" if session.collecting_target else "Show one stationary orange ball"
                    else:
                        issue = ""
                        if isinstance(observation, Seat):
                            position = observation.pose.project([[0, 0, FACE], [.05, 0, FACE], [0, .05, FACE]])
                            issue = observation.issue
                        else:
                            position = observation.xy_mm
                        if anchor is None or np.max(np.abs(position - anchor)) > 1.5:
                            anchor, started = position, now
                        ready = not issue and now - started >= HOLD
                        message = issue or ("Ready" if ready else "Hold still...")
            except ValueError as error:
                message, anchor = str(error), None
            if queued:
                message = "QUEUED - " + message
            elif not clear and not session.done:
                message += "   |   SPACE to queue"
            cv2.imshow(TITLE, dashboard(frame, session, observation, notice if now < notice_until else message))
            key = chr(cv2.waitKey(10) & 255).lower()
            if key in ("\x1b", "q") or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) == 0:
                break
            if key == "d":
                notice, notice_until = save_diagnostic(session.folder, frame), now + 1.5
            if key == "u" and session.count:
                session.undo()
                clear, queued, anchor, notice_until = session.count > 0, False, None, 0
            if key == "c":
                queued, notice_until = False, 0
            if key == " " and not clear and not session.done:
                queued, notice_until = True, 0
            if queued and ready:
                queued, anchor, notice_until = False, None, 0
                try:
                    session.capture(frame, observation)
                except ValueError as error:
                    notice, notice_until = str(error), now + 3
                else:
                    clear = True
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="camera index (default: 0)")
    parser.add_argument("--thickness-mm", type=float, help="measured rubber-to-print height, required for new sessions")
    parser.add_argument("--offset-mm", type=float, help="independently marked validation offset (default: 40)")
    parser.add_argument("--check-ball", action="store_true", help="opt in to measured ball checks instead of free preview")
    parser.add_argument("--record-balls", type=Path, metavar="NEW_DIR", help="with --preview, save up to 16 distinct steady PNGs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="new session folder (default: outputs/extrinsics/TIMESTAMP)")
    mode.add_argument("--resume", type=Path, help="continue on the same unmoved mount")
    mode.add_argument("--preview", type=Path, help="read-only live XY preview from two or more target placements")
    mode.add_argument("--solve", type=Path, help="replay a session to stdout without a camera or writes")
    args = parser.parse_args()
    try:
        if args.record_balls and not args.preview:
            parser.error("--record-balls requires --preview")
        if args.check_ball and (args.solve or args.preview):
            parser.error("--check-ball requires a new session or --resume")
        if args.resume or args.solve or args.preview:
            if any(value is not None for value in (args.camera, args.thickness_mm, args.offset_mm)):
                parser.error("Existing sessions use saved settings; omit overrides")
            session = Session.load(args.resume or args.solve or args.preview)
            if args.solve:
                print(json.dumps(session.report(), indent=2, allow_nan=False))
                return
        else:
            if args.thickness_mm is None:
                parser.error("Measure the target stack and pass --thickness-mm")
            folder = args.output or Path("outputs/extrinsics") / datetime.now().strftime("%Y%m%d-%H%M%S")
            session = Session(folder, args.camera or 0, args.thickness_mm,
                              40.0 if args.offset_mm is None else args.offset_mm)
            folder.mkdir(parents=True, exist_ok=False)
            save_json(folder / "session.json", session.settings)
        print(f"Session: {session.folder}", flush=True)
        live(session, preview=args.preview is not None, check_ball=args.check_ball, record_balls=args.record_balls)
    except (ValueError, OSError, KeyError, cv2.error) as error:
        parser.exit(1, f"Paddle calibration: {error}\n")


if __name__ == "__main__":
    main()
