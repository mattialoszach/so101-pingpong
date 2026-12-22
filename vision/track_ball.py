"""Log a camera-only trial or replay its raw frames. No arm or policy interface."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

from vision.calibrate import AMBER, INK, MINT, MUTED, WHITE
from vision.calibrate_paddle import overlay
from vision.calibration import save_json
from vision.extrinsics import LENS, SIZE
from vision.tracking import HZ, MAX_DT, PROFILE, SESSION, Tracker, retaped_pose, summarize


TITLE = "SO-101  |  Read-only ball tracking"


def display(frame, pose, ball, row, message):
    canvas = np.full((660, 960, 3), INK, np.uint8)
    if frame is not None:
        canvas[:540] = overlay(frame, pose, ball)
    center = np.array([850, 430])
    cv2.circle(canvas, center, 99, INK, -1, cv2.LINE_AA)
    cv2.circle(canvas, center, 73, MINT, 2, cv2.LINE_AA)
    cv2.line(canvas, center - [73, 0], center + [73, 0], MUTED, 1)
    cv2.line(canvas, center - [0, 73], center + [0, 73], MUTED, 1)
    cv2.putText(canvas, "TIP", (838, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.45, MINT, 1, cv2.LINE_AA)
    lines = [(message, WHITE)]
    if ball is None:
        reason = (row["rejection"] or row["status"]).replace("_", " ").upper()
        lines.append((f"{reason}   |   No position or velocity", AMBER))
    else:
        point = center + np.rint(ball.xy_mm * [1, -1]).astype(int)
        cv2.circle(canvas, point, 20, AMBER, -1, cv2.LINE_AA)
        cv2.circle(canvas, point, 3, INK, -1, cv2.LINE_AA)
        vector = np.array([row["vx_m_s"], -row["vy_m_s"]]) * 100
        length = np.linalg.norm(vector)
        if length >= 3:
            end = point + np.rint(vector * min(1, 60 / length)).astype(int)
            cv2.arrowedLine(canvas, point, end, WHITE, 3, cv2.LINE_AA, tipLength=0.3)
        velocity = (f"V {row['vx_m_s']:+.3f}, {row['vy_m_s']:+.3f} m/s" if row["status"] == "tracking"
                    else f"Velocity reset: {row['status']}")
        lines.append((f"XY {row['x_mm']:+.1f}, {row['y_mm']:+.1f} mm    {velocity}    "
                      f"Apparent D {row['diameter_mm']:.1f} mm", MINT))
    lines.append(("Candidate fit  |  Resting height assumed  |  Arm OFF  |  Q / Esc: finish", AMBER))
    for index, (label, color) in enumerate(lines):
        cv2.putText(canvas, label, (16, 572 + 35 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.67, color, 2, cv2.LINE_AA)
    cv2.imshow(TITLE, canvas)
    key = cv2.waitKey(1) & 255
    if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
        return "q"
    return chr(key).lower()


class Trial:
    def __init__(self, folder, settings):
        self.model = None
        if settings.get("estimator"):
            from vision.estimator import load_estimator
            self.model = load_estimator(settings["estimator"])
        self.tracker = Tracker(retaped_pose(), self.model)
        self.folder = folder
        self.rows = []
        self.settings = settings
        self.writer = None
        self.stream = None

    def start(self):
        self.folder.mkdir(parents=True, exist_ok=False)
        save_json(self.folder / "session.json", self.settings)
        print(f"Logging to {self.folder}", flush=True)
        self.stream = (self.folder / "frames.csv").open("x", newline="", buffering=1)

    def record(self, frame, timestamp, read_ms=None):
        started = time.monotonic()
        ball, row = self.tracker.observe(frame, timestamp)
        row["processing_ms"] = 1000 * (time.monotonic() - started)
        row["read_ms"] = read_ms
        row["between_reads_ms"] = (1000 * row["dt_s"] - read_ms
                                   if row["dt_s"] is not None and read_ms is not None else None)
        row["frame"] = len(self.rows) + 1
        if self.settings["save_frames"] and frame is not None:
            path = self.folder / f"frame-{row['frame']:06d}.bmp"
            if not cv2.imwrite(str(path), frame):
                raise OSError(f"Cannot save {path}")
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=row.keys())
            self.writer.writeheader()
        self.writer.writerow(row)
        self.rows.append(row)
        return ball, row

    def finish(self, reason):
        self.stream.close()
        trial = self.settings["trial"]
        result = dict(trial=trial, ended=reason, **summarize(self.rows, trial))
        save_json(self.folder / "summary.json", result)
        print(json.dumps(result, indent=2, allow_nan=False))


def live(trial, camera_index, seconds):
    camera = cv2.VideoCapture(camera_index)
    started = None
    failures = 0
    try:
        if not camera.isOpened():
            raise ValueError("Cannot open camera. Check index and camera permission.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        preview = Tracker(trial.tracker.pose, trial.model)
        while True:
            read_started = time.monotonic()
            ok, frame = camera.read()
            timestamp = time.monotonic()
            if not ok:
                frame = None
            failures = failures + 1 if frame is None else 0
            if started is None:
                ball, row = preview.observe(frame, timestamp)
                message = f"Confirm wrist camera and level blade   |   Space: start {trial.settings['trial']} ({seconds:g} s)"
            else:
                ball, row = trial.record(frame, timestamp, 1000 * (timestamp - read_started))
                remaining = seconds - (timestamp - started)
                message = f"{trial.settings['trial'].upper()}    {max(remaining, 0):.1f} s left    |    Frame {row['frame']}"
            if failures >= 5:
                raise ValueError("Five consecutive camera read failures; check the connection")
            key = display(frame, trial.tracker.pose, ball, row, message)
            if key in ("q", "\x1b"):
                return "quit"
            if started is not None and remaining <= 0:
                return "elapsed"
            if key == " " and started is None and frame is not None:
                trial.start()
                started = time.monotonic()
    finally:
        camera.release()
        cv2.destroyAllWindows()


def replay(trial, source):
    saved = json.loads((source / "session.json").read_text())
    if not saved["save_frames"] or saved["session"] != SESSION or saved["lens"] != LENS.name:
        raise ValueError("Replay needs a retaped trial recorded with --save-frames")
    trial.settings["trial"] = saved["trial"]
    trial.start()
    with (source / "frames.csv").open(newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            if int(row["frame"]) != index:
                raise ValueError("Frame log is out of sequence")
            frame = None
            if row["status"] != "read_failed":
                path = source / f"frame-{index:06d}.bmp"
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError(f"Missing recorded frame: {path}")
            read_ms = float(row["read_ms"]) if row.get("read_ms") else None
            trial.record(frame, float(row["timestamp_s"]), read_ms)
    if not trial.rows:
        raise ValueError("Empty replay")
    return "replayed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int, help="live camera index; Space starts logging, Q ends")
    source.add_argument("--replay", type=Path, help="saved trial folder; never opens the camera")
    parser.add_argument("--trial", choices=("empty", "stationary", "roll"))
    parser.add_argument("--estimator", type=Path, help="optional retaped neural estimator; default is geometry")
    parser.add_argument("--seconds", type=float, help="live duration after Space (default 20)")
    parser.add_argument("--save-frames", action="store_true", help="save native BMPs, ~187 MB/s at 30 Hz; max 10 s")
    parser.add_argument("--output", type=Path, help="new folder (default outputs/tracking/TIMESTAMP)")
    args = parser.parse_args()
    if args.replay and (args.trial or args.save_frames or args.seconds is not None):
        parser.error("--trial, --seconds and --save-frames are live options only")
    if args.camera is not None and args.camera < 0:
        parser.error("use a nonnegative camera index")
    seconds = args.seconds if args.seconds is not None else (5 if args.save_frames else 20)
    if not np.isfinite(seconds) or seconds <= 0 or (args.save_frames and seconds > 10):
        parser.error("use a positive duration, at most 10 s with --save-frames")
    folder = args.output or Path("outputs/tracking") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    settings = dict(session=SESSION, profile=PROFILE.name, lens=LENS.name, size=SIZE, opencv=cv2.__version__,
                    trial=args.trial or "free", camera=args.camera, seconds=None if args.replay else seconds,
                    replay=str(args.replay) if args.replay else None, save_frames=args.save_frames,
                    clock="monotonic after camera.read", nominal_hz=HZ, reset_gap_s=MAX_DT,
                    estimator=str(args.estimator) if args.estimator else None)
    try:
        trial = Trial(folder, settings)
        reason = "interrupted"
        try:
            if args.replay:
                reason = replay(trial, args.replay)
            else:
                reason = live(trial, args.camera, seconds)
        finally:
            if trial.stream is not None:
                trial.finish(reason)
    except (OSError, KeyError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Tracking: {error}\n")


if __name__ == "__main__":
    main()
