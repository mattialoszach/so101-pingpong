"""Exercise the five-joint controller in simulation, on a replay or in read-only shadow mode."""
import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE
from hardware.control import Controller, LIMITS, PERIOD, Stop, check_time, load_models
from hardware.shadow import live_samples, reference
from sim.env import BalanceEnv
from sim.model import CONTROL_HZ, load_profile
from sim.wrist import distortion_map, render, scene
from vision.extrinsics import LENS, SIZE
from vision.tracking import PROFILE, SESSION


TITLE = "SO-101  |  DRY RUN  |  Motor output disabled"


@contextmanager
def simulation(seed, settings):
    profile = load_profile(PROFILE)
    env = BalanceEnv(profile)
    try:
        env.reset(seed=seed)
        settings.update(seed=seed, command_delay_ticks=env.latency)
        size = (3200, 1800)
        model, data = scene(profile, size)
        mapping = distortion_map(size)
        with mujoco.Renderer(model, width=size[0], height=size[1]) as renderer:
            def sample(record):
                position, height, _ = env.ball_state()
                frame = render(renderer, data, mapping, position * 1000, height_m=height)
                timestamp = env.steps * PERIOD
                return frame, timestamp, env.data.qpos[env.joints] - env.home, timestamp

            yield sample, env
    finally:
        env.close()


@contextmanager
def replay(folder, start):
    saved = json.loads((folder / "session.json").read_text())
    if (saved["save_frames"] is not True or saved["session"] != SESSION or saved["lens"] != LENS.name
            or saved["profile"] != PROFILE.name or tuple(saved["size"]) != SIZE or saved["nominal_hz"] != CONTROL_HZ):
        raise Stop("Expected a raw retaped wrist recording")
    with (folder / "frames.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if start > len(rows) or any(int(row["frame"]) != index for index, row in enumerate(rows, 1)):
        raise Stop("Invalid replay frame sequence or start")

    def sample(record):
        index = start + record["tick"]
        if index > len(rows):
            return None
        row = rows[index - 1]
        record["source_frame"] = index
        timestamp = float(row["timestamp_s"])
        if row["status"] == "read_failed":
            raise Stop("Recorded read failure")
        frame = cv2.imread(str(folder / f"frame-{index:06d}.bmp"))
        if frame is None:
            raise Stop(f"Missing replay frame {index}")
        return frame, timestamp, np.zeros(5), timestamp

    yield sample, None


@contextmanager
def source(args, settings):
    if args.mode == "sim":
        with simulation(args.seed, settings) as inputs:
            yield inputs
    elif args.mode == "replay":
        settings.update(folder=str(args.folder), start_frame=args.start_frame, encoders="synthetic stationary home")
        with replay(args.folder, args.start_frame) as inputs:
            yield inputs
    else:
        evidence = args.evidence
        settings.update(reference=str(args.reference), home_ticks=evidence.home, signs=evidence.signs,
                        adapter_serial=evidence.serial, camera=args.camera, encoders="torque-off readback")
        with live_samples(evidence, args.camera) as sample:
            yield sample, None


def dashboard(frame, record, mode):
    canvas = np.full((540, 1080, 3), (34, 27, 20), np.uint8)
    canvas[66:471, :720] = cv2.resize(frame, (720, 405), interpolation=cv2.INTER_AREA)

    def text(left, top, label, color=(235, 235, 235), scale=0.55):
        cv2.putText(canvas, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    text(18, 38, f"{mode.upper()}   /   NO MOTOR OUTPUT   /   {record['state'].upper()}", (168, 240, 110), 0.72)
    text(735, 38, f"Tick {record['tick']}   |   {record['processing_ms']:.1f} ms processing")
    row = record["ball"]
    text(735, 93, f"Wrist: {row['rejection'] or row['status']}")
    if row["x_mm"] is not None:
        text(735, 130, f"XY  {row['x_mm']:+.1f}, {row['y_mm']:+.1f} mm")
        text(735, 161, f"V    {row['vx_m_s']:+.3f}, {row['vy_m_s']:+.3f} m/s")
    text(735, 216, "Joint           measured / proposed", (90, 185, 255))
    for index, joint in enumerate(ARM_JOINTS):
        top = 257 + index * 35
        text(735, top, joint)
        text(888, top, f"{record['offset_rad'][index]:+.3f}")
        text(985, top, f"{record['proposed_offset_rad'][index]:+.3f}" if "bounded_action" in record else "---")
    text(735, 447, "Offsets in rad  /  " + ("limited" if record.get("limited") else "preview only"))
    text(18, 512, "Q / Esc: stop session     |     No torque or motor commands     |     Not a physical E-stop")
    cv2.imshow(TITLE, canvas)
    if cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
        raise Stop("Operator stop")


def run(args, folder, controller, settings, totals):
    with (folder / "ticks.jsonl").open("x", buffering=1) as log, source(args, settings) as (sample, env):
        live = args.mode == "shadow"
        next_tick = None
        for tick in range(args.seconds * CONTROL_HZ):
            record = dict(tick=tick)
            try:
                if live and next_tick is not None:
                    time.sleep(max(0, next_tick - time.monotonic()))
                inputs = sample(record)
                if inputs is None:
                    return "replay complete"
                frame, captured, angles, measured = inputs
                started = time.monotonic()
                if live:
                    deadline = captured + PERIOD
                    next_tick = max(deadline, (next_tick or captured) + PERIOD)
                    if started > deadline:
                        raise Stop("Control loop missed a complete period")
                if not np.isfinite([captured, measured]).all():
                    raise Stop("Invalid sensor clock")
                record.update(frame_s=captured, encoder_s=measured)
                clock = time.monotonic if live else lambda: captured
                command = controller.update(frame, captured, angles, measured, clock, record)
                record["processing_ms"] = 1000 * (time.monotonic() - started)
                if live:
                    record["frame_age_ms"] = 1000 * (time.monotonic() - captured)
                if args.dashboard:
                    dashboard(frame, record, args.mode)
                if live:
                    now = time.monotonic()
                    check_time(now, captured, measured)
                    record["deadline_margin_ms"] = 1000 * (deadline - now)
                    if now > deadline:
                        raise Stop("Control loop deadline exceeded")
                totals["frames"] += 1
                totals["proposals"] += int(command is not None)
                totals["limited"] += int(record.get("limited", False))
                if env is not None:
                    _, _, terminated, truncated, info = env.step(np.zeros(5) if command is None else command)
                    record["sim_distance_mm"] = info["dist"] * 1000
                    if terminated:
                        raise Stop("Simulation unstable" if info["bad_qacc"] else "Simulated ball lost")
                    if truncated:
                        totals["sim_success"] = info["is_success"]
                        return "simulation complete"
            except (Exception, KeyboardInterrupt) as error:
                record.update(state="stopped", reason=str(error) or type(error).__name__)
                raise
            finally:
                if "state" in record:
                    log.write(json.dumps(record, allow_nan=False) + "\n")
        return "time limit"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    sim = modes.add_parser("sim", help="rendered MuJoCo closed loop, no devices")
    sim.add_argument("--seed", type=int, default=81001)
    saved = modes.add_parser("replay", help="recorded camera frames, synthetic stationary joints")
    saved.add_argument("folder", type=Path)
    saved.add_argument("--start-frame", type=int, default=1)
    preflight = modes.add_parser("preflight", help="validate saved arm evidence without opening devices")
    live = modes.add_parser("shadow", help="requires measured evidence, read-only devices, no actuation")
    live.add_argument("--camera", type=int, required=True)
    for mode in (preflight, live):
        mode.add_argument("--serial", required=True)
        mode.add_argument("--file", type=Path, default=DEFAULT_FILE)
        mode.add_argument("--reference", type=Path, required=True)
    for mode in (sim, saved, live):
        mode.add_argument("--output", type=Path, help="new session folder")
        mode.add_argument("--seconds", type=int, choices=range(1, 11), default=10)
        if mode is not live:
            mode.add_argument("--dashboard", action="store_true")
    live.set_defaults(dashboard=True)
    args = parser.parse_args()
    if getattr(args, "start_frame", 1) < 1 or getattr(args, "camera", 0) < 0 or getattr(args, "seed", 0) < 0:
        parser.error("Check frame number, camera index or seed")
    if args.mode in ("preflight", "shadow"):
        try:
            args.evidence = reference(args.reference, args.file, args.serial)
        except (ValueError, TypeError, KeyError, OSError, Stop) as error:
            parser.error(f"Arm evidence rejected; no devices opened: {error}")
    return args


def main():
    args = arguments()
    if args.mode == "preflight":
        print(json.dumps(dict(home_ticks=args.evidence.home, provisional_signs=args.evidence.signs), indent=2))
        print("Saved evidence matched. No devices opened; no motion authorized.")
        return
    folder = args.output or Path("outputs/dry-run") / datetime.now().strftime(f"%Y%m%d-%H%M%S-%f-{args.mode}")
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise SystemExit(f"Cannot create new log folder: {error}") from error
    print(f"{args.mode}: motor output disabled | {folder}", flush=True)
    settings = dict(mode=args.mode, seconds=args.seconds, joints=ARM_JOINTS, hz=CONTROL_HZ,
                    motor_output=False, preview_limits=asdict(LIMITS), calibration_session=SESSION)
    totals = dict(frames=0, proposals=0, limited=0, stopped=True)
    controller = None
    try:
        actor, estimator, settings["weights"] = load_models()
        controller = Controller(actor, estimator, simulated=args.mode == "sim")
        if args.dashboard:
            cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
            cv2.waitKey(1)
        totals["reason"] = run(args, folder, controller, settings, totals)
        totals["stopped"] = False
    except KeyboardInterrupt:
        totals["reason"] = "Operator interrupt"
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, cv2.error, csv.Error) as error:
        totals["reason"] = str(error)
    finally:
        if controller is not None:
            controller.stop(totals.get("reason", "Unexpected failure"))
        if args.dashboard:
            cv2.destroyAllWindows()
        with (folder / "summary.json").open("x") as stream:
            json.dump(dict(settings=settings, **totals), stream, indent=2, allow_nan=False)
    print(json.dumps(totals, indent=2))
    if totals["stopped"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
