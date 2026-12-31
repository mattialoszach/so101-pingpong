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

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE, load_arm_calibration
from hardware.check_arm import MIN_MARGIN, capture, verified_assessment
from hardware.control import Controller, LIMITS, PERIOD, TICK_RAD, Stop, ball_ready, check_time, load_models
from hardware.reference import default_session, validate
from hardware.shadow import live_samples, reference
from hardware.start_panel import StartPanel, at_start, errors
from sim.check_pose import return_screen
from sim.env import BalanceEnv
from sim.model import CONTROL_HZ, load_profile
from sim.wrist import distortion_map, render, scene
from vision import theme
from vision.extrinsics import LENS, SIZE
from vision.tracking import PROFILE, SESSION


TITLE = "SO-101  |  DRY RUN  |  Motor output disabled"


@contextmanager
def simulation(seed, settings):
    profile = load_profile(PROFILE)
    env = BalanceEnv(profile)
    try:
        env.reset(seed=seed)
        if settings.get("encoder_grid"):
            env.target = env.home + np.rint((env.target - env.home) / TICK_RAD) * TICK_RAD
            env.data.ctrl[env.actuators] = env.target
        settings.update(seed=seed, command_delay_ticks=env.latency)
        size = (3200, 1800)
        model, data = scene(profile, size)
        mapping = distortion_map(size)
        with mujoco.Renderer(model, width=size[0], height=size[1]) as renderer:
            def sample(record, *, empty=False):
                position, height, _ = env.ball_state()
                frame = render(renderer, data, mapping, None if empty else position * 1000,
                               height_m=height, show_target=False)
                timestamp = record["tick"] * PERIOD
                angles = env.data.qpos[env.joints] - env.home
                if settings.get("encoder_grid"):
                    angles = np.rint(angles / TICK_RAD) * TICK_RAD
                return frame, timestamp, angles, timestamp

            yield sample, env
    finally:
        env.close()


@contextmanager
def replay(folder, start):
    saved = json.loads((folder / "session.json").read_text())
    if (saved["save_frames"] is not True or saved["session"] != SESSION or saved["lens"] != LENS.name
            or saved["profile"] != PROFILE.name or tuple(saved["size"]) != SIZE or saved["nominal_hz"] != CONTROL_HZ):
        raise Stop("Expected a raw wrist recording from the current mount")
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
        settings.update(start_ticks=args.start_ticks, start_pose=str(args.start_pose or args.reference))

        def before_camera(read):
            StartPanel(TITLE).wait(args.start_ticks, read=read)

        with live_samples(evidence, args.camera, before_camera) as sample:
            yield sample, None


REASONS = dict(
    no_candidate="No orange ball in view",
    clipped="Ball touches the image edge",
    weak_color="Orange area too faint: check lighting",
    shape="Outline not round: hand in view or ball moving?",
    plane="Not on the paddle plane",
    diameter="Size does not match a 40 mm ball: check camera calibration",
    outside="Ball outside the paddle area",
    estimator_range="Estimate off the paddle",
    ambiguous="More than one ball candidate: remove orange objects",
    missing="No ball detected",
    read_failed="Camera read failed",
)


def dashboard(frame, record, mode, *, powered=False, title=TITLE):
    canvas = np.full((540, 1080, 3), theme.BLACK, np.uint8)
    black, muted, white = map(theme.bgr, (theme.BLACK, theme.MUTED, theme.WHITE))
    canvas[66:471, :720] = cv2.resize(frame, (720, 405), interpolation=cv2.INTER_AREA)

    def text(left, top, label, color=white, scale=0.55):
        cv2.putText(canvas, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def notice(headline, detail, strong):
        """Over the picture: white when the operator can act, black with a white outline while waiting."""
        cv2.rectangle(canvas, (0, 66), (719, 126), white if strong else black, cv2.FILLED)
        cv2.rectangle(canvas, (0, 66), (719, 126), white, 1)
        text(16, 96, headline, black if strong else white, 0.8)
        text(16, 118, detail, black if strong else white, 0.5)

    if powered:                                              # torque on: a white block
        cv2.rectangle(canvas, (10, 12), (161, 50), white, cv2.FILLED)
    text(18, 38, "TORQUE ON" if powered else "NO MOTOR OUTPUT", black if powered else white, 0.72)
    text(180 if powered else 250, 38, f"{mode.upper()}   /   {record['state'].upper()}", white, 0.72)
    text(735, 38, f"Tick {record['tick']}   |   {record['processing_ms']:.1f} ms processing")
    row = record.get("ball", dict(status="homing", rejection=None, x_mm=None))
    text(735, 93, f"Wrist: {row['rejection'] or row['status']}")
    if row["x_mm"] is not None:
        text(735, 130, f"XY  {row['x_mm']:+.1f}, {row['y_mm']:+.1f} mm")
        text(735, 161, f"V    {row['vx_m_s']:+.3f}, {row['vy_m_s']:+.3f} m/s")
    text(735, 216, "Joint           measured / proposed", muted)
    for index, joint in enumerate(ARM_JOINTS):
        top = 257 + index * 35
        text(735, top, joint)
        text(888, top, f"{record['offset_rad'][index]:+.3f}")
        text(985, top, f"{record['proposed_offset_rad'][index]:+.3f}" if "proposed_offset_rad" in record else "---")
    if record["state"] == "holding":
        notice("WAITING FOR THE BALL  -  arm holds its pose", "Starts moving by itself when the ball is back. Q: stop", False)
        text(735, 447, REASONS.get(record["holding"], record["holding"])[:38])
    elif record["state"] == "place ball":
        seen, waiting = ball_ready(row) if powered else (row["status"] in ("acquired", "tracking"), None)
        headline = ("BALL READY  -  press SPACE to start" if seen else "BALL DETECTED  -  NOT READY" if waiting
                    else "NO BALL DETECTED")
        detail = ("Hands clear first" if seen else waiting
                  or REASONS.get(row["rejection"] or row["status"], row["rejection"] or row["status"]))
        notice(headline, detail, seen)
        if record.get("wait_left_s") is not None:
            text(600, 118, f"{record['wait_left_s']:4.1f} s left", black if seen else white, 0.5)
        text(735, 447, "Hands clear? SPACE to arm" if seen else "Place ball near centre")
    else:
        text(735, 447, "Offsets in rad  /  " + ("limited" if record.get("limited") else "sent" if powered else "preview only"))
    text(18, 512, "Q / Esc: stop policy, servos hold last goal     |     Not a physical E-stop" if powered
         else "Q / Esc: stop session     |     No torque or motor commands     |     Not a physical E-stop")
    cv2.imshow(title, canvas)
    key = cv2.waitKey(1) & 255
    if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
        raise Stop("Operator stop")
    return key


def prepare_simulation(env, sample, controller, log, display):
    """Settle near model home, check an empty blade, then place the simulated ball."""
    def prompt(returned):
        offsets = np.rint((env.data.qpos[env.joints] - env.home) / TICK_RAD).astype(int)
        StartPanel(TITLE).wait(dict.fromkeys(ARM_JOINTS, 0), offsets=offsets, returned=returned)

    if display:
        prompt(False)
    ball = env.data.joint("ball_joint")
    offset = env.rotation.T @ (ball.qpos[:3] - env.data.geom_xpos[env.blade])
    velocity = env.rotation.T @ ball.qvel[:3]
    orientation, spin = ball.qpos[3:].copy(), ball.qvel[3:].copy()
    ball.qpos[:3] = [2, 2, env.ball_radius]
    ball.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    settled = waiting = stationary = 0
    goal = np.zeros(5)
    for tick in range(3 * CONTROL_HZ):
        record = dict(tick=tick)
        try:
            frame, timestamp, angles, measured = sample(record, empty=True)
            record.update(frame_s=timestamp, encoder_s=measured)
            started = time.monotonic()
            if settled < 5:
                command = controller.home_step(angles, measured, record, goal)
            else:
                command = controller.update(frame, timestamp, angles, measured, lambda: timestamp, record)
                if command is not None or record["ball"]["status"] != "missing":
                    raise Stop("Unexpected detection before simulated placement")
                command = np.zeros(5)
                waiting += 1
            at_goal = (np.allclose(env.target, env.home + goal, rtol=0, atol=1e-10)
                       and not any(np.any(pending) for pending in env.pending) and not np.any(command)
                       and controller.speed is not None and np.max(np.abs(controller.speed)) <= 0.05)
            stationary = stationary + 1 if at_goal else 0
            stable = (at_goal and at_start(np.rint(angles / TICK_RAD))
                      and env.rotation[2, 2] >= np.cos(np.deg2rad(2)))
            if waiting and not stable:
                raise Stop("Simulated arm drifted while waiting for placement")
            if stationary >= 5 and not stable:
                goal -= angles
                stationary = 0
            settled = settled + 1 if stable else 0
            record.update(settled_ticks=settled, processing_ms=1000 * (time.monotonic() - started))
            if display:
                dashboard(frame, record, "sim")
            env.advance_arm(command)
            if env.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                raise Stop("Simulation unstable during homing")
            if waiting == 10:
                mujoco.mj_forward(env.model, env.data)
                if display:
                    prompt(True)
                ball.qpos[:3] = env.data.geom_xpos[env.blade] + env.rotation @ offset
                ball.qpos[3:] = orientation
                ball.qvel[:3] = env.rotation @ velocity
                ball.qvel[3:] = spin
                mujoco.mj_forward(env.model, env.data)
                return tick + 1
        except (Exception, KeyboardInterrupt) as error:
            record.update(state="stopped", reason=str(error) or type(error).__name__)
            raise
        finally:
            log.write(json.dumps(record, allow_nan=False) + "\n")
    raise Stop("Simulated home did not settle before timeout")


def run(args, folder, controller, settings, totals):
    with (folder / "ticks.jsonl").open("x", buffering=1) as log, source(args, settings) as (sample, env):
        live = args.mode == "shadow"
        next_tick = None
        start = 0
        if args.mode == "sim" and args.home_first:
            start = prepare_simulation(env, sample, controller, log, args.dashboard)
            totals["placement_tick"] = start
        for tick in range(start, start + args.seconds * CONTROL_HZ):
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
                    if not controller.active and not at_start(errors(record["ticks"], args.start_ticks)):
                        raise Stop("Arm left recorded start before policy activation")
                elif env is not None and args.home_first and not controller.active:
                    if not at_start(np.rint(angles / TICK_RAD)):
                        raise Stop("Simulated arm left start before policy activation")
                if not np.isfinite([captured, measured]).all():
                    raise Stop("Invalid sensor clock")
                record.update(frame_s=captured, encoder_s=measured)
                clock = time.monotonic if live else lambda: captured
                command = controller.update(frame, captured, angles, measured, clock, record)
                if live and command is not None:
                    record["proposed_ticks"] = args.evidence.preview_ticks(record["proposed_offset_ticks"])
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


def compare_pose(args):
    arm = load_arm_calibration(args.file)
    manifest = json.loads(args.reference.read_text())
    target, signs = validate(manifest, args.reference.parent, arm, args.serial, partial=True)
    if target is None:
        raise Stop("A measured level recording is required")
    recording = json.loads((args.reference.parent / manifest["home"]).read_text())
    print(f"Recorded start: {manifest['home']} | {len(signs)}/5 directions | Motor output disabled", flush=True)
    panel = StartPanel(TITLE) if args.dashboard else None
    while True:
        if args.snapshot:
            path = args.snapshot
            report = json.loads(path.read_text())
        else:
            path, report = capture(arm, args.serial, args.file, None, args.reference.parent)
        if not isinstance(report, dict) or report.get("adapter_serial") != args.serial:
            raise Stop("Snapshot adapter does not match the selected recording")
        print(f"Snapshot: {path}", flush=True)
        assessment = verified_assessment(report, arm)
        values = {joint: assessment["joints"][joint]["median_ticks"] for joint in ARM_JOINTS}
        screen = return_screen(recording, arm, values)
        print("Return path (model hypothesis only):", json.dumps(screen), flush=True)
        issues = assessment["issues"]
        if issues:
            if not panel:
                raise Stop("; ".join(issues))
            print("Motion locked: " + "; ".join(issues), flush=True)
            issues = [issue.replace("from saved range boundary", f"margin (min {MIN_MARGIN})") for issue in issues]
        else:
            delta = errors(values, target)
            print(json.dumps(dict(start=target, measured=values, delta_ticks=delta.tolist(), at_start=bool(at_start(delta)))),
                  flush=True)
        if not panel:
            return
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        if not panel.show_snapshot(values, target, issues, screen=screen, offline=bool(args.snapshot)):
            if issues:
                raise Stop("; ".join(report["issues"]))
            return
        cv2.destroyWindow(TITLE)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    sim = modes.add_parser("sim", help="rendered MuJoCo closed loop, no devices")
    sim.add_argument("--seed", type=int, default=81001)
    sim.add_argument("--encoder-grid", action="store_true", help="quantize feedback and targets to single-turn ticks")
    sim.add_argument("--home-first", action="store_true", help="settle near model home before simulated placement")
    saved = modes.add_parser("replay", help="recorded camera frames, synthetic stationary joints")
    saved.add_argument("folder", type=Path)
    saved.add_argument("--start-frame", type=int, default=1)
    preflight = modes.add_parser("preflight", help="validate saved arm evidence without opening devices")
    pose = modes.add_parser("pose", help="compare a torque-off arm snapshot to the selected start; no camera or policy")
    pose.add_argument("--dashboard", action="store_true")
    pose.add_argument("--snapshot", type=Path, help="use a recorded snapshot instead of opening the arm port")
    live = modes.add_parser("shadow", help="requires measured evidence, read-only devices, no actuation")
    live.add_argument("--camera", type=int, required=True)
    for mode in (preflight, live, pose):
        mode.add_argument("--serial", required=True)
        mode.add_argument("--file", type=Path, default=DEFAULT_FILE)
        mode.add_argument("--reference", type=Path, help="override the selected reference session")
    for mode in (preflight, live):
        mode.add_argument("--start-pose", type=Path, help="checked five-joint recording; defaults to verified level home")
    for mode in (sim, saved, live):
        mode.add_argument("--output", type=Path, help="new session folder")
        mode.add_argument("--seconds", type=int, choices=range(1, 11), default=10)
        if mode is not live:
            mode.add_argument("--dashboard", action="store_true")
    live.set_defaults(dashboard=True, encoder_grid=True)
    saved.set_defaults(encoder_grid=False)
    args = parser.parse_args()
    if args.mode == "sim" and (args.home_first or args.dashboard):
        args.home_first = args.encoder_grid = True
    if getattr(args, "start_frame", 1) < 1 or getattr(args, "camera", 0) < 0 or getattr(args, "seed", 0) < 0:
        parser.error("Check frame number, camera index or seed")
    if args.mode in ("preflight", "shadow", "pose"):
        try:
            if args.reference is None:
                args.reference = default_session(args.serial)
            if args.mode == "pose":
                return args
            args.evidence = reference(args.reference, args.file, args.serial)
            args.start_ticks = args.evidence.start_ticks(args.start_pose)
        except (ValueError, TypeError, KeyError, OSError, Stop) as error:
            parser.error(f"Arm evidence rejected; no devices opened: {error}")
    return args


def main():
    args = arguments()
    if args.mode == "pose":
        try:
            compare_pose(args)
        except (ValueError, TypeError, KeyError, RuntimeError, OSError, cv2.error) as error:
            raise SystemExit(f"Read-only pose check stopped: {error}") from error
        finally:
            if args.dashboard:
                cv2.destroyAllWindows()
        return
    if args.mode == "preflight":
        print(json.dumps(dict(home_ticks=args.evidence.home, start_ticks=args.start_ticks,
                              provisional_signs=args.evidence.signs), indent=2))
        print("Saved evidence matched. No devices opened; no motion authorized.")
        return
    folder = args.output or Path("outputs/dry-run") / datetime.now().strftime(f"%Y%m%d-%H%M%S-%f-{args.mode}")
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise SystemExit(f"Cannot create new log folder: {error}") from error
    print(f"{args.mode}: motor output disabled | {folder}", flush=True)
    settings = dict(mode=args.mode, seconds=args.seconds, joints=ARM_JOINTS, hz=CONTROL_HZ, encoder_grid=args.encoder_grid,
                    motor_output=False, preview_limits=asdict(LIMITS), calibration_session=SESSION)
    totals = dict(frames=0, proposals=0, limited=0, stopped=True)
    if args.mode == "sim":
        settings["home_first"] = args.home_first
    controller = None
    try:
        actor, estimator, settings["weights"] = load_models()
        controller = Controller(actor, estimator, simulated=args.mode == "sim", encoder_grid=args.encoder_grid)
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
