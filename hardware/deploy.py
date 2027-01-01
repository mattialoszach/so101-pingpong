"""Balance on the arm (`arm`), or rehearse the same session in MuJoCo without devices (`sim`).

`arm` needs a level reading, checked joint directions and someone at the arm. It
enables torque where the supported arm already rests and then moves only the wrist
joints. Every stop leaves the servos holding their last goal until the operator
confirms that the arm is supported again. This is not an emergency stop.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from itertools import count
import json
from pathlib import Path
from queue import Empty, Full, Queue
import signal
import sys
from threading import Event, Thread
import time

import cv2
import torch

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE
from hardware.check_arm import MAX_SPREAD, follower_port
from hardware.control import (FAST_LIMITS, HOLD_TICKS, LIMITS, PERIOD, START_TICKS, TICK_RAD, Stop, ball_ready, check_time,
                              checked_digest, errors, within)
from hardware.dashboard import dashboard
from hardware.follower import GAIN_CHOICES, POSITION_GAIN, WRIST_P, Follower, glide
from hardware.guided import guided_start
from hardware.reference import DEFAULT_START, default_session, load_reference
from hardware.sag import close_to_level, correct_sag
from hardware.start_panel import TITLE, Operator, StartPanel
from hardware.wiggle import wiggle_test
from hardware.wrist_control import gains_from
from hardware.wrist_session import CONTROLLERS, WristSession, lean_acceleration, load_policy
from sim.env import BalanceEnv
from sim.model import CONTROL_HZ, GAINS, MOUNT, load_profile
from sim.wrist_env import tilt_matrix
from vision.camera import open_camera as open_device
from vision.estimator import CHECKPOINT, load_estimator
from vision.extrinsics import SIZE


SETTLE_S = 0.5
WAIT_S = 20
CHECK_S = 1.0            # during control, one motor per interval: alarm and temperature
FIRST_FRAME_S = 8.0      # opening the camera at 1920x1080 alone takes ~2-3 s on macOS
RETURN_STEP = 2          # ticks per joint per period on the slow return to level (~0.09 rad/s)
RETURN_GAP = 60          # ticks: the arm must follow the return closely


def capture_frames(index, latest, done):
    camera = None
    try:
        camera = open_device(index, settle_s=0)     # the white balance settles while the ball is placed
        while not done.is_set():
            started = time.monotonic()
            ok, frame = camera.read()
            timestamp = time.monotonic()
            if not ok or frame is None or frame.shape[1::-1] != SIZE:
                raise Stop("Expected a native 1920 x 1080 wrist frame")
            try:
                latest.put_nowait((frame, timestamp, timestamp - started))
            except Full:
                raise Stop("Camera queue overrun; discarded run") from None
    except Exception as error:
        try:
            latest.get_nowait()
        except Empty:
            pass
        latest.put_nowait(error)
    finally:
        if camera is not None:
            camera.release()


class Camera:
    def __init__(self, index):
        self.latest, self.done = Queue(maxsize=1), Event()
        self.worker = Thread(target=capture_frames, args=(index, self.latest, self.done), daemon=True)
        self.worker.start()

    def get(self, timeout):
        try:
            item = self.latest.get(timeout=timeout)
        except Empty:
            raise Stop("Camera watchdog expired") from None
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.done.set()
        self.worker.join(timeout=0.5)
        if self.worker.is_alive():
            raise Stop("Camera did not shut down within 500 ms")


@contextmanager
def open_camera(index):
    camera = Camera(index)
    try:
        yield camera
    finally:
        camera.close()


class WallClock:
    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)


def settle(follower, goal, clock):
    """While the support still carries the arm, zero requested displacement must stay put."""
    started = clock.now()
    while clock.now() - started < SETTLE_S:
        ticks, _ = follower.sample(1)
        if not within(errors(ticks, goal), MAX_SPREAD):
            raise Stop("Arm moved after torque enable while supported")
        clock.sleep(PERIOD)


def control(follower, camera, controller, clock, args, goal, log, totals):
    evidence = follower.evidence
    controller.hold_at([evidence.signs[joint] * (goal[joint] - evidence.home[joint]) * TICK_RAD
                        for joint in ARM_JOINTS])
    budget = totals["commands"] + args.seconds * CONTROL_HZ if args.seconds else float("inf")     # per attempt; 0: until stopped
    next_check, motor = clock.now(), 0
    waiting_until = clock.now() + WAIT_S
    armed = not args.dashboard              # without a window the simulated ball starts the run
    next_tick = None
    pending = []                 # (time, goals): the rest of the last move, sent before the next frame is due
    for tick in count():
        record = dict(tick=tick)
        try:
            for due, goals in pending:
                clock.sleep(max(0, due - clock.now()))
                follower.send(goals)
            pending = []
            if controller.active and totals["commands"] >= budget:
                return "time limit"
            if not controller.active and clock.now() > waiting_until:
                raise Stop(f"No ball acquired within {WAIT_S} s")
            if not controller.active:
                record["wait_left_s"] = max(0.0, waiting_until - clock.now())
            if next_tick is not None:
                clock.sleep(max(0, next_tick - clock.now()))
            limit = controller.gap_limit()
            try:
                frame, captured, read_duration = camera.get(FIRST_FRAME_S if tick == 0 else limit)
            except Stop as error:
                if tick == 0 and "watchdog" in str(error):
                    raise Stop("Wrist camera delivered no image: check it is plugged in and no other program "
                               "uses it; unplug and replug it if this repeats") from None
                raise
            record["camera_read_ms"] = 1000 * read_duration
            if tick and read_duration > limit:
                raise Stop("Camera read deadline exceeded")
            measured = clock.now()
            ticks, angles = follower.sample(1)
            started = clock.now()
            record.update(frame_s=captured, encoder_s=measured, ticks=ticks, encoder_read_ms=1000 * (started - measured))
            deadline = captured + PERIOD
            next_tick = deadline                    # from this image, so that a late cycle does not delay all later ones
            if started > deadline:
                raise Stop("Control loop missed a complete period")
            if not controller.active:
                hold_error = errors(ticks, totals["hold_ticks"])
                record["hold_error_ticks"] = hold_error.tolist()
                if not within(hold_error, HOLD_TICKS):
                    raise Stop("Arm left the hold pose before activation")
                if not close_to_level(ticks, evidence):
                    raise Stop("Arm left the corrected level pose before activation")
            command = controller.update(frame, captured, angles, measured, clock.now, record, armed=armed)
            if command is not None:
                goals = evidence.preview_ticks(record["proposed_offset_ticks"], args.limits)
                now = clock.now()
                check_time(now, captured, measured)
                if now > deadline:
                    raise Stop("Control loop deadline exceeded before sending")
                path = glide(dict(follower.goal), goals, args.substeps)
                follower.send(path[0])
                left = deadline - now               # the remaining parts must be sent before the next image is due
                pending = [(now + step * left / args.substeps, part) for step, part in enumerate(path[1:], 1)]
                controller.commit(command)
                record.update(state="sent", goal_ticks=goals, send_ms=1000 * (clock.now() - now))
                totals["commands"] += 1
                totals["limited"] += int(record["limited"])
            if controller.active and clock.now() >= next_check:
                record["temperature"] = temperature = follower.temperature(ARM_JOINTS[motor])
                totals["max_temperature"] = max(temperature, totals.get("max_temperature", 0))
                next_check, motor = clock.now() + CHECK_S, (motor + 1) % len(ARM_JOINTS)
            totals["frames"] += 1
            record["processing_ms"] = 1000 * (clock.now() - started)
            if args.dashboard:
                key = dashboard(frame, record, args.mode)
                if not controller.active:
                    ready, _ = ball_ready(record["ball"])
                    armed = ready and (armed or key == ord(" "))
        except (Exception, KeyboardInterrupt) as error:
            record.update(state="stopped", reason=str(error) or type(error).__name__)
            raise
        finally:
            if "state" in record:
                log.write(json.dumps(record, allow_nan=False) + "\n")


def healthy(follower, check_alarms, limits=LIMITS):
    """After a stop: can the session safely offer another attempt with torque on?"""
    evidence = follower.evidence
    try:
        ticks, _ = follower.sample(1)
        offsets = [evidence.signs[joint] * (ticks[joint] - evidence.home[joint]) * TICK_RAD for joint in ARM_JOINTS]
        room = [LIMITS.offset_rad] * 3 + [limits.offset_rad] * 2
        if any(abs(offset) > most for offset, most in zip(offsets, room)):
            return False, "arm outside the joint envelope"
        if check_alarms:
            for joint in ARM_JOINTS:
                follower.feedback(joint)
        return True, None
    except (Stop, OSError, RuntimeError, ValueError, KeyError) as error:
        return False, str(error) or type(error).__name__


def return_to(follower, target, clock, log):
    """Ramp every goal back to the session's level goal, a few ticks per period, watching the encoders."""
    goal = {joint: follower.goal.get(joint, target[joint]) for joint in ARM_JOINTS}
    deadline = clock.now() + 4.0
    while True:
        ticks, _ = follower.sample(1)
        log.write(json.dumps(dict(state="Returning to level", time_s=clock.now(), ticks=ticks, goal_ticks=goal)) + "\n")
        for joint in ARM_JOINTS:
            if abs(ticks[joint] - goal[joint]) > RETURN_GAP:
                raise Stop(f"{joint}: not following the return to level")
        if goal == target:
            break
        if clock.now() > deadline:
            raise Stop("Return to level timed out")
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            step = max(-RETURN_STEP, min(RETURN_STEP, target[joint] - goal[joint]))
            if step:
                follower.write(motor_id, "goal_position", goal[joint] + step, retries=1)
                goal[joint] += step
        clock.sleep(PERIOD)
    for _ in range(CONTROL_HZ // 2):            # let it settle before the sag check measures
        clock.sleep(PERIOD)
        follower.sample(1)


def attempt(follower, camera, controller, operator, clock, args, log, totals, goal, first):
    """Sag check (first attempt: support removal panel), then the wiggle test or balancing. Returns (goal, reason)."""
    home = follower.evidence.home
    if first:
        operator.prepare_trim(lambda: follower.sample(1)[0], home)
    display = None
    if args.dashboard:
        display = StartPanel(tolerance=MAX_SPREAD, mode="POWERED  /  SAG CHECK", note="Hands clear. Keep the ball off.",
                             start_label="Open camera").monitor(home)
    goal = correct_sag(follower, goal, clock, display, log, totals,
                       feedback=follower.feedback if args.mode == "arm" else None)

    def read_corrected():
        ticks, _ = follower.sample(1)
        if not within(errors(ticks, totals["hold_ticks"]), HOLD_TICKS) or not close_to_level(ticks, follower.evidence):
            raise Stop("Arm moved after sag correction")
        return ticks

    operator.hold(read_corrected, home)
    with camera() as source:
        if not args.wiggle:
            return goal, control(follower, source, controller, clock, args, goal, log, totals)
        goal, summary = wiggle_test(follower, source, goal, clock, log, args.substeps, FIRST_FRAME_S)
    totals.setdefault("wiggle_tests", []).append(summary)
    print(json.dumps(summary, indent=2), flush=True)
    return goal, summary.get("problem") or "Wiggle test complete. The arm still holds level: measure the paddle lean now"


def run(follower, camera, make_controller, operator, clock, args, log, totals):
    """Torque cycles, each with as many attempts as the operator wants; always ends holding or released."""
    supported = True
    totals.update(attempts=[], late_frames=0, coasted_frames=0)
    try:
        with camera() as source:                             # before any torque: is the wrist camera alive?
            try:
                source.get(FIRST_FRAME_S)
            except Stop:
                raise Stop("Wrist camera delivered no image before torque: check it is plugged in and no other "
                           "program uses it; unplug and replug it, then start again") from None
        while True:                                          # one torque cycle
            follower.check()
            operator.at_start(lambda: follower.sample(0)[0], follower.evidence.home)
            follower.check()
            goal = follower.enable(follower.evidence.home, operator.start_tolerance)
            totals.update(torque="on", hold_ticks=goal, registers=follower.settings)
            settle(follower, goal, clock)
            supported = False
            first = True
            while True:                                      # attempts while torque stays on
                controller = make_controller()
                commands = totals["commands"]
                try:
                    goal, reason = attempt(follower, camera, controller, operator, clock, args, log, totals, goal, first)
                except Stop as error:
                    reason = str(error) or "Stopped"
                finally:
                    controller.stop("attempt ended")
                    totals["late_frames"] += controller.late_frames
                    totals["coasted_frames"] += controller.coasted_frames
                first = False
                totals.setdefault("first_stop", reason)
                ok, problem = healthy(follower, args.mode == "arm", args.limits)
                totals["attempts"].append(dict(reason=reason, commands=totals["commands"] - commands,
                                               late_frames=controller.late_frames,
                                               coasted_frames=controller.coasted_frames,
                                               ball_waits=controller.holds,
                                               retry_offered=ok, health=problem))
                totals["reason"] = reason
                print(f"Attempt {len(totals['attempts'])}: {reason} | {totals['commands'] - commands} commands", flush=True)
                if operator.after_run(reason, ok, problem) != "again":
                    break
                return_to(follower, goal, clock, log)
            follower.release()                               # the operator confirmed the support carries the arm
            supported = True
            totals["torque"] = "released"
            failed = follower.restore_gains()
            totals["gains_restored"] = not failed
            if failed or not operator.again_after_release():
                break
            operator.start_tolerance = START_TICKS              # re-enable wherever the supported arm rests
        return totals.get("reason", "Operator exit")
    except (Exception, KeyboardInterrupt) as error:
        totals["first_stop"] = totals.get("first_stop") or str(error) or type(error).__name__
        totals["reason"] = str(error) or type(error).__name__
        raise
    finally:
        try:
            if follower.energized:
                totals["torque"] = "on"
                if supported:
                    follower.release()
                else:
                    operator.release(follower, totals.get("reason", "Session ended"))
                totals["torque"] = "released"
        finally:
            if (follower.gains or follower.damping) and not follower.energized:
                failed = follower.restore_gains()
                totals["gains_restored"] = not failed
                if failed:
                    print(f"Position gain not restored on {failed}; power-cycle the motors to reset it.", flush=True)
            elif follower.settings:
                totals["gains_restored"] = not follower.gains


def arm_session(args, controller, log, totals):
    import rustypot

    model, definition = rustypot.find_model("sts3215")
    if model != 777:
        raise Stop("Unexpected follower model")
    port = follower_port(args.serial)
    with rustypot.Bus(port, 1_000_000, 0.02, {motor_id: definition for motor_id in range(1, 6)}) as bus:
        follower = Follower(bus, args.evidence, model, args.gain)
        operator = Operator(args.window)
        return run(follower, lambda: open_camera(args.camera), controller, operator, WallClock(), args, log, totals)


def rehearsal_session(args, controller, log, totals):
    from hardware.rehearsal import Bus, SimOperator, World, evidence, open_camera as sim_camera, with_compute_time

    world = World(args.seed, flip=args.flip, camera_gaps=args.camera_gaps, camera_delay_s=args.camera_delay_ms / 1000,
                  detection_drop=args.drop_detections, lean_deg=args.lean_deg)
    try:
        follower = Follower(Bus(world, evidence().arm), evidence(), gain=args.gain)
        operator = SimOperator(world, args.dashboard, args.attempts)
        return run(follower, lambda: sim_camera(world), with_compute_time(controller, world), operator, world, args, log,
                   totals)
    finally:
        totals["sim"] = world.summary()


def load_controller(args):
    """A function that makes a fresh controller for every attempt, and what it was made of."""
    torch.set_num_threads(1)
    learned, trained_gains, hashes = load_policy(args.controller)       # a policy needs the filter it was trained with
    gains = replace(gains_from(trained_gains or json.loads(args.gains.read_text())["gains"]), delay=args.camera_delay_periods)
    options = dict(tilt=tilt_matrix(BalanceEnv(load_profile(MOUNT))), gains=gains, wait_for_ball=args.lost_ball == "wait",
                   **learned)
    if args.right_low is not None:
        options.update(lean=lean_acceleration(args.right_low, args.tip_low), lean_error=float(lean_acceleration(0, 0.5)[1]))
    weights = {CHECKPOINT.name: checked_digest(CHECKPOINT), **hashes}
    estimator = load_estimator()
    settings = dict(weights=weights, controller=args.controller, lost_ball=args.lost_ball, gains=asdict(gains),
                    right_low_deg=args.right_low, tip_low_deg=args.tip_low)
    return lambda: WristSession(estimator, **options), settings


def interrupt(signum, frame):
    raise KeyboardInterrupt


def confirm(args):
    print(f"POWERED CONTROL of IDs 1-5 via adapter {args.serial}. The program WILL move the arm.")
    print("  - Tested physical motor-power cutoff within reach. Q, Esc and Ctrl+C are NOT emergency stops.")
    print("  - Base secured. Arm resting unchanged on its support. Ball off the paddle.")
    print("  - People, cables and the taped jaw clear of the arm. No other motor program running.")
    print(f"  - At most ±{args.limits.target_offset_rad} rad on the two wrist joints around the level pose, "
          + (f"{args.seconds} s of control." if args.seconds else "NO TIME LIMIT: Q or Esc ends the run."))
    print(f"  - Controller: {args.controller}")
    print("  - After Open camera: place ball, withdraw hands, then press SPACE in the camera window.")
    args.window.authorize(args.limits.target_offset_rad)
    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, interrupt)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    arm = modes.add_parser("arm", help="powered session on the arm; attended terminal required")
    arm.add_argument("--serial", help="USB serial number (default: the selected adapter)")
    arm.add_argument("--camera", type=int, default=0)
    arm.add_argument("--file", type=Path, default=DEFAULT_FILE, help="LeRobot calibration of the arm")
    sim = modes.add_parser("sim", help="the same session against MuJoCo; no devices")
    sim.add_argument("--seed", type=int, default=81000)
    sim.add_argument("--dashboard", action="store_true", help="show the operator panels and the camera window")
    sim.add_argument("--attempts", type=int, default=1, help="scripted operator: attempts before releasing")
    sim.add_argument("--lean-deg", type=float, default=0.0, help="unseen paddle lean, in a direction set by the seed")
    sim.add_argument("--camera-delay-ms", type=float, default=43.0, help="age of an image when it arrives")
    sim.add_argument("--camera-gaps", action="store_true", help="drop one frame in 37, as the real camera does")
    sim.add_argument("--drop-detections", type=float, default=0.0, help="chance that an image shows no ball")
    sim.add_argument("--flip", choices=ARM_JOINTS, help="simulate a wrong direction label on one joint")
    for mode, seconds, lost_ball in ((arm, 2, "wait"), (sim, 10, "stop")):
        mode.add_argument("--controller", choices=tuple(CONTROLLERS), default="classic",
                          help="rl-fast moves farther and faster than the others")
        mode.add_argument("--seconds", type=int, choices=range(61), metavar="0-60", default=seconds,
                          help="time limit after the start; 0 runs until Q or Esc")
        mode.add_argument("--lost-ball", choices=("wait", "stop"), default=lost_ball,
                          help="hold the pose until the ball is back, or end the run")
        mode.add_argument("--wiggle", action="store_true",
                          help="measure the camera delay with a small wrist motion instead of balancing; no ball")
        mode.add_argument("--camera-delay-periods", type=int, choices=range(1, 7), default=1,
                          help="measured image age in 33 ms periods")
        mode.add_argument("--right-low", type=float, help="degrees the right side is low, seen from the handle")
        mode.add_argument("--tip-low", type=float, help="degrees the tip is low")
        mode.add_argument("--gains", type=Path, default=GAINS, help="for the classic controller")
        mode.add_argument("--gain", type=int, choices=GAIN_CHOICES, default=POSITION_GAIN,
                          help=f"servo P of pan, shoulder and elbow; the wrist runs at {WRIST_P}")
        mode.add_argument("--substeps", type=int, choices=range(1, 6), default=4,
                          help="split each 30 Hz goal change into this many smaller ones")
        mode.add_argument("--output", type=Path, help="new session folder")
    arm.set_defaults(dashboard=True)
    parser.set_defaults(window=None)
    args = parser.parse_args()
    if (args.right_low is None) != (args.tip_low is None):
        parser.error("Give both --right-low and --tip-low")
    args.limits = FAST_LIMITS if args.controller == "rl-fast" else LIMITS
    if args.mode == "sim":
        if args.seed < 0:
            parser.error("Seed must be nonnegative")
        return args
    if args.camera < 0:
        parser.error("Expected a nonnegative camera index")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("Powered control requires an attended terminal")
    try:
        from hardware.setup_window import SetupWindow

        args.serial = args.serial or json.loads(DEFAULT_START.read_text())["adapter_serial"]
        args.window = SetupWindow(args.serial, args.camera, args.seconds or "until stopped", args.controller)
        args.reference = guided_start(default_session(args.serial), args.file, args.serial, args.window)
        args.evidence = load_reference(args.reference, args.file, args.serial)
    except (KeyboardInterrupt, EOFError):
        parser.exit(1, "Canceled before powered control. No motor commands sent.\n")
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
        if args.window is not None:
            args.window.error(f"Setup stopped. No motor commands sent.\n\n{error}")
        parser.exit(1, f"Arm evidence rejected; no motor commands sent: {error}\n"
                       "Run `uv run --locked python -m hardware.reference` for the next measurement.\n")
    return args


def main():
    args = arguments()
    folder = args.output or Path("outputs/deploy") / datetime.now().strftime(f"%Y%m%d-%H%M%S-%f-{args.mode}")
    settings = dict(mode=args.mode, seconds=args.seconds, hz=CONTROL_HZ, limits=asdict(args.limits), position_gain=args.gain,
                    substeps=args.substeps, calibration_session=load_profile(MOUNT)["wrist_camera"]["session"])
    if args.mode == "arm":
        evidence = args.evidence
        settings.update(reference=str(args.reference), home_ticks=evidence.home, signs=evidence.signs,
                        adapter_serial=evidence.serial, camera=args.camera)
    totals = dict(frames=0, commands=0, limited=0, torque="never enabled", stopped=True)
    try:
        controller, settings["controller"] = load_controller(args)
        if args.mode == "arm":
            confirm(args)
        folder.mkdir(parents=True, exist_ok=False)
        print(f"{args.mode}: powered session | {folder}", flush=True)
        if args.dashboard:
            cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
            cv2.waitKey(1)
        session = arm_session if args.mode == "arm" else rehearsal_session
        with (folder / "ticks.jsonl").open("x", buffering=1) as log:
            totals["reason"] = session(args, controller, log, totals)
        totals["stopped"] = False
    except KeyboardInterrupt:
        totals["reason"] = "Operator interrupt"
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, cv2.error) as error:
        totals["reason"] = str(error) or type(error).__name__
    finally:
        if args.dashboard:
            cv2.destroyAllWindows()
        if folder.is_dir():
            with (folder / "summary.json").open("x") as stream:
                json.dump(dict(settings=settings, **totals), stream, indent=2, allow_nan=False)
    print(json.dumps(totals, indent=2))
    if args.mode == "arm" and totals["torque"] != "released" and totals["torque"] != "never enabled":
        print("TORQUE MAY STILL BE ON. Cut motor power before touching the arm.")
    if args.window is not None:
        args.window.finish(totals)
        args.window.root.destroy()
    if totals["stopped"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
