"""Powered SO-101 balancing from the selected level start, or a MuJoCo rehearsal of it.

`arm` needs complete level and direction evidence and an attended terminal. It
enables torque where the supported arm already rests, then sends bounded policy
goals to IDs 1-5 only. Every stop leaves the servos holding their last goal
until the operator confirms the arm is supported again. Not an emergency stop.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from itertools import count
import json
from pathlib import Path
from queue import Empty, Queue
import signal
import sys
from threading import Event, Thread
import time

import cv2

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE
from hardware.check_arm import MAX_SPREAD, follower_port, read, verify
from hardware.control import FAST_LIMITS, IDLE_GAP_S, LATE_FRAME_S, LATE_SPACING_S, LIMITS, ball_ready, PERIOD, TICK_RAD, Controller, Stop, check_time, load_models
from hardware.dry_run import dashboard
from hardware.guided import guided_start
from hardware.reference import DEFAULT_START, default_session
from hardware.sag import MAX_TRIM, close_to_level, correct_sag
from hardware.shadow import capture_frames, reference
from hardware.start_panel import StartPanel, at_start, errors
from hardware.wrist_session import CONTROLLERS, WRIST_D, WRIST_P, WristSession, lean_acceleration, load_actor
from sim.model import CONTROL_HZ
from sim.train_estimator import POLICY
from vision.tracking import SESSION


TITLE = "SO-101  |  POWERED  |  Torque on IDs 1-5"
HOLD_TICKS = 20         # ~0.03 rad: training episodes start within ±0.03 rad of home
START_TICKS = 20        # placed by hand near the recorded start; torque holds wherever it rests
TORQUE_LIMIT = 700      # RAM, per mille of rated torque; never raised above the present value
GOAL_SPEED = 977        # RAM, steps/s (~1.5 rad/s): servo-side cap below the 2 rad/s stop
ACCELERATION = 254      # RAM, 100 steps/s² (~39 rad/s²): below the 60 rad/s² stop
SETTLE_S = 0.5
WAIT_S = 20
CHECK_S = 1.0            # during control, one motor per interval: alarm and temperature
MAX_TEMPERATURE = 55     # deg C, stops the run; the servo's own limit is higher
FIRST_FRAME_S = 8.0      # opening the camera at 1920x1080 alone takes ~2-3 s on macOS
# LeRobot leaves every SO-101 servo at P=16. On December 23 the shoulder then held
# 13-22 ticks low at ~10% load and ignored a further 8-tick goal change; at P=32 it
# ignored a 30-tick error at 25% load. Load rises ~0.27 per mille per tick per unit
# of P (~0.52 Nm/rad per P), below the 30 Nm/rad the policy saw in training until
# P≈64. IDs 1-5 run at the session gain only: written with the EEPROM
# lock set (not saved at power-off) and restored after torque release.
POSITION_GAIN = 32                  # default: Feetech factory value
GAIN_CHOICES = (32, 64, 96, 128)
GAIN_JOINTS = ARM_JOINTS          # all five: at P=16 even frictionless pan/roll broke balance in rehearsal
WRITABLE = ("torque_limit", "acceleration", "goal_speed", "goal_position", "torque_enable", "lock", "p_coefficient",
            "d_coefficient")
D_RANGE = (8, 128)       # step-test sweep only; restored after release


def glide(previous, target, substeps):
    """Evenly spaced integer goals from one validated goal to the next, ending exactly on the target."""
    return [{joint: previous[joint] + round((target[joint] - previous[joint]) * step / substeps) for joint in target}
            for step in range(1, substeps + 1)]


class Follower:
    """IDs 1-5 through RAM control registers only. The gripper is never addressed."""

    def __init__(self, bus, evidence, model=777, gain=POSITION_GAIN, wrist=None):
        if gain not in GAIN_CHOICES:
            raise Stop(f"Position gain {gain} not in {GAIN_CHOICES}")
        self.bus, self.evidence, self.model, self.gain = bus, evidence, model, gain
        self.wrist = wrist       # (P, D) for flex and roll instead of the session gain
        self.energized = False
        self.settings = {}
        self.gains = {}  # joint -> (original p_coefficient, original lock) while raised
        self.goal = {}   # last acknowledged goal per joint
        self.damping = {}  # joint -> original d_coefficient while changed

    def check(self):
        verify(self.bus, self.evidence.arm, self.model)
        for motor_id in range(1, 6):
            if read(self.bus, motor_id, "angular_resolution") != 1:
                raise Stop(f"Motor {motor_id}: expected single-turn encoder resolution")

    def sample(self, torque):
        return self.evidence.sample(self.bus, torque)

    def feedback(self, joint):
        motor_id = self.evidence.arm[joint].id
        values = {key: read(self.bus, motor_id, key, retries=0) for key in
                  ("status", "present_load", "present_current", "present_voltage", "present_temperature")}
        if values["status"]:
            raise Stop(f"{joint}: servo alarm during sag check ({values['status']})")
        return values

    def temperature(self, joint):
        """One quick health reading during control."""
        motor_id = self.evidence.arm[joint].id
        try:
            alarm, value = (read(self.bus, motor_id, key, retries=0) for key in ("status", "present_temperature"))
        except ValueError as error:
            raise Stop(str(error)) from error
        if alarm:
            raise Stop(f"{joint}: servo alarm ({alarm})")
        if value >= MAX_TEMPERATURE:
            raise Stop(f"{joint}: {value} °C, let the motors cool down")
        return value

    def write(self, motor_id, register, value, *, retries=0):
        """Zero retries in the control loop. Setup writes on the supported arm pass
        retries=1: each is idempotent and read back before the session continues."""
        if motor_id not in range(1, 6) or register not in WRITABLE:
            raise Stop("Writes are limited to RAM control registers on IDs 1-5")
        if register == "p_coefficient" and not (ARM_JOINTS[motor_id - 1] in GAIN_JOINTS and 1 <= value <= self.gain):
            raise Stop(f"Motor {motor_id}: position gain {value} outside the session limit")
        if register == "d_coefficient" and not D_RANGE[0] <= value <= D_RANGE[1]:
            raise Stop(f"Motor {motor_id}: damping {value} outside {D_RANGE}")
        try:
            status = self.bus.write_register_with_error(motor_id, register, value, retries=retries)
        except (OSError, RuntimeError, ValueError) as error:
            raise Stop(f"Motor {motor_id} {register}: {error}") from error
        if status:
            raise Stop(f"Motor {motor_id} {register}: error status 0x{status:02x}")
        if register == "goal_position":
            self.goal[ARM_JOINTS[motor_id - 1]] = value

    def enable(self, start, tolerance=START_TICKS):
        """Hold the supported pose: cap RAM limits, goal = present position, then torque on."""
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            original = read(self.bus, motor_id, "torque_limit")
            if not 1 <= original <= 1000:
                raise Stop(f"{joint}: invalid torque limit {original}")
            limits = dict(torque_limit=min(original, TORQUE_LIMIT), acceleration=ACCELERATION, goal_speed=GOAL_SPEED)
            for register, value in limits.items():
                self.write(motor_id, register, value, retries=1)
                if read(self.bus, motor_id, register) != value or read(self.bus, motor_id, "torque_enable") != 0:
                    raise Stop(f"{joint}: {register} not acknowledged or torque changed")
            self.settings[joint] = dict(original_torque_limit=original, **limits)
        self.raise_gains()
        goal = {}
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            position = read(self.bus, motor_id, "present_position", retries=0)
            if abs(position - start[joint]) > tolerance:
                raise Stop(f"{joint}: too far from the recorded start")
            self.energized = True  # a goal write alone can energize the servo
            self.write(motor_id, "goal_position", position, retries=1)
            if read(self.bus, motor_id, "goal_position") != position:
                raise Stop(f"{joint}: goal not acknowledged")
            goal[joint] = position
        for motor_id in range(1, 6):
            self.write(motor_id, "torque_enable", 1)
        self.sample(1)
        return goal

    def raise_gains(self):
        """Torque still off: lock EEPROM saving, then set P on the gravity-loaded joints. Never lowers a gain."""
        for joint in GAIN_JOINTS:
            motor_id = self.evidence.arm[joint].id
            original, lock = read(self.bus, motor_id, "p_coefficient"), read(self.bus, motor_id, "lock")
            if not 1 <= original <= 254:
                raise Stop(f"{joint}: invalid position gain {original}")
            softer = self.wrist if joint in ("wrist_flex", "wrist_roll") else None
            gain = max(original, softer[0] if softer else self.gain)
            self.settings[joint].update(original_p_coefficient=original, original_lock=lock, p_coefficient=gain)
            if gain == original:
                continue
            self.gains[joint] = (original, lock)
            if lock != 1:
                self.write(motor_id, "lock", 1, retries=1)
                if read(self.bus, motor_id, "lock") != 1:
                    raise Stop(f"{joint}: EEPROM lock not acknowledged; gain left unchanged")
            self.write(motor_id, "p_coefficient", gain, retries=1)
            if read(self.bus, motor_id, "p_coefficient") != gain or read(self.bus, motor_id, "torque_enable") != 0:
                raise Stop(f"{joint}: position gain not acknowledged or torque changed")
            if softer:
                self.set_pd(joint, *softer)
                self.settings[joint]["d_coefficient"] = softer[1]

    def set_pd(self, joint, p, d):
        """Step-test sweep: RAM P and D on one joint. Needs the EEPROM lock that raise_gains set."""
        if joint not in self.gains:
            raise Stop(f"{joint}: gain sweep needs the session's raised gain and EEPROM lock")
        motor_id = self.evidence.arm[joint].id
        if joint not in self.damping:
            self.damping[joint] = read(self.bus, motor_id, "d_coefficient")
        for register, value in (("p_coefficient", p), ("d_coefficient", d)):
            self.write(motor_id, register, value, retries=1)
            if read(self.bus, motor_id, register) != value:
                raise Stop(f"{joint}: {register} {value} not acknowledged")

    def restore_gains(self):
        """After torque-off: put back the original D, P and lock. Failure is reported, not raised."""
        failed = []
        for joint, original in list(self.damping.items()):
            motor_id = self.evidence.arm[joint].id
            try:
                self.bus.write_register_with_error(motor_id, "d_coefficient", original, retries=1)
                if read(self.bus, motor_id, "d_coefficient") == original:
                    del self.damping[joint]
                    continue
            except (OSError, RuntimeError, ValueError):
                pass
            failed.append(joint)
        for joint, (original, lock) in list(self.gains.items()):
            motor_id = self.evidence.arm[joint].id
            try:
                self.bus.write_register_with_error(motor_id, "p_coefficient", original, retries=1)
                if lock != 1:
                    self.bus.write_register_with_error(motor_id, "lock", lock, retries=1)
                if read(self.bus, motor_id, "p_coefficient") == original:
                    del self.gains[joint]
                    continue
            except (OSError, RuntimeError, ValueError):
                pass
            failed.append(joint)
        return failed

    def send(self, goals):
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            self.write(motor_id, "goal_position", goals[joint])

    def release(self):
        failed = []
        for motor_id in range(1, 6):
            for _ in range(2):
                try:
                    status = self.bus.write_register_with_error(motor_id, "torque_enable", 0, retries=0)
                    if not status and read(self.bus, motor_id, "torque_enable", retries=0) == 0:
                        break
                except (KeyboardInterrupt, OSError, RuntimeError, ValueError):
                    continue
            else:
                failed.append(motor_id)
        if failed:
            raise Stop(f"CUT MOTOR POWER NOW: torque-off not verified on IDs {failed}")
        self.energized = False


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


class Operator:
    """Attended steps with explicit release via the guide or terminal fallback."""

    start_tolerance = START_TICKS
    window = None

    def at_start(self, read, start):
        StartPanel(TITLE, tolerance=self.start_tolerance, mode="POWERED  /  TORQUE OFF", note="Arm on its support, ball removed.",
                   start_label="Enable torque", footer="Hold current pose; movement possible    /    "
                   "Q or Esc to exit    /    Not a physical E-stop").wait(start, read=read)

    def prepare_trim(self, read, home):
        StartPanel(TITLE, tolerance=MAX_TRIM, mode="POWERED  /  SUPPORT REMOVAL",
                   note="Support out. Ball off. Hands clear.", start_label="Check & correct sag",
                   footer="Clicking may move the arm up to 26 ticks per pitch joint.    /    Q or Esc to stop").wait(
                       home, read=read, timeout=30)

    def hold(self, read, goal, *, corrected=False, label="Open camera"):
        note = "Check paddle is level. Hands clear." if corrected else "Remove the support; then start."
        StartPanel(TITLE, tolerance=MAX_SPREAD if corrected else HOLD_TICKS, mode="POWERED  /  HOLDING", note=note,
                   start_label=label, footer="Torque on    /    Q or Esc: stop, then release    /    "
                   "Not a physical E-stop").wait(goal, read=read, timeout=30)

    def after_run(self, reason, retry, problem):
        """'again' (torque stays on, arm returns to level) or 'release' (support already back in place)."""
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        if self.window is not None:
            try:
                return self.window.after_run(reason, retry, problem)
            except Exception as error:
                print(f"Guide window unavailable: {error}. Use the terminal.", flush=True)
        print(f"\nRun ended: {reason}. Servos hold their last goal with torque ON.", flush=True)
        while True:
            try:
                answer = input("Type AGAIN (ball off, hands clear) or RELEASE (support in place): " if retry
                               else "Fault: replace the support, then type RELEASE: ").strip().upper()
            except (KeyboardInterrupt, EOFError):
                raise Stop("Torque left ON: cut motor power before touching the arm") from None
            if answer == "RELEASE" or (retry and answer == "AGAIN"):
                return answer.lower()

    def again_after_release(self):
        if self.window is not None:
            try:
                return self.window.again_after_release()
            except Exception:
                pass
        try:
            return input("Torque off. Type AGAIN to enable torque again, Enter to exit: ").strip().upper() == "AGAIN"
        except (KeyboardInterrupt, EOFError):
            return False

    def release(self, follower, reason):
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("\nPolicy stopped. Servos hold their last goal with torque ON.", flush=True)
        print("Put the support back under the arm with hands clear of the joints, or cut motor power.")
        if self.window is not None:
            try:
                self.window.release(reason)
            except Exception as error:
                print(f"Release window unavailable: {error}. Use the terminal or cut motor power.", flush=True)
            else:
                follower.release()
                return
        while True:
            try:
                answer = input("Type RELEASE once the arm rests on its support: ")
            except (KeyboardInterrupt, EOFError):
                raise Stop("Torque left ON: cut motor power before touching the arm") from None
            if answer == "RELEASE":
                follower.release()
                return


def settle(follower, goal, clock):
    """While the support still carries the arm, zero requested displacement must stay put."""
    started = clock.now()
    while clock.now() - started < SETTLE_S:
        ticks, _ = follower.sample(1)
        if not at_start(errors(ticks, goal), MAX_SPREAD):
            raise Stop("Arm moved after torque enable while supported")
        clock.sleep(PERIOD)


def control(follower, camera, controller, clock, args, goal, log, totals):
    evidence = follower.evidence
    controller.hold_at([evidence.signs[joint] * (goal[joint] - evidence.home[joint]) * TICK_RAD
                        for joint in ARM_JOINTS])
    budget = totals["commands"] + args.seconds * CONTROL_HZ if args.seconds else float("inf")     # per attempt; 0: until stopped
    next_check, motor = clock.now(), 0
    waiting_until = clock.now() + WAIT_S
    armed = args.mode == "sim" and not args.dashboard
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
                if not at_start(hold_error, HOLD_TICKS):
                    raise Stop("Arm left the hold pose before activation")
                if args.correct_sag and not close_to_level(ticks, evidence):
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
            if controller.active and (args.mode == "arm" or args.servo == "measured") and clock.now() >= next_check:
                record["temperature"] = temperature = follower.temperature(ARM_JOINTS[motor])
                totals["max_temperature"] = max(temperature, totals.get("max_temperature", 0))
                next_check, motor = clock.now() + CHECK_S, (motor + 1) % len(ARM_JOINTS)
            totals["frames"] += 1
            record["processing_ms"] = 1000 * (clock.now() - started)
            if args.dashboard:
                key = dashboard(frame, record, args.mode, powered=True, title=TITLE)
                if not controller.active:
                    ready, _ = ball_ready(record["ball"])
                    armed = ready and (armed or key == ord(" "))
        except (Exception, KeyboardInterrupt) as error:
            record.update(state="stopped", reason=str(error) or type(error).__name__)
            raise
        finally:
            if "state" in record:
                log.write(json.dumps(record, allow_nan=False) + "\n")


RETURN_STEP = 2          # ticks per joint per period on the slow return to level (~0.09 rad/s)
RETURN_GAP = 60          # ticks: the arm must follow the return closely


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
    """Sag check (first attempt: support removal panel), camera, policy. Returns (goal, reason)."""
    home = follower.evidence.home
    if args.correct_sag:
        if first:
            operator.prepare_trim(lambda: follower.sample(1)[0], home)
        panel = StartPanel(TITLE, tolerance=MAX_SPREAD, mode="POWERED  /  SAG CHECK",
                           note="Hands clear. Keep the ball off.", start_label="Open camera",
                           footer="Torque on    /    Q or Esc to stop    /    Not a physical E-stop")
        if args.dashboard:
            cv2.setMouseCallback(TITLE, panel.mouse)
        goal = correct_sag(follower, goal, clock, panel.monitor(home) if args.dashboard else None, log, totals,
                           feedback=follower.feedback if args.mode == "arm" else None)

        def read_corrected():
            ticks, _ = follower.sample(1)
            if not at_start(errors(ticks, totals["hold_ticks"]), HOLD_TICKS) or not close_to_level(ticks, follower.evidence):
                raise Stop("Arm moved after sag correction")
            return ticks

        operator.hold(read_corrected, home, corrected=True, label="Start step test" if args.identify else "Open camera")
    else:
        operator.hold(lambda: follower.sample(1)[0], goal, label="Start step test" if args.identify else "Open camera")
    if args.wiggle:
        from hardware.wiggle import wiggle_test
        with camera() as source:
            goal, summary = wiggle_test(follower, source, goal, clock, log, args.substeps, FIRST_FRAME_S)
        totals.setdefault("wiggle_tests", []).append(summary)
        print(json.dumps(summary, indent=2), flush=True)
        if summary.get("problem"):
            return goal, summary["problem"]
        return goal, "Wiggle test complete. The arm still holds level: measure the paddle lean now"
    if args.identify:
        from hardware.servo_id import step_test
        if args.motion:
            from hardware.servo_id import motion_test
            goal, summary = motion_test(follower, goal, clock, log, args.sweep, args.substeps)
            totals.setdefault("motion_tests", []).append(summary)
            return goal, "Motion test complete"
        goal, summary = step_test(follower, goal, clock, log, settings=args.sweep)
        totals.setdefault("step_tests", []).append(summary)
        return goal, "Step test complete"
    with camera() as source:
        return goal, control(follower, source, controller, clock, args, goal, log, totals)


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
                                               ball_waits=getattr(controller, "holds", 0),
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
        follower = Follower(bus, args.evidence, model, args.gain, args.wrist_pd)
        operator = Operator()
        operator.start_tolerance = args.start_tolerance
        operator.window = args.window
        return run(follower, lambda: open_camera(args.camera), controller, operator, WallClock(), args, log, totals)


def rehearsal_session(args, controller, log, totals):
    from hardware.rehearsal import Bus, SimOperator, World, evidence, open_camera as sim_camera, with_compute_time

    world = World(args.seed, flip=args.flip, camera_gaps=args.camera_gaps, level_start=args.correct_sag,
                  servo=args.servo, camera_delay_s=args.camera_delay_ms / 1000, detection_drop=args.drop_detections,
                  lean_deg=args.lean_deg, moving_view=args.wiggle or args.controller != "policy")
    try:
        follower = Follower(Bus(world, evidence().arm), evidence(), gain=args.gain, wrist=args.wrist_pd)
        controller = with_compute_time(controller, world)
        return run(follower, lambda: sim_camera(world), controller, SimOperator(world, args.dashboard, args.attempts), world,
                   args, log, totals)
    finally:
        totals["sim"] = world.summary()


def wrist_options(args, trained_gains=None):
    """`trained_gains`: a learned policy needs the motion filter it was trained with."""
    from dataclasses import replace

    from hardware.wrist_control import gains_from
    from sim.env import BalanceEnv
    from sim.model import load_profile
    from sim.wrist_env import tilt_matrix
    from vision.tracking import PROFILE

    gains = gains_from(trained_gains or json.loads(args.gains.read_text())["gains"])
    if args.camera_delay_periods:
        gains = replace(gains, delay=args.camera_delay_periods)
    options = dict(tilt=tilt_matrix(BalanceEnv(load_profile(PROFILE))), gains=gains)
    if args.right_low is not None:
        options.update(lean=lean_acceleration(args.right_low, args.tip_low),
                       lean_error=float(lean_acceleration(0, 0.5)[1]))
    return options


def interrupt(signum, frame):
    raise KeyboardInterrupt


def confirm(args):
    print(f"POWERED CONTROL of IDs 1-5 via adapter {args.serial}. The program WILL move the arm.")
    print("  - Tested physical motor-power cutoff within reach. Q, Esc and Ctrl+C are NOT emergency stops.")
    print("  - Base secured. Arm resting unchanged on its support. Ball off the paddle.")
    print("  - People, cables and the taped jaw clear of the arm. No other motor program running.")
    print(f"  - At most ±{args.limits.target_offset_rad} rad per joint around the level pose, "
          + (f"{args.seconds} s of control." if args.seconds else "NO TIME LIMIT: Q or Esc ends the run."))
    print(f"  - Controller: {args.controller}")
    print("  - After Open camera: place ball, withdraw hands, then press SPACE in the camera window.")
    if args.window is not None:
        args.window.authorize(args.limits.target_offset_rad)
    elif input("Type BALANCE for the powered session: ") != "BALANCE":
        raise SystemExit("Canceled before opening the port.")
    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, interrupt)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    arm = modes.add_parser("arm", help="powered session on the follower; attended terminal required")
    arm.add_argument("--serial", help="verified USB serial (guided mode defaults to the selected adapter)")
    arm.add_argument("--camera", type=int, required=True)
    arm.add_argument("--file", type=Path, default=DEFAULT_FILE)
    arm.add_argument("--reference", type=Path, help="override the selected reference session")
    arm.add_argument("--guided", action="store_true", help="open the desktop guide for direction checks and level setup")
    sim = modes.add_parser("sim", help="rehearse the same session against MuJoCo stand-ins; no devices")
    sim.add_argument("--seed", type=int, default=81000)
    sim.add_argument("--flip", choices=ARM_JOINTS, help="simulate a wrong direction label on one joint")
    sim.add_argument("--camera-gaps", action="store_true", help="drop one frame in 37, as logged on December 23")
    sim.add_argument("--correct-sag", action="store_true", help="rehearse the guided load correction from level")
    sim.add_argument("--dashboard", action="store_true", help="show the operator panels and dashboard")
    sim.add_argument("--attempts", type=int, default=1, help="scripted operator: attempts before releasing")
    sim.add_argument("--drop-detections", type=float, default=0.0,
                     help="probability that a rendered frame shows no ball (detector miss)")
    sim.add_argument("--camera-delay-ms", type=float, default=0.0,
                     help="image shows the ball this long before its host timestamp (exposure-to-read latency)")
    sim.add_argument("--lean-deg", type=float, default=0.0, help="unseen paddle lean, in a direction set by the seed")
    sim.add_argument("--servo", choices=("model", "measured"), default="model",
                     help="training servo model, or pitch joints fitted to the December 23 sag runs")
    for mode in (arm, sim):
        mode.add_argument("--controller", choices=("policy", *CONTROLLERS), default="policy",
                          help="policy: trained, five joints. On two wrist joints: wrist (classic), rl-* (learned; "
                               "rl-fast moves farther and faster)")
        mode.add_argument("--gains", type=Path, default=Path("configs/wrist-gains-neck.json"),
                          help="for --controller wrist")
        mode.add_argument("--camera-delay-periods", type=int, choices=range(1, 7),
                          help="wrist: measured image age in 33 ms periods (default: the tuned value)")
        mode.add_argument("--right-low", type=float, help="wrist: degrees the right side is low, seen from the handle")
        mode.add_argument("--tip-low", type=float, help="wrist: degrees the tip is low")
        mode.add_argument("--wiggle", action="store_true",
                          help="after the sag check, measure the camera delay with a small wrist motion; no ball")
        mode.add_argument("--identify", action="store_true",
                          help="after the sag check, run the servo step test instead of the camera and policy")
        mode.add_argument("--motion", action="store_true",
                          help="with --identify: slow sine per joint, 30 Hz jumps against smoothed goals")
        mode.add_argument("--substeps", type=int, choices=range(1, 6), default=4,
                          help="split each 30 Hz goal change into this many smaller ones; 1 sends plain jumps")
        mode.add_argument("--sweep", type=lambda text: [tuple(map(int, item.split(":"))) for item in text.split(",")],
                          help="with --identify: P:D settings to step-test in turn, e.g. 96:32,64:32,64:64")
        mode.add_argument("--policy", type=Path, default=POLICY,
                          help="checksummed policy in weights/ (default: the bundled recovery policy)")
        mode.add_argument("--predict-ms", type=float, default=0.0,
                          help="extrapolate the ball by this camera age before the policy sees it (0-200)")
        mode.add_argument("--gain", type=int, choices=GAIN_CHOICES, default=POSITION_GAIN,
                          help="session P on IDs 1-5 (restored on release)")
    for mode, default in ((arm, "wait"), (sim, "stop")):
        mode.add_argument("--lost-ball", choices=("wait", "stop"), default=default,
                          help="wrist controllers: hold the pose until the ball is back, or end the run")
    for mode, default in ((arm, 2), (sim, 10)):
        mode.add_argument("--seconds", type=int, choices=range(61), metavar="0-60", default=default,
                          help="control budget after the controller starts; 0 runs until Q or Esc; policy: 1-10")
        mode.add_argument("--output", type=Path, help="new session folder")
    arm.set_defaults(dashboard=True)
    parser.set_defaults(start_tolerance=START_TICKS, window=None)
    args = parser.parse_args()
    if args.controller == "policy" and not 1 <= args.seconds <= 10:
        parser.error("The five-joint policy runs 1-10 s")
    if (args.right_low is None) != (args.tip_low is None):
        parser.error("Give both --right-low and --tip-low")
    if args.wiggle and args.identify:
        parser.error("Choose either --wiggle or --identify")
    wrist = args.controller != "policy" or args.wiggle
    args.wrist_pd = (WRIST_P, WRIST_D) if wrist else None
    args.limits = FAST_LIMITS if (CONTROLLERS.get(args.controller) or (None, None, False))[2] else LIMITS
    if wrist and args.gain < WRIST_P:
        parser.error(f"The wrist runs at P={WRIST_P}; use --gain 96 for the other joints")
    if args.mode == "sim":
        if args.seed < 0:
            parser.error("Seed must be nonnegative")
        return args
    if args.camera < 0:
        parser.error("Expected a nonnegative camera index")
    args.correct_sag = args.guided
    if not args.serial and (not args.guided or args.reference is not None):
        parser.error("Supply --serial or use --guided with the selected adapter")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("Powered control requires an attended terminal")
    try:
        if not args.serial:
            args.serial = json.loads(DEFAULT_START.read_text())["adapter_serial"]
        if args.guided:
            from hardware.setup_window import SetupWindow

            args.window = SetupWindow(args.serial, args.camera, args.seconds or "until stopped", args.controller)
        if args.reference is None:
            args.reference = default_session(args.serial)
        if args.guided:
            args.reference = guided_start(args.reference, args.file, args.serial, args.window)
            args.start_tolerance = MAX_SPREAD
        args.evidence = reference(args.reference, args.file, args.serial)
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
    settings = dict(mode=args.mode, seconds=args.seconds, joints=ARM_JOINTS, hz=CONTROL_HZ, motor_output=args.mode == "arm",
                    start_tolerance_ticks=args.start_tolerance, hold_tolerance_ticks=HOLD_TICKS, torque_limit=TORQUE_LIMIT, goal_speed=GOAL_SPEED,
                    acceleration=ACCELERATION, idle_gap_s=IDLE_GAP_S, late_frame_s=LATE_FRAME_S, late_spacing_s=LATE_SPACING_S, limits=asdict(args.limits), calibration_session=SESSION,
                    correct_sag=args.correct_sag, position_gain=args.gain, gain_joints=GAIN_JOINTS, substeps=args.substeps, predict_ms=args.predict_ms)
    if args.mode == "arm":
        evidence = args.evidence
        settings.update(reference=str(args.reference), home_ticks=evidence.home, signs=evidence.signs,
                        adapter_serial=evidence.serial, camera=args.camera)
    else:
        settings.update(seed=args.seed, flip=args.flip, camera_gaps=args.camera_gaps, servo=args.servo)
    totals = dict(frames=0, commands=0, limited=0, torque="never enabled", stopped=True)
    try:
        wrist = args.controller != "policy"
        actor, estimator, settings["weights"] = load_models(None if wrist else args.policy)
        if wrist:
            learned, trained_gains, hashes = load_actor(args.controller)
            options = wrist_options(args, trained_gains)
            options["wait_for_ball"] = args.lost_ball == "wait"
            options.update(learned)
            settings["weights"].update(hashes)
            settings["wrist"] = dict(controller=args.controller, lost_ball=args.lost_ball, gains=asdict(options["gains"]), right_low_deg=args.right_low, tip_low_deg=args.tip_low)

        def controller():                      # a fresh controller for every attempt
            if wrist:
                return WristSession(estimator, encoder_grid=True, powered=True, **options)
            return Controller(actor, estimator, encoder_grid=True, powered=True, predict_s=args.predict_ms / 1000)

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
