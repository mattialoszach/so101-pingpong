"""Opt-in, supervised wrist-roll torque test. No camera, policy or homing."""
import argparse
from pathlib import Path
import signal
import sys
import time

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE, load_arm_calibration
from hardware.check_arm import MAX_SPREAD, MIN_MARGIN, assess, follower_port, read, sample


WRIST = 5
PULSE_S = 0.25
MAX_TORQUE = 50


def wrist_read(bus, register):
    return read(bus, WRIST, register, retries=0)


def release(bus):
    for _ in range(2):
        try:
            status = bus.write_register_with_error(WRIST, "torque_enable", 0, retries=0)
            if not status and wrist_read(bus, "torque_enable") == 0:
                return
        except (KeyboardInterrupt, OSError, RuntimeError, ValueError):
            continue
    raise RuntimeError("CUT MOTOR POWER NOW: wrist torque-off could not be verified")


def check_pose(bus, arm, baseline, powered):
    positions = {}
    for joint in ARM_JOINTS:
        motor = arm[joint]
        expected = int(powered and motor.id == WRIST)
        if read(bus, motor.id, "torque_enable", retries=0) != expected:
            raise RuntimeError(f"{joint}: unexpected torque state")
        position = read(bus, motor.id, "present_position", retries=0)
        if (type(position) is not int or not motor.range_min + MIN_MARGIN <= position <= motor.range_max - MIN_MARGIN
                or abs(position - baseline[joint]) > MAX_SPREAD):
            raise RuntimeError(f"{joint}: position changed or outside range margin")
        positions[joint] = position
    if wrist_read(bus, "status") != 0:
        raise RuntimeError("Wrist reported an alarm")
    return positions["wrist_roll"]


def pulse(bus, arm, baseline):
    original = wrist_read(bus, "torque_limit")
    if not 1 <= original <= 1000:
        raise RuntimeError("Invalid wrist torque limit")
    limits = {"torque_limit": min(original, MAX_TORQUE), "acceleration": 1, "goal_speed": 1}
    check_pose(bus, arm, baseline, False)
    try:
        for register, value in limits.items():
            status = bus.write_register_with_error(WRIST, register, value, retries=0)
            if status or wrist_read(bus, register) != value or wrist_read(bus, "torque_enable") != 0:
                raise RuntimeError(f"Wrist rejected {register} or torque changed")
        checking = time.monotonic()
        target = check_pose(bus, arm, baseline, False)
        started = time.monotonic()
        if started - checking > 0.025:
            raise RuntimeError("Stale position before wrist test")
        status = bus.write_register_with_error(WRIST, "goal_position", target, retries=0)
        if status or wrist_read(bus, "goal_position") != target:
            raise RuntimeError("Wrist goal not acknowledged")
        previous = started
        while True:
            position = check_pose(bus, arm, baseline, True)
            if (abs(position - target) > MAX_SPREAD or wrist_read(bus, "goal_position") != target
                    or wrist_read(bus, "torque_limit") != limits["torque_limit"]):
                raise RuntimeError("Wrist drift or torque limit changed")
            now = time.monotonic()
            if now - previous > 0.025:
                raise RuntimeError("Wrist monitor missed its deadline")
            if now - started >= PULSE_S:
                break
            previous = now
            time.sleep(0.005)
    finally:
        release(bus)
    check_pose(bus, arm, baseline, False)
    return target


def run(bus, arm, model, powered):
    if model != 777 or arm["wrist_roll"].id != WRIST or any(motor.drive_mode for motor in arm.values()):
        raise ValueError("Expected the calibrated five-axis STS3215 follower")
    report = assess(arm, sample(bus, arm, model), None)
    if report["issues"]:
        raise ValueError("; ".join(report["issues"]))
    baseline = {joint: data["median_ticks"] for joint, data in report["joints"].items()}
    check_pose(bus, arm, baseline, False)
    if not powered:
        print("Readback passed. No writes made.")
        return
    target = pulse(bus, arm, baseline)
    print(f"Wrist goal {target} ticks. Torque off verified. Disconnect motor power now.")


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--serial", required=True, help="verified follower USB serial")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--pulse", action="store_true", help="allow one powered wrist test; default is read-only")
    args = parser.parse_args()
    try:
        import rustypot

        arm = load_arm_calibration(args.file)
        model, definition = rustypot.find_model("sts3215")
        if args.pulse:
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                parser.error("Powered test requires an attended terminal")
            print("ID 5 may move. Support the entire arm independently, remove the ball, clear people and cables.")
            print("Have a tested physical motor-power cutoff within reach. Ctrl+C is NOT an emergency stop.")
            print("After two seconds of checks: one 250 ms current-position test, then torque off.")
            if input("If secured, hands clear and cutoff ready, type WRIST: ") != "WRIST":
                parser.exit(1, "Canceled before opening the port.\n")
            for event in (signal.SIGTERM, signal.SIGHUP):
                signal.signal(event, interrupt)
        port = follower_port(args.serial)
        motors = {motor_id: definition for motor_id in range(1, 6)}
        with rustypot.Bus(port, 1_000_000, 0.02, motors) as bus:
            run(bus, arm, model, args.pulse)
    except (KeyboardInterrupt, EOFError, OSError, RuntimeError, ValueError) as error:
        warning = "Disconnect motor power. " if args.pulse else ""
        parser.exit(1, f"{warning}Wrist test stopped: {error or 'interrupted'}\n")


if __name__ == "__main__":
    main()
