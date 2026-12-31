"""Supported hold at rising position gains on IDs 1-5, to see where the servos start to shake.

The arm stays on its support throughout. Session limits as in `hardware.deploy`
(torque limit <= 700, acceleration 254, goal speed 977), EEPROM lock set so no
gain is saved, goal = present position, then torque on. Each gain is held for a
few seconds while position, load, temperature and alarms are sampled at 30 Hz,
then P drops back to its original value and the operator confirms the hold was
quiet. Any drift over 4 ticks, alarm or temperature over 50 C releases torque.
The end state is torque off with the original P and lock restored. Not an E-stop.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import signal
import sys
import time

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE, load_arm_calibration
from hardware.check_arm import follower_port, read, verify


GAINS = (64, 96, 128)
MAX_GAIN = 128
HOLD_S = 5.0
PERIOD = 1 / 30
MAX_DRIFT = 4
MAX_TEMPERATURE = 50
LIMITS = dict(torque_limit=700, acceleration=254, goal_speed=977)


class Abort(RuntimeError):
    pass


def write(bus, motor_id, register, value):
    if motor_id not in range(1, 6):
        raise Abort("Only IDs 1-5")
    status = bus.write_register_with_error(motor_id, register, value, retries=1)
    if status:
        raise Abort(f"Motor {motor_id} {register}: error status 0x{status:02x}")
    if register != "torque_enable" and read(bus, motor_id, register) != value:
        raise Abort(f"Motor {motor_id} {register}: write not acknowledged")


def signed_load(raw):
    return -(raw & 1023) if raw & 1024 else raw


def hold(bus, goal, gain, seconds, display=print, on_sample=None, stop=None):
    for motor_id in range(1, 6):
        write(bus, motor_id, "p_coefficient", gain)
    stats = {joint: dict(max_drift=0, load_min=None, load_max=None, reversals=0, max_temperature=0)
             for joint in ARM_JOINTS}
    previous = dict.fromkeys(ARM_JOINTS)
    direction = dict.fromkeys(ARM_JOINTS, 0)
    started = time.monotonic()
    samples = 0
    while time.monotonic() - started < seconds:
        tick = time.monotonic()
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            position = read(bus, motor_id, "present_position", retries=0)
            load = signed_load(read(bus, motor_id, "present_load", retries=0))
            status = read(bus, motor_id, "status", retries=0)
            temperature = read(bus, motor_id, "present_temperature", retries=0)
            item = stats[joint]
            drift = abs(position - goal[joint])
            item["max_drift"] = max(item["max_drift"], drift)
            item["load_min"] = load if item["load_min"] is None else min(item["load_min"], load)
            item["load_max"] = load if item["load_max"] is None else max(item["load_max"], load)
            item["max_temperature"] = max(item["max_temperature"], temperature)
            if previous[joint] is not None and position != previous[joint]:
                step = (position > previous[joint]) - (position < previous[joint])
                if direction[joint] and step != direction[joint]:
                    item["reversals"] += 1
                direction[joint] = step
            previous[joint] = position
            if status:
                raise Abort(f"{joint}: servo alarm 0x{status:02x} at P={gain}")
            if drift > MAX_DRIFT:
                raise Abort(f"{joint}: moved {drift} ticks while supported at P={gain}")
            if temperature > MAX_TEMPERATURE:
                raise Abort(f"{joint}: {temperature} C at P={gain}")
        samples += 1
        if on_sample:
            on_sample(gain, time.monotonic() - started, stats)
        if stop and stop():
            raise Abort(f"Operator stop at P={gain}")
        if samples % 15 == 0:
            display("  " + "  ".join(f"{joint[:8]} d{stats[joint]['max_drift']} "
                                     f"L{stats[joint]['load_min']}..{stats[joint]['load_max']}" for joint in ARM_JOINTS))
        time.sleep(max(0, tick + PERIOD - time.monotonic()))
    return dict(gain=gain, seconds=seconds, samples=samples, joints=stats)


def release(bus):
    failed = []
    for motor_id in range(1, 6):
        for _ in range(3):
            try:
                if not bus.write_register_with_error(motor_id, "torque_enable", 0, retries=0) \
                        and read(bus, motor_id, "torque_enable", retries=0) == 0:
                    break
            except (OSError, RuntimeError, ValueError):
                continue
        else:
            failed.append(motor_id)
    return failed


def run(bus, arm, model, gains, seconds, ask=input, display=print, on_sample=None, stop=None):
    verify(bus, arm, model)                        # calibration matches, torque off on IDs 1-5
    original = {}
    for motor_id, joint in enumerate(ARM_JOINTS, 1):
        original[joint] = {register: read(bus, motor_id, register)
                           for register in ("p_coefficient", "lock", "torque_limit")}
    report = dict(original=original, holds=[], stop=None, torque="never enabled")
    energized = False
    try:
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            write(bus, motor_id, "lock", 1)
            write(bus, motor_id, "torque_limit", min(original[joint]["torque_limit"], LIMITS["torque_limit"]))
            write(bus, motor_id, "acceleration", LIMITS["acceleration"])
            write(bus, motor_id, "goal_speed", LIMITS["goal_speed"])
        goal = {}
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            goal[joint] = read(bus, motor_id, "present_position")
            energized = True                       # a goal write alone can energize the servo
            write(bus, motor_id, "goal_position", goal[joint])
        for motor_id in range(1, 6):
            write(bus, motor_id, "torque_enable", 1)
        report.update(torque="on", goal=goal)
        display(f"Torque on at the original gain. Holding {goal}.")
        for gain in gains:
            display(f"P={gain}: holding {seconds:.0f} s. Watch and listen. Cut power for any buzzing or shaking.")
            report["holds"].append(hold(bus, goal, gain, seconds, display, on_sample, stop))
            for motor_id, joint in enumerate(ARM_JOINTS, 1):
                write(bus, motor_id, "p_coefficient", original[joint]["p_coefficient"])
            answer = ask(gain).strip().lower()
            report["holds"][-1]["operator_quiet"] = answer == "y"
            if answer != "y":
                report["stop"] = f"Operator reported noise or motion at P={gain}"
                break
    except (Abort, KeyboardInterrupt, EOFError, OSError, RuntimeError, ValueError) as error:
        report["stop"] = str(error) or type(error).__name__
    finally:
        if energized:
            failed = release(bus)
            report["torque"] = "released" if not failed else f"NOT VERIFIED OFF on IDs {failed}"
        restored = []
        if report["torque"] in ("released", "never enabled"):
            for motor_id, joint in enumerate(ARM_JOINTS, 1):
                try:
                    for register in ("p_coefficient", "torque_limit", "lock"):
                        bus.write_register_with_error(motor_id, register, original[joint][register], retries=1)
                    restored.append(read(bus, motor_id, "p_coefficient") == original[joint]["p_coefficient"])
                except (OSError, RuntimeError, ValueError):
                    restored.append(False)
        report["gains_restored"] = len(restored) == 5 and all(restored)
    return report


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--serial", help="follower USB serial (default: the selected adapter)")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--gains", type=int, nargs="+", default=list(GAINS))
    parser.add_argument("--seconds", type=float, default=HOLD_S)
    args = parser.parse_args()
    if any(not 16 <= gain <= MAX_GAIN for gain in args.gains) or args.gains != sorted(args.gains):
        parser.error(f"Gains must rise and lie within 16-{MAX_GAIN}")
    if not 1 <= args.seconds <= 10:
        parser.error("Hold 1-10 s per gain")
    if not args.serial:
        args.serial = json.loads(Path("outputs/hardware/default-start.json").read_text())["adapter_serial"]
    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, interrupt)
    from hardware.gain_window import GainWindow

    GainWindow(args).run()


if __name__ == "__main__":
    main()
