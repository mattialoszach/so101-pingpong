"""Read five SO-101 motors without configuration, torque changes or gripper traffic."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import median
import time

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE, load_arm_calibration


MIN_MARGIN = 60
MAX_SPREAD = 4
MAX_TILT_DEG = 0.5
SAMPLES = 21


class MotorReadError(ValueError):
    """A register read failed before the servo returned a usable response."""


def follower_port(serial):
    from serial.tools.list_ports import comports

    matches = [port.device for port in comports()
               if (port.vid, port.pid, port.serial_number) == (0x1A86, 0x55D3, serial)]
    if not serial or len(matches) != 1:
        raise ValueError("Expected exactly one matching follower USB adapter; no port opened")
    return matches[0]


def read(bus, motor_id, register, *, retries=1):
    if motor_id not in range(1, 6):
        raise ValueError("Only arm motor IDs 1-5 are allowed")
    try:
        value, status = bus.read_register_with_error(motor_id, register, retries=retries)
    except (OSError, RuntimeError) as error:
        raise MotorReadError(f"Motor {motor_id} {register}: {error}") from error
    if status:
        raise ValueError(f"Motor {motor_id} {register}: error status 0x{status:02x}")
    return value


def verify(bus, arm, model):
    for motor_id, joint in enumerate(ARM_JOINTS, 1):
        saved = arm[joint]
        expected = dict(model_number=model, id=motor_id, torque_enable=0, operating_mode=0,
                        homing_offset=saved.homing_offset, min_position_limit=saved.range_min,
                        max_position_limit=saved.range_max)
        for register, target in expected.items():
            actual = read(bus, motor_id, register)
            if actual != target:
                raise ValueError(f"{joint} {register}: read {actual}, expected {target}; no settings changed")


def sample(bus, arm, model):
    verify(bus, arm, model)
    samples = []
    started = time.monotonic()
    for index in range(SAMPLES):
        if index:
            time.sleep(0.1)
        positions = {}
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            position = read(bus, motor_id, "present_position")
            if not 0 <= position <= 4095:
                raise ValueError(f"{joint}: unexpected single-turn position {position}")
            positions[joint] = position
        samples.append(dict(elapsed_s=time.monotonic() - started, ticks=positions))
    verify(bus, arm, model)
    return samples


def assess(arm, samples, level_deg):
    issues = []
    joints = {}
    for joint in ARM_JOINTS:
        saved = arm[joint]
        ticks = [sample["ticks"][joint] for sample in samples]
        spread = max(ticks) - min(ticks)
        margin = min(min(ticks) - saved.range_min, saved.range_max - max(ticks))
        joints[joint] = dict(median_ticks=median(ticks), spread_ticks=spread, margin_ticks=margin,
                             calibration=asdict(saved))
        if spread > MAX_SPREAD:
            issues.append(f"{joint}: unstable or wrapped readings ({spread} ticks spread)")
        if margin < MIN_MARGIN:
            issues.append(f"{joint}: only {margin} ticks from saved range boundary" if margin >= 0
                          else f"{joint}: {-margin} ticks outside saved range")
    if level_deg is not None and any(not math.isfinite(angle) or abs(angle) > MAX_TILT_DEG for angle in level_deg):
        issues.append("Measured tilt exceeds the level screen")
    candidate = level_deg is not None and not issues
    return dict(kind="level_candidate" if candidate else "observation", measured_tilt_deg=level_deg,
                joints=joints, issues=issues, samples=samples)


def verified_assessment(report, arm):
    """Recompute the report for display, including any failed position screens."""
    if (report["model_number"] != 777 or report["calibration_matched"] is not True
            or report["torque_off_at_start_and_end"] is not True):
        raise ValueError("Expected a verified five-joint, torque-off STS3215 report")
    samples = report["samples"]
    if not isinstance(samples, list) or len(samples) != SAMPLES:
        raise ValueError(f"Expected {SAMPLES} samples")
    for row in samples:
        ticks = row["ticks"]
        if (not isinstance(ticks, dict) or set(ticks) != set(ARM_JOINTS)
                or any(type(value) is not int or not 0 <= value <= 4095 for value in ticks.values())):
            raise ValueError("Invalid five-joint sample")
    tilt = report["measured_tilt_deg"]
    if tilt is not None and (not isinstance(tilt, list) or len(tilt) != 2
                             or any(type(value) not in (float, int) or not math.isfinite(value) for value in tilt)):
        raise ValueError("Expected two finite tilt readings")
    checked = assess(arm, samples, tilt)
    if any(report[key] != value for key, value in checked.items()):
        raise ValueError("Report disagrees with samples or supplied calibration")
    return checked


def checked_ticks(report, arm):
    checked = verified_assessment(report, arm)
    if checked["issues"]:
        raise ValueError("; ".join(checked["issues"]))
    return {joint: checked["joints"][joint]["median_ticks"] for joint in ARM_JOINTS}


def capture(arm, serial, calibration, level_deg, folder):
    import rustypot

    port = follower_port(serial)
    model, definition = rustypot.find_model("sts3215")
    if model != 777:
        raise ValueError("Unexpected follower model")
    motors = {motor_id: definition for motor_id in range(1, 6)}
    print(f"Read-only: {port}, IDs 1-5. Keep the arm supported and still.", flush=True)
    with rustypot.Bus(port, 1_000_000, 0.12, motors) as bus:
        samples = sample(bus, arm, model)
    report = assess(arm, samples, level_deg)
    now = datetime.now().astimezone()
    report.update(checked_at=now.isoformat(), adapter_serial=serial, calibration_file=calibration.name,
                  model_number=model, calibration_matched=True, torque_off_at_start_and_end=True)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now:%Y%m%d-%H%M%S-%f}-{report['kind']}.json"
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True, help="USB serial number of the follower adapter")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="existing LeRobot calibration")
    parser.add_argument("--level-deg", nargs=2, type=float, metavar=("ACROSS", "ALONG"),
                        help="independent inclinometer readings in degrees on the supported black face")
    args = parser.parse_args()
    if args.level_deg is not None and not all(map(math.isfinite, args.level_deg)):
        parser.error("provide two finite measured angles")
    try:
        arm = load_arm_calibration(args.file)
        path, report = capture(arm, args.serial, args.file, args.level_deg, Path("outputs/hardware"))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Arm check stopped: {error}\n")
    print("Five calibrations matched. Torque off at start and end. No motion authorized.")
    for joint, result in report["joints"].items():
        print(f"{joint:15} {result['median_ticks']:4} ticks   spread {result['spread_ticks']:4}   "
              f"margin {result['margin_ticks']:4}")
    for issue in report["issues"]:
        print(f"Flag: {issue}")
    print(f"Saved {path}")
    if args.level_deg is not None and report["issues"]:
        parser.exit(2, "Not a level candidate. Saved the observation only.\n")


if __name__ == "__main__":
    main()
