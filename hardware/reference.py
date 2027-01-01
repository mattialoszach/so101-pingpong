"""Collect a supported, torque-off arm reference one read-only snapshot at a time."""
import argparse
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE, load_arm_calibration
from hardware.check_arm import MAX_SPREAD, MAX_TILT_DEG, MIN_MARGIN, capture, checked_ticks, read
from hardware.control import LIMITS, TICK_RAD, Stop
from sim.model import ROOT


DEFAULT_START = ROOT / "outputs/hardware/default-start.json"
# A hand return cannot repeat a pose to a few ticks. The sign comes from the
# before/displaced pair; the return only shows the motion was reversible.
RETURN_FRACTION = 1 / 3
RETURN_OTHERS = 20


@dataclass(frozen=True)
class Reference:
    arm: dict
    home: dict
    signs: dict
    serial: str

    def sample(self, bus, torque=0):
        ticks = {}
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            if read(bus, motor_id, "torque_enable", retries=0) != torque:
                raise Stop(f"{joint}: expected torque {'on' if torque else 'off'}")
            position = read(bus, motor_id, "present_position", retries=0)
            motor = self.arm[joint]
            if (type(position) is not int or not motor.range_min + MIN_MARGIN <= position
                    <= motor.range_max - MIN_MARGIN):
                raise Stop(f"{joint}: invalid encoder reading or insufficient range margin")
            ticks[joint] = position
        offsets = [self.signs[name] * (ticks[name] - self.home[name]) for name in ARM_JOINTS]
        return ticks, np.asarray(offsets) * TICK_RAD

    def preview_ticks(self, offsets, limits=LIMITS):
        if len(offsets) != len(ARM_JOINTS):
            raise Stop("Expected five proposed tick offsets")
        goals = {}
        for joint, offset in zip(ARM_JOINTS, offsets):
            motor = self.arm[joint]
            if type(offset) is not int or abs(offset) > limits.target_offset_rad / TICK_RAD:
                raise Stop(f"{joint}: invalid proposed tick offset")
            goal = self.home[joint] + self.signs[joint] * offset
            if not motor.range_min + MIN_MARGIN <= goal <= motor.range_max - MIN_MARGIN:
                raise Stop(f"{joint}: proposed tick outside range margin")
            goals[joint] = goal
        return goals


def load_reference(path, calibration, serial):
    """Level pose and direction of every joint, checked against the saved readings."""
    arm = load_arm_calibration(calibration)
    manifest = json.loads(path.read_text())
    ticks, signs = validate(manifest, path.parent, arm, serial)
    return Reference(arm, ticks, signs, serial)


def check_displacement(before, displaced, joint, direction):
    if joint not in ARM_JOINTS or direction not in ("positive", "negative"):
        raise ValueError("Expected an arm joint and an independently observed model direction")
    for name in ARM_JOINTS:
        if name != joint and abs(displaced[name] - before[name]) > MAX_SPREAD:
            raise ValueError(f"{name} also changed by {displaced[name] - before[name]:+d} ticks; direction is ambiguous")
    delta = displaced[joint] - before[joint]
    if not 3 * MAX_SPREAD <= abs(delta) <= 120:
        raise ValueError(f"{joint}: {delta:+d} ticks, expected {3 * MAX_SPREAD}–120 ticks in either direction")
    sign = 1 if (delta > 0) == (direction == "positive") else -1
    return dict(joint=joint, observed_direction=direction, delta_ticks=delta, provisional_sign=sign)


def compare(reports, arm, joint, direction):
    adapter = reports[0].get("adapter_serial")
    if not adapter or any(report.get("adapter_serial") != adapter for report in reports):
        raise ValueError("Require three reports from the same identified adapter")
    start, changed, end = [datetime.fromisoformat(report["checked_at"]) for report in reports]
    if not start < changed < end:
        raise ValueError("Reports must be in chronological order")
    before, displaced, returned = [checked_ticks(report, arm) for report in reports]
    result = check_displacement(before, displaced, joint, direction)
    for name in ARM_JOINTS:
        allowed = abs(result["delta_ticks"]) * RETURN_FRACTION if name == joint else RETURN_OTHERS
        if abs(returned[name] - before[name]) > allowed:
            raise ValueError(f"{name} did not return near its starting reading "
                             f"({returned[name] - before[name]:+d} ticks, allowed ±{allowed:.0f})")
    return result


def session_file(folder):
    final = folder / "reference.json"
    return final if final.exists() else folder / "reference.pending.json"


def default_session(serial):
    saved = json.loads(DEFAULT_START.read_text())
    if not isinstance(saved, dict) or not saved.get("adapter_serial") or (serial and serial != saved["adapter_serial"]):
        raise ValueError("Default start belongs to another adapter")
    recording = Path(saved["recording"])
    if sha256(recording.read_bytes()).hexdigest() != saved["sha256"]:
        raise ValueError("Default start recording changed; select the level recording again")
    path = session_file(recording.parent)
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or manifest.get("home") != recording.name:
        raise ValueError("Session no longer uses the selected start recording")
    return path


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    Path(stream.name).replace(path)


def validate(manifest, folder, arm, serial, *, partial=False):
    if not isinstance(manifest, dict) or not isinstance(manifest.get("directions"), dict):
        raise ValueError("Expected a reference manifest with home and directions")

    def report(filename):
        data = json.loads((folder / filename).read_text())
        if not isinstance(data, dict) or not serial or data.get("adapter_serial") != serial:
            raise ValueError("Missing or mismatched adapter identity in evidence")
        return data

    if manifest.get("adapter_serial", serial) != serial:
        raise ValueError("Mismatched adapter identity in manifest")
    ticks = None
    if "home" in manifest:
        home = report(manifest["home"])
        ticks = checked_ticks(home, arm)
        if home["kind"] != "level_candidate":
            raise ValueError("Need a measured two-axis level candidate, not an observation")
    elif not partial:
        raise ValueError("Missing measured two-axis level candidate")
    directions = manifest["directions"]
    if set(directions) - set(ARM_JOINTS) or (not partial and set(directions) != set(ARM_JOINTS)):
        raise ValueError("Need direction evidence for exactly the five arm joints")
    signs = {}
    for joint in ARM_JOINTS:
        if arm[joint].drive_mode != 0:
            raise ValueError(f"{joint}: unsupported calibration drive mode")
        if joint not in directions:
            continue
        entry = directions[joint]
        paths = entry["reports"]
        if not isinstance(paths, list) or not (1 if partial else 3) <= len(paths) <= 3:
            raise ValueError(f"{joint}: require before, displaced and returned reports")
        reports = [report(name) for name in paths]
        if len(reports) == 3:
            comparison = compare(reports, arm, joint, entry["direction"])
            signs[joint] = comparison["provisional_sign"]
        else:
            before = checked_ticks(reports[0], arm)
            if len(reports) == 2:
                start, changed = [datetime.fromisoformat(item["checked_at"]) for item in reports]
                if not start < changed:
                    raise ValueError("Reports must be in chronological order")
                check_displacement(before, checked_ticks(reports[1], arm), joint, entry["direction"])
    return ticks, signs


def active_joint(entries):
    return next((joint for joint, entry in entries.items() if len(entry["reports"]) < 3), None)


def status(manifest):
    print("Keep the arm mechanically supported, ball removed, torque off. Disconnect power before repositioning.")
    print("Use --serial with each snapshot; see docs/calibration.md for direction conventions.")
    entries = manifest["directions"]
    joint = active_joint(entries)
    if joint:
        if len(entries[joint]["reports"]) == 1:
            print(f"Next: --displaced {joint} --direction positive|negative")
        else:
            print(f"Next: --returned {joint}")
        return
    print("Level recorded." if "home" in manifest else "Level pending: --level-deg ACROSS ALONG")
    for joint in ARM_JOINTS:
        stage = "complete" if joint in entries else f"--before {joint}"
        print(f"{joint:15} {stage}")


def save_progress(folder, manifest, arm, serial):
    pending = folder / "reference.pending.json"
    final = folder / "reference.json"
    ticks, signs = validate(manifest, folder, arm, serial, partial=True)
    if final.exists():
        raise ValueError(f"Already complete: {final}")
    save_json(pending, manifest)
    if ticks is not None and len(signs) == len(ARM_JOINTS):
        final.hardlink_to(pending)
        pending.unlink()
        return final
    return pending


def collect(args):
    if args.folder is None:
        args.folder = default_session(args.serial).parent if DEFAULT_START.exists() else DEFAULT_START.parent
    pending = args.folder / "reference.pending.json"
    final = args.folder / "reference.json"
    path = session_file(args.folder)
    arm = load_arm_calibration(args.file)
    manifest = dict(adapter_serial=args.serial, directions={})
    if path.exists():
        manifest = json.loads(path.read_text())
        if not isinstance(manifest, dict):
            raise ValueError("Expected a reference manifest")
        serial = args.serial or manifest.get("adapter_serial")
        if not serial:
            raise ValueError("Specify --serial to check this manifest")
        validate(manifest, args.folder, arm, serial, partial=path == pending)
    if args.set_default:
        if not args.serial or "home" not in manifest:
            raise ValueError("Select a session with a measured level pose and supply --serial")
        recording = (args.folder / manifest["home"]).resolve()
        if recording.parent != args.folder.resolve() or recording.name != manifest["home"]:
            raise ValueError("Expected the original level recording in the session folder")
        save_json(DEFAULT_START, dict(adapter_serial=args.serial, recording=str(recording),
                                      sha256=sha256(recording.read_bytes()).hexdigest()))
        print(f"Default start: {recording}. No motor commands enabled.")
        return
    joint = args.before or args.displaced or args.returned
    if not joint and args.level_deg is None:
        print("Offline status only; no devices opened.")
        status(manifest)
        return
    if final.exists():
        raise ValueError(f"Already complete: {final}. Use a new --folder for a new session")
    if any(motor.drive_mode != 0 for motor in arm.values()):
        raise ValueError("Unsupported calibration drive mode")
    entries = manifest["directions"]
    active = active_joint(entries)
    if active and active != joint:
        raise ValueError(f"Finish the {active} direction check before another measurement")
    if args.level_deg is not None:
        if "home" in manifest:
            raise ValueError("Level already recorded; use a new --folder to start over")
        if any(not math.isfinite(angle) or abs(angle) > MAX_TILT_DEG for angle in args.level_deg):
            raise ValueError(f"Both measured angles must be within ±{MAX_TILT_DEG}°")
    else:
        count = len(entries.get(joint, {}).get("reports", []))
        expected = 0 if args.before else 1 if args.displaced else 2
        if count != expected and not (args.restart and count in (1, 2)):
            raise ValueError(f"Unexpected stage for {joint}; check offline status")
        if args.before:
            entries[joint] = dict(reports=[])
        if args.displaced:
            entries[joint]["direction"] = args.direction

    saved, _ = capture(arm, args.serial, args.file, args.level_deg, args.folder)
    print(f"Saved {saved}")
    if joint:
        entries[joint]["reports"].append(saved.name)
    else:
        manifest["home"] = saved.name
    if save_progress(args.folder, manifest, arm, args.serial) == final:
        print(f"Evidence complete: {final}. No motion authorized.")
    else:
        status(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Without a stage, show offline status only.")
    parser.add_argument("--folder", type=Path, help="session directory; otherwise use the selected default")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--serial", help="verified follower USB serial; required for each capture")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--set-default", action="store_true", help="select this session's measured level pose offline")
    stage.add_argument("--level-deg", nargs=2, type=float, metavar=("ACROSS", "ALONG"))
    stage.add_argument("--before", choices=ARM_JOINTS)
    stage.add_argument("--displaced", choices=ARM_JOINTS)
    stage.add_argument("--returned", choices=ARM_JOINTS)
    parser.add_argument("--direction", choices=("positive", "negative"), help="independently observed model direction")
    parser.add_argument("--restart", action="store_true", help="start over on an incomplete joint with --before")
    args = parser.parse_args()
    if bool(args.displaced) != bool(args.direction):
        parser.error("--displaced and --direction must be provided together")
    if args.restart and not args.before:
        parser.error("--restart requires --before")
    if (args.before or args.displaced or args.returned or args.level_deg) and not args.serial:
        parser.error("capture requires --serial")
    try:
        collect(args)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Reference check stopped: {error}\n")


if __name__ == "__main__":
    main()
