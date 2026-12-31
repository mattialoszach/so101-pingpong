"""Screen three previously recorded, supported poses for an isolated encoder sign."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE, load_arm_calibration
from hardware.check_arm import MAX_SPREAD, checked_ticks


# A hand return cannot repeat a pose to a few ticks. The sign comes from the
# before/displaced pair; the return only shows the motion was reversible.
RETURN_FRACTION = 1 / 3
RETURN_OTHERS = 20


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint", choices=ARM_JOINTS)
    parser.add_argument("direction", choices=("positive", "negative"), help="observed motion in model axes")
    parser.add_argument("reports", type=Path, nargs=3, help="before, displaced, returned JSON reports")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args()
    try:
        reports = [json.loads(path.read_text()) for path in args.reports]
        print(json.dumps(compare(reports, load_arm_calibration(args.file), args.joint, args.direction)))
        print("Offline observation only; no zero, travel limit or powered motion approved.")
    except (KeyError, TypeError, OSError, ValueError) as error:
        parser.exit(1, f"Direction check stopped: {error}\n")


if __name__ == "__main__":
    main()
