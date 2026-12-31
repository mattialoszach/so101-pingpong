"""Read the gripper position (ID 6) once. Never writes, never enables torque.

The gripper is held closed on the taped paddle handle, so its angle shows how
wide the handle was cut. The result goes into `gripper_rad` of the mount profile.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

from hardware.calibration import DEFAULT_FILE
from hardware.check_arm import follower_port
from sim.model import ROOT, WRIST, build_model, load_profile


GRIPPER = 6
SAMPLES = 15


def model_angle(ticks, saved, limits):
    """LeRobot stores closed..open as range_min..range_max; the model's joint runs the same way."""
    span = (saved["range_max"] - saved["range_min"]) * 2 * np.pi / 4096
    closed, opened = limits
    share = (ticks - saved["range_min"]) / (saved["range_max"] - saved["range_min"])
    return dict(share_open=share, from_closed_stop_rad=closed + share * span,
                scaled_to_model_rad=closed + share * (opened - closed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="follower adapter serial (default: outputs/hardware/default-start.json)")
    args = parser.parse_args()
    import rustypot

    folder = Path("outputs/hardware")
    try:
        serial = args.serial or json.loads((folder / "default-start.json").read_text())["adapter_serial"]
        saved = json.loads(DEFAULT_FILE.read_text())["gripper"]
        port = follower_port(serial)
        _, definition = rustypot.find_model("sts3215")
        with rustypot.Bus(port, 1_000_000, 0.12, {GRIPPER: definition}) as bus:
            state = {}
            for register in ("torque_enable", "homing_offset", "min_position_limit", "max_position_limit"):
                state[register], status = bus.read_register_with_error(GRIPPER, register, retries=1)
                if status:
                    raise ValueError(f"Gripper {register}: error status 0x{status:02x}")
            ticks = []
            for _ in range(SAMPLES):
                value, status = bus.read_register_with_error(GRIPPER, "present_position", retries=1)
                if status:
                    raise ValueError(f"Gripper position: error status 0x{status:02x}")
                ticks.append(value)
                time.sleep(0.03)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Gripper reading: {error}\n")
    if state["homing_offset"] != saved["homing_offset"]:
        parser.exit(1, f"Gripper offset {state['homing_offset']} differs from the saved {saved['homing_offset']}\n")
    limits = build_model(load_profile(WRIST)).joint("gripper").range
    now = datetime.now().astimezone()
    report = dict(checked_at=now.isoformat(), ticks=ticks, median_ticks=median(ticks), registers=state,
                  calibration=saved, **{key: float(value) for key, value in
                                        model_angle(median(ticks), saved, limits).items()})
    path = ROOT / folder / f"{now:%Y%m%d-%H%M%S}-gripper.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "ticks"}, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
