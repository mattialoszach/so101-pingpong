"""Read the position-loop settings of IDs 1-5. Read-only: no writes, torque must already be off.

Explains holding sag: an STS3215 position loop with a low P coefficient, a dead
zone or a high minimum startup force leaves a steady error under gravity.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path

from hardware.calibration import ARM_JOINTS
from hardware.check_arm import follower_port, read


REGISTERS = ("p_coefficient", "d_coefficient", "i_coefficient", "minimum_startup_force",
             "cw_dead_zone", "ccw_dead_zone", "max_torque_limit", "torque_limit",
             "overload_torque", "protection_current", "present_voltage", "present_temperature")


def torque_off(bus):
    for motor_id, joint in enumerate(ARM_JOINTS, 1):
        if read(bus, motor_id, "torque_enable") != 0:
            raise ValueError(f"{joint}: torque is on; release it in the guide first. Nothing was written")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True, help="USB serial number of the follower adapter")
    args = parser.parse_args()
    import rustypot

    try:
        port = follower_port(args.serial)
        model, definition = rustypot.find_model("sts3215")
        if model != 777:
            raise ValueError("Unexpected follower model")
        print(f"Read-only: {port}, IDs 1-5. No register is written.", flush=True)
        result = {}
        with rustypot.Bus(port, 1_000_000, 0.12, {motor_id: definition for motor_id in range(1, 6)}) as bus:
            torque_off(bus)
            for motor_id, joint in enumerate(ARM_JOINTS, 1):
                values = {}
                for register in REGISTERS:
                    try:
                        values[register] = read(bus, motor_id, register)
                    except (KeyError, ValueError, RuntimeError, OSError) as error:
                        values[register] = f"unreadable: {error}"
                result[joint] = values
            torque_off(bus)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Gain check stopped: {error}\n")

    print(f"{'joint':15}" + "".join(f"{name[:10]:>12}" for name in REGISTERS[:8]))
    for joint, values in result.items():
        print(f"{joint:15}" + "".join(f"{str(values[name])[:10]:>12}" for name in REGISTERS[:8]))
    folder = Path("outputs/hardware")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now().astimezone():%Y%m%d-%H%M%S-%f}-servo-gains.json"
    path.write_text(json.dumps(dict(adapter_serial=args.serial, motors=result), indent=2) + "\n")
    print(f"Torque off at start and end. Saved {path}")


if __name__ == "__main__":
    main()
