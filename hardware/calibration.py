"""Inspect an existing LeRobot follower calibration offline, excluding the gripper."""
import argparse
from dataclasses import dataclass, fields
import json
from pathlib import Path


DEFAULT_FILE = (Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
                / "my_awesome_follower_arm.json")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


@dataclass(frozen=True)
class MotorCalibration:
    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int


def load_arm_calibration(path=DEFAULT_FILE):
    saved = json.loads(Path(path).expanduser().read_text())
    if not isinstance(saved, dict):
        raise ValueError("Expected a LeRobot motor calibration object")
    arm = {}
    keys = [field.name for field in fields(MotorCalibration)]
    for motor_id, joint in enumerate(ARM_JOINTS, start=1):
        record = saved.get(joint)
        if not isinstance(record, dict) or not all(type(record.get(key)) is int for key in keys):
            raise ValueError(f"Missing or invalid calibration for {joint}")
        motor = MotorCalibration(**{key: record[key] for key in keys})
        if motor.id != motor_id:
            raise ValueError(f"Expected {joint} on motor ID {motor_id}, got {motor.id}")
        if motor.drive_mode not in (0, 1) or not 0 <= motor.range_min < motor.range_max <= 4095:
            raise ValueError(f"Invalid drive mode or encoder range for {joint}")
        arm[joint] = motor
    return arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="existing SO-101 follower JSON")
    args = parser.parse_args()
    try:
        arm = load_arm_calibration(args.file)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Arm calibration: {error}\n")
    print(f"Offline only: {args.file} | no motor connection, gripper excluded")
    for joint, motor in arm.items():
        print(f"{motor.id}  {joint:15}  offset {motor.homing_offset:+5}  "
              f"saved range {motor.range_min:4}..{motor.range_max:4} ticks")
    print("Saved encoder ranges are not safe motion limits. Hardware not verified.")


if __name__ == "__main__":
    main()
