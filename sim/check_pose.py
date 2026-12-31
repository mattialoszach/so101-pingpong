"""Compare a saved five-joint observation with the retaped model, entirely offline."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np

from hardware.calibration import ARM_JOINTS, DEFAULT_FILE, load_arm_calibration
from hardware.check_arm import checked_ticks
from sim.model import CONTROL_HZ, JOINTS, ROOT, build_model, load_profile, set_gripper_home


def inferred_pose(report, arm):
    if JOINTS != ARM_JOINTS:
        raise ValueError("Simulation and arm joint order differ")
    ticks = checked_ticks(report, arm)
    if any(motor.drive_mode != 0 for motor in arm.values()):
        raise ValueError("Only the direct-sign midpoint hypothesis is supported")
    angles = []
    for joint in JOINTS:
        midpoint = (arm[joint].range_min + arm[joint].range_max) / 2
        angles.append((ticks[joint] - midpoint) * 2 * np.pi / 4095)
    return np.array(angles)


def blade_tilt(profile, angles):
    model = build_model(profile)
    data = mujoco.MjData(model)
    for joint, angle in zip(JOINTS, angles, strict=True):
        data.joint(joint).qpos[0] = angle
    mujoco.mj_forward(model, data)
    vertical = data.geom("paddle_blade").xmat.reshape(3, 3)[2].clip(-1, 1)
    return np.rad2deg(np.arcsin(vertical[:2])), np.rad2deg(np.arccos(vertical[2]))


def leveled_proxy(profile, angles):
    """Keep the inferred proximal posture, preserving nominal flex sum and wrist roll."""
    proxy = deepcopy(profile)
    home = np.array(profile["home_rad"], dtype=float)
    home[3] += np.sum(home[1:3] - angles[1:3])
    home[:3] = angles[:3]
    proxy["home_rad"] = home.tolist()
    return proxy


def return_screen(recording, arm, current):
    """Screen a joint-space segment on a leveled proxy, never generate motor commands."""
    if recording.get("kind") != "level_candidate":
        raise ValueError("Expected the measured level recording")
    home = checked_ticks(recording, arm)
    profile = leveled_proxy(load_profile(ROOT / "configs/wrist-retaped.json"), inferred_pose(recording, arm))
    model = build_model(profile)
    data = mujoco.MjData(model)
    set_gripper_home(model, data, profile)
    data.joint("ball_joint").qpos[:3] = [0, 0, 2]
    indices = [model.joint(joint).qposadr[0] for joint in JOINTS]
    limits = np.array([model.joint(joint).range for joint in JOINTS])
    delta = np.array([current[joint] - home[joint] for joint in JOINTS])
    steps = max(1, int(np.max(np.abs(delta))))
    outside = set()
    contacts = set()
    for fraction in np.linspace(1, 0, steps + 1):
        angles = profile["home_rad"] + fraction * delta * (2 * np.pi / 4096)
        outside.update(joint for joint, angle, bounds in zip(JOINTS, angles, limits, strict=True)
                       if not bounds[0] <= angle <= bounds[1])
        data.qpos[indices] = angles
        mujoco.mj_forward(model, data)
        for contact in data.contact:
            bodies = sorted(model.body(model.geom_bodyid[index]).name for index in contact.geom)
            contacts.add(" / ".join(bodies))
    return dict(samples=steps + 1, outside_model_range=sorted(outside), modeled_contacts=sorted(contacts))


def static_pose(profile):
    """Horizontal reach in metres and static joint moments, without ball contact."""
    model = build_model(profile)
    data = mujoco.MjData(model)
    set_gripper_home(model, data, profile)
    for joint, angle in zip(JOINTS, profile["home_rad"], strict=True):
        data.joint(joint).qpos[0] = angle
    data.joint("ball_joint").qpos[:3] = [0, 0, 2]
    mujoco.mj_forward(model, data)
    if data.ncon:
        raise ValueError("Unexpected contact in static load comparison")
    offset = data.geom("paddle_blade").xpos - data.joint("shoulder_pan").xanchor
    loads = np.abs([data.qfrc_bias[model.joint(joint).dofadr[0]] for joint in JOINTS])
    return float(np.linalg.norm(offset[:2])), loads


def gravity_loads(profile):
    return static_pose(profile)[1]


def compare_reach(report, arm):
    """Compare level-paddle models only. Never derive a motor goal from this estimate."""
    profile = load_profile(ROOT / "configs/wrist-retaped.json")
    proxy = leveled_proxy(profile, inferred_pose(report, arm))
    reach, loads = static_pose(proxy)
    nominal, reference_loads = static_pose(profile)
    return (round(100 * reach), round(100 * nominal), float(loads[1]), float(reference_loads[1]))


def compare(profile, proxy, episodes):
    import torch
    from sim.env import BalanceEnv
    from sim.eval_policy import evaluate
    from sim.ppo import ActorCritic

    torch.set_num_threads(1)
    checkpoint = torch.load(ROOT / "weights/taped-recovery-100.pt", map_location="cpu", weights_only=True)
    network = ActorCritic()
    network.load_state_dict(checkpoint["model"])
    actor = network.eval().actor
    for name, config in (("Retaped home", profile), ("Hypothetical leveled proxy", proxy)):
        env = BalanceEnv(config)
        try:
            env.max_steps = 10 * CONTROL_HZ
            print(f"{name}, 10 s, seeds 63000..{63000 + episodes - 1}", flush=True)
            evaluate(env, actor, episodes, 63000)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON from hardware.check_arm")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="existing follower calibration")
    parser.add_argument("--episodes", type=int, default=0, help="paired trials per delay on level models only")
    args = parser.parse_args()
    if args.episodes < 0:
        parser.error("--episodes cannot be negative")
    try:
        report = json.loads(args.report.read_text())
        angles = inferred_pose(report, load_arm_calibration(args.file))
        profile = load_profile(ROOT / "configs/wrist-retaped.json")
        slopes, total = blade_tilt(profile, angles)
        print("Offline midpoint hypothesis only. Not measured angles or motion targets.")
        print(f"Model: across {slopes[0]:+.2f}°, along {slopes[1]:+.2f}°, total tilt {total:.2f}°")
        if report["measured_tilt_deg"] is not None:
            residual = slopes - report["measured_tilt_deg"]
            print(f"Model minus measured: across {residual[0]:+.2f}°, along {residual[1]:+.2f}°")
        proxy = leveled_proxy(profile, angles)
        print("Simulated gravity loads without ball (N·m), not motor limits:")
        print("Joint            Retaped home   Leveled proxy")
        for joint, nominal, inferred in zip(JOINTS, gravity_loads(profile), gravity_loads(proxy), strict=True):
            print(f"{joint:16} {nominal:12.3f} {inferred:15.3f}")
        if args.episodes:
            compare(profile, proxy, args.episodes)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Pose comparison stopped: {error}\n")


if __name__ == "__main__":
    main()
