"""Seed-paired, headless evaluation using the same observations as training."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim.env import BalanceEnv, push_schedule
from sim.model import CONTROL_HZ, ROOT, load_profile
from sim.ppo import ActorCritic


@torch.inference_mode()
def evaluate(env, actor, episodes, seed, nudges=0, delays=None):
    records = []
    if delays is None:
        delays = range(env.profile["randomization"]["max_latency"] + 1)
    for latency in delays:
        for trial in range(seed, seed + episodes):
            observation, _ = env.reset(seed=trial, options={"latency": latency})
            env.pushes = push_schedule(np.random.default_rng(trial + 777), nudges)
            distance_sum = speed_sq = change_sq = 0.0
            previous = np.zeros(5)
            for tick in range(1, env.max_steps + 1):
                action = np.zeros(5) if actor is None else actor(torch.from_numpy(observation)).numpy()
                observation, _, terminated, truncated, info = env.step(action)
                distance_sum += info["dist"]
                velocity = env.data.qvel[env.dofs]
                speed_sq += velocity @ velocity
                difference = velocity - previous
                change_sq += difference @ difference
                previous = velocity
                if terminated or truncated:
                    records.append(dict(seed=trial, length=tick, mean_mm=1000 * distance_sum / tick,
                                        rms_rad_s=float(np.sqrt(speed_sq / (5 * tick))),
                                        rms_rad_s2=float(CONTROL_HZ * np.sqrt(change_sq / (5 * tick))),
                                        applied=sum(time < tick for time in env.pushes), **info))
                    break
        report(f"delay {latency}", records[-episodes:])
    report("all", records)
    return records


def pitched(profile, degrees, level=False):
    """Rotate about the jaw tip, optionally re-leveling the simulated wrist."""
    if not degrees:
        return profile
    profile = deepcopy(profile)
    if "jaw_model" not in profile:
        raise ValueError("pitch testing requires a measured jaw profile")
    paddle = profile["paddle"]
    original = np.asarray(paddle["quat_in_gripper_wxyz"], dtype=float)
    half = np.deg2rad(degrees) / 2
    rotated = np.empty(4)
    mujoco.mju_mulQuat(rotated, original, np.array([np.cos(half), np.sin(half), 0., 0.]))
    length = -paddle["center_in_gripper_m"][2] - profile["jaw_model"]["tip_depth_mm"] / 1000
    offsets = []
    for orientation in (original, rotated):
        offset = np.empty(3)
        mujoco.mju_rotVecQuat(offset, np.array([0., length, 0.]), orientation)
        offsets.append(offset)
    paddle["center_in_gripper_m"] = (paddle["center_in_gripper_m"] + offsets[1] - offsets[0]).tolist()
    paddle["quat_in_gripper_wxyz"] = rotated.tolist()
    if level:
        env = BalanceEnv(profile)
        axis = env.data.xaxis[env.model.joint("wrist_flex").id]
        normal = env.rotation[:, 2]
        correction = np.arctan2(axis @ np.cross(normal, [0., 0., 1.]), normal[2])
        profile["home_rad"][3] += float(correction)
        env.close()
    return profile


def report(label, records):
    successes = sum(row["is_success"] for row in records)
    length = np.mean([row["length"] for row in records])
    unstable = sum(row["bad_qacc"] for row in records)
    print(f"{label:8} {successes:3}/{len(records)} successes | {length:5.1f} steps | {unstable} unstable", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--controller", type=Path, default=ROOT / "weights/reference.pt")
    policy.add_argument("--zero", action="store_true", help="hold the initial joint targets")
    parser.add_argument("--profile", type=Path, help="override checkpoint physics for a transfer evaluation")
    parser.add_argument("--episodes", type=int, default=40, help="per latency")
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--nudges", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--seconds", type=int, choices=(10, 60), default=10)
    parser.add_argument("--pitch", type=float, default=0, help="taped mount offset in degrees")
    parser.add_argument("--level", action="store_true", help="compensate the known pitch at home")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("--episodes must be positive and --seed nonnegative")
    if not np.isfinite(args.pitch) or abs(args.pitch) >= 2:
        parser.error("use a finite pitch strictly between -2 and 2 degrees")
    torch.set_num_threads(1)
    actor, profile, iteration = None, None, None
    if not args.zero:
        checkpoint = torch.load(args.controller, map_location="cpu", weights_only=True)
        network = ActorCritic()
        network.load_state_dict(checkpoint["model"])
        actor = network.eval().actor
        profile = checkpoint.get("profile")
        iteration = checkpoint.get("iter")
    if args.profile:
        profile = load_profile(args.profile)
    if args.pitch and not (profile and "jaw_model" in profile):
        parser.error("--pitch requires a taped controller or --profile configs/taped.json")
    env = BalanceEnv(pitched(profile or load_profile(), args.pitch, args.level))
    env.max_steps = CONTROL_HZ * args.seconds
    policy_name = "zero" if args.zero else str(args.controller)
    print(policy_name, "|", env.profile["source"])
    print(f"Iteration: {iteration} | seeds {args.seed}..{args.seed + args.episodes - 1}")
    records = evaluate(env, actor, args.episodes, args.seed, args.nudges)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"profile": env.profile, "policy": policy_name,
                                        "iteration": iteration, "nudges": args.nudges, "seconds": args.seconds,
                                        "pitch": args.pitch, "level": args.level, "episodes": records}, indent=2))


if __name__ == "__main__":
    main()
