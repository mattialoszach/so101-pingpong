"""Seeded evaluation of two-wrist controllers in sim.wrist_env, in parallel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np

from hardware.wrist_control import Gains, WristController, gains_from
from sim.model import CONTROL_HZ, load_profile
from sim.wrist_env import PROFILE, WristEnv

GAINS = PROFILE.parent / "wrist-gains.json"
_ENVS = {}


def environment(lean, seconds, profile):
    key = (lean, seconds, str(profile))
    if key not in _ENVS:
        _ENVS[key] = WristEnv(load_profile(profile), seconds, lean)
    return _ENVS[key]


def episode(env, controller, seed):
    """`controller()` makes a function from sample to goal changes. Reports survival, distance and activity."""
    sample, _ = env.reset(seed=seed)
    controller = controller()
    distances, goals, joints = [], [], []
    for tick in range(1, env.max_steps + 1):
        sample, _, terminated, truncated, info = env.step(controller(sample))
        distances.append(info["dist"])
        goals.append(env.command_offset[3:5].copy())
        joints.append(env.encoder[3:5].copy())
        if terminated or truncated:
            break
    seconds = tick / CONTROL_HZ
    moves = np.diff(goals, axis=0) if len(goals) > 1 else np.zeros((1, 2))
    signs = [np.sign(column[np.abs(column) > 1e-9]) for column in moves.T]
    return dict(seed=seed, seconds=seconds, success=info["is_success"], safety_stop=info["safety_stop"],
                median_mm=1000 * float(np.median(distances[len(distances) // 2:])),
                goal_deg_s=float(np.degrees(np.abs(moves).sum()) / seconds),
                joint_deg_s=float(np.degrees(np.abs(np.diff(joints, axis=0)).sum()) / seconds) if len(joints) > 1 else 0.0,
                reversals_s=float(np.mean([(np.diff(sign) != 0).sum() for sign in signs]) / seconds))


def classic(env, values):
    """`lean_known_deg` in `values`: the lean was measured beforehand, wrong by this much."""
    gains, known = gains_from(values), values.get("lean_known_deg")

    def make():
        lean = error = None
        if known is not None:
            error = 0.6 * 9.81 * np.deg2rad(known)
            angle = np.random.default_rng(env.np_random_seed + 9).uniform(0, 2 * np.pi)
            lean = env.true_lean() + error * np.array([np.cos(angle), np.sin(angle)])
        controller = WristController(env.tilt, gains, lean, error)
        return lambda sample: controller.act(sample.ball_m, sample.angles, sample.target, sample.fresh)
    return make


def policy(env, path):
    from sim.wrist_policy import load_policy
    return load_policy(env, path)


def job(work):
    kind, values, lean, seconds, seeds, profile = work
    env = environment(lean, seconds, profile)
    make = (classic if kind == "classic" else policy)(env, values)
    return [episode(env, make, seed) for seed in seeds]


def evaluate(pool, kind, values, lean, seeds, seconds=10, profile=PROFILE, parts=16):
    chunks = [chunk.tolist() for chunk in np.array_split(np.asarray(seeds), parts) if len(chunk)]
    rows = pool.map(job, [(kind, values, lean, seconds, chunk, profile) for chunk in chunks])
    return [row for part in rows for row in part]


def summary(rows):
    success = np.array([row["success"] for row in rows])
    error = 1.96 * np.sqrt(success.mean() * (1 - success.mean()) / len(rows))
    mean = {key: float(np.mean([row[key] for row in rows])) for key in
            ("seconds", "median_mm", "goal_deg_s", "joint_deg_s", "reversals_s", "safety_stop")}
    return dict(episodes=len(rows), success=float(success.mean()), plus_minus=float(error), **mean)


def show(label, result):
    print(f"{label:34} {100 * result['success']:5.1f}% ±{100 * result['plus_minus']:.1f}  mean {result['seconds']:5.1f} s  "
          f"median {result['median_mm']:4.1f} mm  wrist travel {result['joint_deg_s']:5.1f} deg/s  "
          f"goal reversals {result['reversals_s']:4.1f}/s  safety stops {100 * result['safety_stop']:.1f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gains", type=Path, default=GAINS)
    parser.add_argument("--policy", type=Path, nargs="*", default=[], help="trained wrist policies to compare")
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--lean-known", type=float, help="classic: lean measured before the run, off by this many degrees")
    parser.add_argument("--lean", type=float, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=500000, help="tuning and training never use seeds from 500000")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count() - 2)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    values = json.loads(args.gains.read_text())["gains"] if args.gains.exists() else asdict(Gains())
    if args.lean_known is not None:
        values = {**values, "lean_known_deg": args.lean_known}
    contenders = [("classic", "classic", values)] + [(path.stem, "policy", str(path)) for path in args.policy]
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for lean in args.lean:
            for name, kind, setting in contenders:
                rows = evaluate(pool, kind, setting, lean, range(args.seed, args.seed + args.episodes), args.seconds, args.profile)
                results[f"{name} lean {lean:g}"] = summary(rows)
                show(f"{name}, lean {lean:g} deg", results[f"{name} lean {lean:g}"])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(dict(seed=args.seed, seconds=args.seconds, profile=str(args.profile),
                                             gains=values, results=results), indent=2))


if __name__ == "__main__":
    main()
