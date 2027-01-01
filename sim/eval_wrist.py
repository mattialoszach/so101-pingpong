"""Compare controllers on the same seeded simulated runs, in parallel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import torch

from hardware.wrist_control import WristController, gains_from
from hardware.wrist_session import CONTROLLERS
from sim.model import CONTROL_HZ, GAINS, ROOT, SIM, load_profile
from sim.wrist_env import WristEnv
from sim.wrist_policy import FAST_SCALE, SCALE, LearnedController, load_actor


_ENVS = {}


def controller_for(env, name, gains=None):
    """A function that makes a fresh controller; `name` from CONTROLLERS or the path of a trained policy."""
    if name == "classic":
        gains = gains_from(gains or json.loads(GAINS.read_text())["gains"])
    else:
        torch.set_num_threads(1)
        actor, trained = load_actor(ROOT / f"weights/{name}.pt" if name in CONTROLLERS else name)
        gains = replace(gains_from(trained["gains"]), delay=1)          # as on the arm
        scale = FAST_SCALE if trained["fast"] else SCALE

    def make():
        controller = WristController(env.tilt, gains)
        if name != "classic":
            controller = LearnedController(actor, trained["mode"], controller, scale)
        return lambda sample: controller.act(sample.ball_m, sample.angles, sample.target, sample.fresh)
    return make


def is_fast(name):
    return name != "classic" and load_actor(ROOT / f"weights/{name}.pt" if name in CONTROLLERS else name)[1]["fast"]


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


def job(work):
    name, gains, lean, speed, seconds, seeds = work
    key = (is_fast(name), lean, speed, seconds)
    if key not in _ENVS:
        _ENVS[key] = WristEnv(load_profile(SIM), seconds, lean, fast=key[0], launch_m_s=speed)
    make = controller_for(_ENVS[key], name, gains)
    return [episode(_ENVS[key], make, seed) for seed in seeds]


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
    parser.add_argument("controllers", nargs="*", default=list(CONTROLLERS), metavar="controller",
                        help=f"{', '.join(CONTROLLERS)} or a policy file (default: all five)")
    parser.add_argument("--gains", type=Path, default=GAINS, help="for the classic controller")
    parser.add_argument("--lean", type=float, nargs="+", default=[1])
    parser.add_argument("--speed", type=float, nargs="+", default=[None],
                        help="roll the ball once at this speed (m/s) instead of random rolls and pushes")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=500000, help="tuning and training never use seeds from 500000")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count() - 2)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    gains = json.loads(args.gains.read_text())["gains"]
    seeds = np.array_split(np.arange(args.seed, args.seed + args.episodes), 16)
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for lean in args.lean:
            for speed in args.speed:
                for name in args.controllers:
                    work = [(name, gains, lean, speed, args.seconds, part.tolist()) for part in seeds if len(part)]
                    result = summary([row for rows in pool.map(job, work) for row in rows])
                    results.append(dict(controller=Path(name).stem, lean_deg=lean, speed_m_s=speed, **result))
                    show(f"{Path(name).stem}, lean {lean:g}" + ("" if speed is None else f", {100 * speed:g} cm/s"), result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(dict(seed=args.seed, seconds=args.seconds, results=results), indent=2))


if __name__ == "__main__":
    main()
