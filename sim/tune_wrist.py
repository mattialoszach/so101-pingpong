"""Tune the motion filter and controller together (cross-entropy search on shared seeds)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np

from hardware.wrist_control import Gains
from sim.eval_wrist import GAINS, job, show, summary
from sim.model import ROOT
from sim.wrist_env import PROFILE

# name: (start, spread of its logarithm)
SEARCH = dict(lead=(2.0, 0.4), frequency=(2.5, 0.3), damping=(0.9, 0.25), position_noise_m=(0.002, 0.6), along_noise_m=(0.004, 0.6),
              accel_noise=(0.3, 0.6), lean_drift=(0.05, 0.8), lean_start=(0.25, 0.5), trim=(0.05, 0.8))


def cost(rows, seconds):
    """Failures first; then calm wrists and a centred ball."""
    result = summary(rows)
    return (1 - result["success"]) + 0.05 * (1 - result["seconds"] / seconds) \
        + 0.0015 * result["joint_deg_s"] + 0.002 * result["median_mm"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--population", type=int, default=36)
    parser.add_argument("--episodes", type=int, default=40, help="per candidate and lean")
    parser.add_argument("--lean", type=float, nargs="+", default=[1, 2.5])
    parser.add_argument("--seconds", type=int, default=5, help="almost all balls are lost in the first second")
    parser.add_argument("--workers", type=int, default=os.cpu_count() - 2)
    parser.add_argument("--start", type=Path, help="continue from saved gains with half the spread")
    parser.add_argument("--seed", type=int, default=0, help="search seed; use a new one for each continuation")
    parser.add_argument("--output", type=Path, default=GAINS)
    args = parser.parse_args()
    names = list(SEARCH)
    center = np.log([SEARCH[name][0] for name in names])
    spread = np.array([SEARCH[name][1] for name in names])
    if args.start:
        saved = json.loads(args.start.read_text())["gains"]
        center, spread = np.log([saved.get(name, SEARCH[name][0]) for name in names]), spread / 2
    rng = np.random.default_rng(args.seed)
    base = asdict(Gains())

    def works(vectors, seeds):
        return [("classic", {**base, **dict(zip(names, np.exp(vector).tolist()))}, lean, args.seconds, list(seeds), PROFILE)
                for vector in vectors for lean in args.lean]

    def score(pool, vectors, seeds):
        rows = list(pool.map(job, works(vectors, seeds)))
        size = len(args.lean)
        return np.array([np.mean([cost(part, args.seconds) for part in rows[i:i + size]]) for i in range(0, len(rows), size)])

    with ProcessPoolExecutor(args.workers) as pool:
        for number in range(args.rounds):
            vectors = center + spread * rng.normal(size=(args.population, len(names)))
            vectors[0] = center
            seeds = range(first := 10000 * args.seed + 1000 * (number + 1), first + args.episodes)     # fresh every round
            costs = score(pool, vectors, seeds)
            elite = vectors[np.argsort(costs)[:args.population // 6]]
            center = 0.3 * center + 0.7 * elite.mean(axis=0)
            spread = 0.3 * spread + 0.7 * elite.std(axis=0)
            print(f"round {number + 1:2}  best {costs.min():.3f}  center {costs[0]:.3f}  "
                  + "  ".join(f"{name} {value:.3g}" for name, value in zip(names, np.exp(center))), flush=True)
        gains = {**base, **{name: float(f"{value:.3g}") for name, value in zip(names, np.exp(center))}}
        for lean in args.lean:
            seeds = np.array_split(np.arange(400000, 400300), 16)
            rows = pool.map(job, [("classic", gains, lean, 10, part.tolist(), PROFILE) for part in seeds])
            show(f"tuned, lean {lean:g}", summary([row for part in rows for row in part]))
    args.output.write_text(json.dumps(dict(
        source=f"sim.tune_wrist on {PROFILE.relative_to(ROOT)}, leans {args.lean}", gains=gains), indent=2) + "\n")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
