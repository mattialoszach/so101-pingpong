"""Compare rendered, noisy and true blade observations on identical zero-action rolls."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from sim.env import BalanceEnv, FdVel
from sim.model import CONTROL_HZ, load_profile
from sim.wrist import distortion_map, render, scene
from vision.extrinsics import BALL_Z
from vision.tracking import HZ, PROFILE, Tracker, retaped_pose


def compare(env, renderer, data, mapping, seed, model=None):
    observation, _ = env.reset(seed=seed)
    tracker = Tracker(retaped_pose(), model)
    truth = FdVel()
    reference = FdVel()
    for tick in range(CONTROL_HZ * 2):
        position, height, _ = env.ball_state()
        velocity = truth.update(position)
        image = render(renderer, data, mapping, position * 1000, height_m=height)
        ball, row = tracker.observe(image, tick / CONTROL_HZ)
        error = dict(tick=tick, height_error_mm=1000 * (height - BALL_Z), status=row["status"])
        if ball is None:
            reference.reset()
        else:
            estimate = np.array([row["vx_m_s"], row["vy_m_s"]])
            np.testing.assert_allclose(estimate, reference.update(ball.xy_mm / 1000), atol=1e-12)
            error["camera"] = np.r_[ball.xy_mm - position * 1000, estimate - velocity]
            error["training"] = np.r_[(observation[:2] * env.radius - position) * 1000,
                                      observation[2:4] * 0.5 - velocity]
        yield error
        observation, _, terminated, truncated, _ = env.step(np.zeros(5))
        if terminated or truncated:
            break


def metrics(rows):
    paired = [row for row in rows if "camera" in row]
    result = dict(frames=len(rows), missed=len(rows) - len(paired))
    if paired:
        for method in ("camera", "training"):
            errors = np.array([row[method] for row in paired])
            rms = np.sqrt(np.mean(errors**2, axis=0))
            result[method] = dict(rms_xy_mm=rms[:2].tolist(), rms_velocity_m_s=rms[2:].tolist(),
                                  worst_xy_mm=np.abs(errors[:, :2]).max(axis=0).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimator", type=Path, help="optional neural checkpoint instead of geometry")
    args = parser.parse_args()
    estimator = None
    if args.estimator:
        from vision.estimator import load_estimator
        estimator = load_estimator(args.estimator)
    if HZ != CONTROL_HZ:
        raise ValueError("Tracker and simulation nominal rates differ")
    profile = load_profile(PROFILE)
    env = BalanceEnv(profile)
    size = (3200, 1800)
    model, data = scene(profile, size)
    mapping = distortion_map(size)
    seeds = list(range(63000, 63005))
    with mujoco.Renderer(model, width=size[0], height=size[1]) as renderer:
        rows = [row for seed in seeds for row in compare(env, renderer, data, mapping, seed, estimator)]
    env.close()
    report = dict(seeds=seeds, estimator=str(args.estimator) if args.estimator else "geometry", all_frames=metrics(rows),
                  off_plane=metrics([row for row in rows if abs(row["height_error_mm"]) > 0.5]),
                  settled=metrics([row for row in rows if row["tick"] >= 8 and abs(row["height_error_mm"]) <= 0.5]))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
