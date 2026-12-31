"""Close the frozen policy loop on rendered wrist frames, never on a hardware interface."""
import argparse
from collections import deque
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim.env import BalanceEnv, FdVel, OBS_DIM, push_schedule
from sim.model import CONTROL_HZ, load_profile
from sim.train_estimator import frozen_actor
from sim.wrist import distortion_map, render, scene
from vision.estimator import CHECKPOINT, VELOCITY_SCALE, load_estimator
from vision.tracking import HZ, PROFILE, Tracker, retaped_pose


def camera_observation(row, proprioception, radius):
    if row is None or row["status"] not in ("acquired", "tracking", "coasting"):
        return None
    position = np.array([row["x_mm"], row["y_mm"]]) / (1000 * radius)
    speed = np.array([row["vx_m_s"], row["vy_m_s"]]) / VELOCITY_SCALE
    observation = np.concatenate((position, speed, proprioception)).astype(np.float32)
    if observation.shape != (OBS_DIM,) or not np.isfinite(observation).all():
        raise ValueError("Invalid camera policy input")
    return observation


class CameraPolicy:
    """One episode of camera observations and delayed inference, shared with the live viewer."""

    def __init__(self, actor, estimator, radius, delay=0):
        self.actor = actor
        self.radius = radius
        self.tracker = Tracker(retaped_pose(), estimator)
        self.pending = deque([None] * delay)

    @torch.inference_mode()
    def step(self, image, tick, proprioception):
        ball, row = self.tracker.observe(image, tick / CONTROL_HZ)
        self.pending.append(row)
        observation = camera_observation(self.pending.popleft(), proprioception, self.radius)
        action = None if observation is None else self.actor(torch.from_numpy(observation)).numpy()
        return ball, row, action


@torch.inference_mode()
def episode(env, actor, estimator, capture, seed, latency, args):
    state, _ = env.reset(seed=seed, options={"latency": latency})
    env.pushes = push_schedule(np.random.default_rng(seed + 777), args.nudges)
    policy = CameraPolicy(actor, estimator, env.radius, args.camera_delay)
    truth = FdVel()
    errors = []
    misses = holds = 0
    distance_sum = 0.
    for tick in range(env.max_steps):
        position, height, _ = env.ball_state()
        velocity = truth.update(position)
        lost = args.drop_every and (tick + 1) % args.drop_every == 0
        image = None if lost else capture(position, height)
        ball, row, action = policy.step(image, tick, state[4:])
        if ball is None:
            misses += 1
        else:
            speed = np.array([row["vx_m_s"], row["vy_m_s"]])
            errors.append(np.r_[ball.xy_mm - position * 1000, speed - velocity])
        if action is None:
            holds += 1
            action = np.zeros(5)
        state, _, terminated, truncated, info = env.step(action)
        distance_sum += info["dist"]
        if terminated or truncated:
            break
    return dict(seed=seed, latency=latency, success=info["is_success"], unstable=info["bad_qacc"],
                frames=tick + 1, missed=misses, held=holds, applied=sum(time <= tick for time in env.pushes),
                mean_mm=1000 * distance_sum / (tick + 1),
                squared_errors=np.square(np.asarray(errors).reshape(-1, 4)).sum(0).tolist())


def summarize(records):
    frames = sum(row["frames"] for row in records)
    missed = sum(row["missed"] for row in records)
    result = dict(trials=len(records), successes=sum(row["success"] for row in records),
                  unstable=sum(row["unstable"] for row in records), frames=frames, missed=missed,
                  holds=sum(row["held"] for row in records))
    if frames > missed:
        total = np.sum([row["squared_errors"] for row in records], axis=0)
        rms = np.sqrt(total / (frames - missed))
        result.update(rms_xy_mm=rms[:2].tolist(), rms_velocity_m_s=rms[2:].tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimator", type=Path, default=CHECKPOINT)
    parser.add_argument("--method", choices=("neural", "geometry", "both"), default="both")
    parser.add_argument("--episodes", type=int, default=1, help="10-second trials per command delay")
    parser.add_argument("--seed", type=int, default=81000)
    parser.add_argument("--nudges", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--camera-delay", type=int, default=0, help="extra frames of sensor delay")
    parser.add_argument("--drop-every", type=int, default=0, help="suppress each Nth capture (0 disables)")
    parser.add_argument("--visual-scale", type=float, default=1., help="change only the rendered ball radius")
    parser.add_argument("--json", type=Path, help="new report path")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0 or not 0 <= args.camera_delay <= 30 or args.drop_every < 0:
        parser.error("Invalid trial count, seed, camera delay or dropout interval")
    if not 0.8 <= args.visual_scale <= 1.2 or HZ != CONTROL_HZ:
        parser.error("Expected matching rates and visual scale between 0.8 and 1.2")
    if args.json and args.json.exists():
        parser.error("Choose a new report path")
    torch.set_num_threads(1)
    actor = frozen_actor()
    methods = {}
    if args.method != "geometry":
        methods["neural"] = load_estimator(args.estimator)
    if args.method != "neural":
        methods["geometry"] = None
    profile = load_profile(PROFILE)
    env = BalanceEnv(profile)
    size = (3200, 1800)
    model, data = scene(profile, size)
    model.geom("ball_geom").size[0] *= args.visual_scale
    mapping = distortion_map(size)
    report = dict(settings={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    try:
        with mujoco.Renderer(model, width=size[0], height=size[1]) as renderer:
            def capture(position, height):
                return render(renderer, data, mapping, position * 1000, height_m=height)

            for name, estimator in methods.items():
                records = []
                for latency in range(profile["randomization"]["max_latency"] + 1):
                    for seed in range(args.seed, args.seed + args.episodes):
                        records.append(episode(env, actor, estimator, capture, seed, latency, args))
                    print(name, "delay", latency, summarize(records[-args.episodes:]), flush=True)
                report[name] = dict(summary=summarize(records), episodes=records)
                print(name, "all", report[name]["summary"], flush=True)
    finally:
        env.close()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("x") as stream:
            json.dump(report, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
