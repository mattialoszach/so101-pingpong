"""Train the ball position network on simulated runs and the detections a camera would make of them."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from hardware.wrist_control import WristController, gains_from
from sim.model import CONTROL_HZ, GAINS, SIM, load_profile
from sim.wrist_env import WristEnv
from vision.estimator import HISTORY, POSITION_SCALE, VELOCITY_SCALE, features, network, specification
from vision.extrinsics import RADIUS
from vision.tracking import wrist_pose


def collect(count, seed):
    """Ball centres and speeds in the blade frame while the classic controller runs with extra noise."""
    profile = load_profile(SIM)
    profile["balance"]["launch"]["within_m"] = 0.061                # cover the whole blade
    env = WristEnv(profile)
    gains = gains_from(json.loads(GAINS.read_text())["gains"])
    rng = np.random.default_rng(seed)
    centers, speeds, ages = np.empty((count, 3)), np.empty((count, 2)), np.empty(count, dtype=int)
    index = episodes = 0
    while index < count:
        sample, _ = env.reset(seed=int(rng.integers(1_000_000, 2**31)))
        controller = WristController(env.tilt, gains)
        noise, velocity, previous = rng.uniform(0.02, 0.45), np.zeros(2), None
        episodes += 1
        for tick in range(env.max_steps):
            position, height, _ = env.ball_state()
            if previous is not None:
                velocity += 0.5 * ((position - previous) * CONTROL_HZ - velocity)
            previous = position.copy()
            centers[index], speeds[index], ages[index] = (*position, height), velocity, tick
            index += 1
            action = controller.act(sample.ball_m, sample.angles, sample.target, sample.fresh)[3:]
            sample, _, terminated, truncated, info = env.step(action + rng.normal(0, noise, 2))
            if info["bad_qacc"]:
                raise ValueError("Unstable simulation during data collection")
            if terminated or truncated or index == count:
                break
    pose = wrist_pose()
    rays = np.einsum("ij,nj->ni", pose.rotation, centers) + pose.translation
    if not np.isfinite(rays).all() or np.any(rays[:, 2] <= RADIUS):
        raise ValueError("Invalid simulated camera rays")
    detections = features(rays, RADIUS / np.linalg.norm(rays, axis=1))
    offsets = np.arange(1 - HISTORY, 1)
    windows = detections[np.maximum(0, np.arange(count)[:, None] + offsets)]
    windows[ages[:, None] + offsets < 0] = 0
    targets = np.column_stack((centers[:, :2] / POSITION_SCALE, speeds / VELOCITY_SCALE))
    print(f"{count} simulated samples from {episodes} episodes", flush=True)
    return torch.from_numpy(windows), torch.tensor(targets, dtype=torch.float32)


def augment(windows):
    count = len(windows)
    result = windows.clone()
    jitter = torch.randn(count, 1, 2) * 0.0006 + torch.randn(count, HISTORY, 2) * 0.0002
    result[:, :, :2] += jitter / torch.tensor([0.3, 0.06])
    scale = torch.empty(count, 1).uniform_(0.91, 1.04) + torch.randn(count, HISTORY) * 0.002
    result[:, :, 2] = (result[:, :, 2] + 0.092 / 0.03) * scale - 0.092 / 0.03
    result[windows[:, :, 3] == 0] = 0
    reset = torch.rand(count)
    result[reset < 0.08, 0] = 0
    result[reset < 0.04, 1] = 0
    return result.flatten(1)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    windows, targets = collect(args.frames, args.seed)
    validation, truth = collect(max(1000, args.frames // 10), args.seed + 1)
    validation = augment(validation)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0001)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        samples = augment(windows)
        for indices in torch.randperm(args.frames).split(512):
            error = model(samples[indices]) - targets[indices]
            loss = error[:, :2].square().mean() + 0.025 * error[:, 2:].square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            delta = (model(validation) - truth)[:, :2] * (1000 * POSITION_SCALE)
            rms = delta.square().mean(0).sqrt()
            score = float(rms.norm())
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation error")
        if score < best:
            best = score
            checkpoint = dict(model=deepcopy(model.state_dict()), spec=specification(), epoch=epoch,
                              seed=args.seed, frames=args.frames, epochs=args.epochs, validation_mm=rms.tolist())
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch}: validation RMS {rms[0]:.3f}, {rms[1]:.3f} mm", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(checkpoint, stream)
    print(f"Saved epoch {checkpoint['epoch']} to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=80000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=765432)
    parser.add_argument("--output", type=Path, default=Path("outputs/estimator.pt"))
    args = parser.parse_args()
    if args.output.exists() or args.frames < 1 or args.epochs < 1 or args.seed < 0:
        parser.error("Use a new output path, positive frames and epochs and a nonnegative seed")
    train(args)


if __name__ == "__main__":
    main()
