"""Train a new wrist estimator from simulated trajectories and analytic sphere detections."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim.env import BalanceEnv, FdVel, push_schedule
from sim.model import CONTROL_HZ, ROOT, load_profile
from sim.ppo import ActorCritic
from vision.estimator import HISTORY, POSITION_SCALE, VELOCITY_SCALE, features, network, specification
from vision.extrinsics import BALL_Z, RADIUS
from vision.tracking import HZ, PROFILE, retaped_pose


POLICY = ROOT / "weights/taped-recovery-100.pt"


def frozen_actor(path=POLICY):
    """A checksummed policy from weights/ (default: the bundled recovery policy)."""
    path = Path(path)
    if path.resolve().parent != (ROOT / "weights").resolve():
        raise ValueError("Policies must be installed in weights/ and listed in weights/SHA256SUMS")
    digest = sha256(path.read_bytes()).hexdigest()
    if f"{digest}  weights/{path.name}" not in (ROOT / "weights/SHA256SUMS").read_text().splitlines():
        raise ValueError("Frozen policy checksum mismatch")
    controller = ActorCritic()
    controller.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return controller.eval().requires_grad_(False).actor


@torch.inference_mode()
def collect(actor, count, seed):
    env = BalanceEnv(load_profile(PROFILE))
    if not np.isclose(env.radius, POSITION_SCALE) or HZ != CONTROL_HZ or not np.isclose(env.ball_radius, RADIUS):
        raise ValueError("Unexpected blade, ball or control rate")
    rng = np.random.default_rng(seed)
    centers = np.empty((count, 3))
    speeds = np.empty((count, 2))
    ages = np.empty(count, dtype=int)
    index = episodes = 0
    try:
        while index < count:
            observation, _ = env.reset(seed=int(rng.integers(1_000_000, 2**31)))
            episodes += 1
            env.pushes = push_schedule(rng, int(rng.integers(3)))
            noise = rng.uniform(0.02, 0.45)
            velocity = FdVel()
            if rng.random() < 0.75:
                angle = rng.uniform(0, 2 * np.pi)
                radius = 0.061 * np.sqrt(rng.random())
                offset = [radius * np.cos(angle), radius * np.sin(angle), BALL_Z + rng.uniform(0, 0.003)]
                ball = env.data.joint("ball_joint")
                ball.qpos[:3] = env.data.geom_xpos[env.blade] + env.rotation @ offset
                ball.qvel[:2] = rng.uniform(-0.15, 0.15, 2)
                mujoco.mj_forward(env.model, env.data)
                env.filter.reset()
                observation = env._observe(env.ball_state()[0])
            for tick in range(env.max_steps):
                position, height, _ = env.ball_state()
                centers[index, :2], centers[index, 2] = position, height
                speeds[index] = velocity.update(position)
                ages[index] = tick
                index += 1
                action = actor(torch.from_numpy(observation)).numpy() + rng.normal(0, noise, 5)
                observation, _, terminated, truncated, info = env.step(action)
                if info["bad_qacc"]:
                    raise ValueError("Unstable simulation during data collection")
                if terminated or truncated or index == count:
                    break
    finally:
        env.close()
    pose = retaped_pose()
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
    actor = frozen_actor()
    windows, targets = collect(actor, args.frames, args.seed)
    validation, truth = collect(actor, max(1000, args.frames // 10), args.seed + 1)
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
    parser.add_argument("--output", type=Path, default=Path("outputs/retaped-estimator.pt"))
    args = parser.parse_args()
    if args.output.exists() or args.frames < 1 or args.epochs < 1 or args.seed < 0:
        parser.error("Use a new output path, positive frames and epochs and a nonnegative seed")
    train(args)


if __name__ == "__main__":
    main()
