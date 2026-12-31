"""Train the state controller from scratch, or continue a saved run."""
import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from sim.model import ROOT, TAPED, load_profile
from sim.ppo import ActorCritic, compute_gae, ppo_update
from sim.vec_env import VecBalanceEnv


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.no_grad()
def rollout(env, model, observation, recent, settings):
    horizon = settings["steps"]
    shape = (horizon, env.n_envs)
    observations = np.empty((*shape, env.obs_dim), np.float32)
    actions = np.empty((*shape, env.act_dim), np.float32)
    log_probs, values, rewards, done = (np.empty(shape, np.float32) for _ in range(4))
    timeouts = []
    for tick in range(horizon):
        action, log_prob, value = model.act(torch.from_numpy(observation))
        observations[tick], actions[tick] = observation, action.numpy()
        log_probs[tick], values[tick] = log_prob.numpy(), value.numpy()
        observation, reward, terminated, truncated, final, episodes = env.step(actions[tick])
        rewards[tick] = reward * settings["reward_scale"]
        done[tick] = terminated | truncated
        for index in np.flatnonzero(truncated & ~terminated):
            timeouts.append((tick, index, final[index]))
        recent.extend(episodes)

    next_values = np.empty_like(values)
    next_values[:-1] = values[1:]
    next_values[-1] = model.value(torch.from_numpy(observation)).numpy()
    next_values[done.astype(bool)] = 0
    if timeouts:
        ticks, indices, states = zip(*timeouts)
        next_values[ticks, indices] = model.value(torch.from_numpy(np.stack(states))).numpy()
    advantages, returns = compute_gae(rewards, values, next_values, done, settings["gamma"], settings["lam"])
    batch = {"obs": observations, "act": actions, "logp": log_probs, "adv": advantages, "ret": returns}
    return observation, {key: torch.from_numpy(array).flatten(0, 1) for key, array in batch.items()}


def metrics(recent, max_latency):
    def mean(key, episodes):
        return float(np.mean([episode[key] for episode in episodes])) if episodes else float("nan")

    stats = {"ep_return": mean("ret", recent), "ep_len": mean("length", recent), "success": mean("success", recent)}
    for delay in range(max_latency + 1):
        stats[f"success_lat{delay}"] = mean("success", [episode for episode in recent if episode["latency"] == delay])
    return stats


def train(args):
    folder = args.output / args.name
    last = folder / "last.pt"
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        settings, profile = checkpoint["settings"], checkpoint["profile"]
        start, best = checkpoint["iter"], checkpoint["best"]
    else:
        profile = load_profile(args.profile)
        settings = {key: getattr(args, key) for key in ("iters", "workers", "envs_per_worker", "steps", "seed",
                                                       "lr", "gamma", "lam", "reward_scale", "save_every")}
        start, best = 0, -1.0
        settings.update(push_ramp=args.push_ramp, init=args.init.name if args.init else None,
                        transfer=bool(args.init and args.transfer))
    count = settings["workers"] * settings["envs_per_worker"] * settings["steps"]
    if count < 16 or count % 8:
        raise ValueError("rollout size must be divisible by eight, with at least two samples per minibatch")
    end = min(settings["iters"], args.stop_at or settings["iters"])
    if end <= start:
        raise ValueError(f"already at iteration {start}; requested end is {end}")
    torch.set_num_threads(2)
    torch.manual_seed(settings["seed"])
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], eps=1e-5)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["opt"])
        torch.set_rng_state(checkpoint["rng"])
    elif args.init:
        initial = torch.load(args.init, map_location="cpu", weights_only=True)
        if initial.get("profile") != profile and not args.transfer:
            raise ValueError("warm start requires the same simulation profile (or --transfer)")
        model.load_state_dict(initial["model"])
    folder.mkdir(parents=True, exist_ok=args.resume)
    (folder / "config.json").write_text(json.dumps({"settings": settings, "profile": profile}, indent=2))
    env = VecBalanceEnv(settings["workers"], settings["envs_per_worker"],
                        seed=settings["seed"] * 1000 + start * 50, profile=profile,
                        push_ramp_steps=settings.get("push_ramp", 0) * settings["steps"],
                        initial_steps=start * settings["steps"])
    try:
        observation = env.reset()
        recent = deque(maxlen=200)
        started = time.monotonic()
        print(f"{profile['source']} | {count} samples/update | iterations {start + 1}..{end}", flush=True)
        log_path = folder / "log.csv"
        if checkpoint and log_path.exists():
            lines = log_path.read_text().splitlines()
            log_path.write_text("\n".join(lines[:start + 1]) + "\n")
        with log_path.open("a", newline="") as log:
            writer = None
            for iteration in range(start + 1, end + 1):
                rate = settings["lr"] * (1 - (iteration - 1) / settings["iters"])
                for group in optimizer.param_groups:
                    group["lr"] = rate
                observation, batch = rollout(env, model, observation, recent, settings)
                diagnostics = ppo_update(model, optimizer, batch)
                if not np.isfinite(list(diagnostics.values())).all():
                    raise FloatingPointError(f"nonfinite PPO diagnostics at iteration {iteration}")
                fps = int((iteration - start) * count / (time.monotonic() - started))
                row = dict(iter=iteration, steps=iteration * count, fps=fps, lr=rate,
                           std=model.log_std.detach().exp().mean().item(), **diagnostics,
                           **metrics(recent, profile["randomization"]["max_latency"]))
                if writer is None:
                    writer = csv.DictWriter(log, fieldnames=list(row))
                    if not log.tell():
                        writer.writeheader()
                writer.writerow(row)
                log.flush()
                if iteration % 10 == 0 or iteration in (start + 1, end):
                    print(f"{iteration}/{settings['iters']} | {fps} steps/s | return {row['ep_return']:.2f} | "
                          f"length {row['ep_len']:.1f} | success {row['success']:.1%} | KL {row['kl']:.4f}", flush=True)
                if iteration % settings["save_every"] == 0 or iteration == end:
                    state = dict(model=model.state_dict(), settings=settings, profile=profile,
                                 iter=iteration, steps=iteration * count)
                    if settings.get("push_ramp"):
                        save_checkpoint(folder / f"iter-{iteration}.pt", state)
                    if len(recent) >= 100 and row["success"] >= best:
                        best = row["success"]
                        save_checkpoint(folder / "best.pt", state)
                    save_checkpoint(last, dict(**state, opt=optimizer.state_dict(), rng=torch.get_rng_state(), best=best))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/controller")
    parser.add_argument("--profile", type=Path, default=TAPED)
    parser.add_argument("--resume", action="store_true", help="restore profile and training settings from last.pt")
    parser.add_argument("--init", type=Path, help="warm start model weights with a fresh optimizer")
    parser.add_argument("--transfer", action="store_true",
                        help="with --init: allow weights trained on a different profile (fine-tune to new physics)")
    parser.add_argument("--push-ramp", type=int, default=0, help="updates to full push strength; zero disables pushes")
    parser.add_argument("--stop-at", type=int, help="pause at this absolute iteration without changing LR decay")
    parser.add_argument("--iters", type=int, default=9500)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--reward-scale", type=float, default=0.1)
    args = parser.parse_args()
    if args.push_ramp < 0 or (args.resume and (args.init or args.push_ramp)):
        parser.error("use nonnegative --push-ramp; resume restores initialization and ramp settings")
    if not args.name or args.name in (".", "..") or Path(args.name).name != args.name:
        parser.error("name must be a single directory name")
    if min(args.iters, args.workers, args.envs_per_worker, args.steps, args.save_every) <= 0:
        parser.error("training counts must be positive")
    if args.stop_at is not None and args.stop_at <= 0:
        parser.error("--stop-at must be positive")
    train(args)


if __name__ == "__main__":
    main()
