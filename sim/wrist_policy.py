"""Learned alternative to the classic wrist controller, trained with PPO in sim.wrist_env.

`filter` policies see the motion filter's estimate and replace only the spring/damper.
`history` policies see the raw detections, encoders and goals of the last periods and
must work out speed, lean and delay themselves. `hybrid` policies see both, so they can
tell a rolling ball from the apparent jumps of a paddle that flexes on its neck.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch

from hardware.wrist_control import WristController, gains_from
from sim.eval_wrist import GAINS
from sim.model import ROOT, load_profile
from sim.ppo import ActorCritic, ppo_update
from sim.train_controller import rollout, save_checkpoint
from sim.vec_env import VecBalanceEnv
from sim.wrist_env import DT, PROFILE, Sample, WristEnv

HISTORY = 10
RECENT = 6                      # periods of raw samples in a hybrid observation
SCALE = 0.5                     # full action: 0.02 rad per period, the goal speed limit
FAST_SCALE = 1.0                # with the wider limits


class Observer:
    """Builds the policy input from the same samples the classic controller gets."""

    def __init__(self, tilt, mode, gains, estimator=None):
        self.mode = mode
        self.estimator = WristController(tilt, gains_from(gains)) if estimator is None else estimator
        self.actions = np.zeros((2, 2))
        self.rows = deque([np.zeros(7)] * HISTORY, maxlen=HISTORY)
        self.ball = np.zeros(2)

    def observe(self, sample):
        classic = self.estimator.act(sample.ball_m, sample.angles, sample.target, sample.fresh)
        del classic                                              # only its filter is used
        wrist, target = sample.angles[3:5] / 0.1, sample.target[3:5] / 0.1
        if self.mode == "history":
            seen = sample.ball_m is not None
            if seen:
                self.ball = sample.ball_m / 0.05
            self.rows.append(np.r_[self.ball, seen, wrist, target])
            return np.r_[np.concatenate(self.rows), sample.angles[:3] / 0.02].astype(np.float32)
        recent = np.zeros(0)
        if self.mode == "hybrid":
            seen = sample.ball_m is not None
            if seen:
                self.ball = sample.ball_m / 0.05
            self.rows.append(np.r_[self.ball, seen, wrist, target])
            recent = np.concatenate(list(self.rows)[-RECENT:])
        if self.estimator.filter.state is None:
            estimate = np.zeros(6)
        else:
            estimate = (self.estimator.filter.predict(sample.target) / [[0.05], [0.1], [0.2]]).ravel()
        return np.r_[estimate, wrist, target, sample.angles[:3] / 0.02, self.actions.ravel(), recent].astype(np.float32)

    def acted(self, action):
        self.actions = np.array([action, self.actions[0]])


def size(mode):
    return {"history": 7 * HISTORY + 3, "filter": 17, "hybrid": 17 + 7 * RECENT}[mode]


class PolicyEnv(WristEnv):
    """`smooth` weighs the cost of wrist acceleration; 0 is the reward of the first two policies."""

    def __init__(self, mode, gains, max_lean=3.0, profile=PROFILE, fast=False, smooth=0.0):
        super().__init__(load_profile(profile), fast=fast)
        self.scale, self.smooth = FAST_SCALE if fast else SCALE, smooth
        self.lean_range = [0, max_lean]
        self.mode, self.gains = mode, gains
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size(mode),), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def reset(self, *, seed=None, options=None):
        sample, info = super().reset(seed=seed, options=options)
        self.observer = Observer(self.tilt, self.mode, self.gains)
        return self.observer.observe(sample), info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        previous = self.observer.actions[0].copy()
        speed = self.data.qvel[self.wrist_dofs].copy()
        sample, _, terminated, truncated, info = super().step(action * self.scale)
        self.observer.acted(action)
        size = self.scale / SCALE                                # the same cost for the same motion at either limit
        reward = (1 - info["dist"] / 0.063 - 0.05 * size**2 * np.sum((action - previous) ** 2)
                  - 0.05 * size**2 * np.sum(action**2))
        if self.smooth:
            acceleration = (self.data.qvel[self.wrist_dofs] - speed) / DT
            reward -= self.smooth * (min(np.sum((acceleration / 10) ** 2), 5) + min(self.speed_history[-1] / 0.1, 1))
        return self.observer.observe(sample), float(reward - 5 * terminated), terminated, truncated, info


class LearnedController:
    """A trained policy with the interface of WristController.act; `estimator` supplies the motion filter."""

    def __init__(self, actor, mode, estimator, scale=SCALE):
        self.actor, self.scale = actor, scale
        self.observer = Observer(None, mode, None, estimator)

    @torch.inference_mode()
    def act(self, ball_m, angles, target, fresh=True):
        observation = self.observer.observe(Sample(fresh, ball_m, angles, target))
        action = np.clip(self.actor(torch.from_numpy(observation)).numpy().astype(float), -1, 1)
        if fresh:
            self.observer.acted(action)
        return np.r_[0.0, 0.0, 0.0, action * self.scale]


def load_policy(env, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    model = ActorCritic(size(saved["mode"]), 2)
    model.load_state_dict(saved["model"])
    actor = model.eval().actor
    scale = FAST_SCALE if saved.get("fast") else SCALE

    def make():
        observer = Observer(env.tilt, saved["mode"], saved["gains"])

        def act(sample):
            with torch.inference_mode():
                action = np.clip(actor(torch.from_numpy(observer.observe(sample))).numpy().astype(float), -1, 1)
            if sample.fresh:
                observer.acted(action)
            return action * scale
        return act
    return make


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    gains = json.loads(GAINS.read_text())["gains"]
    if args.delay:
        gains["delay"] = args.delay
    settings = dict(steps=args.steps, reward_scale=0.1, gamma=0.99, lam=0.95)
    env = VecBalanceEnv(args.workers, args.envs_per_worker, seed=1_000_000 * (args.seed + 1),
                        env_class=PolicyEnv, mode=args.mode, gains=gains, profile=args.profile, fast=args.fast,
                        smooth=args.smooth)
    model = ActorCritic(env.obs_dim, env.act_dim)
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        if (saved["mode"], saved.get("fast", False)) != (args.mode, args.fast):
            raise SystemExit("--start needs a policy with the same observation and limits")
        model.load_state_dict(saved["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    path = args.output / f"wrist-{args.name or args.mode}-seed{args.seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    recent, started = deque(maxlen=300), time.monotonic()
    try:
        observation = env.reset()
        for iteration in range(1, args.iters + 1):
            for group in optimizer.param_groups:
                group["lr"] = args.lr * (1 - (iteration - 1) / args.iters)
            observation, batch = rollout(env, model, observation, recent, settings)
            diagnostics = ppo_update(model, optimizer, batch)
            if not np.isfinite(list(diagnostics.values())).all():
                raise FloatingPointError(f"nonfinite PPO diagnostics at iteration {iteration}")
            if iteration % 25 == 0 or iteration == args.iters:
                steps = iteration * args.steps * env.n_envs
                print(f"{args.mode} {iteration}/{args.iters} | {steps / 1e6:.1f}M steps, "
                      f"{steps / (time.monotonic() - started):.0f}/s | success "
                      f"{np.mean([episode['success'] for episode in recent]):.1%} | length "
                      f"{np.mean([episode['length'] for episode in recent]):.0f} | KL {diagnostics['kl']:.4f}", flush=True)
                save_checkpoint(path, dict(model=model.state_dict(), mode=args.mode, gains=gains, fast=args.fast,
                                           profile=args.profile.name, smooth=args.smooth,
                                           iteration=iteration, seed=args.seed))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("filter", "history", "hybrid"))
    parser.add_argument("--name", help="for the file name (default: the mode)")
    parser.add_argument("--start", type=Path, help="continue from this policy")
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--fast", action="store_true", help="wider wrist motion limits (hardware.control.FAST_LIMITS)")
    parser.add_argument("--smooth", type=float, default=0.0, help="cost of wrist acceleration and ball speed")
    parser.add_argument("--delay", type=int, help="camera delay of the motion filter in periods")
    parser.add_argument("--iters", type=int, default=600)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/wrist-policy")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
