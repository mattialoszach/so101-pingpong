"""Parallel BalanceEnvs: n_workers processes, each stepping envs_per_worker envs per pipe message (an env step is only ~0.25 ms,
so one message per env would cost more than the physics).

step() auto-resets finished envs and returns (obs, rew, terminated, truncated, final_obs, episodes):
final_obs = the real last obs of a finished episode (for value bootstrapping at the time limit), episodes = stats of finished episodes.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np

from sim.env import BalanceEnv
from sim.ram import check_ram


def _worker(conn, env_class, env_kwargs, seeds):
    envs = [env_class(**env_kwargs) for _ in seeds]
    obs_dim, act_dim = envs[0].observation_space.shape[0], envs[0].action_space.shape[0]
    conn.send((obs_dim, act_dim))
    ret = np.zeros(len(envs))
    length = np.zeros(len(envs), int)
    for env, seed in zip(envs, seeds):
        env.reset(seed=seed)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send(np.stack([env.reset()[0] for env in envs]))
        elif cmd == "step":
            obs = np.empty((len(envs), obs_dim), np.float32)
            final = np.zeros_like(obs)
            rewards = np.empty(len(envs), np.float32)
            terminated = np.empty(len(envs), bool)
            truncated = np.empty(len(envs), bool)
            episodes = []
            for index, (env, action) in enumerate(zip(envs, data)):
                state, reward, terminated[index], truncated[index], info = env.step(action)
                rewards[index] = reward
                ret[index] += reward
                length[index] += 1
                if terminated[index] or truncated[index]:
                    final[index] = state
                    episodes.append(dict(ret=ret[index], length=int(length[index]),
                                         success=info["is_success"], latency=info["latency"]))
                    ret[index], length[index] = 0.0, 0
                    state, _ = env.reset()
                obs[index] = state
            conn.send((obs, rewards, terminated, truncated, final, episodes))
        elif cmd == "close":
            conn.close()
            return


class VecBalanceEnv:
    def __init__(self, n_workers: int = 6, envs_per_worker: int = 4, seed: int = 0, env_class=BalanceEnv, **env_kwargs):
        check_ram(1.5 * 135 * n_workers * envs_per_worker,
                  "Use fewer envs and raise --steps to keep the batch size, see the README.")
        ctx = mp.get_context("spawn")
        self.n_envs = n_workers * envs_per_worker
        self.conns, self.procs = [], []
        for worker in range(n_workers):
            parent, child = ctx.Pipe()
            first = seed + worker * envs_per_worker
            seeds = range(first, first + envs_per_worker)
            process = ctx.Process(target=_worker, args=(child, env_class, env_kwargs, seeds), daemon=True)
            process.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(process)
        self.per = envs_per_worker
        self.obs_dim, self.act_dim = [conn.recv() for conn in self.conns][0]

    def reset(self):
        for conn in self.conns:
            conn.send(("reset", None))
        return np.concatenate([conn.recv() for conn in self.conns])

    def step(self, actions):
        actions = np.asarray(actions, np.float32).reshape(self.n_envs, self.act_dim)
        for index, conn in enumerate(self.conns):
            conn.send(("step", actions[index * self.per : (index + 1) * self.per]))
        out = [conn.recv() for conn in self.conns]
        obs, rew, term, trunc, final = (np.concatenate([result[key] for result in out]) for key in range(5))
        episodes = [episode for result in out for episode in result[5]]
        return obs, rew, term, trunc, final, episodes

    def close(self):
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            conn.close()
        for process in self.procs:
            process.join(timeout=5)
