"""PPO in plain PyTorch: actor-critic networks, GAE and the clipped update. The training loop is in wrist_policy.py."""
import numpy as np
import torch
import torch.nn as nn


def mlp(inp: int, out: int, hidden: int = 256, layers: int = 2, out_gain: float = 1.0) -> nn.Sequential:
    modules, width = [], inp
    for _ in range(layers):
        layer = nn.Linear(width, hidden)
        nn.init.orthogonal_(layer.weight, np.sqrt(2))
        nn.init.zeros_(layer.bias)
        modules += [layer, nn.Tanh()]
        width = hidden
    last = nn.Linear(width, out)
    nn.init.orthogonal_(last.weight, out_gain)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*modules, last)


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs. Gaussian policy: the actor gives the mean, the std is a learned obs-independent parameter."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, init_std: float = 0.5):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, hidden, out_gain=0.01)
        self.critic = mlp(obs_dim, 1, hidden, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        """Sample actions: (action, log_prob, value). Unclipped; the env clips."""
        distribution = self.dist(obs)
        action = distribution.sample()
        return action, distribution.log_prob(action).sum(-1), self.value(obs)


def compute_gae(rew, val, val_next, done, gamma=0.99, lam=0.95):
    """Generalized Advantage Estimation on (T, N) arrays. Returns (advantages, returns).
    val_next[t] is set by the caller: V(s_t+1) normally, 0 if the ball fell, V(last state) at the time limit.
    done[t] = 1 where an episode ended, so the advantage does not run across episodes."""
    delta = rew + gamma * val_next - val
    adv = np.zeros_like(rew)
    last = np.zeros_like(rew[0])
    for tick in reversed(range(len(rew))):
        last = delta[tick] + gamma * lam * (1.0 - done[tick]) * last
        adv[tick] = last
    return adv, adv + val


@torch.no_grad()
def rollout(env, model, observation, recent, *, steps=256, reward_scale=0.1):
    """Collect `steps` control periods from all environments. Finished episodes are appended to `recent`."""
    shape = (steps, env.n_envs)
    observations = np.empty((*shape, env.obs_dim), np.float32)
    actions = np.empty((*shape, env.act_dim), np.float32)
    log_probs, values, rewards, done = (np.empty(shape, np.float32) for _ in range(4))
    timeouts = []
    for tick in range(steps):
        action, log_prob, value = model.act(torch.from_numpy(observation))
        observations[tick], actions[tick] = observation, action.numpy()
        log_probs[tick], values[tick] = log_prob.numpy(), value.numpy()
        observation, reward, terminated, truncated, final, episodes = env.step(actions[tick])
        rewards[tick] = reward * reward_scale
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
    advantages, returns = compute_gae(rewards, values, next_values, done)
    batch = {"obs": observations, "act": actions, "logp": log_probs, "adv": advantages, "ret": returns}
    return observation, {key: torch.from_numpy(array).flatten(0, 1) for key, array in batch.items()}


def ppo_update(ac, opt, batch, epochs=10, minibatches=8, clip=0.2, vf_coef=0.5, ent_coef=0.0, max_grad=0.5, target_kl=0.03):
    """PPO update on a batch dict (obs, act, logp, adv, ret). Returns mean diagnostics."""
    count = batch["obs"].shape[0]
    if count % minibatches or count // minibatches < 2:
        raise ValueError("PPO requires equal minibatches with at least two samples each")
    stats = dict(pg=0.0, vf=0.0, ent=0.0, kl=0.0, clipfrac=0.0, steps=0)
    for _ in range(epochs):
        perm = torch.randperm(count, device=batch["obs"].device)
        for idx in perm.chunk(minibatches):
            distribution = ac.dist(batch["obs"][idx])
            logp = distribution.log_prob(batch["act"][idx]).sum(-1)
            log_ratio = logp - batch["logp"][idx]
            ratio = log_ratio.exp()
            adv = batch["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
            value = ac.value(batch["obs"][idx])
            vf = 0.5 * (value - batch["ret"][idx]).pow(2).mean()
            ent = distribution.entropy().sum(-1).mean()
            loss = pg + vf_coef * vf - ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), max_grad, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean()
                stats["pg"] += pg.item()
                stats["vf"] += vf.item()
                stats["ent"] += ent.item()
                stats["kl"] += kl.item()
                stats["clipfrac"] += ((ratio - 1).abs() > clip).float().mean().item()
                stats["steps"] += 1
        if stats["kl"] / stats["steps"] > target_kl:
            break
    updates = stats.pop("steps")
    return {key: val / updates for key, val in stats.items()}
