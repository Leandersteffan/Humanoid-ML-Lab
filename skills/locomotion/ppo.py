"""Small PPO trainer for the walk task. CPU only.

Three choices keep the policy able to react to its sensors:
the observation is normalized, the reward is scaled down before it reaches the
value network, and the policy and the value estimate use separate networks.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

REWARD_SCALE = 0.02


def _network(sizes, last_gain):
    layers = []
    for i in range(len(sizes) - 1):
        linear = nn.Linear(sizes[i], sizes[i + 1])
        last = i == len(sizes) - 2
        nn.init.orthogonal_(linear.weight, last_gain if last else 2**0.5)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if not last:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_size, action_size, hidden=(256, 128), start_std=0.6):
        super().__init__()
        self.actor = _network([obs_size, *hidden, action_size], 0.01)
        self.critic = _network([obs_size, *hidden, 1], 1.0)
        self.log_std = nn.Parameter(torch.full((action_size,), float(np.log(start_std))))
        self.register_buffer("obs_mean", torch.zeros(obs_size))
        self.register_buffer("obs_var", torch.ones(obs_size))
        self.register_buffer("obs_count", torch.tensor(1e-4))

    def update_normalizer(self, obs):
        """Fold a batch into the running mean and variance."""
        mean, var, count = obs.mean(0), obs.var(0, unbiased=False), float(len(obs))
        total = self.obs_count + count
        delta = mean - self.obs_mean
        spread = (
            self.obs_var * self.obs_count
            + var * count
            + delta**2 * self.obs_count * count / total
        )
        self.obs_mean += delta * count / total
        self.obs_var.copy_(spread / total)
        self.obs_count.copy_(total)

    def normalize(self, obs):
        return ((obs - self.obs_mean) / (self.obs_var + 1e-4).sqrt()).clamp(-8.0, 8.0)

    def forward(self, obs):
        x = self.normalize(obs)
        mean = self.actor(x)
        return mean, self.log_std.exp().expand_as(mean), self.critic(x).squeeze(-1)


def save_policy(path, model, obs_size, action_size, steps=0):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "obs_size": obs_size,
            "action_size": action_size,
            "steps": int(steps),
        },
        path,
    )


def load_policy(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = ActorCritic(payload["obs_size"], payload["action_size"])
    model.load_state_dict(payload["state_dict"])
    model.training_steps = payload["steps"]
    model.eval()
    return model


def policy_fn(model):
    """The policy without exploration noise, for a batch of observations."""

    def _policy(obs):
        with torch.no_grad():
            return model.actor(model.normalize(torch.as_tensor(obs))).numpy()

    return _policy


def compute_gae(rewards, values, ends, last_value, gamma=0.99, lam=0.95):
    """Advantages for arrays shaped (time, robots)."""
    advantages = np.zeros_like(rewards)
    gae = np.zeros(rewards.shape[1], dtype=rewards.dtype)
    next_value = last_value
    for t in reversed(range(len(rewards))):
        keep = 1.0 - ends[t]
        delta = rewards[t] + gamma * next_value * keep - values[t]
        gae = delta + gamma * lam * keep * gae
        advantages[t] = gae
        next_value = values[t]
    return advantages, advantages + values


def ppo_update(model, optimizer, batch, epochs=5, minibatch=2048, clip=0.2, entropy=0.003,
               target_kl=0.01, mirror=None):
    """One PPO update. The step size follows the measured change of the policy."""
    data = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}
    adv = data["advantages"]
    data["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    with torch.no_grad():
        data["old_mean"], old_std, _ = model(data["obs"])
        old_std = old_std[0].clone()
    count = len(adv)
    kls, value_losses = [], []
    for _ in range(epochs):
        order = torch.randperm(count)
        for start in range(0, count, minibatch):
            idx = order[start : start + minibatch]
            obs = data["obs"][idx]
            mean, std, values = model(obs)
            log_prob = Normal(mean, std).log_prob(data["actions"][idx]).sum(-1)
            with torch.no_grad():
                kl = (
                    torch.log(std / old_std)
                    + (old_std**2 + (data["old_mean"][idx] - mean) ** 2) / (2 * std**2)
                    - 0.5
                ).sum(-1).mean().item()
            kls.append(kl)
            for group in optimizer.param_groups:
                if kl > 2 * target_kl:
                    group["lr"] = max(1e-5, group["lr"] / 1.5)
                elif kl < target_kl / 2:
                    group["lr"] = min(1e-3, group["lr"] * 1.5)
            ratio = (log_prob - data["log_probs"][idx]).exp()
            advantage = data["advantages"][idx]
            policy_loss = -torch.min(
                ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
            ).mean()
            value_loss = (data["returns"][idx] - values).pow(2).mean()
            loss = policy_loss + value_loss - entropy * Normal(mean, std).entropy().sum(-1).mean()
            if mirror is not None:
                # A mirrored robot should do the mirrored action.
                mirror_obs, mirror_act = mirror
                reflected = model.actor(model.normalize(mirror_obs(obs)))
                loss = loss + 0.5 * (mirror_act(mean).detach() - reflected).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                model.log_std.clamp_(np.log(0.15), np.log(1.0))
            value_losses.append(value_loss.item())
    return {
        "kl": float(np.mean(kls)),
        "value_loss": float(np.mean(value_losses)),
        "lr": optimizer.param_groups[0]["lr"],
    }
