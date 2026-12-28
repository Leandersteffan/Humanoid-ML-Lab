"""Small PPO trainer for the walk task. CPU only."""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_size, action_size, hidden=128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.policy = nn.Linear(hidden, action_size)
        self.value = nn.Linear(hidden, 1)
        # Start near the standing action so an untrained policy does not flail.
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        self.log_std = nn.Parameter(torch.full((action_size,), -2.0))

    def forward(self, obs):
        hidden = self.body(obs)
        mean = self.policy(hidden)
        value = self.value(hidden).squeeze(-1)
        std = self.log_std.exp().expand_as(mean)
        return mean, std, value

    def act(self, obs, deterministic=False):
        mean, std, value = self.forward(obs)
        if deterministic:
            action = mean
            log_prob = None
        else:
            dist = Normal(mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, value


def save_policy(path, model, obs_size, action_size):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "obs_size": obs_size,
            "action_size": action_size,
        },
        path,
    )


def load_policy(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = ActorCritic(payload["obs_size"], payload["action_size"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def policy_fn(model, deterministic=True):
    def _policy(obs):
        with torch.no_grad():
            tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action, _, _ = model.act(tensor, deterministic=deterministic)
        return action.squeeze(0).numpy()

    return _policy


class Rollout:
    def __init__(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    gae = 0.0
    next_value = last_value
    for t in reversed(range(len(rewards))):
        mask = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_value * mask - values[t]
        gae = delta + gamma * lam * mask * gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def ppo_update(model, optimizer, batch, clip=0.2, epochs=4, minibatch=256, value_only=False):
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32)
    actions = torch.as_tensor(batch["actions"], dtype=torch.float32)
    old_log_probs = torch.as_tensor(batch["log_probs"], dtype=torch.float32)
    advantages = torch.as_tensor(batch["advantages"], dtype=torch.float32)
    returns = torch.as_tensor(batch["returns"], dtype=torch.float32)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = obs.shape[0]
    last_loss = 0.0
    for _ in range(epochs):
        order = torch.randperm(n)
        for start in range(0, n, minibatch):
            idx = order[start : start + minibatch]
            mean, std, values = model.forward(obs[idx])
            dist = Normal(mean, std)
            log_probs = dist.log_prob(actions[idx]).sum(-1)
            ratio = (log_probs - old_log_probs[idx]).exp()
            unclipped = ratio * advantages[idx]
            clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages[idx]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = 0.5 * (returns[idx] - values).pow(2).mean()
            entropy = dist.entropy().sum(-1).mean()
            if value_only:
                loss = value_loss
            else:
                loss = policy_loss + 0.5 * value_loss - 0.001 * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            with torch.no_grad():
                model.log_std.clamp_(-2.8, -0.8)
            last_loss = float(loss.item())
    return last_loss
