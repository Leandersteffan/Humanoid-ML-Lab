"""Train one skill and save untrained, early, mid, and final checkpoints.

--million-steps sets the length. A stopped run continues with --resume. early and
mid are saved after 1/12 and 1/3 of the steps. final is the best policy, on
practice starts, from the last quarter of the run, so the checkpoints are always
in training order.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from skills.catalog import SKILLS
from skills.locomotion.env import WalkBatch, mirror_action, mirror_observation, run_episodes
from skills.locomotion.ppo import (
    REWARD_SCALE,
    ActorCritic,
    compute_gae,
    policy_fn,
    ppo_update,
    save_policy,
)

# Training starts use seeds below 500_000 and practice checks use 500_000 and up.
# The published measurement uses seeds far above 1_000_000.
TRAIN_SEED_LIMIT = 500_000
PRACTICE_SEEDS = list(range(500_000, 500_016))
GAMMA = 0.99


class Trainer:
    target_kl = 0.01  # how far one update may move the policy

    def __init__(self, robots, horizon, threads, push_speed, seed, skill=SKILLS["walk"]):
        env = WalkBatch(
            robots, threads, push_speed=push_speed, speed=skill.speed, stepping=skill.stepping
        )
        self._start(env, horizon, seed, mirror=(mirror_observation, mirror_action))
        # Spread the episode clocks, so the robots do not all time out together.
        self.env.steps[:] = self.rng.integers(0, 500, robots)

    def _start(self, env, horizon, seed, mirror=None, start_std=0.6):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.env, self.horizon, self.mirror = env, horizon, mirror
        self.obs = env.reset(self._seeds(env.count))
        self.model = ActorCritic(env.observation_size, env.action_size, start_std=start_std)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=3e-4)
        self.steps = 0

    def _seeds(self, count):
        return self.rng.integers(0, TRAIN_SEED_LIMIT, count)

    def save_state(self, path, progress):
        """Everything needed to continue after a stop, written in one move."""
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "steps": self.steps,
                "progress": progress,
            },
            temporary,
        )
        temporary.replace(path)

    def load_state(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
        self.rng = np.random.default_rng([self.steps, 7])
        self.obs = self.env.reset(self._seeds(self.env.count))
        return state["progress"]

    def update(self):
        n, model = self.env.count, self.model
        shape = (self.horizon, n)
        obs_log = np.zeros((*shape, self.env.observation_size), dtype=np.float32)
        act_log = np.zeros((*shape, self.env.action_size), dtype=np.float32)
        logp, rewards, values, ends = (np.zeros(shape, dtype=np.float32) for _ in range(4))
        distances, falls, parts = [], [], []
        for t in range(self.horizon):
            obs_log[t] = self.obs
            with torch.no_grad():
                mean, std, value = model(torch.as_tensor(self.obs))
                dist = torch.distributions.Normal(mean, std)
                action = dist.sample()
                logp[t] = dist.log_prob(action).sum(-1).numpy()
            act_log[t], values[t] = action.numpy(), value.numpy()
            obs, reward, done, info = self.env.step(act_log[t])
            rewards[t] = reward * REWARD_SCALE
            if info["timeout"].any():
                # The time limit is not a failure, so the future still counts.
                with torch.no_grad():
                    future = model(torch.as_tensor(obs))[2].numpy()
                rewards[t] += GAMMA * future * info["timeout"]
            ends[t] = done
            parts.append([float(v.mean()) for v in info["parts"].values()])
            if done.any():
                which = np.nonzero(done)[0]
                distances += info["distance"][which].tolist()
                falls += info["fell"][which].tolist()
                obs = self.env.reset(self._seeds(len(which)), which)
            self.obs = obs
        with torch.no_grad():
            last = model(torch.as_tensor(self.obs))[2].numpy()
        advantages, returns = compute_gae(rewards, values, ends, last, gamma=GAMMA)
        explained = 1.0 - np.var(returns - values) / (np.var(returns) + 1e-8)
        flat = obs_log.reshape(-1, self.env.observation_size)
        stats = ppo_update(
            model,
            self.optimizer,
            {
                "obs": flat,
                "actions": act_log.reshape(-1, self.env.action_size),
                "log_probs": logp.reshape(-1),
                "advantages": advantages.reshape(-1),
                "returns": returns.reshape(-1),
            },
            mirror=self.mirror,
            target_kl=self.target_kl,
        )
        # Updated after the policy step, so the step compares like with like.
        model.update_normalizer(torch.as_tensor(flat))
        self.steps += n * self.horizon
        stats.update(
            steps=self.steps,
            reward=float(rewards.mean() / REWARD_SCALE),
            episodes=len(falls),
            distance=float(np.mean(distances)) if distances else None,
            falls_per_minute=float(sum(falls) / (n * self.horizon * 0.02 / 60)),
            explained_variance=float(explained),
            action_std=float(model.log_std.detach().exp().mean()),
            parts=dict(zip(info["parts"], np.round(np.mean(parts, axis=0), 4).tolist())),
        )
        return stats


def practice(model, threads, skill):
    """Score on practice starts: a robot that stays up and keeps the speed wins."""
    episodes = run_episodes(
        policy_fn(model),
        PRACTICE_SEEDS,
        threads,
        push_speed=skill.practice_push,
        watch_limits=False,
        speed=skill.speed,
        stepping=skill.stepping,
    )
    mean = lambda key: float(np.mean([ep[key] for ep in episodes]))
    result = {
        "distance": mean("distance"),
        "falls": mean("fell"),
        "seconds": mean("seconds"),
        "drift": mean("drift"),
        "speed": mean("mean_forward_speed"),
        "one_foot_share": mean("one_foot_share"),
        "footsteps": mean("footsteps"),
        "min_foot_gap": min(ep["min_foot_gap"] for ep in episodes),
    }
    result["score"] = result["seconds"] / 20.0 - abs(result["distance"] - 20.0 * skill.speed) / 10.0
    return result


def main():
    parser = argparse.ArgumentParser(description="Train one skill on the CPU")
    parser.add_argument("--skill", choices=SKILLS, default="walk")
    parser.add_argument("--million-steps", type=float, help="Default: set per skill")
    parser.add_argument("--robots", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--push", type=float, help="Largest training push in m/s")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true", help="Continue a stopped run")
    parser.add_argument("--out", type=Path, help="Default: artifacts/<skill>")
    args = parser.parse_args()
    skill = SKILLS[args.skill]
    args.million_steps = args.million_steps or skill.million_steps
    args.push = skill.train_push if args.push is None else args.push
    args.out = args.out or skill.folder

    trainer = Trainer(args.robots, args.horizon, args.threads, args.push, args.seed, skill)
    run_training(
        trainer, args.out, args.million_steps * 1e6, args.resume,
        lambda model: practice(model, args.threads, skill), describe,
    )


def describe(check):
    return (
        f"{check['distance']:+.2f} m drift {check['drift']:.2f} falls {check['falls']:.2f} "
        f"up {check['seconds']:.1f} s steps {check['footsteps']:.0f} "
        f"one-foot {check['one_foot_share']:.2f} gap {check['min_foot_gap']:.2f}"
    )


def run_training(trainer, out, total, resume, check_policy, describe):
    """Train to `total` steps and write checkpoints, the history, and a state to resume from."""
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    model = trainer.model

    def save(name):
        save_policy(
            out / f"{name}.pt",
            model,
            trainer.env.observation_size,
            trainer.env.action_size,
            trainer.steps,
        )

    state_path = out / "training_state.pt"
    progress = {
        "waiting": [["early", total / 12], ["mid", total / 3]],
        "next_check": 0.0,
        "best": -1e9,
        "elapsed": 0.0,
        "history": [],
        "checks": [],
    }
    if resume:
        progress = trainer.load_state(state_path)
        print(f"continuing at {trainer.steps / 1e6:.2f}M steps", flush=True)
    else:
        save("untrained")
    check_every = min(500_000.0, total / 10)
    before = progress["elapsed"]
    started = time.time()
    update = 0
    while trainer.steps < total:
        row = trainer.update()
        update += 1
        progress["elapsed"] = before + time.time() - started
        row["elapsed_s"] = progress["elapsed"]
        if update % 10 == 0:
            progress["history"].append(row)
        while progress["waiting"] and trainer.steps >= progress["waiting"][0][1]:
            save(progress["waiting"].pop(0)[0])
        if trainer.steps < progress["next_check"] and trainer.steps < total:
            continue
        progress["next_check"] = trainer.steps + check_every
        check = check_policy(model)
        check.update(steps=trainer.steps, elapsed_s=progress["elapsed"])
        progress["checks"].append(check)
        saved = ""
        if trainer.steps >= 0.75 * total and check["score"] > progress["best"]:
            progress["best"] = check["score"]
            save("final")
            saved = " saved"
        trainer.save_state(state_path, progress)
        (out / "train_history.json").write_text(
            json.dumps(
                {
                    "elapsed_s": progress["elapsed"],
                    "steps": trainer.steps,
                    "checks": progress["checks"],
                    "updates": progress["history"],
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        print(
            f"{progress['elapsed'] / 60:6.1f} min {trainer.steps / 1e6:6.2f}M steps | practice "
            f"{describe(check)} | reward {row['reward']:.2f} "
            f"value fit {row['explained_variance']:.2f} noise {row['action_std']:.2f} "
            f"lr {row['lr']:.0e}{saved}",
            flush=True,
        )
    print(f"saved checkpoints in {out}")


if __name__ == "__main__":
    main()
