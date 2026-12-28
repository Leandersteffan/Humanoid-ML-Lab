"""Train the G1 walk policy and save untrained, early, mid, and final checkpoints."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from skills.walk.env import WalkEnv, run_episode
from skills.walk.ppo import ActorCritic, Rollout, compute_gae, ppo_update, policy_fn, save_policy

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "walk"

# Training seeds stay below 1_000_000. Held-out evaluation uses 9_000_000 and up.
TRAIN_SEED_BASE = 1000


def collect(envs, model, obs, steps):
    rollout = Rollout()
    ep_returns = []
    ep_distances = []
    ep_falls = []
    current_return = np.zeros(len(envs), dtype=np.float64)
    for _ in range(steps):
        obs_tensor = torch.as_tensor(np.stack(obs), dtype=torch.float32)
        with torch.no_grad():
            actions, log_probs, values = model.act(obs_tensor, deterministic=False)
        action_np = actions.numpy()
        next_obs = []
        for i, env in enumerate(envs):
            nxt, reward, done, info = env.step(action_np[i])
            current_return[i] += reward
            rollout.add(
                obs[i],
                action_np[i],
                float(log_probs[i]),
                float(reward),
                bool(done),
                float(values[i]),
            )
            if done:
                ep_returns.append(float(current_return[i]))
                ep_distances.append(float(info["distance"]))
                ep_falls.append(bool(info["fell"]))
                current_return[i] = 0.0
                nxt = env.reset(seed=TRAIN_SEED_BASE + np.random.randint(0, 100000))
            next_obs.append(nxt)
        obs = next_obs
    return rollout, obs, ep_returns, ep_distances, ep_falls


def rollout_to_batch(rollout, last_values, n_envs, steps):
    rewards = np.array(rollout.rewards, dtype=np.float32).reshape(steps, n_envs)
    values = np.array(rollout.values, dtype=np.float32).reshape(steps, n_envs)
    dones = np.array(rollout.dones, dtype=np.float32).reshape(steps, n_envs)
    advantages = np.zeros_like(rewards)
    returns = np.zeros_like(rewards)
    for env_i in range(n_envs):
        adv, ret = compute_gae(
            rewards[:, env_i],
            values[:, env_i],
            dones[:, env_i],
            float(last_values[env_i]),
        )
        advantages[:, env_i] = adv
        returns[:, env_i] = ret
    return {
        "obs": np.array(rollout.obs, dtype=np.float32),
        "actions": np.array(rollout.actions, dtype=np.float32),
        "log_probs": np.array(rollout.log_probs, dtype=np.float32),
        "advantages": advantages.reshape(-1),
        "returns": returns.reshape(-1),
    }


def main():
    parser = argparse.ArgumentParser(description="Train the G1 walk policy on CPU")
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    envs = [WalkEnv() for _ in range(args.envs)]
    obs = [env.reset(seed=TRAIN_SEED_BASE + i) for i, env in enumerate(envs)]
    model = ActorCritic(WalkEnv.observation_size, WalkEnv.action_size)
    if args.resume:
        resume_path = ARTIFACTS / "mid.pt"
        if not resume_path.exists():
            resume_path = ARTIFACTS / "final.pt"
        resumed = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(resumed["state_dict"])
        print(f"resumed from {resume_path.name}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4 if args.resume else 1.5e-4)
    last_good = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_distance = -1e9
    if args.resume:
        start_probe = run_episode(policy_fn(model, deterministic=True), 424242)
        best_distance = start_probe["distance"] + (0.0 if start_probe["fell"] else 100.0)
        save_policy(ARTIFACTS / "best.pt", model, WalkEnv.observation_size, WalkEnv.action_size)
        print(
            f"resume probe distance {start_probe['distance']:.3f} fell {start_probe['fell']}",
            flush=True,
        )

    if not args.resume:
        save_policy(ARTIFACTS / "untrained.pt", model, WalkEnv.observation_size, WalkEnv.action_size)
    marks = {
        max(1, args.updates // 4): "early",
        max(2, args.updates // 2): "mid",
        args.updates: "final",
    }

    history = []
    started = time.time()
    for update in range(1, args.updates + 1):
        rollout, obs, ep_returns, ep_distances, ep_falls = collect(envs, model, obs, args.steps)
        with torch.no_grad():
            last_values = []
            for item in obs:
                tensor = torch.as_tensor(item, dtype=torch.float32).unsqueeze(0)
                _, _, value = model.forward(tensor)
                last_values.append(float(value.item()))
        batch = rollout_to_batch(rollout, last_values, args.envs, args.steps)
        loss = ppo_update(model, optimizer, batch, value_only=False)
        row = {
            "update": update,
            "steps": update * args.envs * args.steps,
            "loss": loss,
            "mean_episode_return": float(np.mean(ep_returns)) if ep_returns else None,
            "mean_episode_distance": float(np.mean(ep_distances)) if ep_distances else None,
            "fall_share": float(np.mean(ep_falls)) if ep_falls else None,
            "episodes": len(ep_returns),
        }
        history.append(row)
        if update == 1 or update % 10 == 0 or update in marks:
            dist = row["mean_episode_distance"]
            dist_text = "n/a" if dist is None else f"{dist:.2f}"
            fall = row["fall_share"]
            fall_text = "n/a" if fall is None else f"{fall:.2f}"
            print(
                f"update {update}/{args.updates} steps {row['steps']} "
                f"distance {dist_text} falls {fall_text} loss {loss:.3f}",
                flush=True,
            )
        if update % 25 == 0 or update in marks:
            probe = run_episode(policy_fn(model, deterministic=True), 424242)
            print(
                f"probe distance {probe['distance']:.3f} fell {probe['fell']} "
                f"speed {probe['mean_forward_speed']:.3f} steps {probe['steps']}",
                flush=True,
            )
            if not probe["fell"]:
                last_good = {k: v.detach().clone() for k, v in model.state_dict().items()}
            # Prefer a farther episode. A fall is allowed only while no surviving walk exists.
            score = probe["distance"] + (0.0 if probe["fell"] else 100.0)
            if score > best_distance:
                best_distance = score
                save_policy(
                    ARTIFACTS / "best.pt",
                    model,
                    WalkEnv.observation_size,
                    WalkEnv.action_size,
                )
        if update in marks:
            name = marks[update]
            save_policy(
                ARTIFACTS / f"{name}.pt",
                model,
                WalkEnv.observation_size,
                WalkEnv.action_size,
            )

    best_path = ARTIFACTS / "best.pt"
    if best_path.exists():
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best["state_dict"])
        save_policy(ARTIFACTS / "final.pt", model, WalkEnv.observation_size, WalkEnv.action_size)
        print("final checkpoint is the best probe policy from this run", flush=True)

    elapsed = time.time() - started
    (ARTIFACTS / "train_history.json").write_text(
        json.dumps({"elapsed_s": elapsed, "updates": history}, indent=2),
        encoding="utf-8",
    )
    print(f"saved checkpoints in {ARTIFACTS} after {elapsed:.1f}s")


if __name__ == "__main__":
    main()
