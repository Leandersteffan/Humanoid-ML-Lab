"""Score the walk checkpoints on held-out starts, calm and with pushes."""

import json
from pathlib import Path

import numpy as np

from skills.walk.env import WalkBatch, run_episodes
from skills.walk.ppo import load_policy, policy_fn

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "walk"

# Never used for training, for practice checks, or for choosing any setting.
HELD_OUT_SEEDS = list(range(9_100_000, 9_100_032))
PUSH_SPEED = 0.4
CHECKPOINTS = ["untrained", "early", "mid", "final"]
THREADS = 6


def standing_policy(obs):
    return np.zeros((len(obs), WalkBatch.action_size), dtype=np.float32)


def load_runs(folder=ARTIFACTS):
    """The standing comparison and every checkpoint, as (name, policy, training steps)."""
    runs = [("standing", standing_policy, 0)]
    for name in CHECKPOINTS:
        model = load_policy(folder / f"{name}.pt")
        runs.append((name, policy_fn(model), model.training_steps))
    return runs


def summarize(episodes):
    def mean(key):
        return float(np.mean([ep[key] for ep in episodes]))

    return {
        "episodes": len(episodes),
        "mean_distance_m": mean("distance"),
        "min_distance_m": min(ep["distance"] for ep in episodes),
        "fall_share": mean("fell"),
        "mean_seconds_up": mean("seconds"),
        "mean_forward_speed": mean("mean_forward_speed"),
        "mean_footsteps": mean("footsteps"),
        "one_foot_share": mean("one_foot_share"),
        "min_foot_gap_m": min(ep["min_foot_gap"] for ep in episodes),
        "torque_limit_hit_share": mean("torque_limit_hit"),
        "max_joint_past_stop_rad": max(ep["joint_past_stop_rad"] for ep in episodes),
    }


def main():
    report = {
        "task": "walk forward at 0.5 m/s for 20 s",
        "held_out_seeds": HELD_OUT_SEEDS,
        "note": "These starts were not used in training or for choosing a setting.",
        "largest_push_m_s": PUSH_SPEED,
        "results": [],
    }
    for name, policy, steps in load_runs():
        row = {"name": name, "training_steps": steps}
        for label, push in (("calm", 0.0), ("pushed", PUSH_SPEED)):
            episodes = run_episodes(policy, HELD_OUT_SEEDS, THREADS, push_speed=push)
            row[label] = summarize(episodes)
            print(
                f"{name:9} {label:6} distance {row[label]['mean_distance_m']:+.2f} m  "
                f"falls {row[label]['fall_share']:.2f}  up {row[label]['mean_seconds_up']:.1f} s  "
                f"speed {row[label]['mean_forward_speed']:+.2f} m/s  "
                f"footsteps {row[label]['mean_footsteps']:.0f}",
                flush=True,
            )
        report["results"].append(row)
    out = ARTIFACTS / "report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
