"""Score walk checkpoints once on held-out starts."""

import argparse
import json
from pathlib import Path

import numpy as np

from skills.walk.env import run_episode
from skills.walk.ppo import load_policy, policy_fn

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "walk"

# Disjoint from training seeds, which stay below 1_000_000.
HELD_OUT_SEEDS = list(range(9_000_000, 9_000_016))
CHECKPOINTS = ["untrained", "early", "mid", "final"]


def standing_policy(_obs):
    return np.zeros(12, dtype=np.float32)


def summarize(name, episodes):
    distances = [ep["distance"] for ep in episodes]
    falls = [ep["fell"] for ep in episodes]
    speeds = [ep["mean_forward_speed"] for ep in episodes]
    return {
        "name": name,
        "episodes": len(episodes),
        "mean_distance_m": float(np.mean(distances)),
        "fall_share": float(np.mean(falls)),
        "no_fall_share": float(1.0 - np.mean(falls)),
        "mean_forward_speed": float(np.mean(speeds)),
        "torque_limit_hit": bool(any(ep["torque_limit_hit"] for ep in episodes)),
        "seeds": [ep["seed"] for ep in episodes],
    }


def score_policy(name, policy, seeds, use_reference=True):
    episodes = [run_episode(policy, seed, use_reference=use_reference) for seed in seeds]
    return summarize(name, episodes), episodes


def main():
    parser = argparse.ArgumentParser(description="Evaluate walk checkpoints on held-out starts")
    parser.add_argument("--seeds", type=int, default=len(HELD_OUT_SEEDS))
    args = parser.parse_args()
    seeds = HELD_OUT_SEEDS[: args.seeds]

    report = {
        "task": "walk forward at 0.5 m/s",
        "held_out_seeds": seeds,
        "note": "These starts were not used in training.",
        "results": [],
    }

    stand_summary, _ = score_policy("standing", standing_policy, seeds, use_reference=False)
    report["results"].append(stand_summary)
    print(
        f"standing  distance {stand_summary['mean_distance_m']:.3f}  "
        f"falls {stand_summary['fall_share']:.2f}  "
        f"speed {stand_summary['mean_forward_speed']:.3f}"
    )

    for name in CHECKPOINTS:
        path = ARTIFACTS / f"{name}.pt"
        if not path.exists():
            raise SystemExit(f"missing checkpoint {path}")
        model = load_policy(path)
        summary, _ = score_policy(name, policy_fn(model, deterministic=True), seeds)
        report["results"].append(summary)
        print(
            f"{name:9} distance {summary['mean_distance_m']:.3f}  "
            f"falls {summary['fall_share']:.2f}  "
            f"speed {summary['mean_forward_speed']:.3f}"
        )

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS / "report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
