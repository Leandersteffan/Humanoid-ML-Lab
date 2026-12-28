"""Score the checkpoints of one skill on held-out starts, calm and with pushes."""

import argparse
import json

import numpy as np

from skills.catalog import SKILLS
from skills.locomotion.env import WalkBatch, run_episodes
from skills.locomotion.ppo import load_policy, policy_fn

CHECKPOINTS = ["untrained", "early", "mid", "final"]
THREADS = 6


def no_policy(obs):
    """The motors hold the starting pose. Nothing keeps the balance."""
    return np.zeros((len(obs), WalkBatch.action_size), dtype=np.float32)


def load_runs(folder):
    """The comparison without a policy and every checkpoint, as (name, policy, training steps)."""
    runs = [("no policy", no_policy, 0)]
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
        "mean_drift_m": mean("drift"),
        "mean_seconds_up": mean("seconds"),
        "mean_forward_speed": mean("mean_forward_speed"),
        "mean_footsteps": mean("footsteps"),
        "one_foot_share": mean("one_foot_share"),
        "min_foot_gap_m": min(ep["min_foot_gap"] for ep in episodes),
        "torque_limit_hit_share": mean("torque_limit_hit"),
        "max_joint_past_stop_rad": max(ep["joint_past_stop_rad"] for ep in episodes),
    }


def main():
    parser = argparse.ArgumentParser(description="Score one skill on held-out starts")
    parser.add_argument("--skill", choices=SKILLS, default="walk")
    skill = SKILLS[parser.parse_args().skill]
    report = {
        "skill": skill.name,
        "task": skill.task,
        "held_out_seeds": skill.held_out_seeds,
        "note": "These starts were not used in training or for choosing a setting.",
        "largest_push_m_s": skill.test_push,
        "results": [],
    }
    for name, policy, steps in load_runs(skill.folder):
        row = {"name": name, "training_steps": steps}
        for label, push in (("calm", 0.0), ("pushed", skill.test_push)):
            episodes = run_episodes(
                policy,
                skill.held_out_seeds,
                THREADS,
                push_speed=push,
                speed=skill.speed,
                stepping=skill.stepping,
            )
            row[label] = summarize(episodes)
            print(
                f"{name:9} {label:6} distance {row[label]['mean_distance_m']:+.2f} m  "
                f"drift {row[label]['mean_drift_m']:.2f} m  falls {row[label]['fall_share']:.2f}  up {row[label]['mean_seconds_up']:.1f} s  "
                f"speed {row[label]['mean_forward_speed']:+.2f} m/s  "
                f"footsteps {row[label]['mean_footsteps']:.0f}",
                flush=True,
            )
        report["results"].append(row)
    out = skill.folder / "report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
