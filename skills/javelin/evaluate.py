"""Measure the javelin checkpoints on held-out starts, by the rules of the sport.

The distance runs from the line to the first mark on the ground. A throw counts if
the tip lands first and inside the sector, and if the robot stays behind the line and on its feet.
"""

import json

import numpy as np

from skills.javelin.env import ThrowBatch
from skills.javelin.train import FOLDER, throw
from skills.locomotion.evaluate import CHECKPOINTS, THREADS
from skills.locomotion.ppo import load_policy, policy_fn

FIRST_TEST_SEED = 9_300_000
HELD_OUT_SEEDS = list(range(FIRST_TEST_SEED, FIRST_TEST_SEED + 32))


def sketch_only(obs):
    """The motors follow the sketch of a throw. Nothing keeps the balance."""
    return np.zeros((len(obs), ThrowBatch.action_size), dtype=np.float32)


def load_runs(folder=FOLDER):
    runs = [("sketch only", sketch_only, 0)]
    for name in CHECKPOINTS:
        model = load_policy(folder / f"{name}.pt")
        runs.append((name, policy_fn(model), model.training_steps))
    return runs


def summarize(throws):
    def mean(key):
        return float(np.mean([t[key] for t in throws]))

    counted = [t["distance"] for t in throws if t["valid"]]
    return {
        "throws": len(throws),
        "valid_throws": len(counted),
        "mean_distance_m": mean("distance"),
        "best_valid_m": max(counted, default=None),
        "worst_valid_m": min(counted, default=None),
        "mean_side_m": mean("side"),
        "tip_first_share": mean("tip_first"),
        "in_sector_share": mean("in_sector"),
        "behind_line_share": mean("behind_line"),
        "fall_share": mean("fell"),
        "mean_release_speed_m_s": mean("release_speed"),
        "mean_trunk_lean_deg": mean("trunk_lean_deg"),
        "max_trunk_lean_deg": max(t["trunk_lean_deg"] for t in throws),
        "top_speed_share_throw": max(t["speed_share_throw"] for t in throws),
        "top_speed_share_after": max(t["speed_share_after"] for t in throws),
        "torque_limit_hit_share": mean("torque_limit_hit"),
        "max_joint_past_stop_rad": max(t["joint_past_stop_rad"] for t in throws),
        "mean_seconds_touching_itself": mean("bump_steps") * 0.02,
    }


def main():
    report = {
        "skill": "javelin",
        "task": "throw a 400 g javelin after one step and stay on the feet behind the line",
        "held_out_seeds": HELD_OUT_SEEDS,
        "note": "These starts were not used in training or for choosing a setting.",
        "results": [],
    }
    for name, policy, steps in load_runs():
        row = summarize(throw(policy, HELD_OUT_SEEDS, THREADS))
        report["results"].append({"name": name, "training_steps": steps, **row})
        print(
            f"{name:11} {row['mean_distance_m']:+.2f} m  counts {row['valid_throws']}/{row['throws']}  "
            f"falls {row['fall_share']:.2f}  release {row['mean_release_speed_m_s']:.1f} m/s  "
            f"joint speed {row['top_speed_share_throw']:.2f} of the limit, {row['top_speed_share_after']:.2f} after the release",
            flush=True,
        )
    out = FOLDER / "report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
