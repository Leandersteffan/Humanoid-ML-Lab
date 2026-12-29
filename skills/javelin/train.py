"""Train the javelin throw and save untrained, early, mid, and final checkpoints.

It uses the same trainer as walking and standing. final is the policy with the best
score on practice throws from the last quarter of the run.
"""

import argparse
from pathlib import Path

import numpy as np

from skills.catalog import ROOT
from skills.javelin.env import LINE, MAX_STEPS, RELEASE_STEP, ThrowBatch
from skills.javelin.reward import lean_share
from skills.locomotion.ppo import policy_fn
from skills.locomotion.train import PRACTICE_SEEDS, Trainer, run_training

FOLDER = ROOT / "artifacts" / "javelin"
MILLION_STEPS = 24.0
LONGEST_WAIT = 150  # extra control steps for a javelin that is still in the air


class ThrowTrainer(Trainer):
    def __init__(self, robots, horizon, threads, seed):
        self._start(ThrowBatch(robots, threads, random_start=0.5), horizon, seed, start_std=0.4)


def throw(policy, seeds, threads=1, start_noise=1.0):
    """One throw per seed from the starting pose, for four seconds or until every javelin is down."""
    env = ThrowBatch(len(seeds), threads, start_noise, stop_on_fall=False)
    obs = env.reset(seeds)
    count = len(seeds)
    fell, limit = np.zeros(count, dtype=bool), np.zeros(count, dtype=bool)
    toes, bumps, busiest = np.full(count, -np.inf), np.zeros(count), np.zeros((2, count))
    past_stop = np.zeros(count)
    for step in range(MAX_STEPS + LONGEST_WAIT):
        if step >= MAX_STEPS and env.landed.all():
            break
        obs, _, _, info = env.step(policy(obs))
        fell |= info["fell"]
        standing = ~fell
        toes = np.maximum(toes, np.where(standing, info["toes"], -np.inf))
        bumps += info["bump"] > 0
        limit |= (np.abs(env.force) > env.torque * 1.0001).any(axis=1)
        # Joint speed as a share of the motor's top speed, during the throw and after it.
        share = (np.abs(env.qvel[:, 6:35]) / env.top_speed).max(axis=1) * standing
        phase = 0 if step < RELEASE_STEP else 1
        busiest[phase] = np.maximum(busiest[phase], share)
        joints = env.qpos[:, 7:36]
        past_stop = np.maximum(past_stop, np.maximum(joints - env.high, env.low - joints).max(axis=1))
    # The rules draw the sector from a point 8 m behind the line, 28.96 degrees wide.
    reach = np.maximum(env.mark[:, 0] - LINE + 8.0, 0.0)
    inside = np.abs(env.mark[:, 1]) <= np.tan(np.radians(14.48)) * reach
    behind = toes < LINE
    return [
        {
            "seed": int(seeds[i]),
            "distance": float(env.mark[i, 0] - LINE),
            "side": float(env.mark[i, 1]),
            "landed": bool(env.landed[i]),
            "tip_first": bool(env.tip_first[i]),
            "stuck": bool(env.stuck[i]),
            "fell": bool(fell[i]),
            "behind_line": bool(behind[i]),
            "in_sector": bool(inside[i]),
            "valid": bool(env.landed[i] and env.tip_first[i] and behind[i] and inside[i] and not fell[i]),
            "release_speed": float(env.release_speed[i]),
            "trunk_lean_deg": float(np.degrees(env.lean[i])),
            "bump_steps": int(bumps[i]),
            "torque_limit_hit": bool(limit[i]),
            "speed_share_throw": float(busiest[0, i]),
            "speed_share_after": float(busiest[1, i]),
            "joint_past_stop_rad": float(past_stop[i]),
        }
        for i in range(count)
    ]


def practice(model, threads):
    """Score on practice throws: the mean distance, where a throw that does not count is worth
    nothing and one with too much lean is worth less."""
    throws = throw(policy_fn(model), PRACTICE_SEEDS, threads)
    mean = lambda key: float(np.mean([t[key] for t in throws]))
    result = {
        key: mean(key)
        for key in ("distance", "side", "tip_first", "fell", "behind_line", "valid", "release_speed",
                    "bump_steps", "speed_share_throw", "trunk_lean_deg")
    }
    result["score"] = float(np.mean([
        max(t["distance"], 0.0) * t["valid"] * lean_share(np.radians(t["trunk_lean_deg"])) for t in throws
    ]))
    return result


def describe(check):
    return (
        f"{check['distance']:+.2f} m side {check['side']:+.2f} counts {check['valid']:.2f} "
        f"tip {check['tip_first']:.2f} falls {check['fell']:.2f} line {check['behind_line']:.2f} "
        f"release {check['release_speed']:.1f} m/s lean {check['trunk_lean_deg']:.0f} bumps {check['bump_steps']:.1f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Train the javelin throw on the CPU")
    parser.add_argument("--million-steps", type=float, default=MILLION_STEPS)
    parser.add_argument("--robots", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true", help="Continue a stopped run")
    parser.add_argument("--out", type=Path, default=FOLDER)
    args = parser.parse_args()
    trainer = ThrowTrainer(args.robots, args.horizon, args.threads, args.seed)
    run_training(
        trainer, args.out, args.million_steps * 1e6, args.resume,
        lambda model: practice(model, args.threads), describe,
    )


if __name__ == "__main__":
    main()
