"""Teach a fencer to move: stance, steps, lunge, and a steady sword arm.

    python -m skills.fencing.train_moves

It uses the same trainer as the other skills. The result is moves.pt.
"""

import argparse
from pathlib import Path

import numpy as np

from skills.catalog import ROOT
from skills.fencing.moves import HOLD, LUNGE, MoveTraining
from skills.locomotion.ppo import policy_fn
from skills.locomotion.train import PRACTICE_SEEDS, Trainer, run_training

FOLDER = ROOT / "artifacts" / "fencing" / "moves"
MILLION_STEPS = 24.0


class MoveTrainer(Trainer):
    target_kl = 0.025  # the same change per joint as for walking, but with 29 joints instead of 12

    def __init__(self, fencers, horizon, threads, seed):
        self._start(MoveTraining(fencers // 2, threads), horizon, seed, start_std=0.3)
        self.env.steps[:] = self.rng.integers(0, 400, fencers // 2)


def drill(policy, seeds, threads=1, steps=400):
    """Random orders for eight seconds. How well does each fencer follow them?"""
    env = MoveTraining(len(seeds), threads)
    obs = env.reset(seeds)
    up = np.ones(env.count, dtype=bool)
    log = {"guard": [], "point": [], "feet": [], "bump": [], "lunge_point": [], "shake": []}
    top = np.zeros(env.count)
    for step in range(steps):
        obs, _, _, info = env.step(policy(obs))
        up &= ~info["fell"]
        if step < 25:
            continue
        e = env.errors()
        length = {k: np.linalg.norm(e[k], axis=-1) for k in ("guard", "point", "feet")}
        calm = up & (np.abs(env.ask - env.order).max(axis=1) < 0.01)
        log["guard"] += length["guard"][calm].tolist()
        log["point"] += length["point"][calm].tolist()
        log["lunge_point"] += length["point"][calm & (env.move == LUNGE)].tolist()
        log["feet"] += length["feet"][up].ravel().tolist()
        log["shake"] += np.linalg.norm(env.tip_speed, axis=1)[calm & (env.move == HOLD)].tolist()
        log["bump"] += (env.world.read("bump", slice(None))[..., 0] > 0).mean(axis=1)[up].tolist()
        top = np.maximum(top, np.where(up, (np.abs(env.world.motion[:, 6:35]) / env.world.top_speed).max(axis=1), 0))
    mean = {k: float(np.mean(v)) if v else 9.0 for k, v in log.items()}
    return {**mean, "falls": float(np.mean(~up)), "top_speed_share": float(top.max()), "passes": env.world.passes}


def practice(model, threads):
    result = drill(policy_fn(model), PRACTICE_SEEDS, threads)
    result["score"] = 1.0 - 3.0 * result["falls"] - 5.0 * result["guard"] - 3.0 * result["point"] \
        - 2.0 * result["feet"] - 0.5 * result["bump"] - 0.2 * result["shake"]
    return result


def describe(c):
    return (
        f"score {c['score']:.2f} falls {c['falls']:.2f} guard {c['guard'] * 100:.1f} cm point {c['point'] * 100:.1f} cm "
        f"in lunge {c['lunge_point'] * 100:.1f} cm feet {c['feet'] * 100:.1f} cm shake {c['shake']:.2f} m/s "
        f"bump {c['bump']:.3f} speed {c['top_speed_share']:.2f} passes {c['passes']}"
    )


def main():
    parser = argparse.ArgumentParser(description="Teach a fencer to move, on the CPU")
    parser.add_argument("--million-steps", type=float, default=MILLION_STEPS)
    parser.add_argument("--fencers", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true", help="Continue a stopped run")
    parser.add_argument("--out", type=Path, default=FOLDER)
    args = parser.parse_args()
    trainer = MoveTrainer(args.fencers, args.horizon, args.threads, args.seed)
    run_training(
        trainer, args.out, args.million_steps * 1e6, args.resume,
        lambda model: practice(model, args.threads), describe,
    )


if __name__ == "__main__":
    main()
