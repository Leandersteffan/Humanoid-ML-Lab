"""Measure the fencers in bouts that were not used in training.

    python -m skills.fencing.evaluate

The final fencer meets the scripted partners it started with, its own earlier versions, and
strangers: fencers that were trained separately from another random start, so it has never
seen them. Every attack runs once more afterwards, but the blade of the defender is made of air.
If the point lands then and did not before, the blade really was what prevented it.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from skills.fencing.replay import Attacks, repeat, stopped
from skills.fencing.tactics import COACHES, CONTROLS, HARD_HIT, Bouts, coach, new_plan
from skills.fencing.train_tactics import FOLDER, fresh_start, load, orders
from skills.locomotion.ppo import load_policy, policy_fn

FIRST_TEST_SEED = 9_420_000  # 9_400_000 to 9_400_010 measured an earlier version, so they are used up
CURVE_SEED = 700_000  # the learning curve is only for the picture, so it may use practice seeds
BOUTS = 200  # per opponent
STAGES = ("untrained", "lessons", "mid", "final")  # lessons: right after copying the coach
STRANGERS = ("stranger1", "stranger2")
EVERYBODY = "all partners"  # the scripted partners in turn
AFTER = 13  # decisions that a filmed bout goes on after its end


class Side:
    """Somebody who fences: a trained network or a scripted partner."""

    def __init__(self, who):
        self.who = who

    def __call__(self, env, seen, mine, plan):
        if isinstance(self.who, str):
            style = np.full(env.count, -1)
            style[mine] = np.arange(len(mine)) % len(COACHES) if self.who == EVERYBODY else COACHES.index(self.who)
            move, ask = coach(env, style, plan)
            return move[mine], ask[mine]
        move, ask = self.who.act(seen[mine], calm=True)
        return move, orders(ask)


def fence(mover, one, two, seed, bouts=BOUTS, threads=6, film=None):
    """`one` against `two`. Every bout is fenced once, to its end. `film` is a list for all poses."""
    torch.manual_seed(seed)
    env = Bouts(bouts, mover, threads, seed)
    distance, middle = fresh_start(np.random.default_rng(seed), bouts)
    env.begin(np.arange(bouts), distance, middle)
    if film is not None:
        film.append(env.world.state[:, 1 : 1 + env.world.model.nq].astype("<f4"))
        env.film = film
    plan, ids = new_plan(env.count), np.arange(env.count)
    groups = [(Side(one), ids[:bouts]), (Side(two), ids[bouts:])]
    rows, attacks = [None] * bouts, []
    log = Attacks(env)
    lunges, bends = np.zeros(env.count, dtype=int), np.zeros(env.count)
    tip_top, joint_top, near_miss = np.zeros(env.count), np.zeros(env.count), np.zeros(env.count, dtype=bool)
    extra = 0
    while any(row is None for row in rows) or extra < (0 if film is None else AFTER):
        extra += all(row is not None for row in rows)
        seen = env.view()
        move, ask = np.zeros(env.count, dtype=int), np.zeros((env.count, 5))
        for side, mine in groups:
            move[mine], ask[mine] = side(env, seen, mine, plan)
        log.before(move, ask)
        going = env.move == 3
        _, over, info = env.decide(move, ask)
        attacks += [a for a in log.after(over) if rows[a["bout"]] is None]
        lunges += (env.move == 3) & ~(going & (env.move_step > CONTROLS))
        tip_top = np.maximum(tip_top, np.linalg.norm(env.tip_speed, axis=1))
        joint_top = np.maximum(joint_top, (np.abs(env.world.motion[:, 6:35]) / env.world.top_speed).max(axis=1))
        for b in np.nonzero(over[:bouts])[0]:
            if rows[b] is None:
                pair = [b, b + bouts]
                rows[b] = {
                    "won": bool(info["won"][b]), "lost": bool(info["lost"][b]), "double": bool(info["double"][b]),
                    "both_hit": bool(info["both_hit"][b]),
                    "fell": info["fell"][pair].tolist(), "off": info["off"][pair].tolist(),
                    "close": bool(info["close"][b]), "late": bool(info["late"][b]), "void": bool(info["void"][b]),
                    "parries": env.parries[pair].tolist(), "riposte": info["riposte"][pair].tolist(),
                    "lunges": lunges[pair].tolist(), "seconds": float(env.clock[b] * 0.02),
                    "touch_ms": [None if np.isinf(t) else float(t) for t in env.first[pair]],
                    "force": env.force[pair].tolist(), "tip_top": tip_top[pair].tolist(),
                    "joint_top": joint_top[pair].tolist(),
                }
    return rows, attacks


def summarize(rows):
    k = len(rows)
    good = [r for r in rows if not r["void"]]
    share = lambda test: float(np.mean([bool(test(r)) for r in good]))
    hits = [r["force"][i] for r in good for i in (0, 1) if r["touch_ms"][i] is not None]
    lunges = sum(r["lunges"][1] for r in good)
    return {
        "bouts": k, "voided": k - len(good),
        "won": share(lambda r: r["won"] or (r["off"][1] and not r["off"][0])),
        "lost": share(lambda r: r["lost"] or r["off"][0]),
        "double": share(lambda r: r["double"]),
        "decided_by_right_of_way": share(lambda r: r["both_hit"] and not r["double"]),
        "fell": share(lambda r: r["fell"][0]), "other_fell": share(lambda r: r["fell"][1]),
        "stopped": share(lambda r: r["close"] or r["late"]),
        "parries": int(sum(r["parries"][0] for r in good)),
        "parries_against": int(sum(r["parries"][1] for r in good)),
        "lunges": int(sum(r["lunges"][0] for r in good)), "lunges_against": int(lunges),
        "ripostes": int(sum(r["riposte"][0] for r in good)),
        "mean_seconds": float(np.mean([r["seconds"] for r in good])),
        "median_hit_force_n": float(np.median(hits)) if hits else None,
        "max_hit_force_n": float(np.max(hits)) if hits else None,
        "hard_hit_share": float(np.mean(np.array(hits) > HARD_HIT)) if hits else None,
        "top_point_speed_m_s": max(max(r["tip_top"]) for r in good),
        "top_joint_speed_share": max(max(r["joint_top"]) for r in good),
    }


def defence(attacks, air, side):
    """How one side deals with attacks that would land if it had no blade. `air`: the result of repeating them."""
    mine = np.array([a["defender"] == side for a in attacks], dtype=bool)
    saved = stopped(attacks, air) & mine
    parried = saved & np.array([a["parry"] for a in attacks], dtype=bool)
    return {"attacks": int(mine.sum()), "would_land": int((np.asarray(air, dtype=bool) & mine).sum()),
            "stopped_by_blade": int(saved.sum()), "parried": int(parried.sum())}


def describe(name, row):
    return (
        f"{name:10} won {row['won']:.0%} lost {row['lost']:.0%} double {row['double']:.0%} fell {row['fell']:.0%} "
        f"(other {row['other_fell']:.0%}) stopped {row['stopped']:.0%} | ripostes {row['ripostes']} | {row['mean_seconds']:.1f} s, hits {row['median_hit_force_n'] or 0:.0f} N "
        f"max {row['max_hit_force_n'] or 0:.0f}, joints {row['top_joint_speed_share']:.2f}, void {row['voided']}"
    )


def opponents(folder):
    return [*COACHES, *(s for s in (*STAGES, *STRANGERS) if (folder / f"{s}.pt").exists())]


def start_worker():
    torch.set_num_threads(1)


def movement():
    return policy_fn(load_policy(FOLDER / "moves" / "final.pt"))


def measure(job):
    """The final fencer against one opponent."""
    name, seed, bouts, threads = job
    folder, mover = FOLDER / "tactics", movement()
    other = name if name in COACHES else load(folder / f"{name}.pt")
    rows, attacks = fence(mover, load(folder / "final.pt"), other, seed, bouts, threads)
    steel, air = (repeat(mover, attacks, air, threads) for air in (False, True))
    return {"opponent": name, "training_steps": getattr(other, "steps", None), **summarize(rows),
            "defence": defence(attacks, air, 0), "other_defence": defence(attacks, air, 1),
            "same_result_with_steel": float(np.mean([a["hit"] == s for a, s in zip(attacks, steel)]))}


def moment(file):
    """How a saved version did against the scripted partners."""
    fencer = load(file)
    result = summarize(fence(movement(), fencer, EVERYBODY, CURVE_SEED, 96, 2)[0])
    return {"steps": fencer.steps, "won": result["won"], "falls": result["fell"]}


def main():
    parser = argparse.ArgumentParser(description="Measure the fencers")
    parser.add_argument("--bouts", type=int, default=BOUTS)
    parser.add_argument("--workers", type=int, default=4, help="opponents measured at the same time")
    args = parser.parse_args()
    folder = FOLDER / "tactics"
    jobs = [(name, FIRST_TEST_SEED + i, args.bouts, 2) for i, name in enumerate(opponents(folder))]
    results = []
    with ProcessPoolExecutor(args.workers, initializer=start_worker) as pool:
        for result in pool.map(measure, jobs):
            results.append(result)
            own = result["defence"]
            print(describe(result["opponent"], result), f"| of {own['would_land']} dangerous attacks the blade stopped "
                  f"{own['stopped_by_blade']}, {own['parried']} with a parry | repeat exact {result['same_result_with_steel']:.0%}",
                  flush=True)
        saved = sorted((folder / "pool").glob("*.pt"))[1::3]
        if saved:  # the older versions are too many to keep them in the repository
            points = list(pool.map(moment, [folder / "lessons.pt", *saved, folder / "final.pt"]))
            (FOLDER / "curve.json").write_text(json.dumps(points, indent=1), encoding="utf-8")
    report = {
        "skill": "fencing",
        "task": "touch the other fencer with an epee under the right of way, without falling",
        "bouts_per_opponent": args.bouts,
        "held_out_seeds": [FIRST_TEST_SEED + i for i in range(len(results))],
        "note": "No start position or random number of these bouts was used in training or for choosing a setting.",
        "training_steps": load(folder / "final.pt").steps,
        "results": results,
    }
    (FOLDER / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
