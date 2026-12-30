"""Write what the fencing page needs into web/data/fencing.

    python -m skills.fencing.export
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from skills.fencing import arm, model, moves, tactics, world
from skills.fencing.evaluate import STAGES, fence, movement, start_worker
from skills.fencing.motion import MOVES
from skills.fencing.replay import repeat, stopped
from skills.fencing.train_tactics import ASKS_OUT, FOLDER, MOVES_OUT, load
from skills.locomotion.export import DATA, export_network, write_json

FILM_SEED = 9_450_000  # not used in training or for the measured results either
FILMS = (  # who fences whom, and what the bout should show
    ("final", "untrained", "won"), ("final", "lessons", "parry"), ("final", "mid", "parry"),
    ("final", "stranger1", "riposte"), ("final", "stranger2", "parry"), ("final", "final", "parry"),
)


def settings(movers):
    """Every number the browser needs to run the same bout. `movers` is any batch of fencers."""
    library, scene, weight, net = movers.library, movers.world, movers.weight, movers.arm
    movers.place(np.array([0]), np.zeros(1), np.zeros(1), np.zeros((1, 2), int), np.zeros((1, 2), int),
                 np.tile(moves.ON_GUARD, (1, 2, 1)), np.zeros((1, 2, 35)))
    short = lambda v: np.round(v, 7).tolist()
    names = {}
    for name, where in scene.sensor.items():
        names[name] = [int(where.start), int(where.stop - where.start)]
    w = net.layers
    judge = tactics.ParryJudge
    return {
        "start_pose": scene.pose[0, :36].tolist(),
        "moves": {
            "names": list(MOVES), "length": library.length.tolist(), "first": library.first.tolist(),
            "pose": short(library.pose), "feet": short(library.feet), "push": short(movers.push),
        },
        "arm": {
            "layers": [{"weight": w[i].tolist(), "bias": w[i + 1].tolist()} for i in (0, 2, 4)],
            "middle": net.middle.tolist(), "half": net.half.tolist(),
        },
        "weight": {
            "stiffness": weight.stiffness.tolist(),
            "links": [
                {"pos": pos.tolist(), "turn": turn.ravel().tolist(), "axis": axis.tolist(), "mass": float(mass),
                 "center": center.tolist()}
                for pos, turn, _, axis, mass, center in weight.links
            ],
        },
        "sensors": names,
        "joint_low": scene.low.tolist(), "joint_high": scene.high.tolist(),
        "action_scale": moves.ACTION_SCALE.tolist(), "action_clip": moves.ACTION_CLIP,
        "arm_lead": moves.ARM_LEAD, "arm_damping": movers.arm_damping.tolist(),
        "on_guard": moves.ON_GUARD.tolist(), "stance_x": moves.STANCE_X, "blade": model.BLADE,
        "ask_low": arm.LOW.tolist(), "ask_high": arm.HIGH.tolist(), "ask_speed": moves.ASK_SPEED.tolist(),
        "ask_middle": tactics.MIDDLE.tolist(), "ask_half": tactics.HALF.tolist(),
        "fall_height": moves.FALL_HEIGHT, "fall_gravity_z": moves.FALL_GRAVITY_Z,
        "physics_steps": world.PHYSICS_STEPS, "touch_force": world.TOUCH_FORCE,
        "controls": tactics.CONTROLS, "delay": tactics.DELAY, "frames": tactics.FRAMES, "spacing": tactics.SPACING,
        "seen_noise": tactics.SEEN_NOISE, "strip": tactics.STRIP, "start": tactics.START, "lockout_ms": tactics.LOCKOUT_MS,
        "max_seconds": tactics.MAX_SECONDS, "too_close": tactics.TOO_CLOSE, "attack_steps": tactics.ATTACK_STEPS,
        "riposte_steps": tactics.RIPOSTE_STEPS,
        "parry": {"on_line": judge.ON_LINE, "off_line": judge.OFF_LINE, "arrives": judge.ARRIVES, "wait": judge.WAIT},
    }


def export_tactician(source, target):
    """The same file format as for the other networks. The view is already scaled, so mean 0 and spread 1."""
    fencer = load(source)
    arrays = [torch.zeros(fencer.seen), torch.ones(fencer.seen)]
    for layer in fencer.actor[::2]:
        arrays += [layer.weight, layer.bias]
    flat = np.concatenate([a.detach().numpy().ravel() for a in arrays])
    target.write_bytes(flat.astype("<f4").tobytes())


def pick(rows, wish, saved):
    """The first bout that shows what it should, or else the first with a touch.

    `saved` are the bouts in which a parry of the first fencer really prevented a touch.
    """
    tests = {
        "riposte": lambda i, r: i in saved and r["riposte"][0] and r["won"],
        "parry": lambda i, r: i in saved and r["won"],
        "won": lambda i, r: r["won"],
    }
    order = ["riposte", "parry", "won"]
    for name in order[order.index(wish):]:
        for i, row in enumerate(rows):
            if not row["void"] and tests[name](i, row):
                return i
    return 0


def outcome(row):
    if row["won"] or row["lost"]:
        winner = 0 if row["won"] else 1
        kind = "riposte" if row["riposte"][winner] else "right" if row["both_hit"] else "touch"
        return {"kind": kind, "winner": winner}
    for name in ("double", "close", "late"):
        if row[name]:
            return {"kind": {"late": "time"}.get(name, name), "winner": None}
    if any(row["off"]):
        return {"kind": "off", "winner": int(row["off"][0])}
    return {"kind": "fall", "winner": None}


def film_one(job):
    """One bout for the page: what is known about it, and every pose."""
    i, (one, two, wish) = job
    folder, mover, film = FOLDER / "tactics", movement(), []
    rows, attacks = fence(mover, load(folder / f"{one}.pt"), load(folder / f"{two}.pt"), FILM_SEED + i, 24, 2, film=film)
    parries = [a for a, saved in zip(attacks, stopped(attacks, repeat(mover, attacks, True, 2))) if saved and a["parry"]]
    bout = pick(rows, wish, {a["bout"] for a in parries if a["defender"] == 0})
    row = rows[bout]
    count = int(round(row["seconds"] / 0.02))
    poses = np.stack([frame[bout] for frame in film[: count + 26]])
    return {
        "left": one, "right": two, "count": len(poses), "decided": row["seconds"],
        "touches": [None if t is None else t / 1000 for t in row["touch_ms"]],
        "parries": [{"side": a["defender"], "met": a["met"]} for a in parries if a["bout"] == bout], "result": outcome(row),
    }, poses.astype("<f4").tobytes()


def films():
    facts, blocks, offset = [], [], 0
    with ProcessPoolExecutor(4, initializer=start_worker) as pool:
        for fact, block in pool.map(film_one, enumerate(FILMS)):
            facts.append({**fact, "offset": offset})
            blocks.append(block)
            offset += len(block)
            print(f"{fact['left']} against {fact['right']}: {fact['result']} after {fact['decided']:.1f} s, "
                  f"real parries {len(fact['parries'])}", flush=True)
    return facts, b"".join(blocks)


def main():
    folder, source = DATA / "fencing", FOLDER / "tactics"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "physics.xml").write_text(model.bout_xml(), encoding="utf-8")
    moves_file = FOLDER / "moves" / "final.pt"
    export_network(moves_file, folder / "moves.bin")
    for name in STAGES:
        export_tactician(source / f"{name}.pt", folder / f"{name}.bin")
    bouts, raw = films()
    (folder / "recordings.bin").write_bytes(raw)
    history = json.loads((source / "history.json").read_text(encoding="utf-8"))
    practice = json.loads((FOLDER / "moves" / "train_history.json").read_text(encoding="utf-8"))
    report = json.loads((FOLDER / "report.json").read_text(encoding="utf-8"))
    stages = [{"name": name, "training_steps": load(source / f"{name}.pt").steps} for name in STAGES]
    env = tactics.Bouts(1, movement())
    write_json(folder / "skill.json", {
        "name": "fencing",
        "settings": {**settings(env), "sizes": {
            "moves": [moves.Movers.observation_size, moves.Movers.action_size],
            "tactics": [env.observation_size, MOVES_OUT + ASKS_OUT],
        }},
        "report": report,
        "stages": stages,
        "bouts": bouts,
        "curve": json.loads((FOLDER / "curve.json").read_text(encoding="utf-8")),
        "moves": {"steps": practice["steps"], "minutes": practice["elapsed_s"] / 60},
        "training_minutes": history[-1]["minutes"],
        "training_steps": history[-1]["steps"],
    })


if __name__ == "__main__":
    main()
