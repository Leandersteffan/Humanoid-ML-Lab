"""Run every attack once more, with one thing changed.

Whether a parry was needed cannot be seen from the outside: many attacks would have missed
anyway. So each lunge is repeated from its first moment with the same orders, but the blade of
the defender is made of air. If the point lands now and did not before, the blade stopped it.
"""

import numpy as np

from skills.fencing.model import BLADES
from skills.fencing.motion import CONTROL_DT
from skills.fencing.moves import LUNGE
from skills.fencing.tactics import ATTACK_STEPS, CONTROLS, Bouts

LONG = ATTACK_STEPS // CONTROLS  # decisions of a lunge that belong to the attack
KEPT = ("move", "move_step", "anchor", "ask", "order", "previous", "feet", "tip", "tip_speed", "last_arm")
KEPT_WORLD = ("pose", "motion")
SIZE = 16  # attacks repeated at the same time


def snapshot(env):
    w = env.world
    return {**{k: getattr(env, k).copy() for k in KEPT}, **{k: getattr(w, k).copy() for k in KEPT_WORLD},
            "state": w.state.copy(), "reading": w.reading.copy()}


def one_bout(saved, bout, bouts):
    """The part of a snapshot that belongs to one bout."""
    both = [bout, bout + bouts]
    return {k: v[[bout]] if k in ("state", "reading") else v[both] for k, v in saved.items()}


def restore(env, parts):
    """Bouts from several snapshots, side by side."""
    n = env.world.bouts
    for key in (*KEPT, *KEPT_WORLD, "state", "reading"):
        target = getattr(env.world if key in (*KEPT_WORLD, "state", "reading") else env, key)
        for i, part in enumerate(parts):
            if key in ("state", "reading"):
                target[i] = part[key][0]
            else:
                target[i], target[i + n] = part[key][0], part[key][1]


def make_blade_of_air(model, side):
    for g in range(model.ngeom):
        if model.geom(g).name.startswith((f"{side}_blade", f"{side}_guard", f"{side}_point")):
            model.geom_contype[g] = model.geom_conaffinity[g] = 0
    # The blades of the other side must not look for this one either.
    other = "b" if side == "a" else "a"
    for g in range(model.ngeom):
        if model.geom(g).name.startswith((f"{other}_blade", f"{other}_guard")):
            model.geom_conaffinity[g] &= ~BLADES[side]


class Attacks:
    """Writes down every lunge of a batch of bouts, so that it can be repeated later."""

    def __init__(self, env):
        self.env, self.open = env, {}

    def before(self, move, ask):
        """Call it with the orders of everybody just before they are carried out."""
        env, n = self.env, self.env.world.bouts
        touched = np.isfinite(np.minimum(env.first, env.world.across(env.first)))
        begin = env.ready() & (move == LUNGE) & ~touched  # what comes after a touch decides nothing
        self.orders = np.where(env.ready(), move, 0), ask.copy()  # a repeat knows nothing of waiting for the start
        saved = snapshot(env) if begin.any() else None
        for i in np.nonzero(begin)[0]:
            self.open[i] = {
                "bout": int(i % n), "defender": int(i < n), "start": one_bout(saved, i % n, n), "orders": [],
                "steel": False, "hit": False, "parry": False, "time": float(env.clock[i % n] * CONTROL_DT), "met": None,
            }

    def after(self, over):
        """Call it when the decision is done. Returns the attacks that are over now."""
        env, n, ended = self.env, self.env.world.bouts, []
        for i, attack in list(self.open.items()):
            bout, defender = i % n, (i + n) % (2 * n)
            attack["orders"].append(tuple(a[[bout, bout + n]] for a in self.orders))
            if env.steel[i, 0] > 0 and not attack["steel"]:
                attack["steel"] = True
                attack["met"] = float(env.clock[bout] * CONTROL_DT)
                # Somebody who lunges as well is not parrying, even if the blades happen to meet.
                attack["parry"] = not (env.move[defender] == LUNGE and env.move_step[defender] < ATTACK_STEPS)
            attack["hit"] |= bool(np.isfinite(env.first[i]))
            if over[bout] or len(attack["orders"]) == LONG:
                ended.append(self.open.pop(i))
        return ended


class Repeater:
    """Two sets of bouts that are kept ready, because building a new world takes a while."""

    def __init__(self, mover, air, threads=6):
        self.mover, self.worlds = mover, []
        for side in "ab":
            env = Bouts(SIZE, mover, threads)
            if air:
                make_blade_of_air(env.world.model, side)
            self.worlds.append(env)

    def __call__(self, attacks):
        """Returns for each attack whether the point lands now."""
        landed = np.zeros(len(attacks), dtype=bool)
        for defender, env in enumerate(self.worlds):
            which = [i for i, a in enumerate(attacks) if a["defender"] == defender]
            for start in range(0, len(which), SIZE):
                some = which[start : start + SIZE]
                landed[some] = self._run(env, defender, [attacks[i] for i in some])
        return landed

    def _run(self, env, defender, attacks):
        full = attacks + [attacks[0]] * (SIZE - len(attacks))
        restore(env, [a["start"] for a in full])
        attacker = np.arange(SIZE) + (0 if defender else SIZE)
        hit = np.zeros(SIZE, dtype=bool)
        long = np.array([len(a["orders"]) for a in full])
        for t in range(long.max()):
            pairs = [a["orders"][min(t, len(a["orders"]) - 1)] for a in full]
            move = np.concatenate([[m[s] for m, _ in pairs] for s in (0, 1)])
            ask = np.concatenate([[a[s] for _, a in pairs] for s in (0, 1)])
            new = np.nonzero(env.ready() & ((move != 0) | (env.move != 0)))[0]
            if len(new):
                env.command(new, move[new])
            env.aim(ask)
            for _ in range(CONTROLS):
                super(Bouts, env).step(self.mover(env.observation()))
                hit |= (env.world.touches()[attacker] >= 0) & (t < long)
        return hit[: len(attacks)]


def stopped(attacks, air):
    """The attacks that would have landed without the blade of the defender, and did not."""
    return np.array([bool(lands) and a["steel"] and not a["hit"] for a, lands in zip(attacks, air)], dtype=bool)


def repeat(mover, attacks, air, threads=6):
    return Repeater(mover, air, threads)(attacks) if attacks else np.zeros(0, dtype=bool)
