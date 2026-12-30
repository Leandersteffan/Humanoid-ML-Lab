"""The second thing a fencer learns: what to do, and when.

Tactics cannot move a joint. Every 40 ms they give the same orders that the movement policy
was trained on: which move to make, and where guard and point should go. The movement policy
then has to carry that out with real motors, so a clever idea never turns into a strange body.

The whole body is a target, like in épée. If both touch within 0.3 s, the right of way decides,
like in foil: whoever attacked first has it, and the other one only gets it by parrying. Without
that rule the fencers learned to walk at each other with stretched arms, and nobody ever
needed a parry.

A fencer sees its opponent late: positions are 100 ms old and a little noisy. Together with
the 40 ms between two decisions and the time an arm needs, that is close to how fast people
react. Only contact between the blades is felt at once, like in a real hand. When a bout begins,
each fencer takes up to half a second to get going. Two equal robots that start in step stay in
step: before this delay, two out of three lunges began at the very same moment on both sides.
"""

from collections import deque

import numpy as np

from skills.fencing.arm import HIGH, LOW
from skills.fencing.model import BLADE
from skills.fencing.motion import CONTROL_DT, MOVES
from skills.fencing.moves import HOLD, LUNGE, ON_GUARD, Movers
from skills.fencing.world import PHYSICS_STEPS

CONTROLS = 2  # control steps per decision
DELAY = 5  # control steps until the opponent is seen, 100 ms
FRAMES, SPACING = 4, 2  # pictures of the opponent that are remembered, 40 ms apart
SEEN_NOISE = 0.008  # m
START = 25  # control steps. Nobody reacts at once when the bout begins, and not both at the same moment.
STRIP = 7.0  # m from the middle to each end
LOCKOUT_MS = 300  # after the first touch the other fencer has this long to touch as well, like in foil
ATTACK_STEPS = 34  # control steps in which a lunge is an attack. After that the fencer goes back on guard.
RIPOSTE_STEPS = 50  # control steps for which a parry gives the right of way
MAX_SECONDS = 15.0
TOO_CLOSE = 0.55  # m between the trunks. The referee stops the bout when nobody can use the point any more.
HARD_HIT = 300.0  # N. The blade gives way at about 150 N, so a clean touch stays near that.
MIDDLE, HALF = 0.5 * (LOW + HIGH), 0.5 * (HIGH - LOW)

PRIZES = {
    "touch": 10.0,  # and the same amount lost by the one who was hit
    "poke": -7.0,  # off that prize when nobody was lunging and it was no answer to a parry, see _judge()
    "double": -4.0,  # for both, when both touch and nobody has the right of way
    "fall": -12.0,
    "too_close": -3.0,  # for both
    "off_strip": -10.0,
    "nothing": -3.0,  # for both, when the time runs out
    "parry": 0.0,  # training pays for parries later, see SAVED in train_tactics.py
    "lunge": -0.4,  # for the effort. Without it they lunged all the time, mostly from too far away.
    "rash": -3.0,  # for lunging into an attack that is already on its way, instead of parrying first
    "danger": 2.0,  # change of the own chance minus the other's, see danger()
    "hard": -2.0,
    "restless": -0.02,  # for waving the arm about: times the squared change of the order
    "stretched": -0.03,  # for holding the arm out without attacking, which would heat up its motors
}


def body_line(trunk, turn):
    """The middle of the target from the hips to the chin, as two points."""
    up = turn[..., :, 2]
    return trunk - 0.12 * up, trunk + 0.38 * up


def line_miss(tip, blade, low, high, reach=1.2):
    """How far the point would pass from the middle of the body if it flew straight on."""
    u, v, w = blade * reach, high - low, tip - low
    a, b, c = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1)
    d, e = (u * w).sum(-1), (v * w).sum(-1)
    det = np.maximum(a * c - b * b, 1e-9)
    s = np.clip((b * e - c * d) / det, 0.0, 1.0)
    t = np.clip((b * s + e) / c, 0.0, 1.0)
    s = np.clip((b * t - d) / np.maximum(a, 1e-9), 0.0, 1.0)
    gap = w + u * s[..., None] - v * t[..., None]
    return np.linalg.norm(gap, axis=-1)


def danger(tip, blade, low, high):
    """Between 0 and 1: how close the point is, and whether it is on its way to the body."""
    middle = 0.5 * (low + high)
    away = np.linalg.norm(tip - middle, axis=-1)
    return np.exp(-(np.maximum(away - 0.2, 0.0) / 0.5) ** 2) * np.exp(-(line_miss(tip, blade, low, high) / 0.2) ** 2)


def flight_miss(tip, speed, low, high, ahead=0.25):
    """How close the point gets to the middle of the body within `ahead` seconds if nothing stops it."""
    return line_miss(tip, speed, low, high, reach=ahead)


class ParryJudge:
    """Counts real parries, which are stricter than blades that happen to touch.

    The attacker lunges while the defender does not. The blade points at the body, and the point
    is flying towards it and would arrive within a quarter of a second. Then the blades meet,
    the point leaves its line, and for 0.3 s no touch follows. The limits were chosen by fencing
    2400 attacks twice, once with a real blade and once with a blade of air in the way.
    """

    ON_LINE, OFF_LINE, ARRIVES, WAIT = 0.17, 0.18, 0.18, 15

    def __init__(self, count):
        self.count = count
        self.clear(np.arange(count))

    def clear(self, which):
        if not hasattr(self, "open"):
            self.open = np.full(self.count, -1)
            self.turned = np.zeros(self.count, dtype=bool)
            self.used = np.zeros(self.count, dtype=bool)
            self.was_on = np.zeros(self.count, dtype=bool)
        self.open[which], self.turned[which], self.used[which], self.was_on[which] = -1, False, False, False

    def look(self, attack, miss, flight, steel, hit):
        """All arrays describe the attack that comes at each fencer. True where a parry is complete."""
        on = attack & (flight < self.ARRIVES) & (miss < self.ON_LINE)
        self.used &= attack  # one parry per lunge
        begin = steel & (on | self.was_on) & (self.open < 0) & ~self.used
        self.open[begin], self.turned[begin] = 0, False
        running = self.open >= 0
        self.turned |= running & (miss > self.OFF_LINE)
        self.open[running] += 1
        self.open[hit] = -1
        done = self.open >= self.WAIT
        success = done & self.turned
        self.used |= success
        self.open[done] = -1
        self.was_on = on
        return success


class RightOfWay:
    """Who gets the touch when both hit.

    The fencer whose lunge began first has the right of way until the lunge is over. When the other
    one takes the blade out of line, the right changes sides for a second. If both lunge at the
    same moment, nobody has it.
    """

    def __init__(self, count):
        self.spoiled = np.zeros(count, dtype=bool)  # this lunge was parried
        self.answer = np.zeros(count, dtype=int)  # control steps left for a riposte
        self.now = np.zeros(count, dtype=bool)

    def clear(self, which):
        self.spoiled[which], self.answer[which], self.now[which] = False, 0, False

    def look(self, going, age, taken, across):
        """`taken`: the fencer has just turned the opponent's blade away. `across` swaps the two sides."""
        self.spoiled &= going
        self.answer = np.maximum(self.answer - 1, 0)
        fresh = taken & across(going & ~self.spoiled)
        self.spoiled |= across(fresh)
        self.answer[fresh], self.answer[across(fresh)] = RIPOSTE_STEPS, 0
        age = np.where(going & ~self.spoiled, age + 1, 0)
        answering = self.answer > 0
        self.now = answering | ((age > across(age)) & ~across(answering))
        return self.now


class Bouts(Movers):
    """Two fencers per bout. Both get their orders from outside, once per decision."""

    own_size = 5 + 3 + 3 + 3 + 4 + 3 + 3 + 2 + 2 + 2
    picture = 3 + 3 + 3 + 2
    observation_size = own_size + FRAMES * picture
    extra_size = 3 + 3 + 3 + 3 + 4 + 2 + 5 + 2 + 2  # what only the value estimate may know in training

    def __init__(self, bouts, mover, threads=1, seed=0):
        super().__init__(bouts, threads)
        self.mover = mover
        self.rng = np.random.default_rng(seed)
        self.judge = ParryJudge(self.count)
        self.right = RightOfWay(self.count)
        self.had_right = np.zeros(self.count, dtype=bool)  # at the first touch of the bout
        self.clock = np.zeros(bouts, dtype=int)
        self.waits = np.zeros(self.count, dtype=int)  # control steps until a fencer gets going
        self.fought = np.zeros(self.count, dtype=bool)  # a touch now would come from a real action
        self.first = np.full(self.count, np.inf)  # ms at which each fencer landed its touch
        self.force = np.zeros(self.count)
        self.parries = np.zeros(self.count, dtype=int)
        self.parry_time = np.full(self.count, -1e9)
        self.voided = np.zeros(bouts, dtype=bool)
        self.idle_arm = np.zeros(self.count)
        self.lunged, self.rash = np.zeros((2, self.count), dtype=bool)
        self.steel = np.zeros((self.count, 3))
        self.chance = np.zeros(self.count)
        self.past = deque(maxlen=DELAY + SPACING * (FRAMES - 1) + 1)
        self.film = None  # a list here keeps every pose, for the website

    # Starting

    def ready(self):
        return super().ready() & (np.tile(self.clock, 2) >= self.waits)

    def begin(self, bouts, distance, middle, ask=None):
        """Both on guard. `middle` is where the bout starts on the strip."""
        k = len(bouts)
        zero = np.zeros((k, 2), dtype=int)
        ask = np.tile(ON_GUARD, (k, 2, 1)) if ask is None else ask
        self.place(bouts, distance, middle, zero, zero, ask, self.rng.uniform(-1, 1, (k, 2, 35)))
        ids = np.concatenate([bouts, bouts + self.world.bouts])
        self.judge.clear(ids)
        self.right.clear(ids)
        self.had_right[ids] = self.fought[ids] = False
        self.clock[bouts], self.voided[bouts] = 0, False
        self.first[ids], self.force[ids], self.parries[ids], self.parry_time[ids] = np.inf, 0.0, 0, -1e9
        self.steel[ids], self.waits[ids] = 0.0, self.rng.integers(0, START + 1, 2 * k)
        now = self._picture()
        if not self.past:
            self.past.extend(now.copy() for _ in range(self.past.maxlen))
        for old in self.past:
            old[ids] = now[ids]
        self.chance[ids] = self._chances()[0][ids]

    # What can be seen

    def _picture(self):
        """What others can see of each fencer, in its own frame."""
        w = self.world
        return np.concatenate([
            w.place("chain4"), w.place("chain0"), w.place("trunk"), self._feet()[:, :, 0], self.right.now[:, None],
        ], axis=1)

    def _opponent(self, picture):
        """The same picture from the other side of the strip, measured from the own hips."""
        other, here = self.world.across(picture), self.world.pose[:, 0]
        points = other[:, :9].reshape(-1, 3, 3) * [-1.0, -1.0, 1.0]
        points[:, :, 0] -= here[:, None]
        return np.concatenate([points.reshape(-1, 9), -other[:, 9:11] - here[:, None]], axis=1)

    def view(self):
        """What a fencer knows when it decides."""
        w = self.world
        here = np.stack([w.pose[:, 0], np.zeros(self.count), np.zeros(self.count)], axis=1)
        steps = self.library.length[self.move]
        trunk, turn = w.trunk()
        right = self.past[-1 - DELAY][:, 11]
        own = np.concatenate([
            (self.order - MIDDLE) / HALF,
            w.place("chain0") - here - ON_GUARD[:3],
            w.place("chain4") - here - [1.18, 0.0, 0.94],
            0.2 * self.tip_speed,
            np.eye(4)[self.move],
            np.stack([self.ready(), np.where(self.move == HOLD, 0, self.move_step / np.maximum(steps - 1, 1)),
                      w.motion[:, 0]], axis=1),
            self.steel,
            turn[:, :2, 2],
            np.stack([np.minimum(w.pose[:, 0] + STRIP, 3.0) / 3.0,
                      np.tile(self.clock * CONTROL_DT / MAX_SECONDS, 2)], axis=1),
            np.stack([right, w.across(right)], axis=1),
        ], axis=1)
        frames = []
        for i in range(FRAMES):
            seen = self._opponent(self.past[-1 - DELAY - SPACING * i])
            seen = seen + self.rng.normal(0, SEEN_NOISE, seen.shape)
            frames.append((seen - [0.8, 0, 0.94, 1.5, 0, 0.86, 1.9, 0, 0.8, 2.1, 1.8]) / 0.5)
        return np.clip(np.concatenate([own, *frames], axis=1), -6, 6).astype(np.float32)

    def hidden(self):
        """The undelayed truth. It only helps to judge positions in training."""
        w = self.world
        now = self._opponent(self._picture())
        speed = w.across(self.tip_speed) * [-1.0, -1.0, 1.0]
        steps = self.library.length[self.move]
        progress = np.where(self.move == HOLD, 0, self.move_step / np.maximum(steps - 1, 1))
        mine, theirs = self._chances()
        return np.concatenate([
            now[:, :9], 0.2 * speed, np.eye(4)[w.across(self.move)],
            np.stack([w.across(progress), w.across(w.motion[:, 0])], axis=1),
            (w.across(self.order) - MIDDLE) / HALF, np.stack([mine, theirs], axis=1),
            np.stack([self.right.now, w.across(self.right.now)], axis=1),
        ], axis=1).astype(np.float32)

    def _lines(self):
        """Own point and blade, and the opponent's body, in the own frame."""
        w = self.world
        tip, blade = w.place("chain4"), w.place("aim")
        low, high = body_line(*w.trunk())
        return tip, blade, w.seen(low), w.seen(high)

    def _chances(self):
        mine = danger(*self._lines())
        return mine, self.world.across(mine)

    # Fencing

    def decide(self, move, ask):
        """One decision: 40 ms. `move` only counts for fencers that are ready for one."""
        w, n = self.world, self.world.bouts
        ready = self.ready()
        which = np.nonzero(ready & ((move != HOLD) | (self.move != HOLD)))[0]
        self.lunged = ready & (move == LUNGE)
        visible = (self.move == LUNGE) & (self.move_step > DELAY + CONTROLS) & (self.move_step < ATTACK_STEPS)
        self.rash = self.lunged & w.across(visible) & (self.right.answer == 0)
        if len(which):
            self.command(which, move[which])
        waved = np.sum(((np.clip(ask, LOW, HIGH) - self.ask) / HALF) ** 2, axis=1)
        self.aim(ask)
        parried, hard = np.zeros(self.count, dtype=bool), np.zeros(self.count, dtype=bool)
        fell, close = np.zeros(self.count, dtype=bool), np.zeros(n, dtype=bool)
        steel = np.zeros((self.count, 3))
        for _ in range(CONTROLS):
            super().step(self.mover(self.observation()))
            if self.film is not None:
                self.film.append(w.state[:, 1 : 1 + w.model.nq].astype("<f4"))
            jumped = w.jumps()
            self.voided |= jumped
            fell |= self.fallen()
            pressure = w.pressure()
            self.force = np.maximum(self.force, pressure.max(axis=1))
            hard |= pressure.max(axis=1) > HARD_HIT
            ms = w.touches()
            start = np.tile(self.clock * PHYSICS_STEPS, 2)
            open_bout = np.isinf(np.minimum(self.first, w.across(self.first)))
            self.first = np.where((ms >= 0) & np.isinf(self.first), start + ms, self.first)
            met = w.read("steel", slice(None))
            touch = (met[..., 0] > 0).mean(axis=1)
            push = np.linalg.norm(met[..., 1:4], axis=-1).mean(axis=1)
            steel = np.maximum(steel, np.stack([touch > 0, touch, np.minimum(push / 20.0, 3.0)], axis=1))
            self.clock += 1
            # The attack that comes at each fencer
            tip, blade, low, high = self._lines()
            miss = w.across(line_miss(tip, blade, low, high))
            closing = self.tip_speed - w.seen(w.motion[:, :3])
            flight = w.across(flight_miss(tip, closing, low, high))
            going = (self.move == LUNGE) & (self.move_step < ATTACK_STEPS)
            success = self.judge.look(w.across(going) & ~going, miss, flight, touch > 0, np.isfinite(w.across(self.first)))
            parried |= success
            self.right.look(going, self.move_step, self.judge.turned & (self.judge.open >= 0), w.across)
            self.had_right = np.where(open_bout, self.right.now, self.had_right)
            lunging = self.move == LUNGE
            action = lunging | w.across(lunging) | (self.right.answer > 0)
            self.fought = np.where(open_bout, action, self.fought)
            self.parry_time[success] = np.tile(self.clock * CONTROL_DT, 2)[success]
            self.past.append(self._picture())
            gap = -(w.place("trunk")[:n, 0] + w.place("trunk")[n:, 0])
            close |= gap < TOO_CLOSE
        self.steel = steel
        self.parries += parried
        self.idle_arm = np.clip((self.order[:, 0] - 0.52) / 0.15, 0.0, 1.0) * ~going
        return self._judge(fell, close, parried, hard, waved)

    def _judge(self, fell, close, parried, hard, waved=0.0):
        """Points for this decision and the bouts that are over.

        A touch counts in a bout however it was made. But in training, one that lands while both just
        walk earns little: it cannot be parried, so it was a way to win without the risk of an attack.
        After three million decisions the fencers had almost given up lunging because of it.
        """
        w, n = self.world, self.world.bouts
        mine, theirs = self.first, w.across(self.first)
        now = np.tile(self.clock * PHYSICS_STEPS, 2)
        touched = np.isfinite(np.minimum(mine, theirs))
        # A fall or a collision right after a touch ends the wait for the other one.
        settled = touched & ((np.minimum(mine, theirs) + LOCKOUT_MS < now) | np.tile(close, 2) | fell | w.across(fell))
        both_hit = settled & np.isfinite(mine) & np.isfinite(theirs)
        right, other_right = self.had_right, w.across(self.had_right)
        won = settled & np.where(both_hit, right, np.isfinite(mine))
        lost = settled & np.where(both_hit, other_right, np.isfinite(theirs))
        double = both_hit & ~right & ~other_right
        pending = touched & ~settled
        off = (self._feet()[:, :, 0].max(axis=1) < -STRIP) & ~settled & ~pending
        both = np.tile(close, 2) & ~settled & ~pending
        late = np.tile(self.clock * CONTROL_DT >= MAX_SECONDS, 2) & ~settled & ~pending
        void = np.tile(self.voided, 2)
        over = settled | off | w.across(off) | fell | w.across(fell) | both | late | void
        p = PRIZES
        chance, other = self._chances()
        parts = {
            "touch": p["touch"] * (won.astype(float) - lost),
            "poke": p["poke"] * (won & ~self.fought),
            "double": p["double"] * double,
            "fall": p["fall"] * fell,
            "too_close": p["too_close"] * both,
            "off_strip": p["off_strip"] * off,
            "nothing": p["nothing"] * (late & ~both & ~fell),
            "parry": p["parry"] * (parried.astype(float) - w.across(parried)),
            "lunge": p["lunge"] * self.lunged,
            "rash": p["rash"] * self.rash,
            "hard": p["hard"] * hard,
            "restless": p["restless"] * (np.zeros(self.count) + waved),
            "stretched": p["stretched"] * self.idle_arm,
            "danger": p["danger"] * np.where(
                over, -(self.chance - w.across(self.chance)),
                (chance - other) - (self.chance - w.across(self.chance)),
            ),
        }
        self.chance = chance
        reward = sum(parts.values()) * ~void  # a bout with a glitch teaches nothing
        info = {
            "won": won, "lost": lost, "double": double, "fell": fell, "off": off, "close": both, "late": late,
            "void": void, "parried": parried, "parts": parts, "both_hit": both_hit,
            "riposte": won & (np.where(np.isfinite(mine), mine, 0) / 1000.0 - self.parry_time < 1.0) & (self.parries > 0),
        }
        return reward, over, info


def coach(env, style, plan):
    """Orders from scripted partners. `style` names one of COACHES per fencer, `plan` is their memory."""
    n, rng = env.count, env.rng
    seen = env._opponent(env.past[-1 - DELAY])
    tip, trunk = seen[:, :3], seen[:, 6:9]
    gap = trunk[:, 0]
    move, ask = np.zeros(n, dtype=int), plan["ask"].copy()
    ready = env.ready()
    plan["wait"] -= CONTROLS
    due = plan["wait"] <= 0

    # Everybody chooses a new target and a new guard now and then.
    new = np.nonzero(due)[0]
    if len(new):
        plan["ask"][new] = np.clip(ON_GUARD + rng.normal(0, [0.04, 0.06, 0.05, 0.10, 0.10], (len(new), 5)), LOW, HIGH)
        plan["target"][new] = rng.uniform([-0.02, -0.04], [0.10, 0.16], (len(new), 2))
        plan["reach"][new] = rng.uniform(1.42, 1.66, len(new))
        plan["go"][new] = rng.uniform(size=len(new)) < 0.4
        plan["parry"][new] = PARRIES[rng.integers(0, len(PARRIES), len(new))] + rng.normal(0, 0.02, (len(new), 5))
        plan["wait"][new] = rng.integers(20, 70, len(new))
        plan["ask"][style == COACHES.index("asleep"), 3:] = [0.40, -0.40]
        ask[new] = plan["ask"][new]

    advance, retreat = MOVES.index("advance"), MOVES.index("retreat")
    attacker, stepper, parrier, fencer = (style == COACHES.index(s) for s in ("attacker", "stepper", "parrier", "fencer"))
    lunging = (env.move == LUNGE) & (env.move_step < ATTACK_STEPS)
    move[attacker & (gap > plan["reach"])] = advance
    move[attacker & (gap <= plan["reach"])] = LUNGE
    move[attacker & (gap < 1.2)] = retreat
    move[stepper] = np.where(gap > 1.9, advance, np.where(gap < 1.5, retreat, HOLD))[stepper]
    move[parrier] = np.where(gap > 2.0, advance, np.where(gap < 1.25, retreat, HOLD))[parrier]

    # The complete fencer keeps its distance and lunges when the other one steps into reach.
    before = env._opponent(env.past[-1 - DELAY - 3 * SPACING])
    nearing = np.clip((before[:, 6] - gap) / (3 * SPACING * CONTROL_DT), 0.0, 1.0)
    keen = plan["go"] & (gap > plan["reach"] + 0.05)
    move[fencer] = np.where((gap > 2.1) | keen, advance, HOLD)[fencer]
    move[fencer & (gap - 0.4 * nearing <= plan["reach"] + 0.03)] = LUNGE
    move[fencer & (gap < 1.15)] = retreat

    # An attack: the arm stretches towards the target, then the legs follow.
    going = (attacker | fencer) & (lunging | (ready & (move == LUNGE)))
    target = np.stack([gap, trunk[:, 1] + plan["target"][:, 0], trunk[:, 2] + plan["target"][:, 1]], axis=1)
    ask[going] = point_at(target, reach=0.68)[going]

    # A parry: when the point shoots forward, sweep the blade across. Then straight back at the body.
    closing = (env._opponent(env.past[-1 - DELAY - SPACING])[:, 0] - tip[:, 0]) / (SPACING * CONTROL_DT)
    comes = (parrier & (closing > 0.8)) | (fencer & (closing > 1.2) & ~lunging)
    comes &= (tip[:, 0] < 0.5) & (plan["answer"] <= 0)
    plan["answer"] = np.where(comes, 16, plan["answer"] - 1)
    sweeping = (parrier | fencer) & (plan["answer"] > 8)
    plan["parry"][fencer] = PARRIES[0]  # always the same one, so that it can be copied
    ask[sweeping] = np.clip(plan["parry"], LOW, HIGH)[sweeping]
    move[sweeping] = HOLD
    answer = (parrier | fencer) & (plan["answer"] > 0) & (plan["answer"] <= 8)
    ask[answer] = point_at(target, reach=0.66)[answer]
    move[answer & (gap > 1.35)] = LUNGE
    return move, ask


# Orders for the sword arm that stopped nearly every attack when tried one after another.
PARRIES = np.array([
    [0.45, 0.23, 1.05, 0.20, -0.31], [0.32, 0.17, 1.08, 0.32, -0.26],
    [0.52, 0.24, 0.83, 0.03, 0.27], [0.30, 0.23, 0.88, -0.13, 0.27],
])
COACHES = ("asleep", "stepper", "attacker", "parrier", "fencer")


def new_plan(count):
    return {
        "ask": np.tile(ON_GUARD, (count, 1)), "wait": np.zeros(count, dtype=int),
        "target": np.zeros((count, 2)), "reach": np.full(count, 1.55), "answer": np.zeros(count, dtype=int),
        "parry": np.tile(PARRIES[0], (count, 1)), "go": np.zeros(count, dtype=bool),
    }


def point_at(target, reach):
    """An order that stretches the arm and points the blade at a place, given from the own hips."""
    guard = np.tile([reach, -0.04, 0.95], (len(target), 1))
    guard[:, 1:] += 0.35 * (target[:, 1:] - [0.0, 0.95])
    line = target - guard
    line = line / np.maximum(np.linalg.norm(line, axis=1, keepdims=True), 1e-6)
    return np.clip(np.concatenate([guard, BLADE * line[:, 1:]], axis=1), LOW, HIGH)
