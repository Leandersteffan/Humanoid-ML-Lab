"""Teach a fencer what to do. It starts with coaches and goes on against its own past.

    python -m skills.fencing.train_tactics

The movement policy must exist already and does not change here. It begins like a beginner in a
club: the policy copies a scripted coach that keeps its distance, lunges and parries. Without
these lessons it never tried a lunge often enough to become good at it. It then fenced itself
by walking into the other point.

In some bouts it practices nothing but parries: the partner attacks well, and the pupil has to
stand still until it has turned the other blade away. Then it may answer. A touch before that
does not count.

A parry only earns something if it was needed. Every attack is repeated with a blade of air, and
the point has to land then. A simpler rule, paying whenever the blades met at the right moment,
was soon exploited: the fencers collected parries against attacks that would have missed anyway.

After the lessons it learns from its own bouts, first against scripted partners, then mostly
against itself and older versions of itself, so that a trick that only works once does not pay.
It meets those most often that still beat it, and the pupil straight after the lessons stays among
them. With older versions picked evenly, a fencer with four million decisions of practice still
lost to that pupil in every second bout.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from skills.catalog import ROOT
from skills.fencing.replay import Attacks, Repeater, stopped
from skills.fencing.tactics import (
    COACHES, HALF, MIDDLE, STRIP, Bouts, coach, new_plan,
)
from skills.locomotion.ppo import _network, load_policy, policy_fn

FOLDER = ROOT / "artifacts" / "fencing"
MILLION = 8.0
GAMMA, LAMBDA = 0.985, 0.95
PRIZE_SCALE = 0.1
NOISE = (0.30, 0.12)  # most random variation of the orders at the start and at the end of training
MOVES_OUT, ASKS_OUT = 4, 5
SAVED = 5.0  # prize for a parry that prevented a touch. The attacker loses the same.
WATCH = 600  # decisions per bout after the lessons in which only the value estimate learns
PARTNERS = 480  # decisions per bout until other older versions are picked
KINDS = (*COACHES, "self", "past", "drill")
DRILL = (0.6, 0.25)  # share of parry practice at the start and later
COACH_WEIGHTS = np.array([0.08, 0.12, 0.25, 0.20, 0.35])
PAST = 0.6  # share of the bouts without a coach that go against older versions
CURIOUS = 0.04  # share of moves that are picked by chance in training, so that none is ever forgotten


class Tactician(nn.Module):
    """Chooses a move and five numbers for the sword arm. The critic also sees the hidden truth."""

    def __init__(self, seen=Bouts.observation_size, hidden=Bouts.extra_size):
        super().__init__()
        self.seen = seen
        self.actor = _network([seen, 256, 128, MOVES_OUT + ASKS_OUT], 0.01)
        self.critic = _network([seen + hidden, 256, 128, 1], 1.0)
        self.log_std = nn.Parameter(torch.full((ASKS_OUT,), float(np.log(NOISE[0]))))
        with torch.no_grad():
            self.actor[-1].bias[:MOVES_OUT] = torch.tensor([1.5, 0.0, 0.0, -0.5])

    def plan(self, seen):
        out = self.actor(seen)
        return out[:, :MOVES_OUT], out[:, MOVES_OUT:]

    def value(self, both):
        return self.critic(both).squeeze(-1)

    def log_prob(self, seen, move, ask, ready):
        """A choice of move only counts when the fencer was free to make one."""
        logits, mean = self.plan(seen)
        moves, asks = curious(logits), Normal(mean, self.log_std.exp().expand_as(mean))
        chance = ready * moves.log_prob(move) + asks.log_prob(ask).sum(-1)
        return chance, ready * moves.entropy(), asks.entropy().sum(-1)

    def act(self, seen, calm=False):
        """`calm` is for bouts that count: the arm is steady, but the moves stay unpredictable."""
        with torch.no_grad():
            logits, mean = self.plan(torch.as_tensor(seen))
            move = (Categorical(logits=logits) if calm else curious(logits)).sample()
            ask = mean if calm else Normal(mean, self.log_std.exp().expand_as(mean)).sample()
        return move.numpy(), ask.numpy()


def curious(logits):
    return Categorical(probs=(1 - CURIOUS) * logits.softmax(-1) + CURIOUS / MOVES_OUT)


def orders(ask):
    return MIDDLE + HALF * np.clip(ask, -1.0, 1.0)


def save(path, model, steps):
    torch.save({"state": model.state_dict(), "steps": int(steps)}, path)


def load(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = Tactician()
    model.load_state_dict(payload["state"])
    model.steps = payload["steps"]
    return model.eval()


def fresh_start(rng, count):
    """Where bouts begin. One third starts with somebody's back near the end of the strip."""
    distance = rng.uniform(1.6, 3.6, count)
    middle = np.where(rng.uniform(size=count) < 0.35, rng.choice([-1, 1], count) * rng.uniform(4.0, 5.0, count),
                      rng.uniform(-1.5, 1.5, count))
    room = STRIP - 0.5 * distance - 0.6
    return distance, np.clip(middle, -room, room)


class TacticsTrainer:
    def __init__(self, mover, bouts, horizon, threads, seed, partners=()):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.env, self.horizon, self.bouts = Bouts(bouts, mover, threads, seed), horizon, bouts
        self.model = Tactician()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=3e-4)
        self.lr = 3e-4
        self.pool = [copy.deepcopy(m) for m in partners]
        self.slots = [None] * 4  # places in the pool
        self.lost_to = []  # per partner in the pool: how often it wins, as a running average
        self.kind = np.zeros(bouts, dtype=int)
        self.slot = np.zeros(bouts, dtype=int)
        self.plan = new_plan(2 * bouts)
        self.steps, self.updates = 0, 0
        self.coach_share, self.drill_share, self.noise = 1.0, 0.0, NOISE[0]
        self.score = {}
        self.air = Repeater(mover, True, threads)
        self.attacks = Attacks(self.env)
        self.saved = {}  # per kind of bout: attacks that needed stopping, and those a parry stopped
        self._begin(np.arange(bouts))

    def _begin(self, bouts):
        k = len(bouts)
        kinds = self.rng.choice(len(COACHES), k, p=COACH_WEIGHTS)
        other = self.rng.uniform(size=k) >= self.coach_share
        past = (self.rng.uniform(size=k) < PAST) & (self.slots[0] is not None)
        self.kind[bouts] = np.where(other, np.where(past, KINDS.index("past"), KINDS.index("self")), kinds)
        drill = self.rng.uniform(size=k) < self.drill_share
        self.kind[bouts[drill]] = KINDS.index("drill")
        self.slot[bouts] = self.rng.integers(0, len(self.slots), k)
        distance, middle = fresh_start(self.rng, k)
        distance = np.where(drill, np.minimum(distance, 2.2), distance)
        self.env.begin(bouts, distance, middle)
        self.plan["wait"][bouts + self.bouts] = 0
        self.plan["answer"][bouts + self.bouts] = 0

    def _refresh_partners(self):
        """One opponent is recent. The others come from the whole past, mostly those that are hard to beat."""
        if self.pool:
            self.lost_to += [0.5] * (len(self.pool) - len(self.lost_to))
            weight = np.square(self.lost_to) + 0.01
            self.slots = [int(self.rng.integers(max(0, len(self.pool) - 5), len(self.pool))),
                          *self.rng.choice(len(self.pool), len(self.slots) - 1, p=weight / weight.sum()).tolist()]

    def _orders(self, seen):
        """Everybody's decision. The first of each bout always learns."""
        n = self.bouts
        move, ask = self.model.act(seen)
        used = orders(ask)
        style = np.where(self.kind == KINDS.index("drill"), COACHES.index("attacker"), self.kind)
        coached = np.concatenate([np.full(n, -1), np.where(style < len(COACHES), style, -1)])
        if (coached >= 0).any():
            their_move, their_ask = coach(self.env, coached, self.plan)
            who = coached >= 0
            move[who], used[who] = their_move[who], their_ask[who]
        for i, partner in enumerate(self.slots):
            who = n + np.nonzero((self.kind == KINDS.index("past")) & (self.slot == i))[0]
            if len(who):
                their_move, their_ask = self.pool[partner].act(seen[who])
                move[who], used[who] = their_move, orders(their_ask)
        return move, ask, used

    def _count(self, over, info):
        n = self.bouts
        for b in np.nonzero(over[:n])[0]:
            row = self.score.setdefault(KINDS[self.kind[b]], np.zeros(9))
            row += [1, info["won"][b], info["lost"][b], info["double"][b], info["fell"][b],
                    info["late"][b] | info["close"][b] | info["off"][b], self.env.parries[b], info["riposte"][b],
                    info["void"][b]]
            if KINDS[self.kind[b]] == "past" and (info["won"][b] or info["lost"][b]):
                partner = self.slots[self.slot[b]]
                self.lost_to[partner] += 0.05 * (info["lost"][b] - self.lost_to[partner])

    def update(self):
        env, model, n, T = self.env, self.model, self.env.count, self.horizon
        seen_log = np.zeros((T, n, env.observation_size + env.extra_size), dtype=np.float32)
        move_log, ask_log = np.zeros((T, n), dtype=np.int64), np.zeros((T, n, ASKS_OUT), dtype=np.float32)
        ready_log, rewards, values, ends, learns = (np.zeros((T, n), dtype=np.float32) for _ in range(5))
        parts, attacks, when = [], [], []
        for t in range(T):
            seen = env.view()
            both = np.concatenate([seen, env.hidden()], axis=1)
            ready_log[t] = env.ready()
            move, ask, used = self._orders(seen)
            still = (self.kind == KINDS.index("drill")) & (env.parries[: self.bouts] == 0) & (env.right.answer[: self.bouts] == 0)
            still = np.concatenate([still, np.zeros(self.bouts, dtype=bool)])
            ready_log[t, still] = 0.0
            with torch.no_grad():
                values[t] = model.value(torch.as_tensor(both)).numpy()
            seen_log[t], move_log[t], ask_log[t] = both, move, ask
            learns[t] = np.concatenate([np.ones(self.bouts), self.kind == KINDS.index("self")])
            given = np.where(still, 0, move)
            self.attacks.before(given, used)
            reward, over, info = env.decide(given, used)
            early = still & info["won"]
            reward[early] -= info["parts"]["touch"][early] + info["parts"]["poke"][early]
            for attack in self.attacks.after(over):
                attacks.append(attack)
                when.append((t, KINDS[self.kind[attack["bout"]]]))
            rewards[t], ends[t] = reward * PRIZE_SCALE, over
            parts.append([v[: self.bouts].mean() for v in info["parts"].values()])
            if over.any():
                self._count(over, info)
                self._begin(np.nonzero(over[: self.bouts])[0])
        air = self.air(attacks)
        for (t, kind), attack, lands, saved in zip(when, attacks, air, stopped(attacks, air)):
            defender = attack["bout"] + self.bouts * attack["defender"]
            attacker = attack["bout"] + self.bouts * (1 - attack["defender"])
            if learns[t, defender]:
                count = self.saved.setdefault(kind, [0, 0, 0])
                count[0] += int(saved and attack["parry"])
                count[1] += int(saved)
                count[2] += int(lands)
            if saved and attack["parry"]:
                rewards[t, defender] += SAVED * PRIZE_SCALE
                rewards[t, attacker] -= SAVED * PRIZE_SCALE
        with torch.no_grad():
            both = np.concatenate([env.view(), env.hidden()], axis=1)
            future = model.value(torch.as_tensor(both)).numpy()
        gain, running = np.zeros_like(rewards), np.zeros(n, dtype=np.float32)
        for t in reversed(range(T)):
            keep = 1.0 - ends[t]
            running = rewards[t] + GAMMA * future * keep - values[t] + GAMMA * LAMBDA * keep * running
            gain[t], future = running, values[t]
        use = learns.ravel() > 0
        flat = lambda a: torch.as_tensor(a.reshape(T * n, *a.shape[2:])[use])
        stats = self._learn({
            "both": flat(seen_log), "move": flat(move_log), "ask": flat(ask_log), "ready": flat(ready_log),
            "gain": flat(gain), "goal": flat(gain + values),
        })
        self.steps += int(use.sum())
        self.updates += 1
        names = info["parts"]
        stats.update(steps=self.steps, reward=float(rewards[learns > 0].mean() / PRIZE_SCALE),
                     parts=dict(zip(names, np.round(np.mean(parts, axis=0), 4).tolist())))
        return stats

    def lessons(self, rounds=5, decisions=250, passes=6, batch=2048):
        """Copy the complete coach. From the second round on the pupil fences and the coach corrects it."""
        env, n = self.env, self.bouts
        fencer = COACHES.index("fencer")
        optimizer = torch.optim.Adam(self.model.actor.parameters(), lr=1e-3)
        seen_all, move_all, ask_all, ready_all = [], [], [], []
        for turn in range(rounds):
            plan, memory = new_plan(env.count), new_plan(env.count)
            for _ in range(decisions):
                seen, ready = env.view(), env.ready()
                best_move, best_ask = coach(env, np.full(env.count, fencer), memory)
                move, used = best_move.copy(), best_ask.copy()
                pupil = np.arange(env.count) % n < (0 if turn == 0 else n // 2)
                if pupil.any():
                    own_move, own_ask = self.model.act(seen, calm=True)
                    move[pupil], used[pupil] = own_move[pupil], orders(own_ask)[pupil]
                partner = np.concatenate([np.full(n, -1), np.where(np.arange(n) % 2, self.kind, -1)])
                partner[partner >= len(COACHES)] = -1
                other_move, other_ask = coach(env, partner, plan)
                who = partner >= 0
                move[who], used[who] = other_move[who], other_ask[who]
                seen_all.append(seen)
                move_all.append(best_move)
                ask_all.append(((best_ask - MIDDLE) / HALF).astype(np.float32))
                ready_all.append(ready.astype(np.float32))
                over = env.decide(move, used)[1]
                if over.any():
                    ended = np.nonzero(over[:n])[0]
                    self._begin(ended)
                    both = np.concatenate([ended, ended + n])
                    memory["answer"][both] = plan["answer"][both] = 0
            seen, move, ask, ready = (torch.as_tensor(np.concatenate(a)) for a in (seen_all, move_all, ask_all, ready_all))
            for _ in range(passes):
                order = torch.randperm(len(seen))
                for start in range(0, len(seen), batch):
                    i = order[start : start + batch]
                    logits, mean = self.model.plan(seen[i])
                    wrong = nn.functional.cross_entropy(logits, move[i], reduction="none")
                    loss = (ready[i] * wrong).sum() / ready[i].sum() + 5.0 * (mean - ask[i]).pow(2).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            same = float(((logits.argmax(-1) == move[i]).float() * ready[i]).sum() / ready[i].sum())
            print(f"lesson {turn + 1}: same move as the coach {same:.0%}, "
                  f"arm off by {float((mean - ask[i]).detach().abs().mean()):.2f}", flush=True)
        with torch.no_grad():
            self.model.log_std.fill_(float(np.log(NOISE[0])))
        self.plan = new_plan(env.count)
        self._begin(np.arange(n))

    def _learn(self, data, epochs=4, clip=0.2, target=0.012):
        model, k = self.model, len(data["gain"])
        batch = max(2048, k // 4)
        seen = data["both"][:, : model.seen]
        with torch.no_grad():
            before = model.log_prob(seen, data["move"], data["ask"], data["ready"])[0]
        gain = (data["gain"] - data["gain"].mean()) / (data["gain"].std() + 1e-8)
        kls = []
        for _ in range(epochs):
            order = torch.randperm(k)
            for start in range(0, k, batch):
                i = order[start : start + batch]
                now, moves, asks = model.log_prob(seen[i], data["move"][i], data["ask"][i], data["ready"][i])
                change = now - before[i]
                ratio = change.exp()
                kl = float((ratio - 1 - change).mean().detach())
                kls.append(kl)
                if kl > 2 * target:
                    self.lr = max(2e-5, self.lr / 1.3)
                elif kl < target / 2:
                    self.lr = min(6e-4, self.lr * 1.1)
                self.optimizer.param_groups[0]["lr"] = self.lr
                policy = -torch.min(ratio * gain[i], ratio.clamp(1 - clip, 1 + clip) * gain[i]).mean()
                value = (data["goal"][i] - model.value(data["both"][i])).pow(2).mean()
                loss = policy + value - 0.01 * moves.mean() - 0.001 * asks.mean()
                if self.updates * self.horizon < WATCH:
                    loss = value
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                self.optimizer.step()
                with torch.no_grad():
                    model.log_std.clamp_(np.log(0.08), np.log(self.noise))
        fit = 1.0 - float(data["gain"].var() / (data["goal"].var() + 1e-8))
        return {"kl": float(np.mean(kls)), "fit": fit, "lr": self.lr, "noise": float(model.log_std.exp().mean().detach())}



def report(score):
    lines = []
    for kind in KINDS:
        if kind in score:
            k, won, lost, double, fell, nothing, parries, riposte, void = score[kind]
            lines.append(f"{kind} {k:.0f}: won {won / k:.0%} lost {lost / k:.0%} double {double / k:.0%} "
                         f"fell {fell / k:.0%} none {nothing / k:.0%} parry {parries / k:.2f} riposte {riposte / k:.2f}"
                         + (f" void {void:.0f}" if void else ""))
    return " | ".join(lines)


def train(trainer, out, total, coach_only=0.10, resume=False, workers=4):
    torch.set_num_threads(workers)
    (out / "pool").mkdir(parents=True, exist_ok=True)
    state, history, spent = out / "state.pt", [], 0.0
    if resume:
        saved = torch.load(state, map_location="cpu", weights_only=True)
        trainer.model.load_state_dict(saved["model"])
        trainer.optimizer.load_state_dict(saved["optimizer"])
        trainer.steps, trainer.lr, spent, history = saved["steps"], saved["lr"], saved["spent"], saved["history"]
        trainer.pool += [load(p) for p in sorted((out / "pool").glob("*.pt"))]
    else:
        save(out / "untrained.pt", trainer.model, 0)
        if (out / "lessons.pt").exists():
            trainer.model.load_state_dict(load(out / "lessons.pt").state_dict())
        else:
            trainer.lessons()
            save(out / "lessons.pt", trainer.model, 0)
    trainer.pool.insert(0, load(out / "lessons.pt"))
    next_note, next_copy = trainer.steps, trainer.steps + total / 40
    while trainer.steps < total:
        done = trainer.steps / total
        # From coaches only to one quarter coaches.
        trainer.coach_share = float(np.clip(1.0 - 0.75 * (done - coach_only) / 0.12, 0.25, 1.0))
        trainer.drill_share = float(np.interp(done, [coach_only, coach_only + 0.12], DRILL))
        trainer.noise = NOISE[0] * (NOISE[1] / NOISE[0]) ** min(1.0, done / 0.7)
        if trainer.updates % max(1, PARTNERS // trainer.horizon) == 0:
            trainer._refresh_partners()
        began = time.time()
        stats = trainer.update()
        spent += min(time.time() - began, 120.0)  # a longer update means that the laptop slept
        if trainer.steps >= next_copy:
            next_copy += total / 40
            save(out / "pool" / f"{trainer.steps:09d}.pt", trainer.model, trainer.steps)
            if done >= coach_only:
                trainer.pool.append(copy.deepcopy(trainer.model).eval())
                trainer.pool[-1].steps = trainer.steps
        if trainer.steps >= next_note or trainer.steps >= total:
            next_note += min(200_000, total / 10)
            minutes = spent / 60
            history.append({**stats, "minutes": minutes, "parries_that_saved": trainer.saved, "score": {k: v.tolist() for k, v in trainer.score.items()}})
            print(f"{minutes:6.1f} min {trainer.steps / 1e6:5.2f}M | reward {stats['reward']:+.3f} fit {stats['fit']:.2f} "
                  f"noise {stats['noise']:.2f} lr {stats['lr']:.0e} kl {stats['kl']:.3f} | saved "
                  f"{', '.join(f'{k} {a}/{b}/{c}' for k, (a, b, c) in trainer.saved.items())} | {report(trainer.score)}", flush=True)
            hard = np.argsort(trainer.lost_to)[::-1][:4]
            print("          hardest: " + ", ".join(f"{getattr(trainer.pool[i], 'steps', 0) / 1e6:.2f}M {trainer.lost_to[i]:.0%}" for i in hard), flush=True)
            trainer.score, trainer.saved = {}, {}
            torch.save({"model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                        "steps": trainer.steps, "lr": trainer.lr, "spent": minutes * 60, "history": history},
                       state.with_suffix(".tmp"))
            state.with_suffix(".tmp").replace(state)
            (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    save(out / "final.pt", trainer.model, trainer.steps)
    print(f"saved in {out}")


def main():
    parser = argparse.ArgumentParser(description="Teach a fencer tactics, on the CPU")
    parser.add_argument("--million-steps", type=float, default=MILLION)
    parser.add_argument("--bouts", type=int, default=96)
    # About 300 bouts end in one update. With 80, luck decided which way the policy moved, and it went in circles.
    parser.add_argument("--horizon", type=int, default=192)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--moves", type=Path, default=FOLDER / "moves" / "final.pt")
    parser.add_argument("--out", type=Path, default=FOLDER / "tactics")
    args = parser.parse_args()
    trainer = TacticsTrainer(policy_fn(load_policy(args.moves)), args.bouts, args.horizon, args.threads, args.seed)
    train(trainer, args.out, args.million_steps * 1e6, resume=args.resume, workers=min(4, args.threads))


if __name__ == "__main__":
    main()
