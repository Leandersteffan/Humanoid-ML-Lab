"""The referee of a bout, what a fencer can see, and what counts as a parry."""

import numpy as np
import torch

from skills.fencing.moves import LUNGE, ON_GUARD
from skills.fencing.replay import Attacks, make_blade_of_air, repeat, stopped
from skills.fencing.tactics import (
    COACHES, CONTROLS, DELAY, PRIZES, RIPOSTE_STEPS, SEEN_NOISE, Bouts, ParryJudge, RightOfWay, coach, danger, line_miss, new_plan,
)
from skills.fencing.train_tactics import FOLDER, KINDS, TacticsTrainer, Tactician, load, save
from skills.locomotion.ppo import load_policy, policy_fn


def still(obs):
    return np.zeros((len(obs), 29))


def bouts(count=1, distance=2.6):
    env = Bouts(count, still)
    env.begin(np.arange(count), np.full(count, distance), np.zeros(count))
    return env


def test_the_line_of_a_blade_and_the_danger_of_it():
    low, high = np.array([[1.0, 0.0, 0.7]]), np.array([[1.0, 0.0, 1.2]])
    ahead, tip = np.array([[1.0, 0.0, 0.0]]), np.array([[0.5, 0.0, 1.0]])
    assert np.isclose(line_miss(tip, ahead, low, high)[0], 0.0, atol=1e-6)
    assert np.isclose(line_miss(tip + [0, 0.3, 0], ahead, low, high)[0], 0.3, atol=1e-6)
    away = line_miss(tip, -ahead, low, high)[0]
    assert np.isclose(away, 0.5, atol=1e-6)  # pointing away, the point itself is closest
    near = danger(tip + [0.3, 0, 0], ahead, low, high)[0]
    assert near > danger(tip, ahead, low, high)[0] > danger(tip + [0, 0.3, 0], ahead, low, high)[0]


def play(judge, frames):
    """frames: (lunging, miss of the line in m, miss of the flight in m, blades touch, hit)"""
    return sum(bool(judge.look(*(np.array([v]) for v in frame))[0]) for frame in frames)


def test_only_real_parries_count():
    on, off = (True, 0.05, 0.05, False, False), (True, 0.40, 0.40, False, False)
    meet, meet_off = (True, 0.05, 0.05, True, False), (True, 0.40, 0.40, True, False)
    hit = (True, 0.05, 0.05, False, True)
    after = [off] * 20
    assert play(ParryJudge(1), [on, meet, meet_off, *after]) == 1
    assert play(ParryJudge(1), [on, on, off, *after]) == 0  # the attacker missed alone
    assert play(ParryJudge(1), [off, meet_off, off, *after]) == 0  # it would have missed anyway
    assert play(ParryJudge(1), [on, meet, *[on] * 20]) == 0  # the blade stayed on target
    assert play(ParryJudge(1), [on, meet, meet_off, off, hit, *after]) == 0  # touched all the same
    short = [(True, 0.05, 0.50, *frame[3:]) for frame in [on, meet, meet, *after]]
    assert play(ParryJudge(1), short) == 0  # it would not have arrived
    lazy = [(False, *frame[1:]) for frame in [on, meet, meet_off, *after]]
    assert play(ParryJudge(1), lazy) == 0  # nobody attacked
    assert play(ParryJudge(1), [on, meet, *[off] * 16, on, meet, *[off] * 16]) == 1  # once per lunge


def decide(env, first, right=(False, False), fell=(False, False)):
    """One decision in which the touches land at the given ms, or not at all."""
    env.first[:], env.had_right[:] = first, right
    env.clock[:] = 40
    n = env.count
    return env._judge(np.array(fell), *(np.zeros(k, dtype=bool) for k in (env.world.bouts, n, n)))


def test_the_right_of_way_decides_when_both_hit():
    env = bouts()
    env.chance[:] = env._chances()[0]
    reward, over, info = decide(env, [300, np.inf], right=(False, True))
    assert over.all() and info["won"].tolist() == [True, False] and info["lost"].tolist() == [False, True]
    assert np.isclose(info["parts"]["touch"][0], PRIZES["touch"])
    _, over, info = decide(env, [300, 450], right=(False, True))  # a counterattack loses, even if it lands first
    assert over.all() and info["won"].tolist() == [False, True] and not info["double"].any()
    _, over, info = decide(env, [300, 310])
    assert over.all() and info["double"].all() and not info["won"].any()
    _, over, _ = decide(env, [600, np.inf])  # the other one may still hit
    assert not over.any()
    _, over, info = decide(env, [600, np.inf], fell=(True, False))  # but nobody waits for a robot that fell
    assert over.all() and info["won"].tolist() == [True, False] and info["fell"].tolist() == [True, False]


def test_walking_into_a_touch_earns_little():
    env = bouts()
    env.chance[:] = env._chances()[0]
    _, _, info = decide(env, [300, np.inf])
    assert info["won"][0] and info["parts"]["poke"].tolist() == [PRIZES["poke"], 0.0]
    env.fought[0] = True
    _, _, info = decide(env, [300, np.inf])
    assert info["won"][0] and not info["parts"]["poke"].any()
    env = bouts()
    for _ in range(20):
        env.decide(np.zeros(2, dtype=int), np.tile(ON_GUARD, (2, 1)))
    assert not env.fought.any()
    env.decide(np.array([LUNGE, 0]), np.tile(ON_GUARD, (2, 1)))
    assert env.fought.all()  # whoever is attacked may hit back


def test_who_has_the_right_of_way():
    swap = lambda v: v[::-1]
    look = lambda right, going, age, taken=(0, 0): right.look(
        np.array(going, bool), np.array(age), np.array(taken, bool), swap).tolist()
    right = RightOfWay(2)
    assert look(right, [0, 0], [0, 0]) == [False, False]
    assert look(right, [1, 0], [0, 0]) == [True, False]
    assert look(right, [1, 1], [4, 0]) == [True, False]  # a counterattack does not change it
    assert look(right, [0, 1], [0, 30]) == [False, True]  # until the first attack is over
    assert look(right, [1, 1], [3, 3]) == [False, False]  # both at the same moment
    right = RightOfWay(2)
    look(right, [1, 0], [10, 0])
    assert look(right, [1, 0], [11, 0], [0, 1]) == [False, True]  # parried
    assert look(right, [1, 1], [12, 0], [0, 1]) == [False, True]
    for age in range(1, RIPOSTE_STEPS):
        assert look(right, [0, 0], [0, 0]) == [False, age < RIPOSTE_STEPS - 1]
    right = RightOfWay(2)
    look(right, [1, 0], [10, 0], [0, 1])
    assert look(right, [0, 1], [0, 5], [1, 0]) == [True, False]  # the riposte is parried as well


def test_a_bout_is_worth_the_same_for_both():
    """Except for falls, wasted time and the like, one fencer's gain is the other's loss."""
    env = bouts(4, 1.6)
    plan, style = new_plan(8), np.repeat([2, 3], 4)
    for _ in range(25):
        _, over, info = env.decide(*coach(env, style, plan))
        for name in ("touch", "parry", "danger"):
            value = info["parts"][name]
            assert np.allclose(value[:4], -value[4:], atol=1e-9)
        if over.any():
            env.begin(np.nonzero(over[:4])[0], np.full(over[:4].sum(), 1.6), np.zeros(over[:4].sum()))


def test_the_opponent_is_seen_late():
    env = bouts()
    before = env.view()[0, env.own_size :]
    ask = np.tile(ON_GUARD, (2, 1))
    move = np.array([0, LUNGE])
    ask[1, 0] = 0.70
    late = SEEN_NOISE / 0.5 * 6
    for step in range(1, 9):
        env.decide(move, ask)
        change = np.abs(env.view()[0, env.own_size : env.own_size + env.picture] - before[: env.picture]).max()
        if step * CONTROLS <= DELAY:
            assert change < late + 0.03  # nothing to see yet
    assert change > 0.3  # and now the attack is visible


def test_training_against_itself_and_older_versions(tmp_path):
    trainer = TacticsTrainer(still, bouts=8, horizon=6, threads=2, seed=3, partners=[Tactician()])
    trainer.coach_share = 0.25
    trainer._refresh_partners()
    trainer._begin(np.arange(8))
    trainer.kind[:] = [KINDS.index(k) for k in ("asleep", "attacker", "self", "self", "self", "past", "past", "past")]
    before = [p.clone() for p in trainer.model.parameters()]
    stats = trainer.update()
    # In a bout against itself both sides learn, otherwise only one does.
    assert trainer.steps == 6 * (8 + 3)
    assert np.isfinite(stats["reward"]) and 0 <= stats["kl"] < 0.1
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
    save(tmp_path / "x.pt", trainer.model, 66)
    again = load(tmp_path / "x.pt")
    assert again.steps == 66
    assert all(torch.equal(a, b) for a, b in zip(again.parameters(), trainer.model.parameters()))


def test_a_blade_of_air_is_really_gone():
    """The check that repeats attacks without the parrying blade changes nothing else."""
    env = bouts(1, 1.7)
    model = env.world.model
    before = model.geom_contype.copy()
    make_blade_of_air(model, "b")
    changed = {model.geom(g).name for g in np.nonzero(before != model.geom_contype)[0]}
    assert changed == {"b_guard", "b_point", *(f"b_blade{i}" for i in range(4))}
    for g in range(model.ngeom):
        if model.geom(g).name.startswith("a_blade"):
            for name in changed:
                other = model.geom(name)
                assert not model.geom_conaffinity[g] & other.contype[0]
                assert not model.geom_contype[g] & other.conaffinity[0]


def test_every_attack_is_written_down_and_can_be_repeated():
    """With steel the repeat ends like the bout did. Without the blade some attacks land that it had stopped."""
    mover = policy_fn(load_policy(FOLDER / "moves" / "final.pt"))
    env = Bouts(16, mover, threads=4, seed=5)
    env.begin(np.arange(16), np.full(16, 1.7), np.zeros(16))
    plan, log, attacks = new_plan(32), Attacks(env), []
    style, going = np.repeat([COACHES.index("fencer"), COACHES.index("attacker")], 16), np.ones(16, dtype=bool)
    for _ in range(60):
        move, ask = coach(env, style, plan)
        log.before(move, ask)
        over = env.decide(move, ask)[1]
        attacks += [a for a in log.after(over) if going[a["bout"]]]
        going &= ~over[:16]
    assert len(attacks) > 10
    steel, air = repeat(mover, attacks, False, 4), repeat(mover, attacks, True, 4)
    hit = np.array([a["hit"] for a in attacks])
    assert np.mean(steel == hit) > 0.9
    saved = stopped(attacks, air)
    assert saved.any() and not (saved & hit).any()
    apart = np.array([not a["steel"] for a in attacks])
    assert (air == steel)[apart].all()  # where the blades never met, a blade of air changes nothing
