"""A bout has to obey physics and the rules: bending blades, solid steel, real touches, equal chances."""

import copy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from skills.fencing.arm import JOINTS, Weight
from skills.fencing.model import BLADE, bout_model, bout_xml
from skills.fencing.moves import ON_GUARD, Movers, MoveTraining
from skills.fencing.motion import MOVES, footwork
from skills.fencing.steel import passed_through
from skills.fencing.world import TOUCH_FORCE, World, half_turn, matrix


def rig(build):
    """A small world with only the épées of the real model, held by whatever `build` adds."""
    epees = {b.get("name")[0]: b for b in ET.fromstring(bout_xml()).iter("body") if b.get("name").endswith("_epee")}
    root = ET.fromstring('<mujoco><option timestep="0.001"/><worldbody/></mujoco>')
    build(root.find("worldbody"), {side: copy.deepcopy(e) for side, e in epees.items()})
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def test_the_blade_bends_as_the_rules_demand():
    """Held 70 cm from the point, with 200 g hanging 3 cm from it, it has to give 4.5 to 7 cm."""

    def build(world, epees):
        epees["a"].set("pos", "0 0 0")
        world.append(epees["a"])

    model = rig(build)
    assert BLADE - 0.70 < 0.16  # so the clamp sits on the stiff first piece
    last = model.body("a_blade3").id

    def height(weight):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for _ in range(4000):
            spot = data.xpos[last] + data.xmat[last].reshape(3, 3) @ [0.17, 0, 0]
            data.qfrc_applied[:] = 0
            mujoco.mj_applyFT(model, data, np.array([0, 0, -9.81 * weight]), np.zeros(3), spot, last,
                              data.qfrc_applied)
            data.qvel[:] *= 0.98
            mujoco.mj_step(model, data)
        return data.site("a_point").xpos[2]

    assert 0.045 < height(0.0) - height(0.2) < 0.07


def sweep(speed, overlap):
    """One hand is fixed. The other, with the weight of an arm, sweeps its blade across."""

    def build(world, epees):
        for side, turn in (("a", (np.cos(-0.05), 0, np.sin(-0.05), 0)), ("b", (0, np.sin(0.05), 0, np.cos(0.05)))):
            x = 2 * BLADE - overlap if side == "b" else 0.0
            hand = ET.SubElement(world, "body", pos=f"{x} 0 0", quat=" ".join(map(str, turn)))
            ET.SubElement(hand, "inertial", pos="0 0 0", mass="1.5", diaginertia="0.01 0.01 0.01")
            if side == "a":
                ET.SubElement(hand, "joint", name="sweep", type="slide", axis="0 1 0")
            epees[side].set("pos", "0 0 0")
            hand.append(epees[side])

    model = rig(build)
    data = mujoco.MjData(model)
    data.joint("sweep").qpos[0], data.joint("sweep").qvel[0] = -0.08, speed
    mujoco.mj_forward(model, data)

    def chain(side):
        return np.array([data.body(f"{side}_blade{i}").xpos for i in range(4)] + [data.site(f"{side}_point").xpos])

    before, met = [chain(s) for s in "ab"], False
    for _ in range(200):
        mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        after = [chain(s) for s in "ab"]
        met |= data.ncon > 0
        if passed_through(before, after):
            return "through"
        before = after
    return "stopped" if met else "missed"


@pytest.mark.parametrize("speed", [1, 3, 6, 10])
def test_steel_stops_steel(speed):
    assert {sweep(speed, overlap) for overlap in (0.2, 0.4, 0.7, 1.0)} == {"stopped"}


def test_the_alarm_sees_a_jump_but_not_a_slip_off_the_end():
    along = np.linspace(0, 0.76, 5)
    a = np.stack([along, np.zeros(5), 0.1 * along], axis=1)
    b = np.stack([1.2 - along, np.zeros(5), 0.1 * along], axis=1)
    left, right = b + [0, 0.01, 0], b - [0, 0.01, 0]
    assert passed_through((a, left), (a, right))
    assert not passed_through((a, left), (a, left - [0, 0.005, 0]))
    away = np.array([0.6, 0, 0])
    assert not passed_through((a, left + away), (a, right + away))


def test_a_touch_needs_the_point_and_750_grams():
    world = World(1)
    n = world.model.nsensordata
    world.reading = np.zeros((1, 20, n))
    hit, aim = world.sensor["a_hit"], world.sensor["a_aim"]

    def press(newton, direction, steps):
        world.reading[:] = 0
        world.reading[0, :, aim] = [1.0, 0, 0]
        world.reading[0, 5 : 5 + steps, hit] = [newton, 0, 0, -0.001, *direction, 0, 0, 1]
        return world.touches()[0]

    straight, sideways = (-1, 0, 0), (0, 1, 0)
    assert press(TOUCH_FORCE + 0.1, straight, 4) >= 5
    assert press(TOUCH_FORCE - 0.1, straight, 4) == -1  # too soft
    assert press(TOUCH_FORCE + 0.1, straight, 1) == -1  # too short
    assert press(60.0, sideways, 10) == -1  # a slap with the side


def test_blades_guards_and_bodies_know_each_other():
    model = World(1).model
    meet = lambda g, h: bool(
        model.geom(g).contype[0] & model.geom(h).conaffinity[0] | model.geom(h).contype[0] & model.geom(g).conaffinity[0]
    )
    for part in ("torso", "head", "waist", "right_forearm", "left_thigh", "right_foot", "right_hand"):
        assert meet("a_point", f"b_{part}") and meet("a_blade3", f"b_{part}") and meet("b_point", f"a_{part}")
    assert not meet("a_point", "b_guard")  # so a hit on the guard is never a touch
    assert meet("a_blade3", "b_guard") and meet("a_blade2", "b_blade1") and meet("a_torso", "b_torso")
    assert meet("a_blade3", "floor") and meet("a_point", "floor")


def test_both_sides_see_the_same_bout():
    """The same movements on both sides have to look the same to both fencers."""
    env = MoveTraining(1)
    env.reset([3])
    q = env.world.pose[0].copy()
    env.world.put([0], np.tile(q, (1, 2, 1)), np.zeros((1, 2, 41)))
    assert np.allclose(matrix(env.world.pose[0, 3:7]), matrix(env.world.pose[1, 3:7]), atol=1e-9)
    for name in ("chain4", "trunk", "left_foot"):
        assert np.allclose(*env.world.place(name), atol=1e-9)
    assert np.allclose(matrix(half_turn(half_turn(q[3:7]))), matrix(q[3:7]))


def test_limits_hold_when_two_fencers_go_wild():
    env = MoveTraining(4)
    env.reset(range(4))
    world, rng = env.world, np.random.default_rng(0)
    for _ in range(60):
        env.step(rng.uniform(-4, 4, (8, 29)))
        assert np.isfinite(world.state).all()
        assert np.all(world.pose[:, 7:36] <= world.high + 0.2)
        assert np.all(world.pose[:, 7:36] >= world.low - 0.2)
        assert np.all(np.abs(world.motion[:, 6:35]) <= 1.8 * world.top_speed)
        assert np.all(np.abs(world.motor_torque(env.targets)) <= world.torque)
        if world.jumps().any():  # steel may only fail at speeds that no sane order can reach
            tips = [np.linalg.norm(np.diff(c, axis=1), axis=-1).max(axis=(1, 2)) for c in world.chains()]
            assert np.all((tips[0] + tips[1])[world.jumps()] / 0.001 > 12.0)


def test_the_arm_knows_its_own_weight():
    """The computed holding torque has to be the one MuJoCo finds, in any position."""
    model = bout_model()
    data, weight, rng = mujoco.MjData(model), Weight(model), np.random.default_rng(0)
    for _ in range(5):
        data.qpos[:] = 0.0
        data.qpos[45] = 1.0
        turn = rng.normal(size=4)
        data.qpos[3:7] = turn / np.linalg.norm(turn)
        arm = rng.uniform(*model.jnt_range[1 + JOINTS].T)
        data.qpos[7 + JOINTS] = arm
        mujoco.mj_forward(model, data)
        trunk = data.body("a_torso_link").xmat.reshape(1, 3, 3)
        assert np.allclose(weight(arm[None], trunk)[0] * weight.stiffness, data.qfrc_bias[6 + JOINTS], atol=1e-6)


def test_the_feet_never_cross():
    for move in MOVES:
        feet = footwork()[move]["feet"]
        assert np.all(feet[:, 1, 0] - feet[:, 0, 0] > 0.10)  # the right foot stays in front
        assert np.all(feet[:, :, 2] > 0.03)


def test_the_footwork_is_possible_for_a_body():
    """At every moment, feet on the floor have to be able to carry the motion."""
    for move in MOVES:
        clip = footwork()[move]
        assert clip["off_balance"] < 0.01  # m that the support would leave the soles
        assert clip["unheld"].mean() < 25.0  # N out of a weight of 330 N


@pytest.mark.parametrize("move", range(4))
def test_the_footwork_works_before_any_learning(move):
    """Only the planned torques, no policy. If this falls over, training starts from a bad plan."""
    env = Movers(1)
    zero = np.zeros((1, 2), dtype=int)
    env.place(np.arange(1), np.full(1, 4.5), np.zeros(1), zero, zero, np.tile(ON_GUARD, (1, 2, 1)), np.zeros((1, 2, 35)))
    env.command(np.arange(2), np.full(2, move))
    start, reach = env.feet[0, 1, 0], 0.0
    for _ in range(60):
        env.step(np.zeros((2, 29)))
        assert not env.fallen().any()
        reach = max(reach, abs(env.feet[0, 1, 0] - start))
    assert reach > (0.0, 0.08, 0.08, 0.25)[move]
