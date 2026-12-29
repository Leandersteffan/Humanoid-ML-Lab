"""The throw has to obey physics: motors, joints, collisions, the grip, and the flight."""

import json
import shutil
import subprocess

import mujoco
import numpy as np
import pytest

from skills.catalog import ROOT
from skills.javelin import flight
from skills.javelin.env import LINE, MAX_STEPS, PAY_STEP, RELEASE_STEP, SWING_STEP, ThrowBatch
from skills.javelin.reward import release_reward
from skills.locomotion.ppo import load_policy, policy_fn


def test_motors_and_body_hold_their_limits_under_wild_commands():
    world = ThrowBatch(4, stop_on_fall=False)
    world.reset(range(4))
    rng = np.random.default_rng(0)
    deepest = 0.0
    for _ in range(80):
        world.step(rng.uniform(-4, 4, (4, 29)))
        assert np.all(np.abs(world.force) <= world.torque + 1e-6)
        assert np.all(world.qpos[:, 7:36] <= world.high + 0.2)
        assert np.all(world.qpos[:, 7:36] >= world.low - 0.2)
        # A joint can be carried past its motor's top speed only by the rest of the body.
        assert np.all(np.abs(world.qvel[:, 6:35]) <= 1.8 * world.top_speed)
        for data in world.datas:
            own = (data.contact.geom != world.floor).all(axis=1)
            deepest = min(deepest, data.contact.dist[own].min(initial=0.0))
    assert deepest > -0.03


def test_a_motor_has_no_force_left_at_its_top_speed():
    world = ThrowBatch(1)
    data = world.datas[0]
    data.qpos[:] = world.sketch.qpos[0]
    data.qvel[6:35] = world.top_speed
    mujoco.mj_forward(world.model, data)
    assert np.allclose(-data.qfrc_damper[6:35], world.torque, rtol=1e-6)


def test_the_arm_stops_where_a_human_arm_would():
    world = ThrowBatch(1)
    names = [world.model.joint(j).name for j in range(1, 30)]
    for side in ("left", "right"):
        assert world.high[names.index(f"{side}_elbow_joint")] < np.pi / 2


def test_the_hand_holds_the_javelin_until_the_release():
    world = ThrowBatch(1, start_noise=0.0, stop_on_fall=False)
    world.reset([0])
    for step in range(RELEASE_STEP + 5):
        world.step(np.zeros((1, 29)))
        gap = np.linalg.norm(world.datas[0].body("grip").xpos - world.qpos[0, 38:41])
        if step < RELEASE_STEP:
            assert gap < 0.002
    assert not world.held[0]
    assert gap > 0.01


def test_flight_without_air_is_a_parabola(monkeypatch):
    monkeypatch.setattr(flight, "AIR_DENSITY", 0.0)
    landing = flight.predict_landing([0, 0, 1.5, 1, 0, 0, 0], [6, 0, 3, 0, 0, 0])
    time = (3 + np.sqrt(9 + 2 * 9.81 * 1.5)) / 9.81
    assert abs(landing["mark"][0] - flight.TIP - 6 * time) < 0.25 or \
        abs(landing["mark"][0] + flight.TAIL - 6 * time) < 0.25


def test_air_takes_energy_and_turns_the_tip_down():
    tilt = np.radians(35) / 2
    quat = np.array([[np.cos(tilt), 0, -np.sin(tilt), 0]])
    velocity = np.array([[8.0, 0.0, -5.0]])
    force, torque = flight.air_force(quat, velocity, np.zeros((1, 3)))
    assert np.sum(force * velocity) < 0
    assert torque[0, 1] > 0  # about the y axis, this lowers the tip
    spin = np.array([[0.0, 3.0, 0.0]])
    _, braking = flight.air_force(quat, np.zeros((1, 3)), spin)
    assert braking[0, 1] < 0


def test_the_paid_distance_is_the_simulated_one():
    """The reward looks ahead in time. The javelin then has to land where it said."""
    world = ThrowBatch(1, start_noise=0.0, stop_on_fall=False)
    world.reset([0])
    data = world.datas[0]
    for _ in range(RELEASE_STEP + 1):
        world.step(np.zeros((1, 29)))
    tilt = np.radians(35) / 2
    data.qpos[38:45] = 0.6, 0.0, 1.8, np.cos(tilt), 0.0, -np.sin(tilt), 0.0
    data.qvel[37:43] = 8.0, 0.4, 4.0, 0.0, 1.5, 0.0
    world.landed[0] = world.stuck[0] = False
    world._gather(0)
    expected = flight.predict_landing(world.qpos[0, 38:45], world.qvel[0, 37:43])
    while not world.landed[0]:
        world.step(np.zeros((1, 29)))
    assert np.allclose(world.mark[0], expected["mark"], atol=0.02)
    assert world.tip_first[0] == expected["tip_first"]


def test_leaning_far_over_makes_a_throw_worth_less():
    world = ThrowBatch(1, start_noise=0.0, stop_on_fall=False)
    world.reset([0])
    for _ in range(PAY_STEP):
        world.step(np.zeros((1, 29)))
        largest = max(np.arccos(world.upright[0]), 0.0)
        assert world.lean[0] == 0.0 if world.steps[0] < SWING_STEP else world.lean[0] >= largest
    upright, limit, tilted, flat = (release_reward(30.0, 1.0, 0.0, np.radians(a)) for a in (20, 40, 50, 70))
    assert upright == limit > tilted > flat == release_reward(0.0, 1.0, 0.0, 0.0)


def test_the_sketch_alone_does_not_throw():
    world = ThrowBatch(4, stop_on_fall=False)
    world.reset(range(4))
    fell = np.zeros(4, dtype=bool)
    for _ in range(MAX_STEPS):
        _, _, _, info = world.step(np.zeros((4, 29)))
        fell |= info["fell"]
    assert fell.all()
    assert (world.mark[:, 0] < LINE).all()


FINAL = ROOT / "artifacts" / "javelin" / "final.pt"


def test_the_speed_of_the_javelin_comes_from_the_motors(monkeypatch):
    """Follow every physics step of a throw: the energy gained is never more than the motors put in."""
    world = ThrowBatch(1, start_noise=0.0)
    world.model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    policy = policy_fn(load_policy(FINAL))
    advance = mujoco.mj_step
    work = 0.0

    def counted(simulation, data, steps):
        nonlocal work
        for _ in range(steps):
            before = data.qvel[6:35].copy()
            advance(simulation, data)
            work += 0.002 * np.dot(data.actuator_force, (before + data.qvel[6:35]) / 2)

    monkeypatch.setattr("skills.javelin.env.mujoco.mj_step", counted)
    obs = world.reset([0])
    energies, works = [], []
    for _ in range(RELEASE_STEP + 1):
        obs, _, _, _ = world.step(policy(obs))
        mujoco.mj_energyPos(world.model, world.datas[0])
        mujoco.mj_energyVel(world.model, world.datas[0])
        energies.append(world.datas[0].energy.sum())
        works.append(work)
    lowest = int(np.argmin(energies))
    gained = energies[-1] - energies[lowest]
    paid = works[-1] - works[lowest]
    javelin = 0.5 * 0.4 * np.sum(world.qvel[0, 37:40] ** 2)
    assert 0 < gained <= paid * 1.05
    assert javelin < 0.5 * paid


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_javascript_throws_like_python():
    result = subprocess.run(
        ["node", "tests/throw_check.mjs", "final"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    web = json.loads(result.stdout)
    policy = policy_fn(load_policy(FINAL))
    world = ThrowBatch(1, start_noise=0.0, stop_on_fall=False)
    obs, poses, actions = world.reset([0]), [], []
    for _ in range(MAX_STEPS):
        action = policy(obs)
        obs, _, _, _ = world.step(action)
        actions.append(action[0])
        poses.append(world.qpos[0].copy())
    assert np.allclose(web["actions"][0], actions[0], atol=1e-4)
    # Rounding differs slightly, and contact makes small differences grow.
    assert np.allclose(np.array(web["poses"])[:PAY_STEP], poses[:PAY_STEP], atol=0.01)
    assert abs(web["landed"]["x"] - world.mark[0, 0]) < 0.1
    assert web["landed"]["tipFirst"] == bool(world.tip_first[0])
    assert web["fallen"] is False
