"""The website runs its own copy of the physics and the network. It has to match."""

import json
import shutil
import subprocess

import mujoco
import numpy as np
import pytest

from robots.g1.body import G1Body, load_model
from robots.g1.web_model import web_xml
from skills.catalog import ROOT, SKILLS
from skills.locomotion.env import WalkBatch
from skills.locomotion.ppo import load_policy, policy_fn

STEPS = 300


def python_run(skill, body, push):
    policy = policy_fn(load_policy(skill.folder / "final.pt"))
    env = WalkBatch(1, start_noise=0.0, speed=skill.speed, stepping=skill.stepping, body=body)
    env.reset([0])
    body.reset()
    env.datas[0].qpos[:] = body.stand_qpos
    env.datas[0].qvel[:] = 0.0
    mujoco.mj_forward(body.model, env.datas[0])
    env.phase_start[:] = 0.0
    env._gather(0)
    obs, poses, actions = env.observation(), [], []
    for step in range(STEPS):
        if step == 100:
            env.datas[0].qvel[1] += push
            env._gather(0)
            obs = env.observation()
        action = policy(obs)
        obs, _, _, _ = env.step(action)
        actions.append(action[0])
        poses.append(env.qpos[0].copy())
    return np.array(poses), np.array(actions)


def test_browser_model_moves_exactly_like_the_training_model():
    """The capsules for a fallen robot must not act while it is on its feet."""
    skill = SKILLS["walk"]
    browser = G1Body(servo=True, model=mujoco.MjModel.from_xml_string(web_xml()))
    a, _ = python_run(skill, G1Body(servo=True), 0.3)
    b, _ = python_run(skill, browser, 0.3)
    assert np.array_equal(a, b)
    trained = load_model(servo=True)
    for field in ("body_mass", "body_inertia", "jnt_range", "actuator_forcerange", "actuator_gainprm"):
        assert np.array_equal(getattr(trained, field), getattr(browser.model, field)), field


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("name", list(SKILLS))
def test_javascript_matches_python(name):
    skill = SKILLS[name]
    push = 0.3
    command = ["node", "tests/web_check.mjs", name, "final", str(STEPS), str(push)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    web = json.loads(result.stdout)
    poses, actions = python_run(skill, G1Body(servo=True), push)
    assert np.allclose(web["actions"][0], actions[0], atol=1e-4)
    # Rounding differs slightly, and contact makes small differences grow.
    assert np.allclose(np.array(web["poses"])[:100], poses[:100], atol=2e-3)
    assert abs(web["poses"][-1][0] - poses[-1][0]) < 0.05
    assert web["fallen"] is False
