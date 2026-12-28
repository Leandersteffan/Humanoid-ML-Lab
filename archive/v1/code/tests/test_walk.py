import numpy as np

from skills.walk.env import COMMAND, MAX_STEPS, WalkEnv
from skills.walk.reward import walk_reward


def test_walk_observation_and_forward_command():
    env = WalkEnv()
    obs = env.reset(seed=3)
    assert obs.shape == (WalkEnv.observation_size,)
    assert COMMAND[0] == 0.5
    assert COMMAND[1] == 0.0
    assert COMMAND[2] == 0.0


def test_zero_action_holds_the_standing_targets():
    env = WalkEnv()
    env.reset(seed=4)
    targets = env.targets_from_action(np.zeros(12), use_reference=False)
    assert np.allclose(targets, env.body.stand_joints)


def test_reward_does_not_pay_for_flight():
    gravity = np.array([0.0, 0.0, -1.0])
    reward, parts = walk_reward(
        forward_speed=0.5,
        lateral_speed=0.0,
        yaw_rate=0.0,
        pelvis_height=0.755,
        gravity=gravity,
        torque=np.zeros(29),
        torque_limit=np.ones(29) * 50.0,
        joint_acceleration=np.zeros(29),
    )
    assert "air" not in parts
    assert "flight" not in parts
    assert reward > 0


def test_zero_action_stands_without_walking_away():
    env = WalkEnv()
    env.reset(seed=6)
    done = False
    info = {}
    steps = 0
    while not done:
        _, _, done, info = env.step(np.zeros(12), use_reference=False)
        steps += 1
    assert steps == MAX_STEPS
    assert info["fell"] is False
    assert abs(info["distance"]) < 0.05


def test_episode_ends_by_twenty_seconds_or_a_fall():
    env = WalkEnv()
    env.reset(seed=5)
    done = False
    steps = 0
    info = {}
    while not done and steps < MAX_STEPS + 5:
        _, _, done, info = env.step(np.zeros(12), use_reference=False)
        steps += 1
    assert done
    assert steps <= MAX_STEPS
    assert "fell" in info
    assert "distance" in info
