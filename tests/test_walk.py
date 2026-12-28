import numpy as np

from skills.locomotion.env import (
    ACTION_CLIP,
    CYCLE_STEPS,
    MAX_STEPS,
    WalkBatch,
    mirror_action,
    mirror_observation,
    projected_gravity,
    run_episodes,
    swing_profile,
)
from skills.locomotion.reward import walk_reward


def stand_still(obs):
    return np.zeros((len(obs), WalkBatch.action_size))


def reward_for(contact, swing, height):
    reward, parts = walk_reward(
        velocity=np.array([[0.5, 0.0, 0.0]]),
        command=np.array([[0.5, 0.0, 0.0]]),
        angular_velocity=np.zeros((1, 3)),
        gravity=np.array([[0.0, 0.0, -1.0]]),
        pelvis_height=np.array([0.755]),
        yaw=np.zeros(1),
        foot_contact=np.array([contact]),
        foot_height=np.array([height]),
        foot_speed=np.zeros((1, 2)),
        foot_gap=np.array([0.24]),
        swing=np.array([swing]),
        hip_side_angles=np.zeros((1, 4)),
        action=np.zeros((1, 12)),
        previous_action=np.zeros((1, 12)),
        torque_share=np.zeros((1, 12)),
        leg_speed=np.zeros((1, 12)),
    )
    return float(reward[0]), parts


def test_walk_observation_and_forward_command():
    env = WalkBatch(3)
    obs = env.reset([3, 4, 5])
    assert obs.shape == (3, WalkBatch.observation_size)
    assert np.all(np.isfinite(obs))
    assert np.allclose(obs[:, 9:12], [0.5, 0.0, 0.0])


def test_zero_action_holds_the_standing_targets():
    env = WalkBatch(2)
    env.reset([4, 5])
    targets = env.targets_from_action(np.zeros((2, 12)))
    assert np.allclose(targets, env.body.stand_joints)


def test_a_hop_earns_less_than_a_step():
    step, parts = reward_for([True, False], [0.0, 1.0], [0.0, 0.08])
    hop, _ = reward_for([False, False], [0.0, 1.0], [0.08, 0.08])
    stand, _ = reward_for([True, True], [0.0, 1.0], [0.0, 0.0])
    assert step > hop
    assert step > stand
    assert "air" not in parts and "flight" not in parts


def test_feet_take_turns_in_the_stepping_rhythm():
    swing = swing_profile(np.arange(CYCLE_STEPS) / CYCLE_STEPS)
    assert not np.any((swing[:, 0] > 0) & (swing[:, 1] > 0))
    assert np.allclose(swing[:, 0], np.roll(swing[:, 1], CYCLE_STEPS // 2))


def test_standing_still_lasts_the_whole_episode_and_does_not_travel():
    episode = run_episodes(stand_still, [6], start_noise=0.2)[0]
    assert episode["steps"] == MAX_STEPS
    assert episode["fell"] is False
    assert abs(episode["distance"]) < 0.1
    assert episode["footsteps"] == 0


def test_a_fall_ends_the_episode_early():
    def lean(obs):
        action = stand_still(obs)
        action[:, [4, 10]] = -ACTION_CLIP
        return action

    episode = run_episodes(lean, [5])[0]
    assert episode["fell"] is True
    assert episode["steps"] < MAX_STEPS


def test_the_same_seed_gives_the_same_episode_with_and_without_threads():
    alone = run_episodes(stand_still, [11, 12], push_speed=0.4, max_steps=250)
    threaded = run_episodes(stand_still, [11, 12], threads=2, push_speed=0.4, max_steps=250)
    assert alone == threaded


def test_gravity_points_down_and_follows_a_forward_tilt():
    half = np.radians(10) / 2
    level, forward = projected_gravity(
        np.array([[1.0, 0, 0, 0], [np.cos(half), 0, np.sin(half), 0]])
    )
    assert np.allclose(level, [0, 0, -1])
    assert np.allclose(forward, [np.sin(np.radians(10)), 0, -np.cos(np.radians(10))])


def test_mirrored_robots_stay_mirrored():
    """Stepping a mirrored start with mirrored actions gives a mirrored result."""
    env = WalkBatch(2, start_noise=0.0)
    env.reset([1, 1])
    env.phase_start[:] = [0.1, 0.6]
    rng = np.random.default_rng(0)
    obs = env.observation()
    assert np.allclose(mirror_observation(obs)[0], obs[1], atol=1e-5)
    for _ in range(15):
        action = 0.3 * rng.normal(size=(1, 12))
        obs, reward, _, _ = env.step(np.concatenate([action, mirror_action(action)]))
    # The model itself is not perfectly symmetric, so this is not exact.
    leg_angles = slice(14, 26)
    assert np.allclose(mirror_observation(obs)[0, leg_angles], obs[1, leg_angles], atol=0.03)
    assert abs(reward[0] - reward[1]) < 0.3


def test_the_stand_task_asks_for_no_speed_and_no_rhythm():
    env = WalkBatch(2, speed=0.0, stepping=False)
    obs = env.reset([3, 4])
    assert np.allclose(obs[:, 9:12], 0.0)
    assert np.allclose(obs[:, 50:52], 0.0)
    _, _, _, info = env.step(np.zeros((2, 12)))
    assert np.allclose(info["parts"]["rhythm"], info["foot_contact"].all(axis=1))
