"""Reward for walking and for standing. The plain meaning of each term is also written in the README.

The robot is paid for moving at the commanded velocity, for facing forward, and
for putting the right foot down at the right time of a fixed stepping rhythm. When
it should stand, the commanded velocity is zero and both feet belong on the ground.
It is charged for tilting, bouncing, jerky commands, wasted effort, slipping
feet, and legs that come too close together. A fall costs a fixed amount and
ends the episode, so all later reward is lost as well.

There is no payment for time in the air. The rhythm term pays only when the
stance foot is on the ground and the swing foot is off it, so a hop with both
feet in the air earns less than a step.
"""

import numpy as np

TARGET_SPEED = 0.5
STAND_HEIGHT = 0.755
STEP_HEIGHT = 0.08
MIN_FOOT_GAP = 0.16
FALL_COST = 100.0

WEIGHTS = {
    "speed": 2.0,
    "turn": 0.5,
    "upright": 0.5,
    "alive": 0.3,
    "rhythm": 0.6,
    "clearance": 0.6,
    "tilt": -2.0,
    "height": -10.0,
    "bounce": -1.0,
    "wobble": -0.05,
    "heading": -1.0,
    "splay": -1.0,
    "slip": -0.2,
    "crossing": -5.0,
    "action_change": -0.02,
    "effort": -0.2,
    "joint_speed": -0.001,
}


def walk_reward(
    velocity,
    command,
    angular_velocity,
    gravity,
    pelvis_height,
    yaw,
    foot_contact,
    foot_height,
    foot_speed,
    foot_gap,
    swing,
    hip_side_angles,
    action,
    previous_action,
    torque_share,
    leg_speed,
):
    """Reward for a batch of robots. Every input has one row per robot.

    velocity is (forward, sideways, up). swing is 0 for a foot that should carry
    the robot, and rises to 1 at the middle of that foot's swing.
    """
    planar_error = np.sum((velocity[:, :2] - command[:, :2]) ** 2, axis=1)
    turn_error = (angular_velocity[:, 2] - command[:, 2]) ** 2
    tilt = np.sum(gravity[:, :2] ** 2, axis=1)
    should_swing = swing > 0
    matches = foot_contact != should_swing
    parts = {
        "speed": np.exp(-planar_error / 0.1),
        "turn": np.exp(-turn_error / 0.25),
        "upright": np.exp(-tilt / 0.05),
        "alive": np.ones(len(tilt)),
        "rhythm": np.all(matches, axis=1).astype(np.float64),
        "clearance": np.mean(
            np.exp(-((foot_height - STEP_HEIGHT * swing) ** 2) / 0.0016), axis=1
        ),
        "tilt": tilt,
        "height": (pelvis_height - STAND_HEIGHT) ** 2,
        "bounce": velocity[:, 2] ** 2,
        "wobble": np.sum(angular_velocity[:, :2] ** 2, axis=1),
        "heading": yaw**2,
        "splay": np.sum(hip_side_angles**2, axis=1),
        "slip": np.sum(foot_contact * foot_speed**2, axis=1),
        "crossing": np.maximum(0.0, MIN_FOOT_GAP - foot_gap),
        "action_change": np.sum((action - previous_action) ** 2, axis=1),
        "effort": np.mean(torque_share**2, axis=1),
        "joint_speed": np.sum(leg_speed**2, axis=1),
    }
    reward = sum(WEIGHTS[name] * value for name, value in parts.items())
    return reward, parts
