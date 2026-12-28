"""Walk reward. Plain meaning of each term is also written in the README.

The robot is paid for moving forward near 0.5 m/s, staying upright, and keeping
pelvis height near the standing height. It is charged for sideways tilt, hard
actuator effort, and violent joint acceleration. There is no payment for feet
staying in the air.
"""

import numpy as np

TARGET_SPEED = 0.5
STAND_HEIGHT = 0.755


def walk_reward(
    forward_speed,
    lateral_speed,
    yaw_rate,
    pelvis_height,
    gravity,
    torque,
    torque_limit,
    joint_acceleration,
):
    speed_score = np.exp(-((forward_speed - TARGET_SPEED) ** 2) / 0.25)
    upright = float(np.clip(-gravity[2], 0.0, 1.0))
    height_score = np.exp(-((pelvis_height - STAND_HEIGHT) ** 2) / 0.02)
    tilt = float(gravity[0] ** 2 + gravity[1] ** 2)
    effort = float(np.mean(np.square(torque / np.maximum(torque_limit, 1e-6))))
    accel = float(np.mean(np.square(joint_acceleration)))
    sideways = float(lateral_speed ** 2 + yaw_rate ** 2)
    # Forward speed pays directly, so a slow shuffle scores below a walk near 0.5 m/s.
    progress = float(np.clip(forward_speed, -0.4, 0.8))

    reward = (
        3.2 * speed_score
        + 2.8 * progress
        + 0.8 * upright
        + 0.5 * height_score
        - 0.8 * tilt
        - 0.4 * sideways
        - 0.04 * effort
        - 0.0002 * accel
    )
    parts = {
        "speed": float(speed_score),
        "upright": upright,
        "height": float(height_score),
        "tilt": tilt,
        "effort": effort,
        "sideways": sideways,
    }
    return float(reward), parts
