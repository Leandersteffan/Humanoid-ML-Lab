"""What a fencer is paid for. The plain meaning is also written in the README.

Moving: staying close to the footwork, lifting and setting down each foot in time, with the guard and the point where they were ordered,
and paying for jerks, effort, sliding feet, bumping into itself, and joints at their stops.
A fall costs a fixed amount.
"""

import numpy as np

MOVE_WEIGHTS = {
    "pose": 1.0,
    "trunk": 0.8,
    "place": 0.6,
    "feet": 2.0,
    "steps": -1.5,
    "guard": 1.0,
    "point": 1.0,
    "alive": 0.3,
    "change": -0.02,
    "effort": -0.3,
    "slip": -0.3,
    "bump": -1.0,
    "stop": -2.0,
    "joint_speed": -0.0008,
}
FALL_COST = 40.0


def move_reward(errors, change, torque_share, foot_speed, load, in_air, bump, stop, motion):
    """Reward of one control step for every fencer."""
    joints = errors["joints"]
    followed = np.sum(joints[:, :12] ** 2, axis=1) + 0.5 * np.sum(joints[:, 15:22] ** 2, axis=1)
    trunk = np.sum(errors["gravity"] ** 2, axis=1) + 0.5 * errors["yaw"] ** 2 \
        + 0.5 * np.sum(joints[:, 12:15] ** 2, axis=1)
    place = np.sum(errors["place"] ** 2, axis=1) + errors["height"] ** 2
    parts = {
        "pose": np.exp(-followed / 0.6),
        "trunk": np.exp(-trunk / 0.10),
        "place": np.exp(-place / 0.02),
        "feet": 0.5 * (_close(errors["feet"][:, 0], 0.25, 0.06) + _close(errors["feet"][:, 1], 0.25, 0.06)),
        # Feet that are on the floor while they should swing, or in the air while they should stand.
        # Without this, sliding along on both feet is the easy way out, and nobody learns to step.
        "steps": np.mean(np.where(in_air, np.minimum(load / 60.0, 1.0), load < 5.0), axis=1),
        # Coarse and fine together: there is always a slope to follow, and the last cm count too.
        "guard": _close(errors["guard"], 0.10, 0.03),
        "point": _close(errors["point"], 0.18, 0.05),
        "alive": np.ones(len(change)),
        "change": change,
        "effort": np.mean(torque_share**2, axis=1),
        "slip": np.sum((load > 20.0) * np.sum(foot_speed**2, axis=2), axis=1),
        "bump": bump,
        "stop": np.sum(stop, axis=1),
        "joint_speed": np.sum(motion[:, 6:35] ** 2, axis=1),
    }
    return sum(MOVE_WEIGHTS[name] * value for name, value in parts.items()), parts


def _close(error, coarse, fine):
    square = np.sum(error**2, axis=1)
    return 0.5 * np.exp(-square / coarse**2) + 0.5 * np.exp(-square / fine**2)
