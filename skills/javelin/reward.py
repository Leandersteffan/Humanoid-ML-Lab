"""Reward for the throw. The plain meaning of each term is also written in the README.

The robot is paid for three things: staying close to the sketch of a throw, holding
the javelin so that it points where it should go, and, once, for the distance of the
throw. Leaning the trunk far over makes the arm faster, but past 40 degrees no thrower
still looks like one, so from there on the distance is paid less and at 60 degrees not
at all. The arm is only loosely tied to the sketch, and hardly at all
during the throw itself, so speed and timing are its own. It is charged for jerky
commands, wasted effort, sliding feet, bumping into itself, and pushing a joint
against its stop. A fall costs a fixed amount and ends the episode.
"""

import numpy as np

WEIGHTS = {
    "pose": 1.0,
    "arm": 0.5,
    "trunk": 0.8,
    "place": 0.6,
    "feet": 0.8,
    "aim": 0.8,
    "alive": 0.3,
    "still": 0.4,
    "action_change": -0.015,
    "effort": -0.3,
    "slip": -0.3,
    "bump": -0.5,
    "stop": -2.0,
    "joint_speed": -0.0005,
    "over_line": -2.0,
}
FALL_COST = 100.0
# Paid once, shortly after the release.
METER = 30.0
TIP_FIRST = 60.0
OFF_CENTER = 25.0  # per meter to the side
LEAN_LIMIT = np.radians(40)  # of the trunk, away from vertical
LEAN_WORTHLESS = np.radians(60)


def throw_reward(errors, held, resting, action_change, torque_share, slip, bump, stop, joint_speed,
                 over_line):
    """Reward of one control step for a batch of robots. Every input has one row per robot."""
    parts = {
        "pose": np.exp(-errors["pose"] / 0.8),
        "arm": np.exp(-errors["arm"] / 1.5),
        "trunk": np.exp(-errors["trunk"] / 0.12),
        "place": np.exp(-errors["place"] / 0.03),
        "feet": np.exp(-errors["feet"] / 0.02),
        "aim": held * np.exp(-errors["aim"] / 0.15),
        "alive": np.ones(len(held)),
        "still": resting * np.exp(-joint_speed / 10.0),
        "action_change": action_change,
        "effort": np.mean(torque_share**2, axis=1),
        "slip": slip,
        "bump": bump,
        "stop": stop,
        "joint_speed": joint_speed,
        "over_line": over_line,
    }
    return sum(WEIGHTS[name] * value for name, value in parts.items()), parts


def lean_share(lean):
    """Share of the distance that is paid for the largest lean during the throw."""
    return float(np.clip((LEAN_WORTHLESS - lean) / (LEAN_WORTHLESS - LEAN_LIMIT), 0.0, 1.0))


def release_reward(distance, tip_first_share, side, lean):
    """distance is measured from the line to the mark, in the direction of the throw."""
    paid = max(distance, 0.0) * lean_share(lean) + min(max(distance, -1.0), 0.0)
    return METER * paid * (0.5 + 0.5 * tip_first_share) + TIP_FIRST * tip_first_share \
        - OFF_CENTER * abs(side)
