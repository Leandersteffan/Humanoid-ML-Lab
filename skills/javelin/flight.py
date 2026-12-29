"""Air resistance of the javelin, and where a throw will land.

The shaft is cut into short pieces. Air that crosses a piece sideways pushes it, air
along the shaft only rubs. Because more of the shaft is behind the grip than in
front of it, the push turns the tip into the wind, which is what makes a javelin
fly straight and come down point first.
"""

import mujoco
import numpy as np

from skills.javelin.model import INERTIA, MASS, RADIUS, TAIL, TIP

AIR_DENSITY = 1.2
CROSS_DRAG = 1.1  # drag coefficient of a cylinder in a side wind
SKIN_DRAG = 0.006
MEAN_DIAMETER = 0.019  # the shaft gets thinner towards both ends
PIECES = 8
PHYSICS_STEPS = 10
STICK_DEPTH = 0.03  # m the tip goes in before the ground holds it
STICK_ANGLE = np.radians(8)  # a flatter javelin slides instead

_length = (TIP + TAIL) / PIECES
_places = -TAIL + _length * (np.arange(PIECES) + 0.5)


def shaft_direction(quat):
    """Unit vector towards the tip. One row per javelin."""
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=-1
    )


def rotate(quat, vector):
    """Turn vectors from the body frame into the world frame."""
    w, u = quat[..., :1], quat[..., 1:]
    cross = 2.0 * np.cross(u, vector)
    return vector + w * cross + np.cross(u, cross)


def air_force(quat, velocity, spin):
    """Force and torque of the air in the world frame. spin is in the javelin's own frame."""
    axis = shaft_direction(quat)
    turning = rotate(quat, spin)
    # Speed of every piece: (javelins, pieces, 3)
    speed = velocity[:, None] + np.cross(turning, axis)[:, None] * _places[:, None]
    along = np.sum(speed * axis[:, None], axis=2, keepdims=True)
    across = speed - along * axis[:, None]
    push = -0.5 * AIR_DENSITY * CROSS_DRAG * MEAN_DIAMETER * _length * (
        np.linalg.norm(across, axis=2, keepdims=True) * across
    )
    rub = -0.5 * AIR_DENSITY * SKIN_DRAG * np.pi * MEAN_DIAMETER * _length * (
        np.abs(along) * along * axis[:, None]
    )
    force = push + rub
    torque = np.cross(axis, np.sum(force * _places[:, None], axis=1))
    return force.sum(axis=1), torque


_XML = f"""<mujoco><option timestep="0.002" integrator="implicitfast"/><worldbody>
<body><freejoint/><inertial pos="0 0 0" mass="{MASS}"
diaginertia="{MASS * RADIUS**2 / 2} {INERTIA} {INERTIA}"/></body></worldbody></mujoco>"""
_model = mujoco.MjModel.from_xml_string(_XML)


def predict_landing(qpos, qvel, longest=6.0):
    """Follow one free javelin until it touches the ground.

    Returns the mark on the ground, whether the tip came first, the angle of the
    shaft (negative is nose down), and the time in the air.
    """
    data = mujoco.MjData(_model)
    data.qpos[:], data.qvel[:] = qpos, qvel
    for step in range(int(longest / 0.02)):
        axis = shaft_direction(data.qpos[3:7])
        tip, tail = data.qpos[:3] + TIP * axis, data.qpos[:3] - TAIL * axis
        if min(tip[2], tail[2]) <= 0.0:
            break
        force, torque = air_force(data.qpos[None, 3:7], data.qvel[None, :3], data.qvel[None, 3:6])
        data.xfrc_applied[1, :3], data.xfrc_applied[1, 3:] = force[0], torque[0]
        mujoco.mj_step(_model, data, PHYSICS_STEPS)
    first = tip if tip[2] <= tail[2] else tail
    return {
        "mark": first[:2].copy(),
        "tip_first": bool(tip[2] <= tail[2]),
        "angle": float(np.arcsin(np.clip(axis[2], -1.0, 1.0))),
        "seconds": step * 0.02,
    }
