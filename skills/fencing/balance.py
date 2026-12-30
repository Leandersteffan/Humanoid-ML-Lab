"""Makes the footwork sketch possible for a real body.

A sketch can ask for things that no body can do, such as lifting the front foot while the
weight rests on it. Two calculations repair that:

- `carry` moves the hips so that the body can always be supported by the feet on the floor.
  It uses the point on the floor through which all support has to pass (the zero moment point).
  To step forward, the body starts to fall forward and the front foot catches it, as in people.
- `effort` works out the torque every joint needs along the way. The motors get it as a push in
  advance. Without it the legs sag under the weight and the feet never leave the floor.
"""

import mujoco
import numpy as np

GRAVITY = 9.81
SOLE = np.array([[-0.05, 0.025], [-0.05, -0.025], [0.12, 0.03], [0.12, -0.03]])  # corners, from the ankle
MARGIN = 0.015  # m that the support stays inside the soles
FRICTION = 0.5


def sole_reach(yaw):
    """How far a sole reaches backward and forward from its ankle."""
    x = SOLE @ np.array([np.cos(yaw), -np.sin(yaw)])
    return x.min() + MARGIN, x.max() - MARGIN


def carry(feet, in_air, yaws, start, end, height, dt, through=(), rounds=4000):
    """The path of the center of mass from rest at `start` to rest at `end`.

    feet: x of both ankles per frame. `through` lists (frame, x) to pass on the way. Returns the path and how far the support leaves the soles.
    """
    n, rest = len(feet), 12
    x = np.concatenate([np.tile(feet[:1], (rest, 1)), feet, np.tile(feet[-1:], (rest, 1))])
    air = np.concatenate([np.tile(in_air[:1], (rest, 1)), in_air, np.tile(in_air[-1:], (rest, 1))])
    reach = np.array([sole_reach(yaw) for yaw in yaws])
    low = np.where(air, np.inf, x + reach[:, 0]).min(axis=1)
    high = np.where(air, -np.inf, x + reach[:, 1]).max(axis=1)
    total = len(x)
    bend = np.zeros((total, total))
    for i in range(1, total - 1):
        bend[i, i - 1 : i + 2] = np.array([1.0, -2.0, 1.0]) / dt**2
    support = np.eye(total) - height / GRAVITY * bend
    fixed = np.zeros((2 * (rest - 1), total))
    for i in range(rest - 1):
        fixed[i, i], fixed[-1 - i, -1 - i] = 1.0, 1.0
    known = np.concatenate([np.full(rest - 1, start), np.full(rest - 1, end)])
    calm = 2e-4 * np.diff(bend, axis=0) * np.sqrt(dt)
    passing, places = np.zeros((len(through), total)), np.zeros(len(through))
    for i, (frame, place) in enumerate(through):
        passing[i, rest + frame], places[i] = 30.0, 30.0 * place
    rows = np.concatenate([support, 30.0 * fixed, calm, passing])
    solve = np.linalg.pinv(rows)
    zmp = np.clip(np.linspace(start, end, total), low, high)
    for _ in range(rounds):
        path = solve @ np.concatenate([zmp, 30.0 * known, np.zeros(len(calm)), places])
        zmp = np.clip(support @ path, low, high)
    real = support @ path
    miss = np.maximum(low - real, real - high)[rest:-rest].max()
    return path[rest:-rest], max(0.0, miss)


def effort(model, poses, in_air, dt):
    """Torque per joint of robot "a" for every frame, and the part of the motion that nothing can hold."""
    data = mujoco.MjData(model)
    flags = model.opt.disableflags
    model.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT | mujoco.mjtDisableBit.mjDSBL_CONTACT
    count = len(poses)
    padded = np.concatenate([np.repeat(poses[:1], 2, 0), poses, np.repeat(poses[-1:], 2, 0)])
    torque, missing = np.zeros((count, 29)), np.zeros(count)
    speed = np.zeros((len(padded), 35))
    for i in range(1, len(padded) - 1):
        mujoco.mj_differentiatePos(_single(model), speed[i], 2 * dt, padded[i - 1], padded[i + 1])
    push = np.gradient(speed, dt, axis=0)
    ankles = [model.body(f"a_{side}_ankle_roll_link").id for side in ("left", "right")]
    edges = np.array([[FRICTION, 0, 1], [-FRICTION, 0, 1], [0, FRICTION, 1], [0, -FRICTION, 1]]) / 1.12
    for k in range(count):
        data.qpos[:] = 0.0
        data.qpos[45] = 1.0
        data.qpos[:36] = poses[k]
        data.qvel[:35], data.qacc[:35] = speed[k + 2], push[k + 2]
        mujoco.mj_inverse(model, data)
        need = data.qfrc_inverse[:35].copy()
        columns = []
        for foot, body in enumerate(ankles):
            if in_air[k, foot]:
                continue
            for corner in SOLE:
                spot = data.xpos[body] + data.xmat[body].reshape(3, 3) @ [*corner, -0.03]
                jac = np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, jac, None, spot, body)
                columns += [edge @ jac[:, :35] for edge in edges]
        a = np.array(columns).T
        force = _not_negative(a[:6], need[:6])
        missing[k] = np.linalg.norm(a[:6] @ force - need[:6])
        torque[k] = (need - a @ force)[6:]
    model.opt.disableflags = flags
    return torque, missing


def _single(model):
    """Positions of one robot alone, for differences between two of its poses."""
    if not hasattr(_single, "model"):
        joints = "".join('<body><joint type="hinge"/><geom size="0.1"/>' for _ in range(29)) + "</body>" * 29
        _single.model = mujoco.MjModel.from_xml_string(
            f'<mujoco><worldbody><body><freejoint/><geom size="0.1"/>{joints}</body></worldbody></mujoco>'
        )
    return _single.model


def _not_negative(a, b, rounds=1500, spread=0.02):
    """Least squares with forces that can only push. The load is shared as evenly as possible."""
    square = a.T @ a + spread**2 * np.eye(a.shape[1])
    step, goal = 1.0 / np.linalg.eigvalsh(square)[-1], a.T @ b
    x = y = np.zeros(a.shape[1])
    t = 1.0
    for _ in range(rounds):
        new = np.maximum(0.0, y - step * (square @ y - goal))
        ahead = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y, x, t = new + (t - 1) / ahead * (new - x), new, ahead
    return x
