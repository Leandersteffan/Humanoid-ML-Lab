"""A rough sketch of a throw, written down as a few poses.

This is the example the robot starts from. It says where the feet, the hips, the
trunk, and the throwing hand should be at a few moments, and fills the time in
between with smooth curves. It knows nothing about forces: a robot that only
follows it falls over and drops the javelin a short way ahead. Balance, timing,
and strength have to be learned.

x points along the throw, y to the left, z up. The robot throws with the right hand.
"""

from functools import lru_cache

import mujoco
import numpy as np

from skills.javelin.model import thrower_xml

CONTROL_DT = 0.02
DURATION = 4.0
RELEASE_TIME = 1.24

# Moments of the throw in seconds:
# carry, drawn back, start of the step, foot down, brace, whip, release, reach, down, stand, stand
TIMES = (0.00, 0.45, 0.66, 0.90, 1.04, 1.15, 1.24, 1.33, 1.56, 2.10, 2.70)

# Turned to the right is negative yaw; leaning forward is positive pitch. Degrees.
PELVIS = {
    "x": (0.00, -0.05, -0.05, 0.10, 0.20, 0.27, 0.32, 0.36, 0.43, 0.46, 0.46),
    "y": (0.00, -0.03, -0.03, 0.00, 0.02, 0.03, 0.03, 0.03, 0.03, 0.00, 0.00),
    "z": (0.755, 0.735, 0.73, 0.715, 0.73, 0.745, 0.745, 0.735, 0.725, 0.75, 0.755),
    "yaw": (-20, -45, -48, -38, -15, 2, 8, 11, 12, 2, 0),
    "pitch": (0, -4, -6, -6, -2, 4, 8, 11, 14, 4, 0),
}
WAIST = {
    "yaw": (-8, -16, -18, -26, -24, 0, 14, 20, 22, 4, 0),
    "roll": (0, 4, 5, 5, 2, -4, -8, -8, -5, 0, 0),
    "pitch": (0, -2, -5, -10, -8, 2, 10, 15, 18, 5, 0),
}
# Feet: time, x, y, height, yaw. The left foot steps out, the right foot follows after the throw.
LEFT_FOOT = (
    (0.00, 0.00, 0.12, 0.00, -10), (0.52, 0.00, 0.12, 0.00, -10), (0.72, 0.20, 0.12, 0.07, -8),
    (0.92, 0.40, 0.12, 0.00, -5), (4.00, 0.40, 0.12, 0.00, -5),
)
RIGHT_FOOT = (
    (0.00, 0.00, -0.12, 0.00, -35), (1.26, 0.00, -0.12, 0.00, -35), (1.46, 0.24, -0.13, 0.08, -18),
    (1.68, 0.48, -0.13, 0.00, 0), (4.00, 0.48, -0.13, 0.00, 0),
)
# The throwing arm, measured from the right shoulder: hand (forward, left, up) and
# elbow (forward, left, up) in m, and where the tip points: left turn and climb in
# degrees. None means the javelin has left the hand.
ARM = (
    ((0.03, -0.15, 0.16), (0.01, -0.19, -0.02), (0, 15)),
    ((-0.38, -0.04, 0.07), (-0.14, -0.12, 0.02), (0, 22)),
    ((-0.4, -0.03, 0.07), (-0.14, -0.12, 0.02), (0, 25)),
    ((-0.4, -0.03, 0.08), (-0.14, -0.12, 0.02), (0, 28)),
    ((-0.32, -0.16, 0.14), (-0.08, -0.17, 0.04), (0, 31)),
    ((-0.03, -0.24, 0.27), (0.08, -0.17, 0.09), (0, 33)),
    ((0.20, -0.17, 0.33), (0.13, -0.11, 0.11), (0, 33)),
    ((0.36, -0.15, 0.22), (0.17, -0.09, 0.08), None),
    ((0.20, 0.23, -0.10), (0.16, 0.08, -0.02), None),
    ((0.15, -0.05, -0.32), (0.01, -0.05, -0.18), None),
    ((0.12, -0.08, -0.32), (-0.02, -0.06, -0.18), None),
)
# Left arm: shoulder pitch, roll, yaw, elbow in degrees. It points along the throw, then pulls in.
LEFT_ARM = (
    (-30, 20, 0, 40), (-75, 35, 0, 70), (-80, 40, 0, 75), (-70, 45, 0, 60), (-40, 40, 0, 25),
    (0, 30, 0, 0), (15, 25, 0, 0), (20, 25, 0, 5), (20, 25, 0, 20), (10, 15, 0, 60), (8, 12, 0, 70),
)


def smooth(times, values, t):
    """Curve through the points that never overshoots between two of them."""
    x, y, t = np.asarray(times, float), np.asarray(values, float), np.asarray(t, float)
    h = np.diff(x)
    slope = np.diff(y, axis=0) / h.reshape(-1, *[1] * (y.ndim - 1))
    m = np.zeros_like(y)
    if len(x) > 2:
        a, b = slope[:-1], slope[1:]
        same = a * b > 0
        w1 = (2 * h[1:] + h[:-1]).reshape(-1, *[1] * (y.ndim - 1))
        w2 = (h[1:] + 2 * h[:-1]).reshape(-1, *[1] * (y.ndim - 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            m[1:-1] = np.where(same, (w1 + w2) / (w1 / a + w2 / b), 0.0)
    t = np.clip(t, x[0], x[-1])
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    s = (t - x[i]) / h[i]
    shape = (-1, *[1] * (y.ndim - 1))
    s, step = s.reshape(shape), h[i].reshape(shape)
    return (
        (1 + 2 * s) * (1 - s) ** 2 * y[i] + s * (1 - s) ** 2 * step * m[i]
        + s**2 * (3 - 2 * s) * y[i + 1] + s**2 * (s - 1) * step * m[i + 1]
    )


def _rotation(yaw=0.0, pitch=0.0):
    cz, sz, cy, sy = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[cz * cy, -sz, cz * sy], [sz * cy, cz, sz * sy], [-sy, 0.0, cy]])


class _Fitter:
    """Finds joint angles for wanted positions by damped least squares."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(thrower_xml())
        self.data = mujoco.MjData(self.model)
        name = lambda j: mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
        self.names = [name(j) for j in range(1, 30)]
        self.low, self.high = self.model.jnt_range[1:32].T.copy()

    def body(self, name):
        return self.data.body(name)

    def forward(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def jacobian(self, point, body, joints):
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jp, jr, point, self.model.body(body).id)
        return jp[:, 6 + joints], jr[:, 6 + joints]

    def solve(self, joints, task, prefer, stay=0.02, rounds=60):
        """task() returns rows of (error, jacobian). prefer holds the angles to stay near."""
        q = self.data.qpos
        for _ in range(rounds):
            self.forward()
            errors, jacs = zip(*task())
            error = np.concatenate([*errors, stay * (prefer - q[7 + joints])])
            jac = np.concatenate([*jacs, stay * np.eye(len(joints))])
            step = np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(len(joints)), jac.T @ error)
            step *= min(1.0, 0.3 / (np.abs(step).max() + 1e-9))
            q[7 + joints] = np.clip(q[7 + joints] + step, self.low[joints] + 0.02, self.high[joints] - 0.02)
            if np.abs(step).max() < 1e-5:
                break
        self.forward()
        return np.linalg.norm(np.concatenate(errors))


@lru_cache(maxsize=1)
def sketch():
    """The whole example at 50 Hz: root pose, joint angles, and their speeds."""
    fit = _Fitter()
    q = fit.data.qpos
    t = np.arange(int(round(DURATION / CONTROL_DT)) + 1) * CONTROL_DT
    pelvis = {k: smooth(TIMES, v, t) for k, v in PELVIS.items()}
    waist = np.radians(np.stack([smooth(TIMES, WAIST[k], t) for k in ("yaw", "roll", "pitch")], 1))
    left_arm = np.radians(smooth(TIMES, LEFT_ARM, t))
    feet = [
        smooth([row[0] for row in foot], [row[1:] for row in foot], t)
        for foot in (LEFT_FOOT, RIGHT_FOOT)
    ]
    ankle = 0.033  # height of the ankle joint when the foot is flat

    def place(i):
        q[:3] = pelvis["x"][i], pelvis["y"][i], pelvis["z"][i]
        turn = _rotation(np.radians(pelvis["yaw"][i]), np.radians(pelvis["pitch"][i]))
        mujoco.mju_mat2Quat(q[3:7], turn.ravel())
        q[7 + 12 : 7 + 15] = waist[i]
        q[7 + 15 : 7 + 19] = left_arm[i]

    # The throwing arm is solved at the few key moments and moves smoothly in between.
    arm = np.arange(22, 30)  # seven joints and the pivot of the grip
    rng = np.random.default_rng(0)
    options = []
    for moment, (hand, elbow, tip) in zip(TIMES, ARM):
        place(int(round(moment / CONTROL_DT)))
        fit.forward()
        shoulder = fit.body("right_shoulder_roll_link").xpos.copy()
        want_hand, want_elbow = shoulder + hand, shoulder + elbow

        def task():
            grip = fit.body("grip").xpos
            jh, jr = fit.jacobian(grip, "grip", arm)
            spot = fit.body("right_elbow_link").xpos
            je, _ = fit.jacobian(spot, "right_elbow_link", arm)
            rows = [(want_hand - grip, jh), (0.5 * (want_elbow - spot), 0.5 * je)]
            if tip is not None:
                left, climb = np.radians(tip)
                want = _rotation(left, -climb)[:, 0]
                now = fit.body("grip").xmat.reshape(3, 3)[:, 0]
                cross = np.array([[0, now[2], -now[1]], [-now[2], 0, now[0]], [now[1], -now[0], 0]])
                rows.append((0.6 * (want - now), 0.6 * cross @ jr))
            return rows

        found = []
        for _ in range(60):
            q[7 + arm] = rng.uniform(fit.low[arm], fit.high[arm]) * 0.6
            miss = fit.solve(arm, task, np.zeros(8), stay=0.01, rounds=80)
            found.append((miss, q[7 + arm].copy()))
        options.append(found)
    # Of all the ways to reach the poses, take the one with the least turning in between.
    cost = [m for m, _ in options[0]]
    back = []
    for before, after in zip(options, options[1:]):
        table = np.array([[c + 0.1 * np.sum((x - y) ** 2) + 4 * m for c, (_, x) in zip(cost, before)]
                          for m, y in after])
        back.append(table.argmin(axis=1))
        cost = table.min(axis=1)
    pick = [int(np.argmin(cost))]
    for step in reversed(back):
        pick.insert(0, int(step[pick[0]]))
    misses = [options[k][i][0] for k, i in enumerate(pick)]
    keys = [options[k][i][1] for k, i in enumerate(pick)]
    throwing = smooth(TIMES, keys, t)

    poses = np.zeros((len(t), 37))
    worst = 0.0
    legs = (np.arange(0, 6), np.arange(6, 12))
    for leg in legs:
        q[7 + leg] = (-0.31, 0.0, 0.0, 0.67, -0.36, 0.0)
    crouch = np.array([-0.31, 0.0, 0.0, 0.67, -0.36, 0.0])
    for i in range(len(t)):
        place(i)
        q[7 + arm] = throwing[i]
        for leg, foot, side in zip(legs, feet, ("left", "right")):
            x, y, z, yaw = foot[i]
            body = f"{side}_ankle_roll_link"
            want_turn = _rotation(np.radians(yaw))
            want = np.array([x, y, z + ankle])

            def task():
                here, turn = fit.body(body).xpos, fit.body(body).xmat.reshape(3, 3)
                jp, jr = fit.jacobian(here, body, leg)
                spin = 0.5 * sum(np.cross(turn[:, k], want_turn[:, k]) for k in range(3))
                return [(want - here, jp), (0.2 * spin, 0.2 * jr)]

            worst = max(worst, fit.solve(leg, task, crouch, stay=0.002, rounds=40))
        poses[i] = q[:37]
    return {"poses": poses, "leg_miss": worst, "arm_miss": misses, "arm_keys": np.array(keys), "names": fit.names}
