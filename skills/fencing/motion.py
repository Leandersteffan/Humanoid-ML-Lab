"""The footwork of a right-handed fencer, written down as a few poses.

Like the sketch of the javelin throw, this only says where feet, hips, and trunk should be.
It knows nothing about forces, and it says nothing about when to do what. There are four moves:

- hold: on guard, the right foot in front and the left foot turned out behind it
- advance: the front foot steps first, then the back foot follows
- retreat: the back foot steps first, then the front foot follows
- lunge: the front foot shoots forward while the back leg stretches, then back on guard

The feet never cross. x points at the opponent, y to the left, z up. Every move starts and
ends on guard, and its position is measured from where the fencer stood at its start.
"""

from functools import lru_cache

import mujoco
import numpy as np

from skills.fencing.balance import carry, effort
from skills.fencing.model import bout_model
from skills.javelin.motion import _Fitter, _rotation, smooth

CONTROL_DT = 0.02
ANKLE = 0.033  # height of the ankle joint when the foot is flat
MOVES = ("hold", "advance", "retreat", "lunge")
STEP = 0.20  # m per advance or retreat
LUNGE = 0.44  # m that the front foot travels
LUNGE_DOWN = 0.50  # s until the front foot has landed and the hips are low

FRONT, BACK = (0.17, -0.02, 0), (-0.19, 0.02, 60)  # right and left foot: x, y, yaw
HIPS = {"x": -0.01, "y": 0.0, "z": 0.665, "yaw": 45.0, "pitch": 2.0}
WAIST = {"yaw": -8.0, "roll": 0.0, "pitch": 4.0}
# The left arm stays behind the body, out of the way. Shoulder pitch, roll, yaw, elbow.
LEFT_ARM = (35.0, 40.0, 0.0, -20.0)

SWORD_ARM = (-20.0, -6.0, 6.0, 40.0, 0.0, 0.0, 0.0)
IN_AIR = 0.008  # m above the floor

# Each move: times in s, then hip height, lean, and waist lean at these times, then the steps of
# the two feet as (start, end, distance, height). `end` is how far the body has moved when the
# move is over, and `through` can ask for a place on the way as (time, distance). The exact path
# of the hips follows from balance, see balance.py.
CLIPS = {
    "hold": {"t": (0.0, CONTROL_DT), "z": (0, 0), "pitch": (0, 0), "bend": (0, 0),
             "front": (), "back": (), "end": 0.0, "through": ()},
    "advance": {"t": (0.0, 0.26, 0.52), "z": (0, -0.005, 0), "pitch": (0, 0, 0), "bend": (0, 0, 0),
                "front": ((0.04, 0.26, STEP, 0.04),), "back": ((0.26, 0.48, STEP, 0.04),),
                "end": STEP, "through": ()},
    "retreat": {"t": (0.0, 0.26, 0.52), "z": (0, -0.005, 0), "pitch": (0, 0, 0), "bend": (0, 0, 0),
                "back": ((0.04, 0.26, -STEP, 0.04),), "front": ((0.26, 0.48, -STEP, 0.04),),
                "end": -STEP, "through": ()},
    "lunge": {"t": (0.0, 0.14, 0.32, LUNGE_DOWN, 0.66, 0.94, 1.24),
              "z": (0, -0.005, -0.05, -0.115, -0.115, -0.03, 0),
              "pitch": (0, 0, 4, 8, 8, 2, 0), "bend": (0, 0, 4, 8, 8, 2, 0),
              "front": ((0.14, 0.44, LUNGE, 0.06), (0.80, 1.10, -LUNGE, 0.05)), "back": (),
              "end": 0.0, "through": ((0.56, 0.31),)},
}


class Fencer(_Fitter):
    """Finds joint angles for the first of the two robots."""

    def __init__(self):
        self.model = bout_model()
        self.data = mujoco.MjData(self.model)
        self.low, self.high = self.model.jnt_range[1:30].T.copy()

    def body(self, name):
        return self.data.body(f"a_{name}")

    def jacobian(self, point, body, joints):
        return super().jacobian(point, f"a_{body}", joints)


def _foot(start, moves, t):
    """Where a foot is: it swings during its moves and stands still otherwise."""
    x, height = np.full(len(t), start[0]), np.zeros(len(t))
    for begin, end, distance, lift in moves:
        s = np.clip((t - begin) / (end - begin), 0.0, 1.0)
        x += distance * s**2 * (3 - 2 * s)
        height += lift * np.sin(np.pi * s) ** 2
    return x, height


class Sketch(Fencer):
    """Turns one move into poses."""

    def __init__(self):
        super().__init__()
        self.legs = {"left": (BACK, np.arange(0, 6)), "right": (FRONT, np.arange(6, 12))}
        crouch = np.array([-0.6, 0.0, 0.0, 1.0, -0.4, 0.0])
        self.crouch = {side: crouch + [0, 0, np.radians(at[2] - HIPS["yaw"]), 0, 0, 0]
                       for side, (at, _) in self.legs.items()}
        self.miss = 0.0

    def begin(self):
        for side, (_, leg) in self.legs.items():
            self.data.qpos[7 + leg] = self.crouch[side]

    def pose(self, hip, z, pitch, bend, feet):
        """Joint angles with the hips and both feet in these places. `feet` holds x and height."""
        q = self.data.qpos
        q[:3] = HIPS["x"] + hip, HIPS["y"], HIPS["z"] + z
        # The hips lean towards the opponent, whatever way they are turned.
        turn = _rotation(0.0, np.radians(HIPS["pitch"] + pitch)) @ _rotation(np.radians(HIPS["yaw"]))
        mujoco.mju_mat2Quat(q[3:7], turn.ravel())
        q[19:22] = np.radians([WAIST["yaw"], WAIST["roll"], WAIST["pitch"] + bend])
        q[22:26], q[29:36] = np.radians(LEFT_ARM), np.radians(SWORD_ARM)
        for (side, ((_, y, yaw), leg)), (x, height) in zip(self.legs.items(), feet):
            want, want_turn = np.array([x, y, height + ANKLE]), _rotation(np.radians(yaw))
            name = f"{side}_ankle_roll_link"

            def task():
                here, now = self.body(name).xpos, self.body(name).xmat.reshape(3, 3)
                jp, jr = self.jacobian(here, name, leg)
                spin = 0.5 * sum(np.cross(now[:, n], want_turn[:, n]) for n in range(3))
                return [(want - here, jp), (0.2 * spin, 0.2 * jr)]

            self.miss = max(self.miss, self.solve(leg, task, self.crouch[side], stay=0.002, rounds=60))
        return q[:36].copy(), self.data.subtree_com[self.model.body("a_pelvis").id].copy()


@lru_cache(maxsize=1)
def footwork():
    """Every move at 50 Hz: root pose, joint angles, foot positions, and the torque for each joint."""
    clips, sketch = {}, Sketch()
    sketch.begin()
    _, rest = sketch.pose(0.0, 0.0, 0.0, 0.0, ((BACK[0], 0.0), (FRONT[0], 0.0)))
    for move in MOVES:
        clip = CLIPS[move]
        count = int(round(clip["t"][-1] / CONTROL_DT)) + (0 if move == "hold" else 1)
        t = np.arange(count) * CONTROL_DT
        z, pitch, bend = (smooth(clip["t"], clip[key], t) for key in ("z", "pitch", "bend"))
        # The left foot is always the back foot.
        steps = [_foot(BACK, clip["back"], t), _foot(FRONT, clip["front"], t)]
        x, height = np.stack([s[0] for s in steps], axis=1), np.stack([s[1] for s in steps], axis=1)
        in_air = height > IN_AIR
        goal, lost = np.full(count, rest[0]), 0.0
        if move != "hold":
            through = [(int(round(at / CONTROL_DT)), rest[0] + far) for at, far in clip["through"]]
            goal, lost = carry(x, in_air, np.radians([BACK[2], FRONT[2]]), rest[0], rest[0] + clip["end"],
                               rest[2] + z.mean(), CONTROL_DT, through)
        hips = goal - rest[0]
        for _ in range(3):  # where the body is depends on the whole pose, so this takes a few rounds
            sketch.begin()
            poses, middle = zip(*(
                sketch.pose(hips[i], z[i], pitch[i], bend[i], np.stack([x[i], height[i]], axis=1))
                for i in range(count)
            ))
            hips = hips + goal - np.array(middle)[:, 0]
        poses = np.array(poses)
        torque, unheld = effort(sketch.model, poses, in_air, CONTROL_DT)
        sides = np.tile([[BACK[1], FRONT[1]]], (count, 1))
        clips[move] = {
            "poses": poses, "feet": np.stack([x, sides, height + ANKLE], axis=2), "in_air": in_air,
            "torque": torque, "miss": sketch.miss, "off_balance": lost, "unheld": unheld,
        }
    return clips
