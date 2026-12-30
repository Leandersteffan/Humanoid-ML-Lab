"""The first of two things a fencer learns: moving well.

Each fencer gets orders and has to carry them out without falling over:

- which move to make: hold, advance, retreat, or lunge. A move that has begun is finished.
- where the guard should be and where the point should aim, which may change at any time.

In training the orders are random and two fencers stand opposite each other, so they learn
to keep their balance while blades and points hit them. Who should do what, and when, is
learned later, in tactics.py. That part can only give orders like these, so whatever it comes
up with still looks like fencing.
"""

import mujoco
import numpy as np

from skills.fencing.arm import HIGH, LOW, ArmNet, Weight, blade_direction
from skills.fencing.model import BLADE
from skills.fencing.motion import CONTROL_DT, MOVES, footwork
from skills.fencing.reward import FALL_COST, move_reward
from skills.fencing.world import PHYSICS_STEPS, QPOS, QVEL, World
from skills.locomotion.env import projected_gravity, yaw_angle

HOLD, ADVANCE, RETREAT, LUNGE = range(4)
MAX_STEPS = 500  # 10 s
FALL_HEIGHT = 0.38
FALL_GRAVITY_Z = -0.6
ACTION_CLIP = 4.0
ACTION_SCALE = np.concatenate([np.full(12, 0.25), np.full(3, 0.2), np.full(7, 0.25), np.full(7, 0.15)])
# How fast an order for the sword arm may change: guard in m/s, point against the guard in m/s.
# A person moves the hand about 20 cm in a tenth of a second when parrying.
ASK_SPEED = np.array([2.5, 2.0, 2.0, 5.0, 5.0])
ON_GUARD = np.array([0.42, -0.06, 0.86, 0.03, 0.08])
ARM_LEAD = 0.7
LEGS, WAIST, LEFT_ARM, SWORD_ARM = np.arange(12), np.arange(12, 15), np.arange(15, 22), np.arange(22, 29)
STANCE_X = 0.5 * (0.17 - 0.19)  # middle of the feet on guard


class Library:
    """All moves in one long table, so that a whole batch can look up its poses at once."""

    def __init__(self):
        clips = footwork()
        self.length = np.array([len(clips[m]["poses"]) for m in MOVES])
        self.first = np.concatenate([[0], np.cumsum(self.length)[:-1]])
        self.pose = np.concatenate([clips[m]["poses"] for m in MOVES])
        self.feet = np.concatenate([clips[m]["feet"] for m in MOVES])
        self.gravity = projected_gravity(self.pose[:, 3:7])
        self.yaw = yaw_angle(self.pose[:, 3:7])
        self.in_air = np.concatenate([clips[m]["in_air"] for m in MOVES])
        self.torque = np.concatenate([clips[m]["torque"] for m in MOVES])
        # How fast hips and joints move at each moment, to begin in the middle of a move.
        self.speed = np.zeros((len(self.pose), QVEL))
        for first, length in zip(self.first, self.length):
            if length > 1:
                clip = self.pose[first : first + length]
                rate = np.gradient(clip, CONTROL_DT, axis=0)
                self.speed[first : first + length, :3] = rate[:, :3]
                self.speed[first : first + length, 6:35] = rate[:, 7:36]

    def row(self, move, step):
        return self.first[move] + np.minimum(step, self.length[move] - 1)


class Movers:
    """Both fencers of many bouts, driven by orders and by the actions of the movement policy."""

    # turning 3, gravity 3, velocity 3, yaw 1, height 1, place 2, joint errors 29, joint speeds 29,
    # previous action 29, move 4, progress 3, order 5, slowed order 5, guard error 3, point error 3,
    # point speed 3, feet errors 4, feet loads 2, blade 1
    observation_size = 133
    action_size = 29

    def __init__(self, bouts, threads=1):
        self.world = World(bouts, threads)
        self.library, self.arm, self.weight = Library(), ArmNet(), Weight(self.world.model)
        n = self.count = self.world.count
        self.move, self.move_step = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        self.anchor = np.zeros(n)  # where the fencer stood when the move began
        self.ask, self.order = np.tile(ON_GUARD, (n, 1)), np.tile(ON_GUARD, (n, 1))
        self.previous = np.zeros((n, 29))
        self.feet = np.zeros((n, 2, 3))
        self.tip = np.zeros((n, 3))
        self.tip_speed = np.zeros((n, 3))
        self.targets = np.zeros((n, 29))
        self.last_arm = np.zeros((n, 7))
        # What the motors get on top of the wanted angles, so that they carry the body and keep up.
        library, world = self.library, self.world
        self.push = (library.torque - world.bias[:, 1] * library.speed[:, 6:35]) / world.gain
        self.arm_damping = -self.world.bias[SWORD_ARM, 1] / self.world.gain[SWORD_ARM]

    # Starting

    def place(self, bouts, distance, middle, move, step, ask, wobble):
        """Put both fencers of each bout on their marks. Arrays are shaped (bouts, 2, ...)."""
        library, k = self.library, len(bouts)
        row = library.row(move, step)
        pose, motion = np.zeros((k, 2, QPOS)), np.zeros((k, 2, QVEL))
        pose[..., :36] = library.pose[row]
        side = np.array([1.0, -1.0])
        anchor = -0.5 * distance[:, None] + side * middle[:, None]
        pose[..., 0] += anchor
        ids = np.concatenate([bouts, bouts + self.world.bouts])
        self.move[ids], self.move_step[ids] = move.T.ravel(), step.T.ravel()
        self.anchor[ids] = anchor.T.ravel()
        self.ask[ids] = self.order[ids] = ask.transpose(1, 0, 2).reshape(-1, 5)
        pose[..., 29:36] = self._first_arm(pose, ask)
        joints = pose[..., 7:36] + wobble[..., :29] * 0.03
        pose[..., 7:36] = np.clip(joints, self.world.low, self.world.high)
        motion[..., :35] = library.speed[row][..., :35]
        motion[..., :3] += wobble[..., 29:32] * [0.1, 0.1, 0.03]
        motion[..., 3:6] = wobble[..., 32:35] * 0.1
        self.last_arm[ids] = pose[..., 29:36].transpose(1, 0, 2).reshape(-1, 7)
        self.world.put(bouts, pose, motion)
        self.previous[ids] = 0.0
        self.feet[ids] = self._feet()[ids]
        self.tip[ids], self.tip_speed[ids] = self.world.place("chain4")[ids], 0.0

    def _first_arm(self, pose, ask):
        """Arm angles for the first moment, before the simulation knows where the trunk is."""
        model, data = self.world.model, self.world.datas[0]
        trunk = model.body("a_torso_link").id
        out = np.zeros((*pose.shape[:2], 7))
        for i in np.ndindex(pose.shape[:2]):
            data.qpos[:] = 0.0
            data.qpos[QPOS + 3] = 1.0
            data.qpos[:QPOS] = pose[i]
            mujoco.mj_kinematics(model, data)
            out[i] = self._arm_angles(pose[i][None], ask[i][None], data.xpos[trunk][None],
                                      data.xmat[trunk].reshape(1, 3, 3))[0]
        return out

    # What the orders mean

    def wanted(self, pose, order):
        """The ordered place of the guard, the direction of the blade, and the place of the point."""
        guard = np.stack([pose[:, 0] + order[:, 0], order[:, 1], order[:, 2]], axis=1)
        blade = blade_direction(order[:, 3] / BLADE, order[:, 4] / BLADE)
        return guard, blade, guard + BLADE * blade

    def _arm_angles(self, pose, order, trunk, turn):
        guard, blade, _ = self.wanted(pose, order)
        inside = np.einsum("nji,nj->ni", turn, guard - trunk)
        return self.arm(inside, np.einsum("nji,nj->ni", turn, blade))

    def ready(self):
        """Fencers whose move is over. They can be given the next one."""
        return self.move_step >= self.library.length[self.move] - 1

    def command(self, which, move):
        """Begin a move. It starts from where the feet really are."""
        self.move[which], self.move_step[which] = move, 0
        self.anchor[which] = self._feet()[which, :, 0].mean(axis=1) - STANCE_X

    def aim(self, ask):
        self.ask = np.clip(ask, LOW, HIGH)

    # State

    def _feet(self):
        return np.stack([self.world.place("left_foot"), self.world.place("right_foot")], axis=1)

    def loads(self):
        """Force under each foot in N."""
        return np.stack([
            np.linalg.norm(self.world.read(f"{s}_floor")[:, 0], axis=1) for s in ("left", "right")
        ], axis=1)

    def fallen(self):
        pose = self.world.pose
        return (pose[:, 2] < FALL_HEIGHT) | (projected_gravity(pose[:, 3:7])[:, 2] > FALL_GRAVITY_Z)

    def errors(self):
        pose, row = self.world.pose, self.library.row(self.move, self.move_step)
        goal, library = self.library.pose[row], self.library
        guard, _, point = self.wanted(pose, self.order)
        away = np.stack([goal[:, 0] + self.anchor - pose[:, 0], -pose[:, 1]], axis=1)
        feet = library.feet[row].copy()
        feet[:, :, 0] += self.anchor[:, None]
        return {
            "joints": pose[:, 7:36] - goal[:, 7:36],
            "gravity": projected_gravity(pose[:, 3:7]) - library.gravity[row],
            "yaw": yaw_angle(pose[:, 3:7]) - library.yaw[row],
            "place": away,
            "height": pose[:, 2] - goal[:, 2],
            "guard": guard - self.world.place("chain0"),
            "point": point - self.world.place("chain4"),
            "feet": feet - self.feet,
        }

    def observation(self):
        pose, motion, e = self.world.pose, self.world.motion, self.errors()
        steps = self.library.length[self.move]
        progress = np.where(self.move == HOLD, 0.0, self.move_step / np.maximum(steps - 1, 1))
        steel = self.world.read("steel", slice(None))[..., 0] > 0
        return np.concatenate([
            motion[:, 3:6],
            projected_gravity(pose[:, 3:7]),
            motion[:, :3],
            e["yaw"][:, None],
            pose[:, 2:3] - 0.66,
            e["place"],
            e["joints"],
            0.1 * motion[:, 6:35],
            self.previous,
            np.eye(4)[self.move],
            np.stack([np.sin(np.pi * progress), np.cos(np.pi * progress), progress], axis=1),
            self.ask - ON_GUARD,
            self.order - ON_GUARD,
            e["guard"],
            e["point"],
            0.2 * self.tip_speed,
            e["feet"][:, :, :2].reshape(self.count, 4),
            self.loads() / 300.0,
            steel.mean(axis=1, keepdims=True),
        ], axis=1).astype(np.float32)

    # One control step

    def step(self, action):
        """20 ms for everybody. Returns the parts that training and the tactics need."""
        action = np.clip(np.asarray(action, dtype=np.float64), -ACTION_CLIP, ACTION_CLIP)
        reach = ASK_SPEED * CONTROL_DT
        self.order += np.clip(self.ask - self.order, -reach, reach)
        self.move_step += 1
        over = self.move_step >= self.library.length[self.move]
        self.move_step = np.where(over, self.library.length[self.move] - 1, self.move_step)
        row = self.library.row(self.move, self.move_step)
        base = self.library.pose[row, 7:36] + self.push[row]
        trunk, turn = self.world.trunk()
        arm = self._arm_angles(self.world.pose, self.order, trunk, turn)
        # The damping of the motors would hold back a moving arm, so part of it is added here.
        lead = ARM_LEAD * (arm - self.last_arm) / CONTROL_DT * self.arm_damping
        self.last_arm = arm
        base[:, SWORD_ARM] = arm + self.weight(arm, turn) + lead
        self.targets = np.clip(base + ACTION_SCALE * action, self.world.low, self.world.high)
        self.world.advance(self.targets)
        feet, tip = self._feet(), self.world.place("chain4")
        moved = (feet - self.feet)[:, :, :2] / CONTROL_DT
        self.feet, self.tip_speed, self.tip = feet, (tip - self.tip) / CONTROL_DT, tip
        change = np.sum((action - self.previous) ** 2, axis=1)
        self.previous = action.copy()
        return change, moved


class MoveTraining(Movers):
    """Random orders, for learning to move."""

    def __init__(self, bouts, threads=1):
        super().__init__(bouts, threads)
        self.rng = np.random.default_rng(0)
        self.steps = np.zeros(bouts, dtype=int)
        self.wait, self.keep = np.zeros(self.count, dtype=int), np.zeros(self.count, dtype=int)
        self.stop_on_fall = True

    def reset(self, seeds, which=None):
        """Start again. `which` holds fencers, and a bout always starts with both of them."""
        bouts = np.arange(self.world.bouts) if which is None else np.unique(np.asarray(which) % self.world.bouts)
        k = len(bouts)
        self.rng = np.random.default_rng([int(s) for s in np.atleast_1d(seeds)[:64]])
        rng = self.rng
        move = rng.choice(4, (k, 2), p=[0.4, 0.15, 0.15, 0.3])
        step = (rng.uniform(size=(k, 2)) * self.library.length[move]).astype(int)
        self.place(bouts, rng.uniform(1.5, 3.2, k), rng.uniform(-1, 1, k), move, step,
                   self._asks(k * 2).reshape(k, 2, 5), rng.uniform(-1, 1, (k, 2, 35)))
        self.steps[bouts] = 0
        ids = np.concatenate([bouts, bouts + self.world.bouts])
        self.wait[ids], self.keep[ids] = rng.integers(0, 30, 2 * k), rng.integers(5, 40, 2 * k)
        return self.observation()

    def _asks(self, k):
        """Half of the orders are anywhere, the other half near the normal guard."""
        wide = self.rng.uniform(LOW, HIGH, (k, 5))
        near = ON_GUARD + self.rng.normal(0, [0.06, 0.06, 0.05, 0.08, 0.08], (k, 5))
        return np.clip(np.where(self.rng.uniform(size=(k, 1)) < 0.5, wide, near), LOW, HIGH)

    def _give_orders(self):
        rng, n = self.rng, self.count
        self.wait -= 1
        self.keep -= 1
        gap = np.tile(-(self.world.pose[: n // 2, 0] + self.world.pose[n // 2 :, 0]), 2)
        free = np.nonzero(self.ready() & (self.wait <= 0))[0]
        if len(free):
            draw = rng.uniform(size=len(free))
            normal = np.select([draw < 0.25, draw < 0.45, draw < 0.65], [HOLD, ADVANCE, RETREAT], LUNGE)
            close = np.where(draw < 0.85, RETREAT, HOLD)
            far = np.where(draw < 0.7, ADVANCE, np.where(draw < 0.85, HOLD, LUNGE))
            move = np.where(gap[free] < 1.25, close, np.where(gap[free] > 2.7, far, normal))
            self.command(free, move)
            self.wait[free] = np.where(move == HOLD, rng.integers(5, 40, len(free)), 0)
            lunges = free[(move == LUNGE) & (rng.uniform(size=len(free)) < 0.7)]
            if len(lunges):
                # Most lunges come with a stretched arm, as they should.
                ask = self._asks(len(lunges))
                ask[:, 0] = rng.uniform(0.58, HIGH[0], len(lunges))
                ask[:, 1] = rng.uniform(-0.15, 0.08, len(lunges))
                ask[:, 2] = rng.uniform(0.80, 1.05, len(lunges))
                self.ask[lunges], self.keep[lunges] = ask, 32
        new = np.nonzero(self.keep <= 0)[0]
        if len(new):
            self.ask[new] = self._asks(len(new))
            self.keep[new] = rng.integers(6, 45, len(new))

    def step(self, action):
        self._give_orders()
        change, moved = super().step(action)
        self.steps += 1
        fell, world = self.fallen(), self.world
        reward, parts = move_reward(
            self.errors(), change, world.motor_torque(self.targets) / world.torque, moved, self.loads(),
            self.library.in_air[self.library.row(self.move, self.move_step)],
            (world.read("bump", slice(None))[..., 0] > 0).mean(axis=1),
            np.maximum(0.0, np.maximum(world.pose[:, 7:36] - world.high, world.low - world.pose[:, 7:36]) + 0.04),
            world.motion,
        )
        reward = reward - FALL_COST * fell
        n = world.bouts
        ended = fell[:n] | fell[n:] | (self.steps >= MAX_STEPS)
        done = np.tile(ended, 2)
        # The one who is still standing did nothing wrong, so its future still counts.
        info = {"fell": fell, "timeout": done & ~fell, "distance": np.zeros(self.count), "parts": parts}
        return self.observation(), reward, done, info
