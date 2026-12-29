"""One javelin throw: draw back, step, throw, and stay on the feet behind the line.

ThrowBatch steps many robots at once, like the walking environment does. The hand
opens at a fixed moment of the movement. From then on the javelin is on its own:
only gravity, the air, and the ground act on it.
"""

from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from skills.javelin.flight import (
    PHYSICS_STEPS,
    STICK_ANGLE,
    STICK_DEPTH,
    air_force,
    predict_landing,
    rotate,
    shaft_direction,
)
from skills.javelin.model import TAIL, TIP, thrower_xml, top_speeds
from skills.javelin.motion import CONTROL_DT, RELEASE_TIME, sketch
from skills.javelin.reward import FALL_COST, release_reward, throw_reward
from skills.locomotion.env import projected_gravity, yaw_angle

MAX_STEPS = 200  # 4 s
RELEASE_STEP = int(round(RELEASE_TIME / CONTROL_DT))
# The throw is paid once the javelin has cleared the robot, so brushing the body costs distance.
PAY_STEP = RELEASE_STEP + 10
SWING_STEP = 45  # the left foot is down, and the lean of the trunk counts from here
LINE = 0.90  # m in front of the starting point
FALL_HEIGHT = 0.45
FALL_GRAVITY_Z = -0.5
ACTION_CLIP = 4.0
# Radians of target angle per unit of action. The arms get more, because their motors
# need a larger error to reach full torque.
ACTION_SCALE = np.concatenate([np.full(12, 0.25), np.full(3, 0.2), np.full(4, 0.3),
                               np.full(3, 0.3), np.full(4, 0.5), np.full(3, 0.4)])
LEGS, WAIST = np.arange(0, 12), np.arange(12, 15)
LEFT_ARM, RIGHT_ARM = np.arange(15, 22), np.arange(22, 29)
FREE_ARM = (1.00, 1.45)  # s during which the throwing arm may leave the sketch
CLOCK = np.linspace(0.0, 2.7, 10)  # soft clock marks the policy can see
JAVELIN_Q, JAVELIN_V = slice(38, 45), slice(37, 43)


class Sketch:
    """The example throw as positions and speeds of the whole simulation."""

    def __init__(self, model):
        poses = sketch()["poses"]
        count = len(poses)
        data = mujoco.MjData(model)
        self.qpos = np.zeros((count, model.nq))
        self.qvel = np.zeros((count, model.nv))
        self.tip = np.zeros((count, 3))
        self.feet = np.zeros((count, 2, 3))
        feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        grip = model.body("grip").id
        for i, pose in enumerate(poses):
            data.qpos[:] = 0.0
            data.qpos[:37] = pose
            data.qpos[41] = 1.0
            mujoco.mj_kinematics(model, data)
            data.qpos[JAVELIN_Q] = np.concatenate([data.xpos[grip], data.xquat[grip]])
            self.qpos[i] = data.qpos
            self.feet[i] = data.xpos[feet]
            self.tip[i] = shaft_direction(data.xquat[grip])
        for i in range(count):
            a, b = max(i - 1, 0), min(i + 1, count - 1)
            mujoco.mj_differentiatePos(
                model, self.qvel[i], (b - a) * CONTROL_DT, self.qpos[a], self.qpos[b]
            )
        self.joints = self.qpos[:, 7:36]


class ThrowBatch:
    # angular velocity 3, gravity 3, velocity 3, yaw 1, height 1, place 2, joint errors 29,
    # joint speeds 29, previous action 29, clock 11, holding 1, and until the javelin has
    # cleared the robot its direction 3 and speed 3, foot contact 2
    observation_size = 120
    action_size = 29

    def __init__(self, count, threads=1, start_noise=1.0, random_start=0.0, stop_on_fall=True):
        self.model = mujoco.MjModel.from_xml_string(thrower_xml())
        self.sketch = Sketch(self.model)
        self.count, self.start_noise = count, start_noise
        self.random_start, self.stop_on_fall = random_start, stop_on_fall
        self.datas = [mujoco.MjData(self.model) for _ in range(count)]
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.chunks = np.array_split(np.arange(count), min(count, threads * 2))
        model = self.model
        self.low, self.high = model.jnt_range[1:30].T.copy()
        self.torque = model.actuator_forcerange[:, 1].copy()
        self.top_speed = top_speeds(model)
        self.foot_geoms = np.array([g for g in range(model.ngeom) if model.geom_priority[g] == 1])
        self.foot_radius = float(model.geom_size[self.foot_geoms[0], 0])
        self.foot_bodies = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.javelin_body = model.body("javelin").id
        self.trunk_body = model.body("torso_link").id
        self.floor = model.geom("floor").id
        self.shaft = model.geom("shaft").id
        self.qpos, self.qvel = np.zeros((count, model.nq)), np.zeros((count, model.nv))
        self.force = np.zeros((count, model.nu))
        self.ankles = np.zeros((count, 2, 3))
        self.spheres = np.zeros((count, 8, 3))
        self.bump = np.zeros(count)
        self.air = np.zeros((count, 6))
        self.targets = np.zeros((count, 29))
        self.steps = np.zeros(count, dtype=np.int64)
        self.held = np.zeros(count, dtype=bool)
        self.stuck = np.zeros(count, dtype=bool)
        self.landed = np.zeros(count, dtype=bool)
        self.mark = np.zeros((count, 2))
        self.tip_first = np.zeros(count, dtype=bool)
        self.release_speed = np.zeros(count)
        self.upright = np.ones(count)  # height of the trunk's own up direction
        self.lean = np.zeros(count)  # largest angle from vertical during the throw
        self.previous_action = np.zeros((count, 29))
        self.foot_xy = np.zeros((count, 2, 2))

    # Start

    def reset(self, seeds, which=None):
        """Start the robots in `which` (all by default). One seed per robot."""
        which = np.arange(self.count) if which is None else np.asarray(which)
        for i, seed in zip(which, seeds):
            rng = np.random.default_rng(int(seed))
            data, noise = self.datas[i], self.start_noise
            start = 0
            if rng.uniform() < self.random_start:
                start = int(rng.integers(0, 160))
            mujoco.mj_resetData(self.model, data)
            data.qpos[:] = self.sketch.qpos[start]
            data.qvel[:] = self.sketch.qvel[start] if start else 0.0
            joints = data.qpos[7:36] + noise * rng.uniform(-0.04, 0.04, 29)
            data.qpos[7:36] = np.clip(joints, self.low, self.high)
            data.qpos[2] += noise * 0.008
            data.qvel[0:3] += noise * rng.uniform(-0.12, 0.12, 3) * (1.0, 1.0, 0.3)
            data.qvel[3:6] += noise * rng.uniform(-0.12, 0.12, 3)
            data.qvel[6:35] += noise * rng.uniform(-0.15, 0.15, 29)
            self.steps[i] = start
            self.held[i] = start < RELEASE_STEP
            data.eq_active[0] = int(self.held[i])
            self.stuck[i] = self.landed[i] = not self.held[i]
            if self.held[i]:
                self._put_in_hand(data)
            else:
                # Thrown before this start: it already sticks in the ground.
                tilt = np.radians(35) / 2
                data.qpos[JAVELIN_Q] = 9.0, 0.0, 0.42, np.cos(tilt), 0.0, np.sin(tilt), 0.0
                data.qvel[JAVELIN_V] = 0.0
            mujoco.mj_forward(self.model, data)
            self._gather(i)
        self.mark[which], self.tip_first[which], self.release_speed[which] = 0.0, False, 0.0
        self.lean[which] = 0.0
        self.previous_action[which] = 0.0
        self.foot_xy[which] = self.ankles[which, :, :2]
        return self.observation()

    def _put_in_hand(self, data):
        """Place the javelin exactly in the grip, moving with the hand."""
        mujoco.mj_forward(self.model, data)
        grip = data.body("grip")
        data.qpos[JAVELIN_Q] = np.concatenate([grip.xpos, grip.xquat])
        motion = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_XBODY, grip.id, motion, 0)
        turn = grip.xmat.reshape(3, 3)
        data.qvel[JAVELIN_V] = np.concatenate([motion[3:], turn.T @ motion[:3]])

    # State

    def _gather(self, i):
        data = self.datas[i]
        self.qpos[i], self.qvel[i], self.force[i] = data.qpos, data.qvel, data.actuator_force
        self.ankles[i] = data.xpos[self.foot_bodies]
        self.upright[i] = data.xmat[self.trunk_body, 8]
        self.spheres[i] = data.geom_xpos[self.foot_geoms]
        if data.ncon:
            geoms = data.contact.geom
            own = (geoms != self.floor).all(axis=1)
            self.bump[i] = float(np.sum(data.contact.dist[own] < 0.0))
        else:
            self.bump[i] = 0.0

    def _run_chunk(self, chunk):
        for i in chunk:
            data = self.datas[i]
            data.ctrl[:] = self.targets[i]
            data.xfrc_applied[self.javelin_body] = self.air[i]
            mujoco.mj_step(self.model, data, PHYSICS_STEPS)
            if self.stuck[i]:
                data.qpos[JAVELIN_Q], data.qvel[JAVELIN_V] = self.qpos[i, JAVELIN_Q], 0.0
            # Positions of the bodies belong to the state after the last physics step.
            mujoco.mj_kinematics(self.model, data)
            self._gather(i)

    def foot_contact(self):
        lowest = self.spheres[:, :, 2].reshape(self.count, 2, 4).min(axis=2)
        return lowest - self.foot_radius <= 0.0

    def toes(self):
        """How far forward the front of each foot reaches."""
        return self.spheres[:, :, 0].reshape(self.count, 2, 4).max(axis=2) + self.foot_radius

    def fallen(self):
        gravity = projected_gravity(self.qpos[:, 3:7])
        return (self.qpos[:, 2] < FALL_HEIGHT) | (gravity[:, 2] > FALL_GRAVITY_Z)

    def observation(self):
        yaw = yaw_angle(self.qpos[:, 3:7])
        cos, sin = np.cos(yaw), np.sin(yaw)

        def local(v):
            return np.stack(
                [cos * v[:, 0] + sin * v[:, 1], cos * v[:, 1] - sin * v[:, 0], v[:, 2]], axis=1
            )

        now = np.minimum(self.steps, MAX_STEPS)
        clock = now * CONTROL_DT
        held = self.held[:, None].astype(np.float64)
        near = (self.steps < PAY_STEP)[:, None].astype(np.float64)
        return np.concatenate(
            [
                self.qvel[:, 3:6],
                projected_gravity(self.qpos[:, 3:7]),
                local(self.qvel[:, 0:3]),
                yaw[:, None],
                self.qpos[:, 2:3] - 0.75,
                self.qpos[:, 0:2] - self.sketch.qpos[now, 0:2],
                self.qpos[:, 7:36] - self.sketch.joints[now],
                0.1 * self.qvel[:, 6:35],
                self.previous_action,
                clock[:, None] / 4.0,
                np.exp(-((clock[:, None] - CLOCK) / 0.15) ** 2),
                held,
                near * shaft_direction(self.qpos[:, 41:45]),
                near * self.qvel[:, 37:40],
                self.foot_contact().astype(np.float64),
            ],
            axis=1,
        ).astype(np.float32)

    # One control step

    def targets_from_action(self, action):
        ahead = np.minimum(self.steps + 1, MAX_STEPS)
        return np.clip(self.sketch.joints[ahead] + ACTION_SCALE * action, self.low, self.high)

    def step(self, action):
        """Advance every robot by 0.02 s. The caller resets robots that are done."""
        action = np.clip(np.asarray(action, dtype=np.float64), -ACTION_CLIP, ACTION_CLIP)
        self.targets = self.targets_from_action(action)
        bonus, thrown = np.zeros(self.count), np.zeros(self.count, dtype=bool)
        for i in np.nonzero(self.held & (self.steps >= RELEASE_STEP))[0]:
            self.held[i] = False
            self.datas[i].eq_active[0] = 0
            self.release_speed[i] = np.linalg.norm(self.qvel[i, 37:40])
            thrown[i] = True
        flying = ~self.held & ~self.stuck
        self.air[:] = 0.0
        if flying.any():
            force, torque = air_force(
                self.qpos[flying, 41:45], self.qvel[flying, 37:40], self.qvel[flying, 40:43]
            )
            self.air[flying] = np.concatenate([force, torque], axis=1)
        if self.pool is None:
            self._run_chunk(range(self.count))
        else:
            list(self.pool.map(self._run_chunk, self.chunks))
        self._land()
        self.steps += 1
        swinging = (self.steps >= SWING_STEP) & (self.steps <= PAY_STEP)
        lean = np.arccos(np.clip(self.upright, -1.0, 1.0))
        self.lean = np.where(swinging, np.maximum(self.lean, lean), self.lean)
        fell = self.fallen()
        for i in np.nonzero((self.steps == PAY_STEP) & (self.release_speed > 0) & ~fell)[0]:
            bonus[i] = self._pay(i)

        now = np.minimum(self.steps, MAX_STEPS)
        clock = now * CONTROL_DT
        goal, joints = self.sketch.qpos[now], self.qpos[:, 7:36]
        off = joints - goal[:, 7:36]
        own = projected_gravity(self.qpos[:, 3:7]) - projected_gravity(goal[:, 3:7])
        turn = yaw_angle(self.qpos[:, 3:7]) - yaw_angle(goal[:, 3:7])
        contact = self.foot_contact()
        feet_moved = np.sum((self.ankles[:, :, :2] - self.foot_xy) ** 2, axis=2) / CONTROL_DT**2
        self.foot_xy = self.ankles[:, :, :2].copy()
        loose = (clock > FREE_ARM[0]) & (clock < FREE_ARM[1])
        toes = self.toes().max(axis=1)
        errors = {
            "pose": np.sum(off[:, LEGS] ** 2, axis=1) + np.sum(off[:, LEFT_ARM] ** 2, axis=1),
            "arm": np.sum(off[:, RIGHT_ARM] ** 2, axis=1) * np.where(loose, 0.15, 1.0),
            "trunk": np.sum(own**2, axis=1) + 0.5 * turn**2 + 0.5 * np.sum(off[:, WAIST] ** 2, axis=1),
            "place": np.sum((self.qpos[:, :3] - goal[:, :3]) ** 2, axis=1),
            "feet": np.sum((self.ankles - self.sketch.feet[now]) ** 2, axis=(1, 2)),
            "aim": np.sum((shaft_direction(self.qpos[:, 41:45]) - self.sketch.tip[now]) ** 2, axis=1),
        }
        near = np.maximum(0.0, np.maximum(joints - self.high + 0.05, self.low + 0.05 - joints))
        reward, parts = throw_reward(
            errors,
            held=self.held.astype(np.float64),
            resting=(clock > 2.7).astype(np.float64),
            action_change=np.sum((action - self.previous_action) ** 2, axis=1),
            torque_share=self.force / self.torque,
            slip=np.sum(contact * feet_moved, axis=1),
            bump=np.minimum(self.bump, 4.0),
            stop=np.sum(near, axis=1),
            joint_speed=np.sum(self.qvel[:, 6:35] ** 2, axis=1),
            over_line=np.maximum(0.0, toes - LINE + 0.05),
        )
        parts["throw"] = bonus
        self.previous_action = action.copy()
        reward = reward + bonus - FALL_COST * fell
        timeout = self.steps >= MAX_STEPS
        done = (fell | timeout) if self.stop_on_fall else timeout
        info = {
            "fell": fell,
            "timeout": timeout & ~fell,
            "thrown": thrown,
            "distance": self.mark[:, 0] - LINE,
            "tip_first": self.tip_first.copy(),
            "release_speed": self.release_speed.copy(),
            "toes": toes,
            "bump": self.bump.copy(),
            "parts": parts,
        }
        return self.observation(), reward, done, info

    # The javelin after the hand has opened

    def _pay(self, i):
        """Reward for the distance this javelin is about to reach."""
        if self.landed[i]:
            return release_reward(self.mark[i, 0] - LINE, 0.0, self.mark[i, 1], self.lean[i])
        landing = predict_landing(self.qpos[i, JAVELIN_Q], self.qvel[i, JAVELIN_V])
        nose_down = 1.0 / (1.0 + np.exp(landing["angle"] / np.radians(6)))
        return release_reward(landing["mark"][0] - LINE, nose_down, landing["mark"][1], self.lean[i])

    def _land(self):
        """Write down where the javelin really touched the ground, and let the tip stick."""
        for i in np.nonzero(~self.held & ~self.stuck)[0]:
            axis = shaft_direction(self.qpos[i, 41:45])
            tip, tail = self.qpos[i, 38:41] + TIP * axis, self.qpos[i, 38:41] - TAIL * axis
            if not self.landed[i] and min(tip[2], tail[2]) <= 0.0:
                self.landed[i] = True
                self.mark[i] = tip[:2] if tip[2] <= tail[2] else tail[:2]
                self.tip_first[i] = tip[2] <= tail[2]
            if tip[2] <= -STICK_DEPTH and np.arcsin(np.clip(axis[2], -1, 1)) < -STICK_ANGLE:
                self.stuck[i] = True
                self.qvel[i, JAVELIN_V] = 0.0
                self.datas[i].qvel[JAVELIN_V] = 0.0
