"""G1 on its feet: start in a crouched stand, then walk forward or stand still.

WalkBatch steps many robots at once. The physics runs inside MuJoCo on a few
threads, which is what makes training on a laptop CPU practical.
"""

from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from robots.g1.body import G1Body
from skills.locomotion.reward import FALL_COST, STAND_HEIGHT, TARGET_SPEED, walk_reward

PHYSICS_STEPS = 10  # 0.002 s * 10 = 50 Hz
CONTROL_DT = 0.02
MAX_STEPS = 1000  # 20 s
ACTION_SCALE = 0.25  # rad of target angle per unit of action
ACTION_CLIP = 4.0
FALL_HEIGHT = 0.45
FALL_GRAVITY_Z = -0.6

# Stepping rhythm. One full cycle is a left step and a right step.
CYCLE_STEPS = 40  # 0.8 s, so each step takes 0.4 s and covers 0.2 m at 0.5 m/s
SWING_SHARE = 0.42  # the rest of the cycle each foot is on the ground

# Leg order in actions: hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll.
LEG_MIRROR = np.array([6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5])
LEG_SIGN = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0] * 2)


def projected_gravity(quat):
    """Gravity direction in the body frame. Upright is about (0, 0, -1)."""
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.stack(
        [2.0 * (w * y - x * z), -2.0 * (y * z + w * x), 1.0 - 2.0 * (w * w + z * z)],
        axis=-1,
    )


def yaw_angle(quat):
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def swing_profile(phase):
    """Swing amount for the left and right foot. phase runs from 0 to 1."""
    feet = np.stack([phase, phase + 0.5], axis=-1) % 1.0
    inside = feet < SWING_SHARE
    return np.where(inside, np.sin(np.pi * np.minimum(feet / SWING_SHARE, 1.0)), 0.0)


class WalkBatch:
    # angular velocity 3, gravity 3, velocity 3, command 3, yaw 1, height 1,
    # leg angles 12, leg speeds 12, previous action 12, rhythm 2, foot contact 2
    observation_size = 54
    action_size = 12

    def __init__(self, count, threads=1, start_noise=1.0, push_speed=0.0, watch_limits=False,
                 speed=TARGET_SPEED, stepping=True, body=None):
        self.body = body or G1Body(servo=True)
        self.command = np.array([speed, 0.0, 0.0])
        self.stepping = stepping
        self.count = count
        self.start_noise = start_noise
        self.push_speed = push_speed
        self.watch_limits = watch_limits
        self.datas = [mujoco.MjData(self.body.model) for _ in range(count)]
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.chunks = np.array_split(np.arange(count), min(count, threads * 2))
        model = self.body.model
        self.qpos = np.zeros((count, model.nq))
        self.qvel = np.zeros((count, model.nv))
        self.force = np.zeros((count, model.nu))
        self.feet = np.zeros((count, 8, 3))
        self.limit_hit = np.zeros(count, dtype=bool)
        self.targets = np.tile(self.body.stand_joints, (count, 1))
        self.steps = np.zeros(count, dtype=np.int64)
        self.phase_start = np.zeros(count)
        self.previous_action = np.zeros((count, self.action_size))
        self.foot_xy = np.zeros((count, 2, 2))
        self.start_x = np.zeros(count)
        self.push_times = np.full((count, 8), -1)
        self.push_kicks = np.zeros((count, 8, 2))
        self.legs = self.body.leg_index

    # Start and state

    def reset(self, seeds, which=None):
        """Start the robots in `which` (all by default). One seed per robot."""
        which = np.arange(self.count) if which is None else np.asarray(which)
        body = self.body
        for i, seed in zip(which, seeds):
            rng = np.random.default_rng(int(seed))
            data = self.datas[i]
            mujoco.mj_resetData(body.model, data)
            data.qpos[:] = body.stand_qpos
            noise = self.start_noise
            joints = body.stand_joints + noise * rng.uniform(-0.05, 0.05, 29)
            data.qpos[body.qpos_adr] = body.clip_targets(joints)
            data.qpos[2] += noise * 0.01
            data.qvel[0:3] = noise * rng.uniform(-0.15, 0.15, 3) * (1.0, 1.0, 0.3)
            data.qvel[3:6] = noise * rng.uniform(-0.15, 0.15, 3)
            data.qvel[body.dof_adr] = noise * rng.uniform(-0.2, 0.2, 29)
            mujoco.mj_forward(body.model, data)
            self.phase_start[i] = rng.uniform()
            gaps = rng.integers(100, 250, size=8)
            self.push_times[i] = np.cumsum(gaps)
            angle = rng.uniform(0, 2 * np.pi, 8)
            size = self.push_speed * rng.uniform(0.5, 1.0, 8)
            self.push_kicks[i] = np.stack([np.cos(angle), np.sin(angle)], 1) * size[:, None]
            self._gather(i)
            self.start_x[i] = data.qpos[0]
        self.steps[which] = 0
        self.previous_action[which] = 0.0
        self.foot_xy[which] = self._foot_centers()[which, :, :2]
        return self.observation()

    def _gather(self, i):
        data = self.datas[i]
        self.qpos[i] = data.qpos
        self.qvel[i] = data.qvel
        self.force[i] = data.actuator_force
        self.feet[i] = data.geom_xpos[self.body.foot_geoms]

    def _run_chunk(self, chunk):
        model = self.body.model
        limits = self.body.torque_high - 1e-3
        for i in chunk:
            data = self.datas[i]
            data.ctrl[:] = self.targets[i]
            if self.push_speed > 0:
                hit = np.nonzero(self.push_times[i] == self.steps[i])[0]
                if len(hit):
                    data.qvel[0:2] += self.push_kicks[i, hit[0]]
            if self.watch_limits:
                touched = False
                for _ in range(PHYSICS_STEPS):
                    mujoco.mj_step(model, data)
                    touched |= bool(np.any(np.abs(data.actuator_force) >= limits))
                self.limit_hit[i] = touched
            else:
                mujoco.mj_step(model, data, nstep=PHYSICS_STEPS)
            self._gather(i)

    def _foot_centers(self):
        return self.feet.reshape(self.count, 2, 4, 3).mean(axis=2)

    def foot_contact(self):
        """A foot touches the ground when one of its spheres reaches the floor."""
        lowest = self.feet[:, :, 2].reshape(self.count, 2, 4).min(axis=2)
        return lowest - self.body.foot_radius <= 0.0

    def phase(self):
        return (self.phase_start + self.steps / CYCLE_STEPS) % 1.0

    def velocity(self):
        return self.qvel[:, 0:3]

    def fallen(self):
        gravity = projected_gravity(self.qpos[:, 3:7])
        return (self.qpos[:, 2] < FALL_HEIGHT) | (gravity[:, 2] > FALL_GRAVITY_Z)

    def distance(self):
        return self.qpos[:, 0] - self.start_x

    def observation(self):
        yaw = yaw_angle(self.qpos[:, 3:7])
        angle = 2.0 * np.pi * self.phase()
        velocity = self.velocity()
        cos, sin = np.cos(yaw), np.sin(yaw)
        # Velocity and command as seen from the robot's own heading.
        local = np.stack(
            [
                cos * velocity[:, 0] + sin * velocity[:, 1],
                cos * velocity[:, 1] - sin * velocity[:, 0],
                velocity[:, 2],
            ],
            axis=1,
        )
        joints = self.qpos[:, self.body.qpos_adr[self.legs]] - self.body.stand_joints[self.legs]
        return np.concatenate(
            [
                self.qvel[:, 3:6],
                projected_gravity(self.qpos[:, 3:7]),
                local,
                np.tile(self.command, (self.count, 1)),
                yaw[:, None],
                self.qpos[:, 2:3] - STAND_HEIGHT,
                joints,
                self.qvel[:, self.body.dof_adr[self.legs]],
                self.previous_action,
                np.sin(angle)[:, None] * self.stepping,
                np.cos(angle)[:, None] * self.stepping,
                self.foot_contact().astype(np.float64),
            ],
            axis=1,
        ).astype(np.float32)

    # One control step

    def targets_from_action(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -ACTION_CLIP, ACTION_CLIP)
        targets = np.tile(self.body.stand_joints, (self.count, 1))
        targets[:, self.legs] += ACTION_SCALE * action
        return self.body.clip_targets(targets)

    def step(self, action):
        """Advance every robot by 0.02 s. The caller resets robots that are done."""
        action = np.clip(np.asarray(action, dtype=np.float64), -ACTION_CLIP, ACTION_CLIP)
        self.targets = self.targets_from_action(action)
        if self.pool is None:
            self._run_chunk(range(self.count))
        else:
            list(self.pool.map(self._run_chunk, self.chunks))
        self.steps += 1

        centers = self._foot_centers()
        foot_speed = np.linalg.norm(centers[:, :, :2] - self.foot_xy, axis=2) / CONTROL_DT
        self.foot_xy = centers[:, :, :2].copy()
        yaw = yaw_angle(self.qpos[:, 3:7])
        apart = centers[:, 0, :2] - centers[:, 1, :2]
        gap = np.cos(yaw) * apart[:, 1] - np.sin(yaw) * apart[:, 0]
        contact = self.foot_contact()
        leg_angles = self.qpos[:, self.body.qpos_adr[self.legs]]
        reward, parts = walk_reward(
            velocity=self.velocity(),
            command=np.tile(self.command, (self.count, 1)),
            angular_velocity=self.qvel[:, 3:6],
            gravity=projected_gravity(self.qpos[:, 3:7]),
            pelvis_height=self.qpos[:, 2],
            yaw=yaw,
            foot_contact=contact,
            foot_height=centers[:, :, 2] - self.body.foot_radius,
            foot_speed=foot_speed,
            foot_gap=gap,
            swing=swing_profile(self.phase()) * self.stepping,
            hip_side_angles=leg_angles[:, [1, 2, 7, 8]],
            action=action,
            previous_action=self.previous_action,
            torque_share=self.force[:, self.legs] / self.body.torque_high[self.legs],
            leg_speed=self.qvel[:, self.body.dof_adr[self.legs]],
        )
        self.previous_action = action.copy()
        fell = self.fallen()
        timeout = (self.steps >= MAX_STEPS) & ~fell
        reward = reward - FALL_COST * fell
        info = {
            "fell": fell,
            "timeout": timeout,
            "distance": self.distance(),
            "forward_speed": self.qvel[:, 0].copy(),
            "foot_contact": contact,
            "foot_gap": gap,
            "torque_limit_hit": self.limit_hit.copy(),
            "parts": parts,
        }
        return self.observation(), reward, fell | timeout, info


def mirror_observation(obs):
    """The same situation seen in a mirror: left and right swap."""
    out = obs.clone() if hasattr(obs, "clone") else obs.copy()
    flip = [0, 2, 4, 7, 10, 11, 12]  # roll and yaw rate, sideways terms, heading
    out[:, flip] = -obs[:, flip]
    for start in (14, 26, 38):
        block = obs[:, start : start + 12]
        sign = LEG_SIGN if not hasattr(obs, "clone") else obs.new_tensor(LEG_SIGN)
        out[:, start : start + 12] = block[:, LEG_MIRROR] * sign
    out[:, 50:52] = -obs[:, 50:52]  # half a cycle later
    out[:, 52] = obs[:, 53]
    out[:, 53] = obs[:, 52]
    return out


def mirror_action(action):
    sign = LEG_SIGN if not hasattr(action, "clone") else action.new_tensor(LEG_SIGN)
    return action[:, LEG_MIRROR] * sign


def run_episodes(
    policy, seeds, threads=1, start_noise=1.0, push_speed=0.0, max_steps=MAX_STEPS, watch_limits=True,
    speed=TARGET_SPEED, stepping=True,
):
    """Run one episode per seed and measure each robot until its own end."""
    count = len(seeds)
    env = WalkBatch(count, threads, start_noise, push_speed, watch_limits, speed, stepping)
    obs = env.reset(seeds)
    start = env.qpos[:, :2].copy()
    drift = np.zeros(count)
    alive = np.ones(count, dtype=bool)
    steps = np.zeros(count, dtype=np.int64)
    speed_sum = np.zeros(count)
    single = np.zeros(count)
    touchdowns = np.zeros(count, dtype=np.int64)
    air = np.zeros((count, 2), dtype=np.int64)
    min_gap = np.full(count, np.inf)
    limit = np.zeros(count, dtype=bool)
    past_stop = np.zeros(count)
    distance = np.zeros(count)
    fell = np.zeros(count, dtype=bool)
    for _ in range(max_steps):
        obs, _, done, info = env.step(policy(obs))
        contact = info["foot_contact"]
        steps += alive
        speed_sum += alive * info["forward_speed"]
        single += alive * (contact.sum(axis=1) == 1)
        # A step counts when a foot lands after at least 0.1 s off the ground.
        touchdowns += alive * np.sum(contact & (air >= 5), axis=1)
        air = np.where(contact, 0, air + 1)
        min_gap = np.where(alive, np.minimum(min_gap, info["foot_gap"]), min_gap)
        limit |= alive & info["torque_limit_hit"]
        joints = env.qpos[:, env.body.qpos_adr]
        beyond = np.maximum(joints - env.body.joint_high, env.body.joint_low - joints)
        past_stop = np.where(alive, np.maximum(past_stop, beyond.max(axis=1)), past_stop)
        distance = np.where(alive, info["distance"], distance)
        drift = np.where(alive, np.linalg.norm(env.qpos[:, :2] - start, axis=1), drift)
        fell |= alive & info["fell"]
        alive &= ~done
        if not alive.any():
            break
    return [
        {
            "seed": int(seeds[i]),
            "distance": float(distance[i]),
            "drift": float(drift[i]),
            "fell": bool(fell[i]),
            "steps": int(steps[i]),
            "seconds": float(steps[i] * CONTROL_DT),
            "mean_forward_speed": float(speed_sum[i] / steps[i]),
            "one_foot_share": float(single[i] / steps[i]),
            "footsteps": int(touchdowns[i]),
            "min_foot_gap": float(min_gap[i]),
            "torque_limit_hit": bool(limit[i]),
            "joint_past_stop_rad": float(past_stop[i]),
        }
        for i in range(count)
    ]
