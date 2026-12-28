"""G1 walk task: stand, then walk forward at 0.5 m/s."""

import math

import numpy as np

from robots.g1.body import G1Body
from skills.walk.reward import TARGET_SPEED, walk_reward

PHYSICS_STEPS = 10  # 0.002 s * 10 = 50 Hz
MAX_STEPS = 1000  # 20 s
ACTION_SCALE = 0.16
FALL_HEIGHT = 0.45
FALL_GRAVITY_Z = -0.45
COMMAND = np.array([TARGET_SPEED, 0.0, 0.0], dtype=np.float64)

# Stepping prior. The policy learns a residual on top of these leg targets.
# The prior alone takes a few steps and then falls, so an untrained policy is not a walk.
GAIT_SHIFT_STEPS = 32
GAIT_LIFT_STEPS = 14
GAIT_PLACE_STEPS = 14
GAIT_SHIFT = 0.065
GAIT_KNEE = 0.68
GAIT_SWING = 0.34
GAIT_ABDUCT = 0.46
GAIT_STANCE = 0.08
GAIT_ANKLE_BIAS = -0.025
GAIT_HIP_BIAS = -0.02
GAIT_YAW_GAIN = 0.2


def _yaw(quat):
    w, x, y, z = quat
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def projected_gravity(quat):
    """Gravity direction in the body frame. Upright is about (0, 0, -1)."""
    w, x, y, z = quat
    return np.array(
        [
            2.0 * (-z * x + w * y),
            -2.0 * (z * y + w * x),
            1.0 - 2.0 * (w * w + z * z),
        ],
        dtype=np.float64,
    )


class WalkEnv:
    observation_size = 3 + 3 + 3 + 29 + 29 + 12 + 3 + 1 + 1 + 1
    action_size = 12

    def __init__(self):
        self.body = G1Body()
        self.steps = 0
        self.prev_action = np.zeros(self.action_size, dtype=np.float64)
        self.prev_joint_vel = np.zeros(29, dtype=np.float64)
        self.start_x = 0.0
        self.seed = None
        self._reset_gait()

    def _reset_gait(self):
        self.gait_mode = "shift"
        self.gait_support = 1
        self.gait_phase = 0

    def reset(self, seed=None):
        self.seed = seed
        self.body.reset(seed=seed)
        self.steps = 0
        self.prev_action[:] = 0.0
        self.prev_joint_vel = self.body.joint_velocities()
        self.start_x = float(self.body.data.qpos[0])
        self._reset_gait()
        return self.observation()

    def _gait_lengths(self):
        if self.gait_mode == "shift":
            return GAIT_SHIFT_STEPS
        if self.gait_mode == "lift":
            return GAIT_LIFT_STEPS
        return GAIT_PLACE_STEPS

    def observation(self):
        gravity = projected_gravity(self.body.pelvis_quat())
        joints = self.body.joint_positions() - self.body.stand_joints
        mode_id = {"shift": 0.0, "lift": 1.0, "place": 2.0}[self.gait_mode]
        phase_frac = self.gait_phase / max(1, self._gait_lengths())
        obs = np.concatenate(
            [
                self.body.angular_velocity(),
                gravity,
                COMMAND,
                joints,
                self.body.joint_velocities(),
                self.prev_action,
                [float(self.gait_support), mode_id, phase_frac],
                [self.body.pelvis_height() - 0.755],
                [self.body.forward_speed()],
                [self.body.lateral_speed()],
            ]
        )
        return obs.astype(np.float32)

    def reference_offset(self):
        """Stepping prior. The policy adds the balance residual."""
        length = self._gait_lengths()
        u = min(1.0, (self.gait_phase + 1) / length)
        support = self.gait_support
        left_lift = 0.0
        right_lift = 0.0
        left_hip = 0.0
        right_hip = 0.0
        if self.gait_mode == "shift":
            previous = -support
            shift = previous + (support - previous) * u
        elif self.gait_mode == "lift":
            shift = float(support)
            if support > 0:
                left_lift = u
                left_hip = -GAIT_SWING * u
                right_hip = GAIT_STANCE * u
            else:
                right_lift = u
                right_hip = -GAIT_SWING * u
                left_hip = GAIT_STANCE * u
        elif self.gait_mode == "place":
            shift = float(support)
            if support > 0:
                left_lift = 1.0 - u
                left_hip = -GAIT_SWING * (1.0 - 0.15 * u)
                right_hip = GAIT_STANCE
            else:
                right_lift = 1.0 - u
                right_hip = -GAIT_SWING * (1.0 - 0.15 * u)
                left_hip = GAIT_STANCE
        # Pitch balance is left to the policy. The prior only supplies the step pattern.
        offset = np.zeros(12, dtype=np.float64)
        # left: hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll
        offset[0] = GAIT_HIP_BIAS + left_hip
        offset[1] = GAIT_SHIFT * shift + GAIT_ABDUCT * left_lift
        offset[3] = GAIT_KNEE * left_lift
        offset[4] = GAIT_ANKLE_BIAS - 0.05 * left_lift
        offset[5] = -0.8 * GAIT_SHIFT * shift
        # right
        offset[6] = GAIT_HIP_BIAS + right_hip
        offset[7] = GAIT_SHIFT * shift - GAIT_ABDUCT * right_lift
        offset[9] = GAIT_KNEE * right_lift
        offset[10] = GAIT_ANKLE_BIAS - 0.05 * right_lift
        offset[11] = -0.8 * GAIT_SHIFT * shift
        # Keep the walk from turning. Positive yaw is corrected by both hips.
        yaw = _yaw(self.body.pelvis_quat())
        offset[2] = -GAIT_YAW_GAIN * yaw
        offset[8] = -GAIT_YAW_GAIN * yaw
        return offset

    def _advance_gait(self):
        self.gait_phase += 1
        if self.gait_phase < self._gait_lengths():
            return
        self.gait_phase = 0
        if self.gait_mode == "shift":
            self.gait_mode = "lift"
        elif self.gait_mode == "lift":
            self.gait_mode = "place"
        else:
            self.gait_mode = "shift"
            self.gait_support = -self.gait_support

    def targets_from_action(self, action, use_reference=True):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        targets = self.body.stand_joints.copy()
        residual = ACTION_SCALE * action
        if use_reference:
            residual = residual + self.reference_offset()
        targets[self.body.leg_index] = self.body.stand_joints[self.body.leg_index] + residual
        return self.body.clip_targets(targets)

    def fallen(self):
        gravity = projected_gravity(self.body.pelvis_quat())
        return self.body.pelvis_height() < FALL_HEIGHT or gravity[2] > FALL_GRAVITY_Z

    def step(self, action, use_reference=True):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        targets = self.targets_from_action(action, use_reference=use_reference)
        torque_peak = 0.0
        limit_hit = False
        accel_acc = np.zeros(29)
        for _ in range(PHYSICS_STEPS):
            torque = self.body.pd_torque(targets)
            self.body.data.ctrl[:] = torque
            self.body.step_physics(1)
            force = self.body.actuator_force()
            torque_peak = max(torque_peak, float(np.max(np.abs(force))))
            limits = np.maximum(np.abs(self.body.torque_high), 1e-6)
            if np.any(np.abs(force) >= limits - 1e-3):
                limit_hit = True
            vel = self.body.joint_velocities()
            accel_acc += (vel - self.prev_joint_vel) / self.body.model.opt.timestep
            self.prev_joint_vel = vel

        self.steps += 1
        if use_reference:
            self._advance_gait()
        self.prev_action = action
        gravity = projected_gravity(self.body.pelvis_quat())
        torque = self.body.actuator_force()
        reward, parts = walk_reward(
            forward_speed=self.body.forward_speed(),
            lateral_speed=self.body.lateral_speed(),
            yaw_rate=self.body.yaw_rate(),
            pelvis_height=self.body.pelvis_height(),
            gravity=gravity,
            torque=torque,
            torque_limit=np.abs(self.body.torque_high),
            joint_acceleration=accel_acc / PHYSICS_STEPS,
        )
        fell = self.fallen()
        timeout = self.steps >= MAX_STEPS
        done = bool(fell or timeout)
        info = {
            "fell": bool(fell),
            "distance": float(self.body.data.qpos[0] - self.start_x),
            "forward_speed": self.body.forward_speed(),
            "torque_limit_hit": bool(limit_hit),
            "torque_peak": torque_peak,
            "parts": parts,
        }
        if fell:
            reward -= 15.0
        if done:
            # A farther episode scores higher, including one that later falls.
            reward += 6.0 * float(info["distance"])
        return self.observation(), float(reward), done, info


def run_episode(policy, seed, use_reference=True):
    env = WalkEnv()
    obs = env.reset(seed=seed)
    total = 0.0
    info = {"fell": False, "distance": 0.0, "forward_speed": 0.0, "torque_limit_hit": False}
    speeds = []
    limit_hit = False
    steps = 0
    done = False
    while not done:
        action = policy(obs)
        obs, reward, done, info = env.step(action, use_reference=use_reference)
        total += reward
        speeds.append(info["forward_speed"])
        limit_hit = limit_hit or info["torque_limit_hit"]
        steps += 1
    return {
        "seed": int(seed),
        "reward": float(total),
        "distance": float(info["distance"]),
        "fell": bool(info["fell"]),
        "mean_forward_speed": float(np.mean(speeds)) if speeds else 0.0,
        "steps": steps,
        "seconds": steps * PHYSICS_STEPS * 0.002,
        "torque_limit_hit": bool(limit_hit),
    }
