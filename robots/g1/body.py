"""Unitree G1 body: joint limits, torque limits, and PD control."""

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
SCENE_PATH = ROOT / "scene.xml"
STAND_KEY = "stand"

LEG_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

# PD gains used after the Menagerie position actuators are turned into torque motors.
# Ankles stay stiff enough to hold the crouch. Torque limits still clip the command.
KP = {
    "hip": 150.0,
    "knee": 200.0,
    "ankle": 300.0,
    "waist": 200.0,
    "shoulder": 40.0,
    "elbow": 40.0,
    "wrist": 20.0,
}
KD = {
    "hip": 4.0,
    "knee": 5.0,
    "ankle": 6.0,
    "waist": 5.0,
    "shoulder": 1.0,
    "elbow": 1.0,
    "wrist": 0.5,
}

# Bent-knee stance. The Menagerie stand keyframe keeps the legs straight, which does not step.
CROUCH = {
    "left_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363,
    "right_hip_pitch_joint": -0.312,
    "right_knee_joint": 0.669,
    "right_ankle_pitch_joint": -0.363,
}
CROUCH_HEIGHT = 0.755


def _gain_key(joint_name):
    if "hip" in joint_name:
        return "hip"
    if "knee" in joint_name:
        return "knee"
    if "ankle" in joint_name:
        return "ankle"
    if "waist" in joint_name:
        return "waist"
    if "shoulder" in joint_name:
        return "shoulder"
    if "elbow" in joint_name:
        return "elbow"
    return "wrist"


def load_model(servo=False):
    """Load the pinned scene with every motor clipped to its torque limit.

    servo=False: plain torque motors. The control input is a torque.
    servo=True: the control input is a target angle, and MuJoCo computes
    kp * (target - angle) - kd * speed and clips it to the motor limit. This is
    the same control law as G1Body.pd_torque, evaluated at every physics step.
    """
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    force_range = model.actuator_forcerange.copy()
    for i in range(model.nu):
        joint = model.actuator_trnid[i, 0]
        key = _gain_key(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint))
        model.actuator_gaintype[i] = int(mujoco.mjtGain.mjGAIN_FIXED)
        model.actuator_gainprm[i, :] = 0.0
        model.actuator_biasprm[i, :] = 0.0
        model.actuator_ctrllimited[i] = 1
        if servo:
            model.actuator_biastype[i] = int(mujoco.mjtBias.mjBIAS_AFFINE)
            model.actuator_gainprm[i, 0] = KP[key]
            model.actuator_biasprm[i, 1] = -KP[key]
            model.actuator_biasprm[i, 2] = -KD[key]
            model.actuator_ctrlrange[i] = model.jnt_range[joint]
        else:
            model.actuator_biastype[i] = int(mujoco.mjtBias.mjBIAS_NONE)
            model.actuator_gainprm[i, 0] = 1.0
            model.actuator_ctrlrange[i] = force_range[i]
        model.actuator_forcelimited[i] = 1
        model.actuator_forcerange[i] = force_range[i]
    model.opt.timestep = 0.002
    # Mesh colliders snag during a step. Feet and floor stay collidable.
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        is_foot = (
            model.geom_type[geom_id] == int(mujoco.mjtGeom.mjGEOM_SPHERE)
            and model.geom_priority[geom_id] == 1
        )
        if name == "floor" or is_foot:
            continue
        model.geom_contype[geom_id] = 0
        model.geom_conaffinity[geom_id] = 0
    # Keep the Menagerie ranges, and make the joint stops stiff. A limb
    # thrown into a stop at full torque still passes it by about 0.1 rad.
    for j in range(model.njnt):
        if model.jnt_limited[j]:
            model.jnt_solref[j] = (0.004, 1.0)
            model.jnt_solimp[j, 0] = 0.99
            model.jnt_solimp[j, 1] = 0.999
    return model


class G1Body:
    def __init__(self, servo=False, model=None):
        self.model = load_model(servo=servo) if model is None else model
        self.data = mujoco.MjData(self.model)
        self.joint_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            for j in range(1, self.model.njnt)
        ]
        if len(self.joint_names) != 29 or self.model.nu != 29:
            raise RuntimeError("Expected the 29-DoF G1.")
        self.qpos_adr = np.array(
            [self.model.jnt_qposadr[self._joint_id(name)] for name in self.joint_names]
        )
        self.dof_adr = np.array(
            [self.model.jnt_dofadr[self._joint_id(name)] for name in self.joint_names]
        )
        self.joint_low = np.array(
            [self.model.jnt_range[self._joint_id(name), 0] for name in self.joint_names]
        )
        self.joint_high = np.array(
            [self.model.jnt_range[self._joint_id(name), 1] for name in self.joint_names]
        )
        self.foot_geoms = np.array(
            [g for g in range(self.model.ngeom) if self.model.geom_priority[g] == 1]
        )
        if len(self.foot_geoms) != 8:
            raise RuntimeError("Expected four contact spheres per foot.")
        self.foot_radius = float(self.model.geom_size[self.foot_geoms[0], 0])
        self.torque_low = self.model.actuator_forcerange[:, 0].copy()
        self.torque_high = self.model.actuator_forcerange[:, 1].copy()
        self.kp = np.array([KP[_gain_key(name)] for name in self.joint_names])
        self.kd = np.array([KD[_gain_key(name)] for name in self.joint_names])
        self.leg_index = np.array([self.joint_names.index(name) for name in LEG_JOINTS])
        source = self.model if model is None else load_model()
        key_id = mujoco.mj_name2id(source, mujoco.mjtObj.mjOBJ_KEY, STAND_KEY)
        if key_id < 0:
            raise RuntimeError("Missing stand keyframe.")
        self.stand_key = key_id
        self.stand_qpos = source.key_qpos[key_id].copy()
        self.stand_joints = self.stand_qpos[self.qpos_adr].copy()
        for name, value in CROUCH.items():
            self.stand_joints[self.joint_names.index(name)] = value
        self.stand_qpos[self.qpos_adr] = self.stand_joints
        self.stand_qpos[2] = CROUCH_HEIGHT

    def _joint_id(self, name):
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

    def reset(self, seed=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.stand_qpos
        if seed is not None:
            rng = np.random.default_rng(seed)
            noise = rng.uniform(-0.01, 0.01, size=29)
            joints = np.clip(
                self.stand_joints + noise, self.joint_low, self.joint_high
            )
            self.data.qpos[self.qpos_adr] = joints
        mujoco.mj_forward(self.model, self.data)

    def joint_positions(self):
        return self.data.qpos[self.qpos_adr].copy()

    def joint_velocities(self):
        return self.data.qvel[self.dof_adr].copy()

    def clip_targets(self, targets):
        return np.clip(targets, self.joint_low, self.joint_high)

    def clip_torque(self, torque):
        return np.clip(torque, self.torque_low, self.torque_high)

    def pd_torque(self, targets):
        targets = self.clip_targets(np.asarray(targets, dtype=np.float64))
        torque = self.kp * (targets - self.joint_positions()) - self.kd * self.joint_velocities()
        return self.clip_torque(torque)

    def apply_targets(self, targets):
        self.data.ctrl[:] = self.pd_torque(targets)

    def apply_raw_torque(self, torque):
        """Apply a torque command after the motor limit. Used by the limit test."""
        self.data.ctrl[:] = self.clip_torque(np.asarray(torque, dtype=np.float64))

    def step_physics(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def pelvis_height(self):
        return float(self.data.qpos[2])

    def pelvis_quat(self):
        return self.data.qpos[3:7].copy()

    def forward_speed(self):
        return float(self.data.qvel[0])

    def lateral_speed(self):
        return float(self.data.qvel[1])

    def yaw_rate(self):
        return float(self.data.qvel[5])

    def angular_velocity(self):
        return self.data.qvel[3:6].copy()

    def actuator_force(self):
        return self.data.actuator_force.copy()
