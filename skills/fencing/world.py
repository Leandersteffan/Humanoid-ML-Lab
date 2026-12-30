"""Many bouts at once: the physics, what each fencer feels, and who touched whom.

Every fencer lives in its own frame: x points at the opponent and y to its left, so the
same policy can fence on both sides. Arrays hold all fencers "a" first, then all "b".
The opponent of fencer i is therefore fencer (i + bouts) modulo (2 * bouts).
"""

import mujoco
import numpy as np
from mujoco import rollout

from skills.fencing.model import TIMESTEP, bout_model
from skills.fencing.motion import CONTROL_DT
from skills.fencing.steel import passed_through
from skills.javelin.model import TOP_SPEED, _short

STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS
PHYSICS_STEPS = int(round(CONTROL_DT / TIMESTEP))
TOUCH_FORCE = 0.750 * 9.81  # N on the button, the weight from the official test
TOUCH_STEPS = 2  # ms that the button has to stay down
QPOS, QVEL = 42, 41  # numbers per fencer
HALF_TURN = np.array([-1.0, -1.0, 1.0])


def half_turn(quat):
    """Orientation seen after turning the world by 180 degrees about the vertical."""
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack([-z, -y, x, w], axis=-1)


def matrix(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(*quat.shape[:-1], 3, 3)


class World:
    def __init__(self, bouts, threads=1):
        self.model = model = bout_model()
        self.bouts, self.count = bouts, 2 * bouts
        self.datas = [mujoco.MjData(model) for _ in range(threads)]
        self.runner = rollout.Rollout(nthread=threads if threads > 1 else 0)
        self.start = np.zeros(model.nq)
        self.state = np.zeros((bouts, mujoco.mj_stateSize(model, STATE)))
        self.warm = np.zeros((bouts, model.nv))
        self.low, self.high = model.jnt_range[1:30].T.copy()
        self.torque = model.actuator_forcerange[:29, 1].copy()
        names = [model.joint(j).name[2:] for j in range(1, 30)]
        self.names = names
        self.top_speed = np.array([TOP_SPEED[_short(name)] for name in names])
        self.gain = model.actuator_gainprm[:29, 0].copy()
        self.bias = model.actuator_biasprm[:29, 1:3].copy()
        self.sensor = {}
        for i in range(model.nsensor):
            name, first = model.sensor(i).name, model.sensor_adr[i]
            self.sensor[name] = slice(first, first + model.sensor_dim[i])
        self.reading = np.zeros((bouts, PHYSICS_STEPS, model.nsensordata))
        self.pose, self.motion = np.zeros((self.count, QPOS)), np.zeros((self.count, QVEL))
        self.passes = 0  # times a blade jumped through a blade, which must not happen

    # Reading the simulation

    def read(self, name, steps=slice(-1, None)):
        """A sensor for all fencers, shaped (fencers, physics steps, values)."""
        return np.concatenate([self.reading[:, steps, self.sensor[f"{s}_{name}"]] for s in "ab"])

    def place(self, name, steps=None):
        """A position in the fencer's own frame."""
        value = self.read(name, slice(-1, None) if steps is None else steps).copy()
        value[self.bouts :] *= HALF_TURN
        return value[:, 0] if steps is None else value

    def trunk(self):
        quat = self.read("trunk_turn")[:, 0].copy()
        quat[self.bouts :] = half_turn(quat[self.bouts :])
        return self.place("trunk"), matrix(quat)

    def _own_frame(self):
        nq = self.model.nq
        qpos, qvel = self.state[:, 1 : 1 + nq], self.state[:, 1 + nq : 1 + nq + self.model.nv]
        n = self.bouts
        self.pose[:n], self.pose[n:] = qpos[:, :QPOS], qpos[:, QPOS:]
        self.motion[:n], self.motion[n:] = qvel[:, :QVEL], qvel[:, QVEL:]
        self.pose[n:, :3] *= HALF_TURN
        self.pose[n:, 3:7] = half_turn(self.pose[n:, 3:7])
        self.motion[n:, :3] *= HALF_TURN

    def across(self, value):
        """The same quantity of the opponent, still in the opponent's own frame."""
        return np.concatenate([value[self.bouts :], value[: self.bouts]])

    def seen(self, place):
        """Positions of the opponent, seen from the fencer's own frame."""
        return self.across(place) * HALF_TURN

    # Moving it

    def put(self, which, pose, motion):
        """Start the bouts in `which`. pose and motion hold both fencers in their own frames."""
        data, model = self.datas[0], self.model
        for i, bout in enumerate(which):
            mujoco.mj_resetData(model, data)
            for k, (q, v) in enumerate(zip(pose[i], motion[i])):
                q, v = q.copy(), v.copy()
                if k:
                    q[:3], v[:3], q[3:7] = q[:3] * HALF_TURN, v[:3] * HALF_TURN, half_turn(q[3:7])
                data.qpos[QPOS * k : QPOS * (k + 1)], data.qvel[QVEL * k : QVEL * (k + 1)] = q, v
            mujoco.mj_forward(model, data)
            mujoco.mj_getState(model, data, self.state[bout], STATE)
            self.warm[bout] = 0.0
            self.reading[bout] = data.sensordata
        self._own_frame()

    def advance(self, targets):
        """20 ms of physics with the same target angles, one row of 29 per fencer."""
        control = np.concatenate([targets[: self.bouts], targets[self.bouts :]], axis=1)
        control = np.repeat(control[:, None], PHYSICS_STEPS, axis=1)
        states, self.reading = self.runner.rollout(
            self.model, self.datas, self.state, control, initial_warmstart=self.warm
        )
        self.state = states[:, -1].copy()
        self._own_frame()
        self.passes += int(self.jumps().sum())

    # The referee

    def pressure(self):
        """Force along the blade on each button, for every physics step."""
        hit, aim = self.read("hit", slice(None)), self.read("aim", slice(None))
        force, frame = hit[..., :3], hit[..., 4:10]
        across = np.cross(frame[..., :3], frame[..., 3:])
        world = force[..., :1] * frame[..., :3] + force[..., 1:2] * frame[..., 3:] + force[..., 2:3] * across
        return np.abs((world * aim).sum(-1))

    def touches(self):
        """First physics step at which each button has been down long enough, or -1."""
        down = self.pressure() >= TOUCH_FORCE
        held = down[:, 1:] & down[:, :-1]
        return np.where(held.any(axis=1), held.argmax(axis=1) + 1, -1)

    def chains(self):
        """Both blades as five points, for every physics step, in the frame of the world."""
        return [
            np.stack([self.reading[..., self.sensor[f"{s}_chain{i}"]] for i in range(5)], axis=2)
            for s in "ab"
        ]

    def jumps(self):
        a, b = self.chains()
        near = np.abs(a[:, 0, 0, 0] - b[:, 0, 0, 0]) < 1.7
        found = np.zeros(self.bouts, dtype=bool)
        if near.any():
            a, b = a[near], b[near]
            found[near] = passed_through((a[:, :-1], b[:, :-1]), (a[:, 1:], b[:, 1:])).any(axis=1)
        return found

    def motor_torque(self, targets):
        """What each motor gives, before its speed-dependent loss. For checks and rewards."""
        joints, speed = self.pose[:, 7:36], self.motion[:, 6:35]
        wanted = self.gain * targets + self.bias[:, 0] * joints + self.bias[:, 1] * speed
        return np.clip(wanted, -self.torque, self.torque)


