"""Which angles does the sword arm need to bring the guard here and aim the blade there?

A small network answers this. It is fitted once, before any training, by comparing where its
answers put the guard and the blade with where they should be. It knows nothing about fencing. Its answer is only a starting point: the robot corrects
it, because gravity, motion, and the other blade push the arm around.

    python -m skills.fencing.arm
"""

import mujoco
import numpy as np
import torch
import torch.nn as nn

from skills.catalog import ROOT
from skills.fencing.model import bout_model
from skills.fencing.motion import MOVES, SWORD_ARM, footwork

FILE = ROOT / "artifacts" / "fencing" / "arm.npz"
WIDTH, STEPS = 96, 7000
JOINTS = np.arange(22, 29)  # the seven joints of the right arm
# The arm on guard, in degrees: shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw.
# The elbow is bent and points down, the thumb is on top.
ON_GUARD = np.radians(SWORD_ARM)

# What may be asked for, from the hips of a robot that faces the opponent: the place of the
# guard (forward, left, height above the ground) and how far the point is left of and above it.
LOW = np.array([0.28, -0.30, 0.66, -0.45, -0.45])
HIGH = np.array([0.72, 0.24, 1.10, 0.45, 0.40])


def blade_direction(left, up):
    ahead = np.sqrt(np.maximum(1.0 - left**2 - up**2, 0.05))
    v = np.stack([ahead, left, up], axis=-1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Chain:
    """Position of the guard and direction of the blade for many arm angles at once."""

    def __init__(self, model):
        chain, body = [], model.body("a_epee").id
        trunk = model.body("a_torso_link").id
        while body != trunk:
            joint = model.body_jntadr[body] if model.body_jntnum[body] else -1
            chain.insert(0, (body, joint))
            body = model.body_parentid[body]
        tensor = lambda v: torch.tensor(np.array(v), dtype=torch.float32)
        self.links = []
        for body, joint in chain:
            turn = np.zeros(9)
            mujoco.mju_quat2Mat(turn, model.body_quat[body])
            cross = None
            if joint >= 0:
                x, y, z = model.jnt_axis[joint]
                cross = tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            self.links.append((tensor(model.body_pos[body]), tensor(turn.reshape(3, 3)), cross))
        self.low, self.high = (tensor(v) for v in model.jnt_range[1 + JOINTS].T)

    def __call__(self, q):
        turn, place, k = torch.eye(3).expand(len(q), 3, 3), torch.zeros(len(q), 3), 0
        for pos, fixed, cross in self.links:
            place = place + turn @ pos
            turn = turn @ fixed
            if cross is not None:
                s, c = torch.sin(q[:, k])[:, None, None], torch.cos(q[:, k])[:, None, None]
                turn = turn @ (torch.eye(3) + s * cross + (1 - c) * cross @ cross)
                k += 1
        return place, turn[:, :, 0]


class ArmNet:
    """Three layers. Input: guard and blade direction in the frame of the trunk."""

    def __init__(self, file=FILE):
        saved = np.load(file)
        self.layers = [saved[k] for k in ("w0", "b0", "w1", "b1", "w2", "b2")]
        self.middle, self.half = saved["middle"], saved["half"]

    def __call__(self, guard, blade):
        w0, b0, w1, b1, w2, b2 = self.layers
        x = np.concatenate([guard, blade], axis=-1)
        return self.middle + self.half * np.tanh(np.tanh(np.tanh(x @ w0.T + b0) @ w1.T + b1) @ w2.T + b2)


class Weight:
    """The torque each arm motor needs just to hold arm and épée up, for many arms at once.

    A motor that is only told an angle sags until its spring carries the load. With a stretched
    arm the point would hang 40 cm too low. Real robot arms work this torque out from the masses
    and add it, and so does this one.
    """

    def __init__(self, model):
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        ids = model.jnt_bodyid[1 + JOINTS]
        parents = np.concatenate([[model.body("a_torso_link").id], ids[:-1]])
        self.links = []
        for body, parent, joint in zip(ids, parents, 1 + JOINTS):
            above, turn = data.xmat[parent].reshape(3, 3), data.xmat[body].reshape(3, 3)
            x, y, z = model.jnt_axis[joint]
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            # Everything that is fixed to this link, up to the next motor. The blade counts as straight.
            members = [b for b in range(model.nbody) if self._carrier(model, b, ids) == body]
            mass = model.body_mass[members]
            center = (mass @ data.xipos[members]) / mass.sum()
            self.links.append((above.T @ (data.xpos[body] - data.xpos[parent]), above.T @ turn, cross,
                               np.array([x, y, z]), mass.sum(), turn.T @ (center - data.xpos[body])))
        self.stiffness = model.actuator_gainprm[JOINTS, 0]

    @staticmethod
    def _carrier(model, body, ids):
        while body and body not in ids:
            body = model.body_parentid[body]
        return body

    def __call__(self, q, turn):
        """How far each target angle has to lie beyond the wanted angle. `turn` is that of the trunk."""
        place, axes, spots, centers, masses = np.zeros((len(q), 3)), [], [], [], []
        for k, (pos, fixed, cross, axis, mass, center) in enumerate(self.links):
            place = place + turn @ pos
            sin, cos = np.sin(q[:, k])[:, None, None], np.cos(q[:, k])[:, None, None]
            turn = turn @ fixed @ (np.eye(3) + sin * cross + (1 - cos) * cross @ cross)
            axes.append(turn @ axis)
            spots.append(place)
            centers.append(place + turn @ center)
            masses.append(mass)
        torque, load, pull = np.zeros_like(q), 0.0, np.zeros((len(q), 3))
        for k in reversed(range(len(axes))):
            load += masses[k]
            pull = pull + masses[k] * centers[k]
            lever = pull - load * spots[k]
            # Torque against gravity about this axis: axis . (lever x up) * g
            torque[:, k] = 9.81 * (axes[k][:, 0] * lever[:, 1] - axes[k][:, 1] * lever[:, 0])
        return torque / self.stiffness


def trunk_frames(rng, count):
    """Trunk positions and orientations as they occur in the footwork, with some wobble."""
    model = bout_model()
    data = mujoco.MjData(model)
    trunk = model.body("a_torso_link").id
    frames = []
    for move in MOVES:
        for pose in footwork()[move]["poses"]:
            data.qpos[:36] = pose
            mujoco.mj_kinematics(model, data)
            frames.append((data.xpos[trunk] - [pose[0], pose[1], 0], data.xmat[trunk].reshape(3, 3).copy()))
    pick = rng.integers(0, len(frames), count)
    place, turn = np.array([f[0] for f in frames])[pick], np.array([f[1] for f in frames])[pick]
    for axis, size in ((0, 0.1), (1, 0.12), (2, 0.2)):
        angle = rng.normal(0, size, count)
        c, s, r = np.cos(angle), np.sin(angle), np.tile(np.eye(3), (count, 1, 1))
        i, j = (axis + 1) % 3, (axis + 2) % 3
        r[:, i, i], r[:, i, j], r[:, j, i], r[:, j, j] = c, -s, s, c
        turn = r @ turn
    return place + rng.normal(0, 0.015, (count, 3)), turn


def targets(rng, count):
    ask = rng.uniform(LOW, HIGH, (count, 5))
    place, turn = trunk_frames(rng, count)
    guard = np.einsum("nji,nj->ni", turn, ask[:, :3] - place)
    blade = np.einsum("nji,nj->ni", turn, blade_direction(ask[:, 3] / 0.76, ask[:, 4] / 0.76))
    return guard, blade


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    chain = Chain(bout_model())
    middle, half = (chain.high + chain.low) / 2, (chain.high - chain.low) / 2 - 0.03
    net = nn.Sequential(nn.Linear(6, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 7))
    rest = torch.tensor(ON_GUARD, dtype=torch.float32)
    with torch.no_grad():
        net[-1].weight *= 0.1
        net[-1].bias.copy_(torch.atanh((rest - middle) / half))
    guard, blade = (torch.tensor(v, dtype=torch.float32) for v in targets(rng, 100_000))
    x = torch.cat([guard, blade], 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=2e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS)
    for _ in range(STEPS):
        pick = torch.randint(0, 95_000, (512,))
        q = middle + half * torch.tanh(net(x[pick]))
        place, now = chain(q)
        # The guard and the blade have to be right. Beyond that, stay close to the on-guard arm.
        loss = (
            (place - guard[pick]).pow(2).sum(1).mean() + 0.12 * (now - blade[pick]).pow(2).sum(1).mean()
            + 4e-4 * (q - rest).pow(2).sum(1).mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    FILE.parent.mkdir(parents=True, exist_ok=True)
    parts = [p.detach().numpy() for p in net.parameters()]
    np.savez(FILE, middle=middle.numpy(), half=half.numpy(), **dict(zip(("w0", "b0", "w1", "b1", "w2", "b2"), parts)))
    test = slice(95_000, None)
    q = ArmNet()(guard[test].numpy(), blade[test].numpy())
    place, now = chain(torch.tensor(q, dtype=torch.float32))
    miss = (place - guard[test]).norm(dim=1).numpy() * 1000
    angle = np.degrees(np.arccos(np.clip((now * blade[test]).sum(1).numpy(), -1, 1)))
    print(f"guard off by {np.median(miss):.0f} mm (90%: {np.quantile(miss, 0.9):.0f}), "
          f"blade by {np.median(angle):.1f} deg (90%: {np.quantile(angle, 0.9):.0f})")
    print("on average", np.degrees(q.mean(0)).round(), "spread", np.degrees(q.std(0)).round())


if __name__ == "__main__":
    main()
