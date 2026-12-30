"""The G1 with a javelin in its right hand.

Compared with the walking robot, five things are added so that a throw stays physical:

- the motors lose force as they get faster and have none left at the top speed
  from Unitree's robot description, so no joint can whip faster than the real one
- the joints of the arms and the waist stop where a person's would
- arms, legs, torso, and head collide, so the robot cannot move through itself
- the javelin is a free body with weight and inertia that collides with the robot
- the hand holds the shaft in a grip that lets it pivot a little, as fingers do,
  and that can be opened once
"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robots.g1.web_model import web_xml

# Top speed in rad/s and torque in Nm, from g1_29dof_rev_1_0.urdf by Unitree.
TOP_SPEED = {
    "hip_pitch": 32.0, "hip_roll": 20.0, "hip_yaw": 32.0, "knee": 20.0,
    "ankle_pitch": 30.0, "ankle_roll": 30.0,
    "waist_yaw": 32.0, "waist_roll": 30.0, "waist_pitch": 30.0,
    "shoulder_pitch": 37.0, "shoulder_roll": 37.0, "shoulder_yaw": 37.0, "elbow": 37.0,
    "wrist_roll": 37.0, "wrist_pitch": 22.0, "wrist_yaw": 22.0,
}
# The description gives these joints less torque than the Menagerie model does.
WEAKER = {"ankle_pitch": 35.0, "ankle_roll": 35.0, "waist_roll": 35.0, "waist_pitch": 35.0}

# The G1 can turn these joints farther than a person can. Radians.
HUMAN_RANGE = {
    "waist_yaw": (-0.9, 0.9),
    "elbow": (-0.95, 1.50),  # 1.57 is a straight arm
    "wrist_roll": (-1.5, 1.5),
    "wrist_pitch": (-0.5, 0.5),  # sideways
    "wrist_yaw": (-1.2, 1.2),  # bending
}

# A 400 g youth javelin.
MASS = 0.4
LENGTH = 1.85
TIP = 0.78  # m from the grip, which is also the center of mass, to the tip
TAIL = LENGTH - TIP
RADIUS = 0.011
SOFT_TIP = 0.16  # m of the point that can enter the ground
# The shaft is thicker around the grip, so its inertia is below that of an even rod.
INERTIA = 0.75 * MASS * LENGTH**2 / 12

# Where the shaft crosses the right palm, in the frame of the hand.
# x runs along the fingers, y comes out of the palm, z points to the thumb.
GRIP_POINT = np.array([0.100, 0.044, 0.004])
# The tip points back over the wrist, turned from the forearm towards the little finger.
GRIP_REST = np.radians(50)
GRIP_RANGE = np.radians([8, 115])
GRIP_SIDE = np.radians(12)
GRIP_STIFFNESS = 1.0  # Nm per rad that the fingers can hold against
GRIP_DAMPING = 0.08

# Simple shapes around the body, in the frame of each body: ends and radius of a capsule.
SHAPES = {
    "torso": ("torso_link", (0.008, -0.045, 0.13, 0.008, 0.045, 0.13), 0.075),
    "chest": ("torso_link", (0.008, -0.045, 0.23, 0.008, 0.045, 0.23), 0.075),
    "head": ("torso_link", (0.008, 0.0, 0.36, 0.008, 0.0, 0.41), 0.076),
    "pelvis": ("pelvis", (0.0, -0.04, -0.07, 0.0, 0.04, -0.07), 0.065),
}
for _side, _palm in (("left", -1), ("right", 1)):
    SHAPES.update({
        f"{_side}_thigh": (f"{_side}_hip_yaw_link", (-0.03, 0, -0.03, 0.0, 0, -0.19), 0.045),
        f"{_side}_shin": (f"{_side}_knee_link", (0.01, 0, 0.0, 0.0, 0, -0.27), 0.040),
        f"{_side}_foot": (f"{_side}_ankle_roll_link", (-0.035, 0, -0.008, 0.112, 0, -0.008), 0.026),
        f"{_side}_upper_arm": (f"{_side}_shoulder_yaw_link", (0, 0, -0.08, 0, 0, 0.0), 0.036),
        f"{_side}_forearm": (f"{_side}_elbow_link", (0.02, 0, -0.01, 0.17, 0, -0.01), 0.031),
        f"{_side}_hand": (
            f"{_side}_wrist_yaw_link",
            (0.055, 0.005 * _palm, 0.005, 0.135, 0.01 * _palm, 0.005),
            0.032,
        ),
    })


def body_pairs():
    """Every two parts that could run into each other."""
    pairs = []
    for side, other in (("left", "right"), ("right", "left")):
        for part in ("forearm", "hand"):
            for target in ("torso", "chest", "head", "pelvis", "left_thigh", "right_thigh"):
                pairs.append((f"{side}_{part}", target))
        pairs.append((f"{side}_upper_arm", "head"))
        pairs.append((f"{side}_shin", f"{other}_foot"))
        pairs.append((f"{side}_hand", f"{other}_forearm"))
        pairs.append((f"{side}_hand", f"{other}_upper_arm"))
    for part in ("thigh", "shin", "foot", "forearm", "hand"):
        pairs.append((f"left_{part}", f"right_{part}"))
    return pairs


# The shaft lies against the right hand, and the grip decides how close it can get to the forearm.
JAVELIN_TOUCHES = [name for name in SHAPES if name not in ("right_hand", "right_forearm")]


def _numbers(values):
    return " ".join(f"{float(v):.10g}" for v in np.atleast_1d(values))


def _short(joint):
    return joint.removesuffix("_joint").removeprefix("left_").removeprefix("right_")


def top_speeds(model):
    """Top speed of each of the 29 motors, in the order of the joints."""
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, 30)]
    return np.array([TOP_SPEED[_short(name)] for name in names])


def grip_quat():
    """Rest orientation of the javelin in the right hand. Its x axis points to the tip."""
    tip = np.array([-np.cos(GRIP_REST), 0.0, -np.sin(GRIP_REST)])
    side = np.array([0.0, 1.0, 0.0])
    axes = np.stack([tip, side, np.cross(tip, side)], axis=1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, axes.ravel())
    return quat


def athlete_root(shapes=SHAPES):
    """The G1 with motors that fade with speed, human joint stops, and simple body shapes."""
    root = ET.fromstring(web_xml())
    bodies = {body.get("name"): body for body in root.iter("body")}
    for body in bodies.values():
        for geom in body.findall("geom"):
            if geom.get("contype") == "2":
                body.remove(geom)
    for name, (body, ends, radius) in shapes.items():
        ET.SubElement(
            bodies[body], "geom", name=name, type="capsule", fromto=_numbers(ends),
            size=_numbers(radius), mass="0", group="4", conaffinity="0",
            contype="0" if name.endswith("foot") else "2",
        )
    actuators = {a.get("joint"): a for a in root.find("actuator")}
    for joint in root.iter("joint"):
        name = joint.get("name")
        if name not in actuators:
            continue
        kind, motor = _short(name), actuators[name]
        torque = float(motor.get("forcerange").split()[1])
        torque = min(torque, WEAKER.get(kind, torque))
        motor.set("forcerange", _numbers([-torque, torque]))
        # Resistance grows with the cube of the speed and equals the motor torque at top speed.
        joint.set("damping", _numbers([0.0, 0.0, torque / TOP_SPEED[kind] ** 3]))
        if kind in HUMAN_RANGE:
            joint.set("range", _numbers(HUMAN_RANGE[kind]))
            motor.set("ctrlrange", _numbers(HUMAN_RANGE[kind]))
    return root


def thrower_xml():
    root = athlete_root()
    bodies = {body.get("name"): body for body in root.iter("body")}

    # The fingers: a tiny body that can pivot against a soft spring.
    grip = ET.SubElement(
        bodies["right_wrist_yaw_link"], "body", name="grip",
        pos=_numbers(GRIP_POINT), quat=_numbers(grip_quat()),
    )
    ET.SubElement(grip, "inertial", pos="0 0 0", mass="0.001", diaginertia="2e-5 2e-5 2e-5")
    for name, axis, low, high in (
        ("grip_turn", "0 -1 0", GRIP_RANGE[0] - GRIP_REST, GRIP_RANGE[1] - GRIP_REST),
        ("grip_side", "0 0 1", -GRIP_SIDE, GRIP_SIDE),
    ):
        ET.SubElement(
            grip, "joint", name=name, type="hinge", axis=axis, limited="true",
            range=_numbers([low, high]), stiffness=_numbers(GRIP_STIFFNESS),
            damping=_numbers(GRIP_DAMPING), armature="0.0005", solreflimit="0.008 1",
        )

    javelin = ET.SubElement(root.find("worldbody"), "body", name="javelin", pos="0 0 2")
    ET.SubElement(javelin, "freejoint", name="javelin")
    ET.SubElement(
        javelin, "inertial", pos="0 0 0", mass=_numbers(MASS),
        diaginertia=_numbers([MASS * RADIUS**2 / 2, INERTIA, INERTIA]),
    )
    ET.SubElement(
        javelin, "geom", name="shaft", type="capsule", size=_numbers(RADIUS), mass="0",
        fromto=_numbers([-TAIL, 0, 0, TIP - SOFT_TIP, 0, 0]), contype="2", conaffinity="0",
        friction="0.5",
    )
    contact = ET.SubElement(root, "contact")
    for a, b in body_pairs():
        ET.SubElement(contact, "pair", geom1=a, geom2=b, condim="3", solref="0.006 1")
    for name in JAVELIN_TOUCHES:
        ET.SubElement(contact, "pair", geom1="shaft", geom2=name, condim="3", solref="0.006 1")
    ET.SubElement(
        ET.SubElement(root, "equality"), "weld", name="grip", body1="grip", body2="javelin",
        relpose="0 0 0 1 0 0 0", solref="0.005 1", solimp="0.99 0.999 0.001",
    )
    ET.indent(root, " ")
    return ET.tostring(root, encoding="unicode")
