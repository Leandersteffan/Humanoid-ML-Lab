"""Two G1s with an épée each, in one simulation.

The body has the same motor and joint limits as for the javelin. New here:

- each blade bends. It is made of four stiff pieces joined by springs, tuned with the
  official test: 200 g near the point bend the blade by 4.5 to 7 cm
- blades meet blades, guards, bodies, and the floor, and the bodies meet each other
- a sensor in each point reads the force on the button a thousand times per second

The first robot is called "a" and faces along +x, the second is "b" and faces it.
"""

import copy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from skills.javelin.model import SHAPES, _numbers, athlete_root, body_pairs

SIDES = ("a", "b")
TIMESTEP = 0.001

# A size 0 épée, the length for children under about ten. The robot is 1.3 m tall.
BLADE = 0.76  # m from the guard to the point
HANDLE_MASS = 0.33  # guard, grip, and nut
PIECES = ((0.0, 0.055), (0.16, 0.035), (0.36, 0.025), (0.56, 0.015))  # start in m, mass in kg
BEND = (3.0, 2.0, 1.0)  # how stiff the three springs are, compared with each other
BEND_STIFFNESS = 8.1  # Nm per rad of the softest spring
BEND_DAMPING = 0.006
BLADE_RADIUS = (0.007, 0.006, 0.005, 0.004)
BUTTON = 0.005  # radius of the point
GUARD_RADIUS = 0.055
# Blades stop each other this many meters before they touch. Without it, thin blades that
# meet at more than 8 m/s can jump through each other between two physics steps.
STEEL_MARGIN = 0.004
# Where the handle sits in the right palm, in the frame of the hand. x runs along the fingers.
GRIP_POINT = np.array([0.075, 0.040, 0.004])
GUARD_AHEAD = 0.075  # m from the middle of the handle to the guard

# Damping of the motors in the sword arm, in Nm per rad/s. With the soft setting used for the
# other skills (1 and 0.5) a stretched arm with an épée keeps swinging for seconds.
ARM_DAMPING, WRIST_DAMPING = 5.0, 1.5

# The waist is open in the shapes used for the javelin. A point must not slip in there.
FENCER_SHAPES = {**SHAPES, "waist": ("torso_link", (0.0, -0.03, 0.03, 0.0, 0.03, 0.03), 0.062)}

# Collision bits. Everything of a robot can meet everything of the other one and the floor.
BODY, BLADES, POINTS = {"a": 4, "b": 8}, {"a": 16, "b": 32}, {"a": 64, "b": 128}
# The own blade may not pass through these parts either.
OWN_TOUCHES = ("left_hand", "left_forearm", "torso", "head", "left_thigh", "right_thigh",
               "left_shin", "right_shin", "right_foot")


def _add_epee(hand, side):
    other = "b" if side == "a" else "a"
    meets = {"contype": str(BLADES[side]), "conaffinity": str(BODY[other] | BLADES[other]),
             "friction": "0.3", "solref": "0.002 1", "margin": _numbers(STEEL_MARGIN), "mass": "0"}
    epee = ET.SubElement(hand, "body", name="epee", pos=_numbers(GRIP_POINT + [GUARD_AHEAD, 0, 0]))
    ET.SubElement(epee, "inertial", pos="-0.03 0 0", mass=_numbers(HANDLE_MASS),
                  diaginertia="3e-4 4e-4 4e-4")
    ET.SubElement(epee, "geom", name="guard", type="cylinder", size=_numbers([GUARD_RADIUS, 0.012]),
                  zaxis="1 0 0", **meets)
    ET.SubElement(epee, "site", name="guard", size="0.005")
    parent, starts = epee, [start for start, _ in PIECES] + [BLADE]
    for i, (start, mass) in enumerate(PIECES):
        length = starts[i + 1] - start
        piece = ET.SubElement(parent, "body", name=f"blade{i}",
                              pos=_numbers([start - (starts[i - 1] if i else 0.0), 0, 0]))
        thin = mass * length**2 / 12
        ET.SubElement(piece, "inertial", pos=_numbers([length / 2, 0, 0]), mass=_numbers(mass),
                      diaginertia=_numbers([1e-6, thin, thin]))
        if i:
            for name, axis in (("up", "0 1 0"), ("side", "0 0 1")):
                ET.SubElement(piece, "joint", name=f"bend{i}_{name}", type="hinge", axis=axis,
                              stiffness=_numbers(BEND_STIFFNESS * BEND[i - 1]),
                              damping=_numbers(BEND_DAMPING * BEND[i - 1]), armature="2e-6",
                              limited="false")
        end = length - (BUTTON if i == 3 else 0.0)
        ET.SubElement(piece, "geom", name=f"blade{i}", type="capsule", size=_numbers(BLADE_RADIUS[i]),
                      fromto=_numbers([0.012 if i == 0 else 0, 0, 0, end - 0.004 * (i == 3), 0, 0]), **meets)
        parent = piece
    tip = [starts[4] - starts[3] - BUTTON, 0, 0]
    # The point itself only meets bodies and the floor. The piece behind it meets the guard and
    # the other blade, so the hit sensor cannot mistake those for a touch.
    ET.SubElement(parent, "geom", name="point", type="sphere", size=_numbers(BUTTON),
                  pos=_numbers(tip), **{
                      **meets, "friction": "0.8", "margin": "0", "contype": str(POINTS[side]), "conaffinity": str(BODY[other])})
    ET.SubElement(parent, "site", name="point", size="0.004", pos=_numbers(tip))


def _rename(element, side):
    for part in element.iter():
        for key in ("name", "joint", "geom1", "geom2", "site", "body1", "body2", "geom", "objname", "subtree2"):
            if key in part.attrib:
                part.set(key, f"{side}_{part.get(key)}")
    return element


def _add_sensors(sensors, side, other):
    """What is measured after every single physics step."""

    def add(kind, name, **what):
        ET.SubElement(sensors, kind, name=f"{side}_{name}", **what)

    def touching(name, data, reduce="maxforce", **what):
        add("contact", name, data=data, reduce=reduce, num="1", **what)

    touching("hit", "force dist normal tangent", geom1=f"{side}_point", subtree2=f"{other}_pelvis")
    add("framexaxis", "aim", objtype="site", objname=f"{side}_point")
    # The blade as five points: guard, three springs, tip.
    add("framepos", "chain0", objtype="site", objname=f"{side}_guard")
    for i in (1, 2, 3):
        add("framepos", f"chain{i}", objtype="xbody", objname=f"{side}_blade{i}")
    add("framepos", "chain4", objtype="site", objname=f"{side}_point")
    add("framepos", "trunk", objtype="xbody", objname=f"{side}_torso_link")
    add("framequat", "trunk_turn", objtype="xbody", objname=f"{side}_torso_link")
    for foot in ("left", "right"):
        body = f"{side}_{foot}_ankle_roll_link"
        add("framepos", f"{foot}_foot", objtype="xbody", objname=body)
        touching(f"{foot}_floor", "force", reduce="netforce", body1=body, geom2="floor")
    touching("steel", "found force", subtree1=f"{side}_epee", subtree2=f"{other}_epee")
    touching("bump", "found force dist", subtree1=f"{side}_pelvis", subtree2=f"{side}_pelvis")
    touching("crash", "found force dist", subtree1=f"{side}_pelvis", subtree2=f"{other}_pelvis")
    touching("floor", "found force", subtree1=f"{side}_torso_link", geom2="floor")


def bout_xml():
    source = athlete_root(FENCER_SHAPES)
    root = copy.deepcopy(source)
    world, motors = root.find("worldbody"), root.find("actuator")
    pelvis = next(body for body in world.findall("body") if body.get("name") == "pelvis")
    template_motors = list(motors)
    world.remove(pelvis)
    for motor in template_motors:
        motors.remove(motor)
    contact, sensors = ET.SubElement(root, "contact"), ET.SubElement(root, "sensor")
    option = root.find("option")
    option.set("timestep", _numbers(TIMESTEP))
    for geom in world.findall("geom"):
        if geom.get("name") == "floor":
            geom.set("conaffinity", str(3 | sum(BLADES.values()) | sum(POINTS.values())))
    for side in SIDES:
        robot = copy.deepcopy(pelvis)
        bodies = {body.get("name"): body for body in robot.iter("body")}
        _add_epee(bodies["right_wrist_yaw_link"], side)
        for geom in robot.iter("geom"):
            if geom.get("name") in FENCER_SHAPES:
                # Bit 2 is the floor for a fallen body, the rest is for the opponent.
                fall = 0 if geom.get("name").endswith("foot") else 2
                other = "b" if side == "a" else "a"
                geom.set("contype", str(fall | BODY[side]))
                geom.set("conaffinity", str(BODY[other]))
                geom.set("solref", "0.004 1")
        world.append(_rename(robot, side))
        for motor in template_motors:
            motor = copy.deepcopy(motor)
            if motor.get("joint").startswith(("right_shoulder", "right_elbow", "right_wrist")):
                spring = motor.get("biasprm").split()
                spring[2] = _numbers(-(WRIST_DAMPING if "wrist" in motor.get("joint") else ARM_DAMPING))
                motor.set("biasprm", " ".join(spring))
            motors.append(_rename(motor, side))
        for one, two in body_pairs():
            ET.SubElement(contact, "pair", geom1=f"{side}_{one}", geom2=f"{side}_{two}",
                          condim="3", solref="0.006 1")
        for piece in ("blade1", "blade2", "blade3", "point"):
            for part in OWN_TOUCHES:
                ET.SubElement(contact, "pair", geom1=f"{side}_{piece}", geom2=f"{side}_{part}",
                              condim="3", solref="0.004 1")
    for side in SIDES:
        _add_sensors(sensors, side, "b" if side == "a" else "a")
    ET.indent(root, " ")
    return ET.tostring(root, encoding="unicode")


def bout_model():
    return mujoco.MjModel.from_xml_string(bout_xml())
