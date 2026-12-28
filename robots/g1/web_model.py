"""The same G1 as `body.load_model(servo=True)`, written as one XML without meshes.

The browser runs its physics from this file. Two things differ from the training
model, and neither acts while the robot is on its feet:
the visual meshes are left out, and simple capsules let a robot that has already
fallen land on the floor instead of sinking into it.
"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robots.g1.body import ROOT, load_model

CRASH_BODIES = [
    "pelvis",
    "torso_link",
    *(
        f"{side}_{part}"
        for side in ("left", "right")
        for part in (
            "hip_roll_link",
            "hip_yaw_link",
            "knee_link",
            "shoulder_yaw_link",
            "elbow_link",
            "wrist_yaw_link",
        )
    ),
]


def _text(values):
    return " ".join(repr(float(v)) for v in np.atleast_1d(values))


def visual_parts(model):
    """Every visible mesh piece, as (geom id, mesh id)."""
    return [
        (g, int(model.geom_dataid[g]))
        for g in range(model.ngeom)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_group[g] == 2
    ]


def part_vertices(model, geom, mesh):
    """Mesh points in the frame of the body that carries them."""
    first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    return model.mesh_vert[first : first + count] @ rotation.reshape(3, 3).T + model.geom_pos[geom]


def _crash_capsule(model, body):
    points = np.concatenate(
        [part_vertices(model, g, m) for g, m in visual_parts(model) if model.geom_bodyid[g] == body]
    )
    low, high = points.min(axis=0), points.max(axis=0)
    half = (high - low) / 2
    axis = int(np.argmax(half))
    radius = 0.8 * float(np.mean(np.delete(half, axis)))
    reach = np.zeros(3)
    reach[axis] = max(half[axis] - radius, 0.005)
    middle = (low + high) / 2
    return np.concatenate([middle - reach, middle + reach]), radius


def web_xml():
    model = load_model(servo=True)
    root = ET.parse(ROOT / "g1.xml").getroot()
    for tag in ("asset", "sensor", "keyframe", "actuator"):
        for element in root.findall(tag):
            root.remove(element)
    root.find("compiler").attrib.pop("meshdir")
    for default in root.iter("default"):
        for element in default.findall("position"):
            default.remove(element)
        for geom in default.findall("geom"):
            geom.attrib.pop("material", None)
    for body in root.iter("body"):
        for element in body.findall("site"):
            body.remove(element)
        for geom in body.findall("geom"):
            if geom.get("class") != "foot":
                body.remove(geom)
        for joint in body.findall("joint"):
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint.get("name"))
            joint.set("solreflimit", _text(model.jnt_solref[j]))
            joint.set("solimplimit", _text(model.jnt_solimp[j]))
        if body.get("name") in CRASH_BODIES:
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.get("name"))
            ends, radius = _crash_capsule(model, b)
            ET.SubElement(
                body, "geom", type="capsule", fromto=_text(ends), size=_text(radius),
                mass="0", contype="2", conaffinity="0", group="4",
            )
    root.find("option").set("timestep", _text(model.opt.timestep))
    floor = {"name": "floor", "type": "plane", "size": "0 0 0.05", "conaffinity": "3"}
    root.find("worldbody").insert(0, ET.Element("geom", floor))
    actuators = ET.SubElement(root, "actuator")
    for i in range(model.nu):
        joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[i, 0])
        ET.SubElement(
            actuators, "general", name=joint, joint=joint, gaintype="fixed", biastype="affine",
            gainprm=_text(model.actuator_gainprm[i, :3]), biasprm=_text(model.actuator_biasprm[i, :3]),
            ctrllimited="true", ctrlrange=_text(model.actuator_ctrlrange[i]),
            forcelimited="true", forcerange=_text(model.actuator_forcerange[i]),
        )
    ET.indent(root, " ")
    return ET.tostring(root, encoding="unicode")
