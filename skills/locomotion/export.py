"""Write everything the website needs into web/data.

The robot (shape and physics), each checkpoint's network, the measured results,
and one recorded held-out episode per checkpoint, calm and pushed.
"""

import argparse
import json

import mujoco
import numpy as np

from robots.g1.body import G1Body, load_model
from robots.g1.web_model import part_vertices, visual_parts, web_xml
from skills.catalog import ROOT, SKILLS
from skills.locomotion import env as task
from skills.locomotion.evaluate import CHECKPOINTS, load_runs
from skills.locomotion.ppo import load_policy

DATA = ROOT / "web" / "data"
MERGE = 0.002  # m. Mesh points closer than this become one, which halves the download.
RECORD_EVERY = 2  # 25 poses per second
AFTER_FALL = 100  # control steps shown after a fall


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")


def export_robot():
    folder = DATA / "g1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "physics.xml").write_text(web_xml(), encoding="utf-8")
    model = load_model(servo=True)
    body = G1Body(servo=True)
    parts, points_all, faces_all = [], [], []
    point_at = face_at = 0
    for geom, mesh in visual_parts(model):
        points = part_vertices(model, geom, mesh)
        first, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        faces = model.mesh_face[first : first + count]
        cells = np.round(points / MERGE).astype(np.int16)
        cells, index = np.unique(cells, axis=0, return_inverse=True)
        faces = index.reshape(-1)[faces]
        a, b, c = faces.T
        faces = faces[(a != b) & (b != c) & (a != c)].astype(np.uint16)
        color = model.geom_rgba[geom]
        if model.geom_matid[geom] >= 0:
            color = model.mat_rgba[model.geom_matid[geom]]
        parts.append(
            {
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh),
                "body": int(model.geom_bodyid[geom]),
                "dark": bool(color[0] < 0.4),
                "points": [point_at, len(cells)],
                "faces": [face_at, len(faces)],
            }
        )
        points_all.append(cells)
        faces_all.append(faces)
        point_at += len(cells)
        face_at += len(faces)
    raw = np.concatenate(points_all).astype("<i2").tobytes()
    raw += np.concatenate(faces_all).astype("<u2").tobytes()
    (folder / "shape.bin").write_bytes(raw)
    write_json(
        folder / "robot.json",
        {
            "merge": MERGE,
            "point_count": point_at,
            "face_count": face_at,
            "parts": parts,
            "bodies": [
                {
                    "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b),
                    "parent": int(model.body_parentid[b]),
                    "pos": model.body_pos[b].tolist(),
                    "quat": model.body_quat[b].tolist(),
                    "axis": model.jnt_axis[model.body_jntadr[b]].tolist() if b > 1 else None,
                    "qpos": int(model.jnt_qposadr[model.body_jntadr[b]]) if b > 1 else None,
                }
                for b in range(model.nbody)
            ],
            "joints": body.joint_names,
            "joint_low": body.joint_low.tolist(),
            "joint_high": body.joint_high.tolist(),
            "stand_qpos": body.stand_qpos.tolist(),
            "legs": body.leg_index.tolist(),
            "foot_radius": body.foot_radius,
            "stand_height": task.STAND_HEIGHT,
            "action_scale": task.ACTION_SCALE,
            "action_clip": task.ACTION_CLIP,
            "cycle_steps": task.CYCLE_STEPS,
            "physics_steps": task.PHYSICS_STEPS,
            "fall_height": task.FALL_HEIGHT,
            "fall_gravity_z": task.FALL_GRAVITY_Z,
        },
    )
    print(f"robot: {point_at} points, {face_at} faces, {len(raw) / 1e6:.1f} MB")


def export_network(source, target):
    """Mean, spread, then weights and biases layer by layer, as 32-bit floats."""
    model = load_policy(source)
    arrays = [model.obs_mean, (model.obs_var + 1e-4).sqrt()]
    for layer in model.actor[::2]:
        arrays += [layer.weight, layer.bias]
    flat = np.concatenate([a.detach().numpy().ravel() for a in arrays])
    target.write_bytes(flat.astype("<f4").tobytes())


def record(skill, policy, push):
    """One held-out episode, including the landing if the robot falls."""
    body = G1Body(servo=True, model=mujoco.MjModel.from_xml_string(web_xml()))
    world = task.WalkBatch(
        1, push_speed=push, speed=skill.speed, stepping=skill.stepping, body=body
    )
    obs = world.reset([skill.first_test_seed])
    poses, end, distance = [world.qpos[0].copy()], None, 0.0
    for step in range(1, task.MAX_STEPS + 1):
        action = policy(obs) if end is None else np.zeros((1, world.action_size))
        obs, _, _, info = world.step(action)
        if end is None:
            distance = float(info["distance"][0])
            if info["fell"][0]:
                end = step
        if step % RECORD_EVERY == 0:
            poses.append(world.qpos[0].copy())
        if end is not None and step >= end + AFTER_FALL:
            break
    pushes = [
        {"time": float(t * task.CONTROL_DT), "x": float(kick[0]), "y": float(kick[1])}
        for t, kick in zip(world.push_times[0], world.push_kicks[0])
        if push > 0 and t < (end or task.MAX_STEPS)
    ]
    facts = {
        "frames": len(poses),
        "distance_m": distance,
        "fell_at": None if end is None else end * task.CONTROL_DT,
        "pushes": pushes,
    }
    return np.array(poses, dtype="<f4"), facts


def export_skill(skill):
    folder = DATA / skill.name
    folder.mkdir(parents=True, exist_ok=True)
    report = json.loads((skill.folder / "report.json").read_text(encoding="utf-8"))
    history = json.loads((skill.folder / "train_history.json").read_text(encoding="utf-8"))
    recordings, blocks, offset = [], [], 0
    for name, policy, _ in load_runs(skill.folder):
        for label, push in (("calm", 0.0), ("pushed", skill.test_push)):
            poses, facts = record(skill, policy, push)
            recordings.append({"run": name, "label": label, "offset": offset, **facts})
            blocks.append(poses.tobytes())
            offset += len(blocks[-1])
            print(f"{skill.name} {name:9} {label:6} {facts['distance_m']:+.2f} m fell {facts['fell_at']}")
    (folder / "recordings.bin").write_bytes(b"".join(blocks))
    for name in CHECKPOINTS:
        export_network(skill.folder / f"{name}.pt", folder / f"{name}.bin")
    write_json(
        folder / "skill.json",
        {
            "name": skill.name,
            "speed": skill.speed,
            "stepping": skill.stepping,
            "test_push": skill.test_push,
            "record_fps": round(1 / (task.CONTROL_DT * RECORD_EVERY)),
            "report": report,
            "recordings": recordings,
            "curve": [
                {k: check.get(k) for k in ("steps", "distance", "drift", "falls", "seconds", "footsteps")}
                for check in history["checks"]
            ],
            "training_minutes": history["elapsed_s"] / 60,
            "training_steps": history["steps"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description="Export the data for the website")
    parser.add_argument("--skill", choices=SKILLS, action="append", help="Default: every skill")
    names = parser.parse_args().skill or list(SKILLS)
    export_robot()
    for name in names:
        export_skill(SKILLS[name])


if __name__ == "__main__":
    main()
