"""Write what the javelin page needs into web/data/javelin."""

import json

import numpy as np

from skills.javelin import env as task
from skills.javelin import flight, model
from skills.javelin.evaluate import FIRST_TEST_SEED, FOLDER, load_runs
from skills.javelin.train import LONGEST_WAIT
from skills.locomotion.evaluate import CHECKPOINTS
from skills.locomotion.export import DATA, export_network, write_json

RECORD_FPS = 50


def record(policy):
    """One held-out throw at every control step: the robot's 36 numbers and the javelin's 7.

    It lasts four seconds, or half a second longer than the flight."""
    world = task.ThrowBatch(1, stop_on_fall=False)
    obs = world.reset([FIRST_TEST_SEED])

    def pose():
        return np.concatenate([world.qpos[0, :36], world.qpos[0, task.JAVELIN_Q]])

    poses, fell_at, landed_at = [pose()], None, None
    for step in range(1, task.MAX_STEPS + LONGEST_WAIT):
        if step > task.MAX_STEPS and landed_at and step * task.CONTROL_DT > landed_at + 0.5:
            break
        obs, _, _, info = world.step(policy(obs))
        poses.append(pose())
        if fell_at is None and info["fell"][0]:
            fell_at = step * task.CONTROL_DT
        if landed_at is None and world.landed[0]:
            landed_at = step * task.CONTROL_DT
    facts = {
        "frames": len(poses),
        "fell_at": fell_at,
        "landed_at": landed_at,
        "distance_m": float(world.mark[0, 0] - task.LINE),
        "side_m": float(world.mark[0, 1]),
        "tip_first": bool(world.tip_first[0]),
        "release_speed": float(world.release_speed[0]),
    }
    return np.array(poses, dtype="<f4"), facts


def settings(world):
    sketch = world.sketch
    return {
        "start_qpos": sketch.qpos[0].tolist(),
        "sketch": np.round(sketch.joints, 6).tolist(),
        "sketch_xy": np.round(sketch.qpos[:, :2], 6).tolist(),
        "joint_low": world.low.tolist(),
        "joint_high": world.high.tolist(),
        "action_scale": task.ACTION_SCALE.tolist(),
        "action_clip": task.ACTION_CLIP,
        "clock": task.CLOCK.tolist(),
        "max_steps": task.MAX_STEPS,
        "release_step": task.RELEASE_STEP,
        "pay_step": task.PAY_STEP,
        "physics_steps": task.PHYSICS_STEPS,
        "line": task.LINE,
        "fall_height": task.FALL_HEIGHT,
        "fall_gravity_z": task.FALL_GRAVITY_Z,
        "foot_radius": world.foot_radius,
        "grip_body": int(world.model.body("grip").id),
        "javelin_body": int(world.javelin_body),
        "air": {
            "density": flight.AIR_DENSITY,
            "cross_drag": flight.CROSS_DRAG,
            "skin_drag": flight.SKIN_DRAG,
            "diameter": flight.MEAN_DIAMETER,
            "pieces": flight.PIECES,
            "tip": model.TIP,
            "tail": model.TAIL,
            "stick_depth": flight.STICK_DEPTH,
            "stick_angle": flight.STICK_ANGLE,
        },
    }


def main():
    folder = DATA / "javelin"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "physics.xml").write_text(model.thrower_xml(), encoding="utf-8")
    recordings, blocks, offset = [], [], 0
    for name, policy, _ in load_runs():
        poses, facts = record(policy)
        recordings.append({"run": name, "offset": offset, **facts})
        blocks.append(poses.tobytes())
        offset += len(blocks[-1])
        print(f"{name:11} {facts['distance_m']:+.2f} m fell {facts['fell_at']}")
    (folder / "recordings.bin").write_bytes(b"".join(blocks))
    for name in CHECKPOINTS:
        export_network(FOLDER / f"{name}.pt", folder / f"{name}.bin")
    history = json.loads((FOLDER / "train_history.json").read_text(encoding="utf-8"))
    write_json(
        folder / "skill.json",
        {
            "name": "javelin",
            "record_fps": RECORD_FPS,
            "settings": settings(task.ThrowBatch(1)),
            "report": json.loads((FOLDER / "report.json").read_text(encoding="utf-8")),
            "recordings": recordings,
            "curve": [
                {"steps": c["steps"], "distance": c["distance"], "falls": c["fell"], "valid": c["valid"]}
                for c in history["checks"]
            ],
            "training_minutes": history["elapsed_s"] / 60,
            "training_steps": history["steps"],
        },
    )


if __name__ == "__main__":
    main()
