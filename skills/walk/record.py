"""Record one held-out episode per checkpoint for the local page."""

import json

import mujoco
import numpy as np
from PIL import Image

from skills.walk.env import CONTROL_DT, WalkBatch
from skills.walk.evaluate import ARTIFACTS, HELD_OUT_SEEDS, load_runs

REPLAY_SEED = HELD_OUT_SEEDS[0]
WIDTH = 480
HEIGHT = 360
FRAME_EVERY = 2  # 25 frames per second at the 50 Hz control rate


def record_episode(name, policy, training_steps):
    env = WalkBatch(1)
    obs = env.reset([REPLAY_SEED])
    renderer = mujoco.Renderer(env.body.model, HEIGHT, WIDTH)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance = 3.2
    camera.elevation = -14
    camera.azimuth = 120

    out_dir = ARTIFACTS / "replays" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()

    frames, speeds = [], []
    done = False
    step = 0
    while not done:
        obs, _, ended, info = env.step(policy(obs))
        done = bool(ended[0])
        speeds.append(float(info["forward_speed"][0]))
        if step % FRAME_EVERY == 0 or done:
            position = env.datas[0].qpos[0:3]
            camera.lookat[:] = (position[0], position[1], 0.7)
            renderer.update_scene(env.datas[0], camera=camera)
            frame_name = f"frame_{len(frames):04d}.jpg"
            Image.fromarray(renderer.render()).save(out_dir / frame_name, quality=80)
            frames.append(frame_name)
        step += 1
    renderer.close()

    meta = {
        "checkpoint": name,
        "training_steps": training_steps,
        "seed": REPLAY_SEED,
        "held_out": True,
        "frames": frames,
        "fps": 25,
        "distance_m": float(info["distance"][0]),
        "fell": bool(info["fell"][0]),
        "mean_forward_speed": float(np.mean(speeds)),
        "steps": step,
        "control_hz": 1.0 / CONTROL_DT,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    index = {
        "seed": REPLAY_SEED,
        "note": "Each replay is one held-out episode from that checkpoint.",
        "replays": [],
    }
    for name, policy, steps in load_runs():
        meta = record_episode(name, policy, steps)
        index["replays"].append(meta)
        print(
            f"{name} distance {meta['distance_m']:.2f} m fell {meta['fell']} "
            f"frames {len(meta['frames'])}",
            flush=True,
        )
    (ARTIFACTS / "replays" / "index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
