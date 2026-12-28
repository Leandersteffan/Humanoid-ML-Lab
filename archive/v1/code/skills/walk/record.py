"""Record one held-out episode per checkpoint for the local page."""

import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from skills.walk.env import PHYSICS_STEPS, WalkEnv
from skills.walk.ppo import load_policy, policy_fn

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "walk"
REPLAY_SEED = 9_000_000
CHECKPOINTS = ["untrained", "early", "mid", "final"]
WIDTH = 480
HEIGHT = 360
FRAME_EVERY = 2  # 25 frames per second at the 50 Hz control rate


def standing_policy(_obs):
    return np.zeros(12, dtype=np.float32)


def record_episode(name, policy, use_reference=True):
    env = WalkEnv()
    obs = env.reset(seed=REPLAY_SEED)
    renderer = mujoco.Renderer(env.body.model, HEIGHT, WIDTH)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance = 3.2
    camera.elevation = -18
    camera.azimuth = 140

    out_dir = ARTIFACTS / "replays" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()

    frames = []
    speeds = []
    done = False
    info = {"fell": False, "distance": 0.0}
    step = 0
    while not done:
        action = policy(obs)
        obs, _, done, info = env.step(action, use_reference=use_reference)
        speeds.append(info["forward_speed"])
        if step % FRAME_EVERY == 0 or done:
            camera.lookat[:] = env.body.data.qpos[0:3]
            renderer.update_scene(env.body.data, camera=camera)
            image = renderer.render()
            frame_name = f"frame_{len(frames):04d}.jpg"
            Image.fromarray(image).save(out_dir / frame_name, quality=80)
            frames.append(frame_name)
        step += 1
    renderer.close()

    meta = {
        "checkpoint": name,
        "seed": REPLAY_SEED,
        "held_out": True,
        "frames": frames,
        "fps": 25,
        "distance_m": float(info["distance"]),
        "fell": bool(info["fell"]),
        "mean_forward_speed": float(np.mean(speeds)) if speeds else 0.0,
        "steps": step,
        "control_hz": 1.0 / (PHYSICS_STEPS * 0.002),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    index = {
        "seed": REPLAY_SEED,
        "note": "Each replay is one held-out episode from that checkpoint.",
        "replays": [],
    }
    stand_meta = record_episode("standing", standing_policy, use_reference=False)
    index["replays"].append(stand_meta)
    print(
        f"standing distance {stand_meta['distance_m']:.3f} fell {stand_meta['fell']} "
        f"frames {len(stand_meta['frames'])}"
    )
    for name in CHECKPOINTS:
        model = load_policy(ARTIFACTS / f"{name}.pt")
        meta = record_episode(name, policy_fn(model, deterministic=True))
        index["replays"].append(meta)
        print(
            f"{name} distance {meta['distance_m']:.3f} fell {meta['fell']} "
            f"frames {len(meta['frames'])}"
        )
    (ARTIFACTS / "replays" / "index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
