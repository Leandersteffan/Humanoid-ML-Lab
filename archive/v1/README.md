# Humanoid-ML-Lab

A Unitree G1 learns to walk forward in simulation. This first version keeps the whole body, including joint angle limits and motor torque limits, and shows the training progress on a local page.

Everything here is simulation only. Nothing in this repository has been run on a real robot.

## What the robot should learn

The G1 starts in a crouched stand and should walk forward at 0.5 m/s, with no sideways step and no turn. An episode lasts at most 20 seconds. It ends early if the pelvis drops below 0.45 m or the torso tilts too far.

The learned policy controls the 12 leg joints. The waist and the arms stay in the model and are held at the standing pose, still inside their motor limits.

The unlearned comparison is the same standing pose with action zero. That stiff stand can stay up. The learned policy also has to move forward.

## Body and limits

The model is the MuJoCo Menagerie `unitree_g1` 29-DoF model, pinned to commit `98a70c569c4c1b6da467a20012f766ee1f8dc521`. The license is BSD-3-Clause, copyright Unitree Robotics. See `robots/g1/LICENSE` and `robots/g1/provenance.json`.

- Physics runs in MuJoCo at 0.002 s. The policy decides at 50 Hz.
- Every joint keeps the angle range from the model. A target outside that range is clipped.
- The Menagerie position actuators are converted to torque motors in memory. A PD controller turns target angles into torque, and the torque is clipped to the motor limit from the model.
- A deliberately oversized angle command and a deliberately oversized torque do not drive a joint past its limit. The tests in `tests/test_limits.py` check that.

Later skills and other humanoids can go under `skills/` and `robots/`. This version contains only `g1` and `walk`.

## Reward

The reward is written in `skills/walk/reward.py`.

- Plus when forward speed is near 0.5 m/s, and plus for forward progress.
- Plus for an upright torso and for pelvis height near the standing height.
- Minus for sideways tilt, sideways motion, hard actuator effort, and high joint acceleration.
- A fall subtracts 15. At the end of an episode, distance is added so a farther walk scores higher.
- There is no payment for feet staying in the air.

The leg targets are a crouched stand, plus a stepping pattern, plus the policy residual. The stepping pattern does not balance the torso. An untrained policy falls backward. Training has to supply that balance.

## Training and measurement

PPO runs on the CPU. Training seeds stay below 1,000,000. The published measurement uses held-out seeds 9000000 to 9000015, which were not used in training.

Held-out means from `artifacts/walk/report.json`:

| Run | Distance | Fall share | Speed | Torque limit hit |
| --- | ---: | ---: | ---: | --- |
| Standing | -0.041 m | 0.00 | -0.002 m/s | no |
| Untrained | -0.569 m | 1.00 | -0.214 m/s | no |
| Early | 0.709 m | 1.00 | 0.277 m/s | no |
| Mid | 0.683 m | 1.00 | 0.332 m/s | no |
| Final | 0.713 m | 1.00 | 0.310 m/s | no |

The final checkpoint walks farther than the untrained policy and farther than the standing pose. It still falls before the 20 second limit, and the mean speed stays below 0.5 m/s. No measured episode reached a motor torque limit.

## Watch the checkpoints

```text
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe serve.py --port 8767
```

Open `http://127.0.0.1:8767/web/`. Choose standing, untrained, early, mid, or final. The page plays one held-out episode from that choice and shows distance, speed, and whether the robot fell.

To train, evaluate, and record again:

```text
.\.venv\Scripts\python.exe -m skills.walk.train --updates 200 --envs 8 --steps 256
.\.venv\Scripts\python.exe -m skills.walk.evaluate
.\.venv\Scripts\python.exe -m skills.walk.record
.\.venv\Scripts\python.exe -m pytest
```

Training and playback use the CPU. This machine has no NVIDIA GPU.
