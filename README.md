# Humanoid-ML-Lab

A Unitree G1 learns to walk forward in simulation. The whole body is kept, including joint angle limits and motor torque limits, and a local page shows how the walk develops during training.

**Current result:** 9.76 m in 20 seconds (0.49 m/s) with 49 footsteps and no falls in 32 held-out episodes. When the robot is also pushed at random, it falls in 1 of 32.

Everything here is simulation only. Nothing in this repository has been run on a real robot.

## What the robot should learn

The G1 starts in a crouched stand, with small random errors in its joint angles and speeds, and should walk straight forward at 0.5 m/s. An episode lasts at most 20 seconds. It ends early if the pelvis drops below 0.45 m or the torso tilts too far.

The learned policy controls the 12 leg joints. Its output shifts the target angles of the crouched stand. The waist and the arms stay in the model and are held at the standing pose, inside their motor limits. There is no scripted walking motion: the robot has to find the steps itself.

## Results

Means over 32 held-out episodes per row, from `artifacts/walk/report.json`. "Pushed" adds a sudden change of velocity of 0.2 to 0.4 m/s in a random direction every 2 to 5 seconds.

| Run | Training steps | Distance | Falls | Speed | Footsteps | Distance, pushed | Falls, pushed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standing | 0 | -0.37 m | 56% | -0.17 m/s | 0 | -0.62 m | 100% |
| Untrained | 0 | -0.37 m | 56% | -0.17 m/s | 0 | -0.62 m | 100% |
| Early | 1.0 M | 7.20 m | 0% | 0.36 m/s | 0 | 7.07 m | 0% |
| Mid | 4.0 M | 9.01 m | 0% | 0.45 m/s | 54 | 8.99 m | 0% |
| Final | 10.1 M | 9.76 m | 0% | 0.49 m/s | 49 | 9.66 m | 3% |

- **Standing** holds the crouched stand without any policy. **Untrained** is the policy before training. Its output starts close to zero, so it behaves almost like standing.
- **Early** stays up and moves forward, but it shuffles: no foot leaves the ground for 0.1 s, so no footstep is counted.
- **Mid** takes real steps.
- **Final** is close to the target speed and stands on one foot 79% of the time.

## How it is trained

PPO runs on the CPU with 128 robots at once. The PD control is computed inside MuJoCo and the robots are spread over 6 threads. 12 million steps took 72 minutes on a laptop with an i7-1165G7.

- Policy and value function are separate networks (256 and 128 units). Observations are normalized with running statistics, and rewards are scaled down.
- The learning rate follows the measured change of the policy.
- Reaching the 20 second limit is not treated as a failure.
- A symmetry term asks for the mirrored action in the mirrored situation, which keeps left and right steps alike.
- Pushes of up to 0.4 m/s are part of the training.

The policy sees angular velocity, the direction of gravity, velocity, the commanded velocity, heading, pelvis height, leg angles and speeds, its previous action, the stepping rhythm, and foot contact. True velocity and pelvis height come directly from the simulator. A real robot would have to estimate them.

### Reward

The reward is written in `skills/walk/reward.py`.

- Plus for moving at the commanded velocity, for not turning, for an upright torso, and for staying up.
- Plus for following a stepping rhythm: one foot on the ground and the other off it at the right time of a 0.8 s cycle, with a foot lift of about 8 cm. A hop with both feet in the air earns less than a step.
- Minus for tilt, wrong pelvis height, bouncing, wobbling, a wrong heading, and legs turned outward or too close together.
- Minus for slipping feet, sudden changes of the action, motor effort, and fast joints.
- A fall costs 100 and ends the episode.

### Seeds

- Training starts use seeds below 500,000.
- Practice checks during training, which also select the final checkpoint, use seeds 500,000 to 500,015.
- The published measurement uses held-out seeds 9,100,000 to 9,100,031. They were not used in training or for choosing a setting.

## Body and limits

The model is the MuJoCo Menagerie `unitree_g1` 29-DoF model, pinned to commit `98a70c569c4c1b6da467a20012f766ee1f8dc521`. The license is BSD-3-Clause, copyright Unitree Robotics. See `robots/g1/LICENSE` and `robots/g1/provenance.json`.

- Physics runs at 0.002 s. The policy decides at 50 Hz.
- A target angle outside a joint's range is clipped to the range.
- Motor torque is clipped to the motor limit from the model. This limit is exact. The final policy uses it: in about 9% of control steps, at least one motor is briefly at its limit.
- Joint stops are slightly springy. When a joint is thrown into its stop at full torque, it passes the stop by about 0.1 rad before it is pushed back. In the held-out episodes no joint passed its stop by more than 0.001 rad.

`tests/test_limits.py` checks these limits with deliberately oversized commands.

### Known simplifications

- Only the feet and the floor collide. The legs can pass through each other. The reward keeps the feet apart, but a hard push can still bring them too close.
- The robot walks straight ahead at one speed on flat ground.
- The motors are ideal apart from their torque limits. There is no delay and no sensor noise.

## Watch the checkpoints

```text
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe serve.py --port 8767
```

Open `http://127.0.0.1:8767/web/`. Choose standing, untrained, early, mid, or final. The page plays one held-out episode without pushes from that choice and shows distance, speed, and whether the robot fell.

To train, evaluate, and record again:

```text
.\.venv\Scripts\python.exe -m skills.walk.train
.\.venv\Scripts\python.exe -m skills.walk.evaluate
.\.venv\Scripts\python.exe -m skills.walk.record
.\.venv\Scripts\python.exe -m pytest
```

A stopped training run continues with `-m skills.walk.train --resume`. `--million-steps` changes the length. No GPU is needed.

## Version 1

The first version is kept in `archive/v1`. It reached 0.71 m and fell in every episode: it leaned forward and toppled instead of walking. Its network had saturated and gave the same output in every situation. The start noise and the held-out seeds were different, so its numbers are not directly comparable with the table above.

Later skills and other humanoids can go under `skills/` and `robots/`.
