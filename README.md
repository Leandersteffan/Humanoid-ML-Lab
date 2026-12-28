# Humanoid-ML-Lab

A simulated Unitree G1 learns one skill after another, starting from nothing. So far it can stand and walk.

**Try it in your browser: [leandersteffan.github.io/Humanoid-ML-Lab](https://leandersteffan.github.io/Humanoid-ML-Lab/)**

The robot on the page is a live simulation, and you can push it.

![Five training stages of the same robot, side by side on a running track. The two untrained ones fall over, the other three take a push and keep walking.](docs/race.gif)

Same start, same pushes, different amounts of training. The two untrained robots at the back are on the ground within two seconds.

## Results

Each number is an average over 32 starts that were not used in training. "Pushed" means that every 2 to 5 seconds something knocks the robot in a random direction, by up to 0.6 m/s when it stands and up to 0.4 m/s when it walks. A run lasts 20 seconds.

**Standing**

| Robot | Training steps | Time up | Falls | Time up, pushed | Falls, pushed |
| --- | ---: | ---: | ---: | ---: | ---: |
| No training | 0 | 13.3 s | 38% | 4.0 s | 100% |
| Untrained | 0 | 11.2 s | 50% | 3.7 s | 100% |
| Early | 0.3 M | 20.0 s | 0% | 12.1 s | 84% |
| Mid | 1.3 M | 20.0 s | 0% | 20.0 s | 0% |
| Final | 4.0 M | 20.0 s | 0% | 20.0 s | 0% |

**Walking at 0.5 m/s**

| Robot | Training steps | Distance | Falls | Footsteps | Falls, pushed |
| --- | ---: | ---: | ---: | ---: | ---: |
| No training | 0 | -0.37 m | 56% | 0 | 100% |
| Untrained | 0 | -0.37 m | 56% | 0 | 100% |
| Early | 1.0 M | 7.20 m | 0% | 0 | 0% |
| Mid | 4.0 M | 9.01 m | 0% | 54 | 0% |
| Final | 10.1 M | 9.76 m | 0% | 49 | 3% |

"No training" has no network at all; the motors just hold the starting pose. "Untrained" is the network before its first update.

The early walker covers seven metres without lifting a foot properly. It slides, because that is easier to learn than stepping, and the real steps come later. The final standing robot takes a small step after a hard push, although it is paid to keep both feet down.

## How it works

The robot is the 29-joint G1 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Every joint keeps its range and every motor its torque limit. A small neural network looks at the joints, the balance and the feet 50 times per second and sets target angles for the 12 leg joints. The waist and arms hold still.

The network learns with PPO, written in PyTorch. 128 robots practise at the same time on the CPU. Walking took 72 minutes on a laptop and standing 53, without a GPU.

What the robot is paid for:

- moving at the requested speed (zero when it should stand), staying upright, and keeping its heading
- for walking, putting one foot down while the other swings, in a 0.8 second rhythm
- for standing, keeping both feet on the ground

It loses reward for falling, tilting, bouncing, slipping, crossing its legs, jerky commands and wasted motor effort. The exact terms are in [`reward.py`](skills/locomotion/reward.py). There is no recorded or scripted motion to copy.

On the website, the same physics runs as WebAssembly and the network in plain JavaScript. A test checks that both move the robot like the Python version does.

## What it can't do

- It has only ever existed in simulation. Nothing here has run on a real robot.
- The floor is flat, and walking has one speed and one direction.
- Only the feet touch the ground, so the legs can pass through each other. Capsules around the body only catch a robot that has already fallen, and only on the website.
- The network is told its true speed and height. A real robot would have to estimate them.
- There is no motor delay and no sensor noise.
- Joint stops are slightly springy. At full motor force a joint can go about 0.1 rad past its stop. In the measured runs of the final robots it stayed below 0.001 rad.

## Next skills

Throwing a javelin, fencing, drinking from a cup, driving a car. They already have a tile on the website, but nothing is trained yet.

## Run it yourself

You need Python 3.10. The commands are for Windows.

```text
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe serve.py --port 8767
```

Then open `http://127.0.0.1:8767/web/`.

To train a skill again, measure it, and update the website:

```text
.\.venv\Scripts\python.exe -m skills.locomotion.train --skill walk
.\.venv\Scripts\python.exe -m skills.locomotion.evaluate --skill walk
.\.venv\Scripts\python.exe -m skills.locomotion.export
.\.venv\Scripts\python.exe -m pytest
```

Use `--skill stand` for the other one. If training gets interrupted, add `--resume`. The tests also run the website's code if Node.js is installed.

| Folder | Content |
| --- | --- |
| `robots/g1` | the robot model and its limits |
| `skills` | the list of skills, and the code for standing and walking |
| `artifacts` | trained networks and measured results |
| `web` | the website, no build step |
| `archive/v1` | the first attempt, which fell over after 0.71 m |

Training uses start seeds below 500,000 and practice checks use 500,000 and up. The results above come from seeds starting at 9,100,000 (walking) and 9,200,000 (standing).

## Credits

Made by Leander Steffan.

The robot model is from MuJoCo Menagerie, copyright Unitree Robotics, BSD-3-Clause ([license](robots/g1/LICENSE)). The website uses MuJoCo, three.js and the Archivo typeface; their licenses are in [`web/vendor`](web/vendor).
