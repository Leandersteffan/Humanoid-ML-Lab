# Humanoid-ML-Lab

A simulated Unitree G1 learns one skill after another. So far it can stand, walk, throw a javelin, and fence.

**Try it in your browser: [leandersteffan.github.io/Humanoid-ML-Lab](https://leandersteffan.github.io/Humanoid-ML-Lab/)**

The robot on the page is a live simulation. You can push it, let it throw, or let two of them fence.

![Two robots fence. The green one attacks, the red one pushes its blade down and to the side, then hits it on the head.](docs/fencing.gif)

Red parries and hits back, first at full speed, then in slow motion. Green is a fencer that red had never met in training.

![The robot takes a long step, throws a javelin over its shoulder, and the javelin lands point first after 41 metres.](docs/javelin.gif)

One of the 32 test throws, 41.3 m. The dots show the paths of this throw and of the robots with less training.

| Skill | After training | Before training |
| --- | --- | --- |
| [Stand](https://leandersteffan.github.io/Humanoid-ML-Lab/web/skill.html?skill=stand) | stays up in 32 of 32 runs while being pushed | falls in every run when pushed |
| [Walk](https://leandersteffan.github.io/Humanoid-ML-Lab/web/skill.html?skill=walk) | 9.8 m in 20 seconds, up in 31 of 32 runs while being pushed | falls in every run when pushed |
| [Throw a javelin](https://leandersteffan.github.io/Humanoid-ML-Lab/web/javelin.html) | 44.1 m on average, 32 of 32 throws count | falls over backwards |
| [Fence](https://leandersteffan.github.io/Humanoid-ML-Lab/web/fencing.html) | wins 205 and loses 178 of 400 bouts against two fencers it had never met | loses 77% of its bouts against the trained one |

## Results

Each number for standing, walking and the javelin is an average over 32 starts that were not used in training. "Pushed" means that every 2 to 5 seconds something knocks the robot in a random direction, by up to 0.6 m/s when it stands and up to 0.4 m/s when it walks. A run lasts 20 seconds.

**Standing**

| Robot | Training steps | Time up | Falls | Time up, pushed | Falls, pushed |
| --- | ---: | ---: | ---: | ---: | ---: |
| No training | 0 | 13.3 s | 38% | 4.0 s | 100% |
| Untrained | 0 | 11.2 s | 50% | 3.7 s | 100% |
| Early | 0.3 M | 20.0 s | 0% | 12.1 s | 84% |
| Mid | 1.3 M | 20.0 s | 0% | 20.0 s | 0% |
| Final | 4.0 M | 20.0 s | 0% | 20.0 s | 0% |

**Walking at 0.5 m/s**

![Five training stages of the same robot, side by side on a running track. The two untrained ones fall over, the other three take a push and keep walking.](docs/race.gif)

Same start, same pushes, different amounts of training. The two untrained robots at the back are on the ground within two seconds.

| Robot | Training steps | Distance | Falls | Footsteps | Falls, pushed |
| --- | ---: | ---: | ---: | ---: | ---: |
| No training | 0 | -0.37 m | 56% | 0 | 100% |
| Untrained | 0 | -0.37 m | 56% | 0 | 100% |
| Early | 1.0 M | 7.20 m | 0% | 0 | 0% |
| Mid | 4.0 M | 9.01 m | 0% | 54 | 0% |
| Final | 10.1 M | 9.76 m | 0% | 49 | 3% |

"No training" has no network at all; the motors just hold the starting pose. "Untrained" is the network before its first update.

The early walker covers seven metres without lifting a foot properly. It slides, because that is easier to learn than stepping, and the real steps come later. The final standing robot takes a small step after a hard push, although it is paid to keep both feet down.

**Throwing a javelin**

One step, one throw, with a 400 g javelin, a weight used in youth athletics. A throw counts if the tip lands first and inside the sector, and if the robot stays behind the line and on its feet. The average distance includes the throws that don't count.

| Robot | Training steps | Average distance | Best that counts | Throws that count | Speed at release | Falls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sketch only | 0 | -2.6 m | none | 0 of 32 | 3.3 m/s | 100% |
| Early | 2.0 M | 5.3 m | 8.3 m | 25 of 32 | 10.5 m/s | 22% |
| Mid | 8.0 M | 26.9 m | 28.9 m | 25 of 32 | 18.5 m/s | 0% |
| Final | 23.2 M | 44.1 m | 46.2 m | 32 of 32 | 21.6 m/s | 0% |

"Sketch only" has no network. Its motors follow the sketch that is explained below, and it falls over backwards.

**Fencing**

Two G1s with an épée each, and a bout ends with the first touch. The final fencer had 200 bouts against each opponent. A dangerous attack is a lunge that would have hit if the defender had held no blade.

| Final fencer against | Won | Lost | Dangerous attacks | Stopped by its blade | With a parry |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained | 77% | 18% | 14 | 8 | 3 |
| Just after the lessons | 67% | 32% | 68 | 17 | 10 |
| Halfway, 3.1 M decisions | 69% | 28% | 50 | 22 | 16 |
| Itself, 6.2 M decisions | 49% | 46% | 86 | 33 | 23 |
| The scripted coach | 61% | 37% | 77 | 38 | 24 |
| Stranger 1 | 47% | 48% | 94 | 47 | 33 |
| Stranger 2 | 56% | 41% | 82 | 34 | 26 |

The strangers learned on their own from other random starts. Against them the final fencer parried 59 of 176 dangerous attacks. In the rest of the bouts nobody had the right of way, the referee stopped them, or a robot fell. The final fencer fell twice in all 2,200 measured bouts, which include four simpler partners that are only listed on the website.

## How it works

The robot is the 29-joint G1 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Every joint keeps its range and every motor its torque limit. A small neural network looks at the joints, the balance and the feet 50 times per second and sets target angles for the 12 leg joints. The waist and arms hold still. For the javelin and for fencing, it controls all 29 joints.

The network learns with PPO, written in PyTorch. 128 robots practice at the same time on the CPU. On a laptop without a GPU, walking took 72 minutes, standing 53, the javelin 4.2 hours, and fencing 10.8 hours.

What the robot is paid for when it stands or walks:

- moving at the requested speed (zero when it should stand), staying upright, and keeping its heading
- for walking, putting one foot down while the other swings, in a 0.8 second rhythm
- for standing, keeping both feet on the ground

It loses reward for falling, tilting, bouncing, slipping, crossing its legs, jerky commands and wasted motor effort. The exact terms are in [`reward.py`](skills/locomotion/reward.py). Standing and walking have no recorded or scripted motion to copy.

### The throw

A robot that is only paid for distance finds movements no person would make. So this skill starts from a rough sketch: a table of eleven poses that says where the feet, the trunk and the throwing hand should be from the first step to the follow-through. It is not motion capture. Following the sketch alone ends in a fall. The network learns to correct it, and is paid for

- distance, once, after the javelin has left
- a landing with the tip first, straight ahead
- staying close to the sketch, which hardly binds the arm during the throw itself
- standing calmly afterwards

It loses reward for falling, stepping over the line, sliding, bumping into itself and jerky commands. If the trunk leans more than 40 degrees from vertical, the distance pays less, and from 60 degrees it pays nothing. That rule was added 7.6 million steps into the training. An earlier run without it threw 48 m in practice, but the robot was tilted 67 degrees sideways at the release, and nobody throws like that. The poses are in [`motion.py`](skills/javelin/motion.py) and the terms in [`reward.py`](skills/javelin/reward.py).

These rules keep the throw physical:

- A motor gets weaker the faster it turns and has nothing left at its real top speed. In the measured throws of the final robot, every joint stayed below that speed until the release. While the arm brakes afterwards, one joint briefly overshoots it by 7%.
- The elbow, the wrists and the waist stop where a person's would.
- Arms, legs, head and trunk collide with each other.
- After the release, only gravity, air and ground act on the javelin. The air pushes harder on the tail, which turns the tip down during the flight.
- The javelin gets its energy from the motors. A test adds up their work and checks that no more comes out than went in.

### The bout

Fencing is split between two networks. The first one moves the body: step forward, step back, lunge, and bring guard and point to where they should be. It practiced that with random orders for 16 million steps. The second one decides. It watches the opponent and gives those orders 25 times per second. It can't move a joint itself, so whatever it comes up with still looks like fencing.

The whole body is a target, as in épée. If both hit within 0.3 seconds, the right of way decides, as in foil: whoever attacked first gets the touch, unless the other one parried. Under plain épée rules the robots just walked at each other with stretched arms, and nobody needed a parry.

Most of the work was making parries worth learning:

- **Lessons first.** Left to themselves, the robots stopped lunging before they were any good at it. So the second network starts by copying a scripted coach for a few minutes, and 4% of its moves in training stay random.
- **A blade made of air.** At first every parry was paid for, and the robots collected them against attacks that would have missed anyway. Now each lunge runs a second time with the defender's blade made of air. The parry only pays if the point lands then.
- **Not at the same moment.** Two identical robots stay in step, and in two out of three cases they lunged at the same instant. Now each one waits up to half a second after the start signal.
- **Little pay for poking.** A touch while both are only walking can't be parried and carries no risk. It counts in a bout, but earns less than a third in training.
- **Mixed opponents.** Practicing mostly against itself went in circles: after four million decisions, a version still lost every second bout to its own beginner. Since then it meets those most often that still beat it.

These rules were added while the training was running, so today's code will not repeat it exactly. The first version that was measured lost to both strangers, 46% to 51% and 31% to 67%. It then trained for two million more decisions, and the table above comes from new bouts.

What keeps a bout physical:

- The motors have the same limits as for the javelin. The fastest joint in all measured bouts reached 91% of its top speed.
- Each blade is 76 cm long and made of four pieces with springs. They are tuned to the official test, in which 200 g near the point have to bend it by 4.5 to 7 cm.
- A touch needs 7.4 N on the point, as on a real épée.
- Blades, guards and bodies collide a thousand times per second. An alarm looks for blades that pass through each other, and it stayed silent in every measured bout.
- A fencer sees its opponent 0.1 seconds late and with a few millimeters of noise. It only feels contact between the blades at once.

The prizes are in [`tactics.py`](skills/fencing/tactics.py), and the check with the blade of air is in [`replay.py`](skills/fencing/replay.py).

On the website, the same physics runs as WebAssembly and the network in plain JavaScript. A test checks that both move the robot like the Python version does.

## What it can't do

- It has only ever existed in simulation. Nothing here has run on a real robot.
- The floor is flat, and walking has one speed and one direction.
- When it stands or walks, only the feet touch the ground, so the legs can pass through each other. Capsules around the body only catch a robot that has already fallen, and only on the website.
- The network is told its true speed and height. A real robot would have to estimate them.
- There is no motor delay, and no sensor noise except in what a fencer sees of its opponent.
- The hand can't really grasp. The javelin is held at the palm by a joint that lets it pivot, and it is always let go 1.24 seconds after the start. The network can't choose that moment. The épée is fixed in the hand.
- About one touch in nine lands with more than 300 N, and the hardest one had 624 N. A good fencer hits more softly.
- Luck decides many bouts. Being better than one opponent also doesn't mean being better than the next.
- The fencers don't remember earlier bouts, and there is no referee for anything but touches, falls, the end of the strip and robots that get too close.
- The battery isn't modelled. Every motor always gets the current it asks for, even when many of them work hard at once during the throw.
- Standing and walking use Menagerie's 50 Nm for the ankles and for tilting the waist. Unitree's own robot description says 35 Nm there, and the javelin uses that lower number.
- Joint stops are slightly springy. At full motor force a joint can go about 0.1 rad past its stop. In the measured runs it stayed below 0.001 rad for standing and walking, and the most in a javelin throw was 0.03 rad.

## Next skills

Drinking from a cup and driving a car. They already have a tile on the website, but nothing is trained yet.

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

Use `--skill stand` for standing. The javelin has its own commands: `skills.javelin.train`, `skills.javelin.evaluate` and `skills.javelin.export`. Fencing is trained in two parts, `skills.fencing.train_moves` and `skills.fencing.train_tactics`, then measured with `skills.fencing.evaluate` and exported with `skills.fencing.export`. If training gets interrupted, add `--resume`. The tests also run the website's code if Node.js is installed.

| Folder | Content |
| --- | --- |
| `robots/g1` | the robot model and its limits |
| `skills` | the code for standing and walking, the javelin, and fencing |
| `artifacts` | trained networks and measured results |
| `web` | the website, no build step |
| `archive/v1` | the first attempt, which fell over after 0.71 m |

Training uses start seeds below 500,000 and practice checks use 500,000 and up. The results above come from seeds starting at 9,100,000 (walking), 9,200,000 (standing), 9,300,000 (javelin) and 9,420,000 (fencing).

## Credits

Made by Leander Steffan.

The robot model is from MuJoCo Menagerie, copyright Unitree Robotics, BSD-3-Clause ([license](robots/g1/LICENSE)). The website uses MuJoCo, three.js and the Archivo typeface; their licenses are in [`web/vendor`](web/vendor).
