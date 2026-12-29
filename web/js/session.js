// A live run on a stage: the simulation, the pushes, and what happens after a fall.

import { LiveRobot, loadPolicy } from "./live.js";
import { Footprints, PushArrow, RobotModel, blend } from "./scene.js";

const STEP = 0.02;
const REST_AFTER_FALL = 2.2; // s
let engine = null;

function loadMujoco() {
  engine ??= import("../vendor/mujoco/mujoco.js").then((module) => module.default());
  return engine;
}

export async function loadEngine(robot = "g1") {
  const [mujoco, xml] = await Promise.all([
    loadMujoco(),
    fetch(`data/${robot}/physics.xml`).then((r) => r.text()),
  ]);
  return { mujoco, xml };
}

export class LiveSession {
  constructor(stage, shape, { onChange = () => {} } = {}) {
    this.stage = stage;
    this.shape = shape;
    this.model = new RobotModel(shape);
    stage.scene.add(this.model.root);
    this.prints = new Footprints(stage.scene);
    this.arrow = new PushArrow().addTo(stage.scene);
    this.onChange = onChange;
    this.policies = new Map();
    this.active = true;
    this.paused = false;
    stage.onRobotClick(
      () => this.model.chest(),
      (x, y) => this.active && this.push(x, y),
    );
  }

  async load() {
    const { mujoco, xml } = await loadEngine();
    this.live = new LiveRobot(mujoco, xml, this.shape.robot);
    this.restart();
  }

  // Switches the network. A running robot keeps moving, so walking can turn into standing.
  async use(skill, checkpoint, { restart = false } = {}) {
    const key = `${skill.name}/${checkpoint}`;
    if (checkpoint !== "no policy" && !this.policies.has(key)) {
      this.policies.set(key, await loadPolicy(`data/${key}.bin`));
    }
    this.choice = { policy: this.policies.get(key) ?? null, skill };
    if (!this.live) return;
    this.waiting = true;
    if (restart) this.restart();
  }

  restart() {
    this.live.reset({ jiggle: 1, phase: Math.random() });
    if (this.choice) this.live.use(this.choice.policy, this.choice.skill);
    this.waiting = false;
    this.now = Float64Array.from(this.live.data.qpos);
    this.before = this.now.slice();
    this.spare = 0;
    this.clock = 0;
    this.pushes = 0;
    this.lastPush = null;
    this.fellAt = null;
    this.prints.clear();
    this.arrow.hide();
    this.model.setPose(this.now);
    this.stage.follow(this.now[0], this.now[1], true);
  }

  push(x, y, strength = this.strength ?? 0.4) {
    if (!this.live || this.live.fallen) return;
    this.live.push(x * strength, y * strength);
    this.pushes += 1;
    this.lastPush = { time: this.clock, x: x * strength, y: y * strength };
  }

  frame(passed) {
    this.model.root.visible = this.active;
    if (!this.active || !this.live || !this.choice) return;
    if (!this.paused) this.spare += passed;
    let steps = 0;
    while (this.spare >= STEP && steps < 6) {
      if (this.waiting && (this.choice.skill.stepping || this.live.canStop())) {
        this.live.use(this.choice.policy, this.choice.skill);
        this.waiting = false;
      }
      this.before = this.now;
      this.live.step();
      this.now = Float64Array.from(this.live.data.qpos);
      this.spare -= STEP;
      this.clock += STEP;
      steps += 1;
      if (this.live.fallen && this.fellAt === null) this.fellAt = this.clock;
    }
    if (steps === 6) this.spare = 0; // a slow computer runs slower instead of falling behind
    this.model.setPose(blend(this.before, this.now, Math.min(1, this.spare / STEP)));
    if (this.fellAt === null) this.prints.update(this.model);
    if (this.lastPush) {
      const { time, x, y } = this.lastPush;
      this.arrow.show(this.clock + this.spare - time, x, y, this.model.chest());
    }
    this.stage.follow(this.now[0], this.now[1]);
    if (this.fellAt !== null && this.clock - this.fellAt > REST_AFTER_FALL) this.restart();
    this.onChange({
      time: this.fellAt ?? this.clock,
      distance: this.now[0],
      speed: this.live.data.qvel[0],
      pushes: this.pushes,
      fellAt: this.fellAt,
    });
  }

  setActive(active) {
    this.active = active;
    this.model.root.visible = active;
    this.arrow.hide();
    if (!active) this.prints.clear();
  }
}
