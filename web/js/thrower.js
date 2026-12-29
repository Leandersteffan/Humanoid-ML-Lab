// Live throws on the javelin field: one simulated robot, and the marks of the last throws.

import { blendThrow, followThrow } from "./contest.js";
import { Trail, javelinModel, placeJavelin } from "./field.js";
import { loadPolicy } from "./live.js";
import { Footprints, RobotModel } from "./scene.js";
import { loadEngine } from "./session.js";
import { ThrowRobot } from "./throw.js";

const STEP = 0.02;
const KEEP = 5; // javelins that stay on the field

export class ThrowSession {
  constructor(stage, shape, data, { onChange }) {
    this.stage = stage;
    this.data = data;
    this.onChange = onChange;
    this.model = new RobotModel(shape);
    this.prints = new Footprints(stage.scene);
    stage.scene.add(this.model.root);
    this.policies = new Map();
    this.spots = Array.from({ length: KEEP }, () => {
      const javelin = javelinModel(data.settings.air);
      stage.scene.add(javelin);
      return { javelin, trail: new Trail(stage.scene), used: false };
    });
    this.next = 0;
    this.speed = 1;
    this.camera = "javelin";
    this.wind = 0;
    this.pose = new Float64Array(43);
    this.setActive(false);
  }

  async load() {
    const { mujoco, xml } = await loadEngine("javelin");
    this.live = new ThrowRobot(mujoco, xml, this.data.settings);
    this.ready();
  }

  async use(checkpoint) {
    if (checkpoint !== "sketch only" && !this.policies.has(checkpoint)) {
      this.policies.set(checkpoint, await loadPolicy(`data/javelin/${checkpoint}.bin`, 120, 29));
    }
    this.checkpoint = checkpoint;
  }

  state() {
    const q = this.live.data.qpos;
    return Float64Array.from([...q.slice(0, 36), ...q.slice(38, 45)]);
  }

  // The robot takes its starting pose and waits.
  ready() {
    this.live.reset({ jiggle: 1 });
    this.now = this.state();
    this.before = this.now;
    this.spare = 0;
    this.running = false;
    this.spot = this.spots[this.next % KEEP];
    this.next += 1;
    this.spot.trail.clear();
    this.spot.used = true;
    this.prints.clear();
    this.show(true);
  }

  throw() {
    if (!this.live || this.running) return;
    if (this.live.steps > 0) this.ready();
    this.live.use(this.policies.get(this.checkpoint) ?? null);
    this.live.wind = this.wind;
    this.running = true;
    this.onChange({ phase: "throwing" });
  }

  frame(passed) {
    if (!this.active || !this.live) return;
    if (this.running) {
      this.spare += passed * this.speed;
      let steps = 0;
      while (this.spare >= STEP && steps < 5 && this.running) {
        this.before = this.now;
        this.live.step();
        this.now = this.state();
        this.spare -= STEP;
        steps += 1;
        if (!this.live.held && !this.live.landed && this.live.steps % 2 === 0) {
          this.spot.trail.add(this.now[36], this.now[37], this.now[38]);
        }
        if (this.live.steps >= this.data.settings.max_steps && this.live.landed) this.finish();
      }
      if (steps === 5) this.spare = 0;
      if (!this.live.fallen) this.prints.update(this.model);
    }
    this.show(false);
  }

  finish() {
    this.running = false;
    this.before = this.now;
    const { landed, fallen, toe, releaseSpeed } = this.live;
    const reasons = [];
    if (!landed.tipFirst) reasons.push("landed flat");
    if (toe >= this.data.settings.line) reasons.push("stepped over the line");
    if (fallen) reasons.push("fell");
    this.onChange({
      phase: "done", distance: landed.distance, reasons, speed: releaseSpeed,
      checkpoint: this.checkpoint, wind: this.wind,
    });
  }

  show(snap) {
    const pose = blendThrow(this.before, this.now, Math.min(1, this.spare / STEP), this.pose);
    this.model.setPose(pose);
    placeJavelin(this.spot.javelin, pose);
    followThrow(this.stage, pose, !this.live.held, this.camera, snap);
  }

  setActive(active) {
    this.active = active;
    this.model.root.visible = active;
    this.spots.forEach(({ javelin, trail, used }) => {
      javelin.visible = active && used;
      trail.mesh.visible = active;
    });
    if (!active) this.prints.clear();
    else if (this.live) this.show(true);
  }
}
