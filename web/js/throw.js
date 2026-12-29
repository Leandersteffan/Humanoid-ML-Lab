// One javelin throw simulated in the browser. Mirrors skills/javelin/env.py;
// tests/throw_check.mjs compares the two.

import { airForce, shaftDirection } from "./flight.js";
import { gravityInBody, heading } from "./policy.js";

const JAVELIN_Q = 38; // position 3, orientation 4
const JAVELIN_V = 37; // speed 3, spin 3

export class ThrowRobot {
  constructor(mujoco, xml, settings) {
    this.mujoco = mujoco;
    this.settings = settings;
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.data = new mujoco.MjData(this.model);
    this.feet = [];
    const priority = this.model.geom_priority;
    for (let g = 0; g < this.model.ngeom; g++) if (priority[g] === 1) this.feet.push(g);
    this.wind = 0;
    this.reset();
  }

  reset({ jiggle = 0 } = {}) {
    const { mujoco, model, data, settings } = this;
    mujoco.mj_resetData(model, data);
    const start = settings.start_qpos.slice();
    for (let j = 0; j < 29; j++) {
      const angle = start[7 + j] + jiggle * (Math.random() * 0.08 - 0.04);
      start[7 + j] = Math.min(settings.joint_high[j], Math.max(settings.joint_low[j], angle));
    }
    data.qpos.set(start);
    mujoco.mj_kinematics(model, data);
    const { grip_body: grip } = settings;
    const place = [
      ...data.xpos.slice(grip * 3, grip * 3 + 3), ...data.xquat.slice(grip * 4, grip * 4 + 4),
    ];
    place.forEach((v, i) => (data.qpos[JAVELIN_Q + i] = v));
    mujoco.mj_forward(model, data);
    this.steps = 0;
    this.previous = new Float64Array(29);
    this.held = true;
    this.stuck = false;
    this.landed = null;
    this.fallen = false;
    this.toe = -Infinity;
    this.releaseSpeed = null;
  }

  use(policy) {
    this.policy = policy;
  }

  contact() {
    const at = this.data.geom_xpos;
    return [0, 1].map((foot) => {
      const heights = this.feet.slice(foot * 4, foot * 4 + 4).map((g) => at[g * 3 + 2]);
      return Math.min(...heights) <= this.settings.foot_radius;
    });
  }

  observe() {
    const { data, settings } = this;
    const { qpos: q, qvel: v } = data;
    const yaw = heading(q);
    const [cos, sin] = [Math.cos(yaw), Math.sin(yaw)];
    const now = Math.min(this.steps, settings.max_steps);
    const clock = now * 0.02;
    const held = this.held ? 1 : 0;
    const near = this.steps < settings.pay_step ? 1 : 0;
    const out = [
      v[3], v[4], v[5],
      ...gravityInBody(q),
      cos * v[0] + sin * v[1], cos * v[1] - sin * v[0], v[2],
      yaw,
      q[2] - 0.75,
      q[0] - settings.sketch_xy[now][0], q[1] - settings.sketch_xy[now][1],
    ];
    for (let j = 0; j < 29; j++) out.push(q[7 + j] - settings.sketch[now][j]);
    for (let j = 0; j < 29; j++) out.push(0.1 * v[6 + j]);
    out.push(...this.previous, clock / 4);
    for (const mark of settings.clock) out.push(Math.exp(-(((clock - mark) / 0.15) ** 2)));
    out.push(held, ...shaftDirection(q, JAVELIN_Q + 3).map((c) => near * c));
    for (let k = 0; k < 3; k++) out.push(near * v[JAVELIN_V + k]);
    out.push(...this.contact().map(Number));
    return out;
  }

  // One control step of 0.02 s.
  step() {
    const { mujoco, model, data, settings } = this;
    let action = new Float64Array(29);
    if (this.policy) {
      const limit = settings.action_clip;
      action = this.policy.act(this.observe()).map((a) => Math.min(limit, Math.max(-limit, a)));
    }
    const ahead = settings.sketch[Math.min(this.steps + 1, settings.max_steps)];
    for (let j = 0; j < 29; j++) {
      const target = ahead[j] + settings.action_scale[j] * action[j];
      data.ctrl[j] = Math.min(settings.joint_high[j], Math.max(settings.joint_low[j], target));
    }
    if (this.held && this.steps >= settings.release_step) {
      this.held = false;
      data.eq_active[0] = 0;
      this.releaseSpeed = Math.hypot(...data.qvel.slice(JAVELIN_V, JAVELIN_V + 3));
    }
    const push = this.held || this.stuck
      ? new Array(6).fill(0)
      : airForce(
          settings.air, data.qpos, JAVELIN_Q + 3,
          [data.qvel[JAVELIN_V] - this.wind, data.qvel[JAVELIN_V + 1], data.qvel[JAVELIN_V + 2]],
          Array.from(data.qvel.slice(JAVELIN_V + 3, JAVELIN_V + 6)),
        );
    push.forEach((f, k) => (data.xfrc_applied[settings.javelin_body * 6 + k] = f));
    const rest = this.stuck ? data.qpos.slice(JAVELIN_Q, JAVELIN_Q + 7) : null;
    for (let i = 0; i < settings.physics_steps; i++) mujoco.mj_step(model, data);
    if (rest) this.freeze(rest);
    mujoco.mj_kinematics(model, data);
    if (!this.held && !this.stuck) this.land();
    this.previous = action;
    this.steps += 1;
    const gravity = gravityInBody(data.qpos);
    if (data.qpos[2] < settings.fall_height || gravity[2] > settings.fall_gravity_z) this.fallen = true;
    if (!this.fallen) {
      for (const g of this.feet) this.toe = Math.max(this.toe, data.geom_xpos[g * 3] + settings.foot_radius);
    }
    return action;
  }

  freeze(place) {
    place.forEach((v, i) => (this.data.qpos[JAVELIN_Q + i] = v));
    for (let k = 0; k < 6; k++) this.data.qvel[JAVELIN_V + k] = 0;
  }

  // Writes down where the javelin touched the ground, and lets the tip stick.
  land() {
    const { data, settings } = this;
    const { tip: ahead, tail: behind, stick_depth: depth, stick_angle: angle } = settings.air;
    const axis = shaftDirection(data.qpos, JAVELIN_Q + 3);
    const at = (far) => axis.map((c, k) => data.qpos[JAVELIN_Q + k] + far * c);
    const [tip, tail] = [at(ahead), at(-behind)];
    if (!this.landed && Math.min(tip[2], tail[2]) <= 0) {
      const tipFirst = tip[2] <= tail[2];
      const mark = tipFirst ? tip : tail;
      this.landed = { x: mark[0], y: mark[1], distance: mark[0] - settings.line, tipFirst };
    }
    if (tip[2] <= -depth && Math.asin(axis[2]) < -angle) {
      this.stuck = true;
      for (let k = 0; k < 6; k++) data.qvel[JAVELIN_V + k] = 0;
    }
  }
}
