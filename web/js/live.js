// A G1 simulated in the browser: MuJoCo compiled to WebAssembly plus the trained network.

import { Policy, gravityInBody, observe } from "./policy.js";

export class LiveRobot {
  constructor(mujoco, xml, robot) {
    this.mujoco = mujoco;
    this.robot = robot;
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.data = new mujoco.MjData(this.model);
    // The eight contact spheres, four per foot, in the order of the training code.
    this.feet = [];
    const priority = this.model.geom_priority;
    for (let g = 0; g < this.model.ngeom; g++) if (priority[g] === 1) this.feet.push(g);
    this.reset();
  }

  reset({ jiggle = 0, phase = 0 } = {}) {
    const { mujoco, model, data, robot } = this;
    mujoco.mj_resetData(model, data);
    const start = robot.stand_qpos.slice();
    for (let j = 0; j < 29; j++) start[7 + j] += jiggle * (Math.random() * 0.1 - 0.05);
    data.qpos.set(start);
    mujoco.mj_forward(model, data);
    this.phase0 = phase;
    this.steps = 0;
    this.previous = new Float64Array(12);
    this.fallen = false;
  }

  // policy: Policy or null (the motors then only hold the starting pose).
  use(policy, { speed, stepping }) {
    this.policy = policy;
    this.speed = speed;
    this.stepping = stepping;
  }

  phase() {
    return (this.phase0 + this.steps / this.robot.cycle_steps) % 1;
  }

  // Walking can turn into standing only while the weight passes from one foot to the other.
  canStop() {
    const half = (this.phase() * 2) % 1;
    return !this.stepping || half < 0.14 || half > 0.86;
  }

  contact() {
    const at = this.data.geom_xpos;
    const lowest = [0, 1].map((foot) =>
      Math.min(...this.feet.slice(foot * 4, foot * 4 + 4).map((g) => at[g * 3 + 2])),
    );
    return lowest.map((height) => height <= this.robot.foot_radius);
  }

  push(x, y) {
    const speed = this.data.qvel;
    speed[0] += x;
    speed[1] += y;
  }

  // One control step of 0.02 s.
  step() {
    const { mujoco, model, data, robot } = this;
    let action = new Float64Array(12);
    if (this.policy && !this.fallen) {
      action = this.policy
        .act(
          observe(robot, {
            qpos: data.qpos,
            qvel: data.qvel,
            previous: this.previous,
            phase: this.phase(),
            contact: this.contact(),
            speed: this.speed,
            stepping: this.stepping,
          }),
        )
        .map((a) => Math.min(robot.action_clip, Math.max(-robot.action_clip, a)));
    }
    const target = robot.stand_qpos.slice(7);
    robot.legs.forEach((leg, i) => (target[leg] += robot.action_scale * action[i]));
    data.ctrl.set(target.map((v, j) => Math.min(robot.joint_high[j], Math.max(robot.joint_low[j], v))));
    for (let i = 0; i < robot.physics_steps; i++) mujoco.mj_step(model, data);
    this.previous = action;
    this.steps += 1;
    const gravity = gravityInBody(data.qpos);
    if (data.qpos[2] < robot.fall_height || gravity[2] > robot.fall_gravity_z) this.fallen = true;
    return action;
  }
}

export async function loadPolicy(url, ...sizes) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url}`);
  return new Policy(await response.arrayBuffer(), ...sizes);
}
