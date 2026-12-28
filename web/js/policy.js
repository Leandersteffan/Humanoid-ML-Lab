// The trained network and the observation it expects.
// Mirrors skills/locomotion/env.py and ppo.py; tests/web_check.mjs compares the two.

const OBSERVATION = 54;
const ACTIONS = 12;
const LAYERS = [OBSERVATION, 256, 128, ACTIONS];

export class Policy {
  constructor(buffer) {
    const data = new Float32Array(buffer);
    let at = 0;
    const take = (count) => data.subarray(at, (at += count));
    this.mean = take(OBSERVATION);
    this.spread = take(OBSERVATION);
    this.layers = [];
    for (let i = 1; i < LAYERS.length; i++) {
      this.layers.push({ weight: take(LAYERS[i] * LAYERS[i - 1]), bias: take(LAYERS[i]) });
    }
    if (at !== data.length) throw new Error("The network file has an unexpected size.");
  }

  act(observation) {
    let x = new Float64Array(OBSERVATION);
    for (let i = 0; i < OBSERVATION; i++) {
      x[i] = Math.min(8, Math.max(-8, (observation[i] - this.mean[i]) / this.spread[i]));
    }
    this.layers.forEach(({ weight, bias }, index) => {
      const out = new Float64Array(bias.length);
      for (let row = 0; row < bias.length; row++) {
        let sum = bias[row];
        const start = row * x.length;
        for (let i = 0; i < x.length; i++) sum += weight[start + i] * x[i];
        const last = index === this.layers.length - 1;
        out[row] = last || sum > 0 ? sum : Math.expm1(sum);
      }
      x = out;
    });
    return x;
  }
}

export function gravityInBody(q) {
  const [w, x, y, z] = [q[3], q[4], q[5], q[6]];
  return [2 * (w * y - x * z), -2 * (y * z + w * x), 1 - 2 * (w * w + z * z)];
}

export function heading(q) {
  const [w, x, y, z] = [q[3], q[4], q[5], q[6]];
  return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}

// qpos and qvel are MuJoCo's position and velocity arrays. contact is [left, right].
export function observe(robot, { qpos, qvel, previous, phase, contact, speed, stepping }) {
  const yaw = heading(qpos);
  const [cos, sin] = [Math.cos(yaw), Math.sin(yaw)];
  const angle = 2 * Math.PI * phase;
  const out = [
    qvel[3], qvel[4], qvel[5],
    ...gravityInBody(qpos),
    cos * qvel[0] + sin * qvel[1], cos * qvel[1] - sin * qvel[0], qvel[2],
    speed, 0, 0,
    yaw,
    qpos[2] - robot.stand_height,
  ];
  for (const leg of robot.legs) out.push(qpos[7 + leg] - robot.stand_qpos[7 + leg]);
  for (const leg of robot.legs) out.push(qvel[6 + leg]);
  out.push(...previous);
  out.push(stepping ? Math.sin(angle) : 0, stepping ? Math.cos(angle) : 0);
  out.push(contact[0] ? 1 : 0, contact[1] ? 1 : 0);
  return out;
}
