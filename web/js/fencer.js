// One of the two fencers: what it senses, what it is told to do, and how its motors carry that out.
// Mirrors skills/fencing/moves.py and arm.py; tests/bout_check.mjs compares the two.
//
// Every fencer lives in its own frame: x points at the opponent and y to its left.

import { gravityInBody, heading } from "./policy.js";

const QPOS = 42;
const QVEL = 41;
const STEP = 0.02; // s per control step
export const HOLD = 0;
export const LUNGE = 3;

const clip = (v, low, high) => Math.min(high, Math.max(low, v));
export const minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const plus = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const size = (a) => Math.hypot(a[0], a[1], a[2]);

// Matrices are nine numbers, row by row.
const turned = (m, v) => [dot(m.slice(0, 3), v), dot(m.slice(3, 6), v), dot(m.slice(6, 9), v)];
const turnedBack = (m, v) => [0, 1, 2].map((i) => m[i] * v[0] + m[3 + i] * v[1] + m[6 + i] * v[2]);
function times(a, b) {
  const out = new Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) out[3 * r + c] = a[3 * r] * b[c] + a[3 * r + 1] * b[3 + c] + a[3 * r + 2] * b[6 + c];
  }
  return out;
}
function about([x, y, z], angle) {
  const [s, c] = [Math.sin(angle), Math.cos(angle)];
  const k = 1 - c;
  return [
    c + k * x * x, k * x * y - s * z, k * x * z + s * y,
    k * x * y + s * z, c + k * y * y, k * y * z - s * x,
    k * x * z - s * y, k * y * z + s * x, c + k * z * z,
  ];
}
function matrix([w, x, y, z]) {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}
const halfTurn = ([w, x, y, z]) => [-z, -y, x, w];

export function bladeDirection(left, up) {
  const v = [Math.sqrt(Math.max(1 - left * left - up * up, 0.05)), left, up];
  const n = size(v);
  return v.map((c) => c / n);
}

// Which arm angles bring the guard here and aim the blade there?
function armAngles({ layers, middle, half }, guard, blade) {
  let x = [...guard, ...blade];
  for (const { weight, bias } of layers) {
    x = bias.map((b, r) => Math.tanh(weight[r].reduce((sum, w, i) => sum + w * x[i], b)));
  }
  return x.map((v, j) => middle[j] + half[j] * v);
}

// How far each target angle has to lie beyond the wanted one, so that the motors hold arm and épée up.
function armWeight({ links, stiffness }, q, trunkTurn) {
  let [turn, place] = [trunkTurn, [0, 0, 0]];
  const parts = links.map(({ pos, turn: fixed, axis, mass, center }, k) => {
    place = plus(place, turned(turn, pos));
    turn = times(times(turn, fixed), about(axis, q[k]));
    return { axis: turned(turn, axis), spot: place, center: plus(place, turned(turn, center)), mass };
  });
  const out = new Array(links.length);
  let [load, pull] = [0, [0, 0, 0]];
  for (let k = links.length - 1; k >= 0; k--) {
    const { axis, spot, center, mass } = parts[k];
    load += mass;
    pull = plus(pull, center, mass);
    const lever = plus(pull, spot, -load);
    out[k] = (9.81 * (axis[0] * lever[1] - axis[1] * lever[0])) / stiffness[k];
  }
  return out;
}

export class Fencer {
  // world: { data, reading(name), settings }. side: 0 for the left fencer, 1 for the right one.
  constructor(world, side) {
    this.world = world;
    this.side = side;
    this.letter = "ab"[side];
    this.sign = side ? -1 : 1;
  }

  // Starting

  startPose(anchor, wobble) {
    const { settings } = this.world;
    const pose = settings.start_pose.slice();
    pose[0] += anchor;
    for (let j = 0; j < 29; j++) pose[7 + j] = clip(pose[7 + j] + 0.03 * wobble[j], settings.joint_low[j], settings.joint_high[j]);
    const motion = new Array(QVEL).fill(0);
    for (let i = 0; i < 6; i++) motion[i] = wobble[29 + i] * [0.1, 0.1, 0.03, 0.1, 0.1, 0.1][i];
    Object.assign(this, {
      move: HOLD, moveStep: 0, anchor, ask: settings.on_guard.slice(), order: settings.on_guard.slice(),
      previous: new Array(29).fill(0), lastArm: pose.slice(29, 36), tipSpeed: [0, 0, 0],
    });
    if (this.side) {
      [pose[0], pose[1], motion[0], motion[1]] = [-pose[0], -pose[1], -motion[0], -motion[1]];
      halfTurn(pose.slice(3, 7)).forEach((v, i) => (pose[3 + i] = v));
    }
    this.world.data.qpos.set(pose, QPOS * this.side);
    this.world.data.qvel.set(motion, QVEL * this.side);
  }

  // Called once the simulation has worked out where everything is.
  settle() {
    this.sense();
    this.feet = this.footPlaces();
    this.tip = this.place("chain4");
  }

  // Senses

  sense() {
    const { data } = this.world;
    this.pose = Array.from(data.qpos.slice(QPOS * this.side, QPOS * (this.side + 1)));
    this.motion = Array.from(data.qvel.slice(QVEL * this.side, QVEL * (this.side + 1)));
    let quat = this.last("trunk_turn");
    if (this.side) {
      for (const list of [this.pose, this.motion]) [list[0], list[1]] = [-list[0], -list[1]];
      halfTurn(this.pose.slice(3, 7)).forEach((v, i) => (this.pose[3 + i] = v));
      quat = halfTurn(quat);
    }
    this.trunkTurn = matrix(quat);
    this.trunk = this.place("trunk");
  }

  // All physics steps of a sensor, or only the last one.
  all(name) {
    return this.world.reading(`${this.letter}_${name}`);
  }

  last(name) {
    return this.all(name).at(-1);
  }

  place(name) {
    const [x, y, z] = this.last(name);
    return [this.sign * x, this.sign * y, z];
  }

  footPlaces() {
    return [this.place("left_foot"), this.place("right_foot")];
  }

  get fallen() {
    const { settings } = this.world;
    return this.pose[2] < settings.fall_height || gravityInBody(this.pose)[2] > settings.fall_gravity_z;
  }

  // Orders

  get length() {
    return this.world.settings.moves.length[this.move];
  }

  get ready() {
    return this.moveStep >= this.length - 1;
  }

  get progress() {
    return this.move === HOLD ? 0 : this.moveStep / Math.max(this.length - 1, 1);
  }

  get row() {
    return this.world.settings.moves.first[this.move] + Math.min(this.moveStep, this.length - 1);
  }

  command(move) {
    this.move = move;
    this.moveStep = 0;
    const feet = this.footPlaces();
    this.anchor = (feet[0][0] + feet[1][0]) / 2 - this.world.settings.stance_x;
  }

  aim(ask) {
    const { ask_low: low, ask_high: high } = this.world.settings;
    this.ask = ask.map((v, i) => clip(v, low[i], high[i]));
  }

  wanted() {
    const { order } = this;
    const reach = this.world.settings.blade;
    const guard = [this.pose[0] + order[0], order[1], order[2]];
    const blade = bladeDirection(order[3] / reach, order[4] / reach);
    return { guard, blade, point: plus(guard, blade, reach) };
  }

  observe() {
    const { pose, motion, world } = this;
    const { settings } = world;
    const goal = settings.moves.pose[this.row];
    const feet = settings.moves.feet[this.row];
    const { guard, point } = this.wanted();
    const { progress } = this;
    const out = [
      motion[3], motion[4], motion[5],
      ...gravityInBody(pose),
      motion[0], motion[1], motion[2],
      heading(pose) - heading(goal),
      pose[2] - 0.66,
      goal[0] + this.anchor - pose[0], -pose[1],
    ];
    for (let j = 0; j < 29; j++) out.push(pose[7 + j] - goal[7 + j]);
    for (let j = 0; j < 29; j++) out.push(0.1 * motion[6 + j]);
    out.push(...this.previous);
    for (let m = 0; m < 4; m++) out.push(m === this.move ? 1 : 0);
    out.push(Math.sin(Math.PI * progress), Math.cos(Math.PI * progress), progress);
    this.ask.forEach((v, i) => out.push(v - settings.on_guard[i]));
    this.order.forEach((v, i) => out.push(v - settings.on_guard[i]));
    out.push(...minus(guard, this.place("chain0")), ...minus(point, this.place("chain4")));
    out.push(...this.tipSpeed.map((v) => 0.2 * v));
    feet.forEach(([x, y], i) => out.push(x + this.anchor - this.feet[i][0], y - this.feet[i][1]));
    for (const foot of ["left", "right"]) out.push(size(this.last(`${foot}_floor`)) / 300);
    const steel = this.all("steel");
    out.push(steel.filter((s) => s[0] > 0).length / steel.length);
    return out;
  }

  // Motor targets for the next 20 ms.
  drive(action) {
    const { settings } = this.world;
    this.order = this.order.map((v, i) => {
      const reach = settings.ask_speed[i] * STEP;
      return v + clip(this.ask[i] - v, -reach, reach);
    });
    this.moveStep = Math.min(this.moveStep + 1, this.length - 1);
    const { row } = this;
    const goal = settings.moves.pose[row];
    const push = settings.moves.push[row];
    const { guard, blade } = this.wanted();
    const arm = armAngles(
      settings.arm, turnedBack(this.trunkTurn, minus(guard, this.trunk)), turnedBack(this.trunkTurn, blade),
    );
    const weight = armWeight(settings.weight, arm, this.trunkTurn);
    const moves = action.map((a) => clip(a, -settings.action_clip, settings.action_clip));
    const targets = Array.from(moves, (a, j) => {
      const k = j - 22;
      const base = k < 0
        ? goal[7 + j] + push[j]
        : arm[k] + weight[k] + (settings.arm_lead * (arm[k] - this.lastArm[k]) / STEP) * settings.arm_damping[k];
      return clip(base + settings.action_scale[j] * a, settings.joint_low[j], settings.joint_high[j]);
    });
    this.lastArm = arm;
    this.previous = Array.from(moves);
    this.world.data.ctrl.set(targets, 29 * this.side);
  }

  // After those 20 ms.
  moved() {
    this.sense();
    this.feet = this.footPlaces();
    const tip = this.place("chain4");
    this.tipSpeed = minus(tip, this.tip).map((v) => v / STEP);
    this.tip = tip;
  }
}
