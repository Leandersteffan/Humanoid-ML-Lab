// A whole bout in the browser: the physics, what the fencers see, and the referee.
// Mirrors skills/fencing/world.py and tactics.py; tests/bout_check.mjs compares the two.

import { Fencer, HOLD, LUNGE, cross, dot, minus, plus, size } from "./fencer.js";

const clip = (v, low, high) => Math.min(high, Math.max(low, v));
const HIPS_SEEN = [0.8, 0, 0.94, 1.5, 0, 0.86, 1.9, 0, 0.8, 2.1, 1.8];

// Counts a parry only if the attacker's point was about to arrive at the body, the blades met,
// the point left its line, and no touch followed for 0.3 s.
class ParryJudge {
  constructor(rules) {
    this.rules = rules;
    Object.assign(this, { open: -1, turned: false, used: false, wasOn: false });
  }

  look(attack, miss, flight, steel, hit) {
    const { on_line: onLine, off_line: offLine, arrives, wait } = this.rules;
    const on = attack && flight < arrives && miss < onLine;
    this.used &&= attack;
    if (steel && (on || this.wasOn) && this.open < 0 && !this.used) [this.open, this.turned] = [0, false];
    if (this.open >= 0) {
      this.turned ||= miss > offLine;
      this.open += 1;
    }
    if (hit) this.open = -1;
    const done = this.open >= wait;
    const success = done && this.turned;
    this.used ||= success;
    if (done) this.open = -1;
    this.wasOn = on;
    return success;
  }
}

// Who gets the touch when both hit: the one whose lunge began first, until the other one parries.
class RightOfWay {
  constructor(settings) {
    this.settings = settings;
    Object.assign(this, { spoiled: [false, false], answer: [0, 0], now: [false, false] });
  }

  look(going, age, taken) {
    this.spoiled = this.spoiled.map((s, i) => s && going[i]);
    this.answer = this.answer.map((a) => Math.max(a - 1, 0));
    const fresh = [0, 1].map((i) => taken[i] && going[1 - i] && !this.spoiled[1 - i]);
    fresh.forEach((yes, i) => {
      if (!yes) return;
      this.spoiled[1 - i] = true;
      this.answer[i] = this.settings.riposte_steps;
      this.answer[1 - i] = 0;
    });
    const old = age.map((a, i) => (going[i] && !this.spoiled[i] ? a + 1 : 0));
    this.now = [0, 1].map((i) => this.answer[i] > 0 || (old[i] > old[1 - i] && !(this.answer[1 - i] > 0)));
  }
}

// How far the point would pass from the middle of the body if it flew straight on.
function lineMiss({ tip, low, high }, direction, reach) {
  const [u, v, w] = [direction.map((c) => c * reach), minus(high, low), minus(tip, low)];
  const [a, b, c, d, e] = [dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w)];
  let s = clip((b * e - c * d) / Math.max(a * c - b * b, 1e-9), 0, 1);
  const t = clip((b * s + e) / c, 0, 1);
  s = clip((b * t - d) / Math.max(a, 1e-9), 0, 1);
  return size(plus(plus(w, u, s), v, -t));
}

export class Bout {
  constructor(mujoco, xml, settings) {
    this.mujoco = mujoco;
    this.settings = settings;
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.data = new mujoco.MjData(this.model);
    this.fencers = [new Fencer(this, 0), new Fencer(this, 1)];
    this.movement = null;
    this.random = Math.random;
  }

  reading(name) {
    const [first, count] = this.settings.sensors[name];
    return this.log.map((row) => row.subarray(first, first + count));
  }

  // The network that moves the bodies is the same for both. `tactics` holds one network each.
  use(movement, tactics) {
    this.movement = movement;
    this.tactics = tactics;
  }

  begin({ distance = 2.4, middle = 0, wobble = true } = {}) {
    const { mujoco, model, data, settings } = this;
    mujoco.mj_resetData(model, data);
    this.fencers.forEach((fencer) => {
      const noise = Array.from({ length: 35 }, () => (wobble ? 2 * this.random() - 1 : 0));
      fencer.startPose(-distance / 2 + fencer.sign * middle, noise);
    });
    mujoco.mj_forward(model, data);
    this.log = Array.from({ length: settings.physics_steps }, () => Float64Array.from(data.sensordata));
    this.fencers.forEach((fencer) => fencer.settle());
    this.clock = 0;
    // Nobody reacts at once when the bout begins, and not both at the same moment.
    this.waits = [0, 1].map(() => (wobble ? Math.floor(this.random() * (this.settings.start + 1)) : 0));
    this.first = [Infinity, Infinity]; // ms of the first touch of each fencer
    this.force = [0, 0];
    this.steel = [[0, 0, 0], [0, 0, 0]];
    this.judges = this.fencers.map(() => new ParryJudge(settings.parry));
    this.parries = [];
    this.right = new RightOfWay(settings);
    this.hadRight = [false, false]; // at the first touch of the bout
    const now = this.pictures();
    this.past = Array.from({ length: settings.delay + settings.spacing * (settings.frames - 1) + 1 }, () => now);
    this.result = null;
  }

  // What others can see of each fencer, in its own frame.
  pictures() {
    return this.fencers.map((f) => [
      f.place("chain4"), f.place("chain0"), f.place("trunk"), f.footPlaces().map((p) => p[0]), this.right.now[f.side],
    ]);
  }

  ready(side) {
    return this.fencers[side].ready && this.clock >= this.waits[side];
  }

  view(side) {
    const { settings } = this;
    const me = this.fencers[side];
    const x = me.pose[0];
    const relative = (name, usual) => minus(minus(me.place(name), [x, 0, 0]), usual);
    const out = [
      ...me.order.map((v, i) => (v - settings.ask_middle[i]) / settings.ask_half[i]),
      ...relative("chain0", settings.on_guard.slice(0, 3)),
      ...relative("chain4", [1.18, 0, 0.94]),
      ...me.tipSpeed.map((v) => 0.2 * v),
      ...[0, 1, 2, 3].map((m) => (m === me.move ? 1 : 0)),
      this.ready(side) ? 1 : 0, me.progress, me.motion[0],
      ...this.steel[side],
      me.trunkTurn[2], me.trunkTurn[5],
      Math.min(x + settings.strip, 3) / 3, (this.clock * 0.02) / settings.max_seconds,
      ...[side, 1 - side].map((s) => (this.past.at(-1 - settings.delay)[s][4] ? 1 : 0)),
    ];
    for (let i = 0; i < settings.frames; i++) {
      const [tip, guard, trunk, feet] = this.past.at(-1 - settings.delay - settings.spacing * i)[1 - side];
      const seen = [tip, guard, trunk].flatMap((p) => [-p[0] - x, -p[1], p[2]]).concat(feet.map((f) => -f - x));
      seen.forEach((v, k) => out.push((v + this.blur() - HIPS_SEEN[k]) / 0.5));
    }
    return out.map((v) => clip(v, -6, 6));
  }

  // The fencers do not see perfectly: normally distributed, 8 mm.
  blur() {
    if (!this.settings.seen_noise) return 0;
    const r = Math.sqrt(-2 * Math.log(1 - this.random()));
    return this.settings.seen_noise * r * Math.cos(2 * Math.PI * this.random());
  }

  // Which move, and where guard and point should go.
  think(side) {
    const out = this.tactics[side].act(this.view(side));
    const { ask_middle: middle, ask_half: half } = this.settings;
    const scores = Array.from(out.slice(0, 4));
    const top = Math.max(...scores);
    const chances = scores.map((s) => Math.exp(s - top));
    let left = this.random() * chances.reduce((a, b) => a + b, 0);
    let move = 0;
    while (move < 3 && (left -= chances[move]) > 0) move += 1;
    return { move, ask: middle.map((m, i) => m + half[i] * clip(out[4 + i], -1, 1)) };
  }

  // Own point and blade, and the opponent's body, in the own frame.
  lines(side) {
    const [me, other] = [this.fencers[side], this.fencers[1 - side]];
    const [ax, ay, az] = me.last("aim");
    const up = [other.trunkTurn[2], other.trunkTurn[5], other.trunkTurn[8]];
    const seen = ([x, y, z]) => [-x, -y, z];
    return {
      tip: me.place("chain4"), blade: [me.sign * ax, me.sign * ay, az],
      low: seen(plus(other.trunk, up, -0.12)), high: seen(plus(other.trunk, up, 0.38)),
    };
  }

  // Force along the blade on the button, for every millisecond.
  pressure(fencer) {
    const aim = fencer.all("aim");
    return fencer.all("hit").map((h, i) => {
      const [normal, along] = [h.slice(4, 7), h.slice(7, 10)];
      const other = cross(normal, along);
      const force = [0, 1, 2].map((k) => h[0] * normal[k] + h[1] * along[k] + h[2] * other[k]);
      return Math.abs(dot(force, aim[i]));
    });
  }

  // Both fencers decide, unless their orders are given.
  decide(orders = [this.think(0), this.think(1)]) {
    this.fencers.forEach((fencer, i) => {
      if (this.ready(i) && (orders[i].move !== HOLD || fencer.move !== HOLD)) fencer.command(orders[i].move);
      fencer.aim(orders[i].ask);
    });
    this.felt = [[0, 0, 0], [0, 0, 0]];
    this.half = 0;
  }

  // One control step of 0.02 s. A decision holds for two of them.
  step(orders) {
    const { mujoco, model, data, settings } = this;
    if (this.clock % settings.controls === 0) this.decide(orders);
    this.actions = this.fencers.map((fencer) => this.movement.act(fencer.observe()));
    this.fencers.forEach((fencer, i) => fencer.drive(this.actions[i]));
    data.qacc_warmstart.fill(0);
    this.log = [];
    for (let i = 0; i < settings.physics_steps; i++) {
      mujoco.mj_step(model, data);
      this.log.push(Float64Array.from(data.sensordata));
    }
    this.fencers.forEach((fencer) => fencer.moved());
    const start = this.clock * settings.physics_steps;
    this.clock += 1;
    const open = Math.min(...this.first) === Infinity;
    this.fencers.forEach((fencer, i) => {
      const force = this.pressure(fencer);
      this.force[i] = Math.max(this.force[i], ...force);
      const down = force.findIndex((f, k) => k > 0 && f >= settings.touch_force && force[k - 1] >= settings.touch_force);
      if (down > 0 && this.first[i] === Infinity) this.first[i] = start + down;
    });
    const going = this.fencers.map((f) => f.move === LUNGE && f.moveStep < settings.attack_steps);
    this.fencers.forEach((fencer, i) => {
      const steel = fencer.all("steel");
      const share = steel.filter((s) => s[0] > 0).length / steel.length;
      const push = steel.reduce((sum, s) => sum + size(s.subarray(1, 4)), 0) / steel.length;
      [share > 0 ? 1 : 0, share, Math.min(push / 20, 3)].forEach((v, k) => (this.felt[i][k] = Math.max(this.felt[i][k], v)));
      const other = this.fencers[1 - i];
      const line = this.lines(1 - i);
      const [vx, vy, vz] = fencer.motion;
      const closing = minus(other.tipSpeed, [-vx, -vy, vz]);
      const parried = this.judges[i].look(going[1 - i] && !going[i], lineMiss(line, line.blade, 1.2), lineMiss(line, closing, 0.25), share > 0, this.first[1 - i] < Infinity);
      if (parried) this.parries.push({ side: i, time: this.clock * 0.02 });
    });
    this.right.look(going, this.fencers.map((f) => f.moveStep), this.judges.map((j) => j.turned && j.open >= 0));
    if (open) this.hadRight = this.right.now;
    this.past.push(this.pictures());
    this.past.shift();
    if (this.clock % settings.controls === 0) this.steel = this.felt;
    this.result ??= this.judge();
  }

  // Null while the bout goes on.
  judge() {
    const { settings, first } = this;
    const now = this.clock * settings.physics_steps;
    const touch = Math.min(...first);
    const fallen = this.fencers.map((f) => f.fallen);
    const close = -(this.fencers[0].trunk[0] + this.fencers[1].trunk[0]) < settings.too_close;
    if (touch < Infinity) {
      // A fall or a collision right after a touch ends the wait for the other one.
      if (touch + settings.lockout_ms >= now && !close && !fallen[0] && !fallen[1]) return null;
      const both = Math.max(...first) < Infinity;
      const winner = both ? this.hadRight.indexOf(true) : first.indexOf(touch);
      if (winner < 0) return { kind: "double", winner: null };
      const parry = this.parries.findLast((p) => p.side === winner);
      if (parry && first[winner] / 1000 - parry.time < 1) return { kind: "riposte", winner };
      return { kind: both ? "right" : "touch", winner };
    }
    if (fallen[0] || fallen[1]) return { kind: "fall", winner: null, who: fallen };
    const off = this.fencers.findIndex((f) => Math.max(...f.feet.map((p) => p[0])) < -settings.strip);
    if (off >= 0) return { kind: "off", winner: 1 - off };
    if (close) return { kind: "close", winner: null };
    if (this.clock * 0.02 >= settings.max_seconds) return { kind: "time", winner: null };
    return null;
  }

  state() {
    return Float64Array.from(this.data.qpos);
  }
}
