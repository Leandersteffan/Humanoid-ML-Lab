// Shows bouts: recorded ones from the test, or one that is being fenced right now in the browser.

import { Bout } from "./bout.js";
import { loadPolicy } from "./live.js";
import { loadEngine } from "./session.js";
import { Pair, SIDES, boutSize } from "./strip.js";

const STEP = 0.02;
const AFTER = 0.5; // s that a bout goes on after it is decided
const REPLAY_FROM = 0.55; // s before the end
const REPLAY_SPEED = 0.12;
const PAUSE = 1.0; // s between two bouts
const PARRY_SHOWN = 0.45; // s

export const VIEWPOINTS = {
  side: [0.0, -4.4, 0.75],
  above: [0.0, -1.5, 4.0],
  shoulder: [-3.3, -1.5, 0.95],
};

const OUTCOMES = {
  double: "Both hit at once, no touch",
  fall: "A robot fell",
  off: "Off the strip",
  close: "Too close, stopped",
  time: "No touch",
};

export function outcome({ kind, winner }, names) {
  if (kind === "riposte") return `Parried and hit back by ${names[winner]}`;
  if (kind === "right") return `Both hit, right of way for ${names[winner]}`;
  if (kind === "touch") return `Touch by ${names[winner]}`;
  return OUTCOMES[kind];
}

// The picture on the stage and the scoring box above it.
export class DuelView {
  constructor(stage, shape) {
    this.stage = stage;
    this.pair = new Pair(stage.scene, shape);
    this.box = document.createElement("div");
    this.box.className = "scorebox";
    this.box.setAttribute("aria-live", "polite");
    this.box.innerHTML = SIDES.map((side) => `<div class="lamp ${side}"><i></i><b></b></div>`).join("<p></p>");
    stage.host.append(this.box);
    this.lamps = [...this.box.querySelectorAll(".lamp")];
    this.message = this.box.querySelector("p");
    this.near = 1;
    this.look("side");
  }

  names(names) {
    this.lamps.forEach((lamp, i) => (lamp.querySelector("b").textContent = names[i]));
  }

  look(name) {
    this.stage.camera.position.fromArray(VIEWPOINTS[name]).add(this.stage.controls.target);
    this.near = 1;
  }

  // film: { state(i), count, touches, parries, result, names }
  show(film, time, { snap = false, replay = false } = {}) {
    const at = Math.min(Math.max(0, time / STEP), film.count - 1);
    const first = Math.min(Math.floor(at), Math.max(0, film.count - 2));
    const second = Math.min(first + 1, film.count - 1);
    if (snap) this.pair.clear();
    this.pair.show(film.state(first), film.state(second), at - first, time, film.touches);
    this.stage.follow(this.pair.middle, 0, snap, snap ? 1 : 0.1);
    this.zoom(snap ? 1 : 0.06);
    const hit = film.touches.map((t) => t !== null && time >= t);
    const decided = film.result && time >= film.decided;
    this.lamps.forEach((lamp, i) => {
      const counts = !film.result || film.result.winner === null || film.result.winner === i;
      lamp.classList.toggle("on", hit[i] && counts);
    });
    // A parry is certain only 0.3 s later, but shown when it happens.
    const parry = film.parries.find((p) => time >= p.met && time < p.met + PARRY_SHOWN);
    const text = decided
      ? outcome(film.result, film.names)
      : parry ? `Parry by ${film.names[parry.side]}` : replay ? "Replay in slow motion" : "";
    if (this.message.textContent !== text) this.message.textContent = text;
    this.message.classList.toggle("shown", text !== "");
  }

  // Robots that are far apart need more room in the picture.
  zoom(share) {
    const { camera, controls } = this.stage;
    const narrow = camera.aspect < 1.2 ? 1.25 / Math.max(0.55, camera.aspect) : 1;
    const wanted = (0.86 + 0.2 * Math.max(0, this.pair.apart - 1.4)) * narrow;
    const step = 1 + (wanted / this.near - 1) * share;
    camera.position.sub(controls.target).multiplyScalar(step).add(controls.target);
    this.near *= step;
  }

  visible(on) {
    this.box.hidden = !on;
    this.pair.fencers.forEach(({ model, tail }) => {
      model.root.visible = on;
      tail.mesh.visible = on;
    });
    if (!on) this.pair.clear();
  }
}

// Plays time forward, and shows the end of each bout again in slow motion.
class Player {
  constructor(view) {
    this.view = view;
    this.speed = 1;
    this.replays = true;
    this.active = false;
    this.playing = true;
  }

  start() {
    this.time = 0;
    this.phase = "bout";
    this.wait = 0;
    this.fresh = true;
  }

  get end() {
    return (this.film.count - 1) * STEP;
  }

  // Returns true when the bout and its replay are over.
  run(passed) {
    const { film } = this;
    if (this.phase === "bout") {
      this.time = Math.min(this.end, this.time + passed * this.speed);
      if (this.time < this.end || !film.result) return false;
      this.wait += passed;
      if (this.wait < 0.5) return false;
      const good = film.result.kind !== "time" && film.result.kind !== "off";
      if (this.replays && good && this.speed > REPLAY_SPEED) {
        this.phase = "replay";
        this.time = Math.max(0, film.decided - REPLAY_FROM);
        this.wait = 0;
        this.fresh = true;
        return false;
      }
      this.phase = "over";
    }
    if (this.phase === "replay") {
      this.time = Math.min(this.end, this.time + passed * REPLAY_SPEED);
      if (this.time < Math.min(this.end, film.decided + 0.1)) return false;
      this.phase = "over";
      this.wait = 0;
    }
    this.wait += passed;
    return this.wait > PAUSE;
  }

  show() {
    this.view.show(this.film, this.time, { snap: this.fresh, replay: this.phase === "replay" });
    this.fresh = false;
  }
}

// Recorded bouts, one after another.
export class Recorded extends Player {
  constructor(view, data, raw, title) {
    super(view);
    this.films = data.bouts.map((facts) => ({
      ...facts,
      names: [title(facts.left), title(facts.right)],
      state: (i) => new Float32Array(raw, facts.offset + i * boutSize * 4, boutSize),
    }));
    this.at = 0;
  }

  select(index) {
    this.at = index;
    this.film = this.films[index];
    this.view.names(this.film.names);
    this.start();
    this.onSelect?.(index);
  }

  seek(time) {
    this.phase = "bout";
    this.wait = 0;
    this.time = Math.min(this.end, Math.max(0, time));
    this.fresh = true;
  }

  frame(passed) {
    if (!this.active) return;
    if (this.playing && this.run(passed)) this.select((this.at + 1) % this.films.length);
    this.show();
  }

  setActive(active) {
    this.active = active;
    if (active) this.select(this.at);
  }
}

// Bouts simulated in the browser. The pictures run a little behind, so that they stay smooth.
export class Live extends Player {
  constructor(view, data, title) {
    super(view);
    this.data = data;
    this.title = title;
    this.names = ["final", "final"];
    this.wanted = [...this.names]; // chosen, but perhaps still loading
    this.networks = new Map();
    this.fencing = false;
  }

  async network(name) {
    if (!this.networks.has(name)) {
      const { sizes } = this.data.settings;
      this.networks.set(name, await loadPolicy(`data/fencing/${name}.bin`, ...(name === "moves" ? sizes.moves : sizes.tactics)));
    }
    return this.networks.get(name);
  }

  async load() {
    const [{ mujoco, xml }, moves] = await Promise.all([loadEngine("fencing"), this.network("moves"), this.network("final")]);
    this.moves = moves;
    this.bout = new Bout(mujoco, xml, this.data.settings);
    this.prepare();
  }

  async use(side, name) {
    this.wanted[side] = name;
    await this.network(name);
    if (this.wanted[side] !== name) return;
    this.names[side] = name;
    if (this.bout && !this.fencing) this.prepare();
  }

  // Both on guard, waiting for the start.
  prepare() {
    const tactics = this.names.map((name) => this.networks.get(name));
    this.bout.use(this.moves, tactics);
    this.bout.begin({ distance: 2.2 + 1.2 * Math.random(), middle: 0 });
    const states = [this.bout.state()];
    this.film = {
      names: this.names.map(this.title), touches: [null, null], parries: [], result: null, decided: null,
      count: 1, state: (i) => states[i],
    };
    this.states = states;
    this.view.names(this.film.names);
    this.spare = 0;
    this.start();
  }

  async begin() {
    if (!this.bout || this.fencing || this.waiting) return;
    this.waiting = true;
    try {
      await Promise.all(this.wanted.map((name) => this.network(name)));
    } finally {
      this.waiting = false;
    }
    if (!this.active) return;
    this.names = [...this.wanted];
    this.prepare();
    this.fencing = true;
    this.onChange?.({ phase: "fencing" });
  }

  simulate() {
    const { bout, film, states } = this;
    bout.step();
    states.push(bout.state());
    film.count = states.length;
    film.touches = bout.first.map((ms) => (Number.isFinite(ms) ? ms / 1000 : null));
    film.parries = bout.parries.map((p) => ({ ...p, met: p.time - 0.3 }));
    if (bout.result && !film.result) {
      film.result = bout.result;
      film.decided = bout.clock * STEP;
    }
  }

  get complete() {
    return this.film.result && this.end >= this.film.decided + AFTER;
  }

  frame(passed) {
    if (!this.active || !this.bout) return;
    if (this.fencing) {
      // Never more than what the picture needs, and never so much that the page stops reacting.
      const until = performance.now() + 28;
      const wanted = this.time + passed * this.speed + 2 * STEP;
      while (!this.complete && this.end < wanted && performance.now() < until) this.simulate();
      if (this.run(passed)) {
        this.fencing = false;
        const { result, names, touches, parries } = this.film;
        this.onChange?.({ phase: "done", result, names, touches, parries, seconds: this.film.decided });
      }
    }
    this.show();
  }

  setActive(active) {
    this.active = active;
    if (active && this.bout) {
      this.fencing = false;
      this.prepare();
    }
  }
}
