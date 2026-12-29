// The recorded test: the checkpoints throw one after another on the same field.

import { Trail, javelinModel, placeJavelin } from "./field.js";
import { Footprints, RobotModel, THREE, blend } from "./scene.js";
import { RUNS, steps } from "./skills.js";

const PAUSE = 1.2; // s between two throws

const turnA = new THREE.Quaternion();
const turnB = new THREE.Quaternion();

// Robot and javelin between two recorded or simulated states.
export function blendThrow(a, b, share, out) {
  blend(a, b, share, out);
  for (let i = 36; i < 39; i++) out[i] = a[i] + (b[i] - a[i]) * share;
  turnA.set(a[40], a[41], a[42], a[39]);
  turnB.set(b[40], b[41], b[42], b[39]);
  turnA.slerp(turnB, share);
  out[39] = turnA.w;
  out[40] = turnA.x;
  out[41] = turnA.y;
  out[42] = turnA.z;
  return out;
}

// The camera stays with the robot, or leaves with the javelin and rests where it lands.
export function followThrow(stage, pose, released, mode, snap = false) {
  const away = mode === "javelin" && released;
  const [x, y] = away ? [pose[36] - 0.4, pose[37] * 0.6] : [pose[0] + 0.25, pose[1]];
  // The further behind, the faster it catches up: a good throw leaves at 20 m/s.
  const behind = Math.abs(x - stage.controls.target.x);
  const share = snap ? 1 : away ? Math.min(0.5, 0.09 + 0.1 * behind) : 0.12;
  stage.follow(x, y, snap, share);
  stage.lift(away ? Math.max(0, pose[38] - 1.8) : 0, share);
}

export function result(facts) {
  const meters = `${Math.max(0, facts.distance_m).toFixed(2)} m`;
  if (facts.fell_at !== null) return `${meters}, fell`;
  return facts.tip_first ? meters : `${meters}, flat`;
}

export class Contest {
  constructor(stage, shape, data, recordings, releaseTime) {
    this.stage = stage;
    this.recordings = recordings;
    this.releaseTime = releaseTime;
    this.model = new RobotModel(shape);
    this.prints = new Footprints(stage.scene);
    stage.scene.add(this.model.root);
    this.throwers = recordings.map((recording) => {
      const javelin = javelinModel(data.settings.air);
      const tag = document.createElement("button");
      tag.type = "button";
      tag.className = "tag";
      tag.textContent = `${RUNS[recording.run]}: ${Math.max(0, recording.distance_m).toFixed(1)} m`;
      tag.addEventListener("click", () => this.select(this.throwers.findIndex((t) => t.recording === recording)));
      stage.host.append(tag);
      stage.scene.add(javelin);
      return { recording, javelin, tag, trail: new Trail(stage.scene) };
    });
    this.playing = true;
    this.active = true;
    this.speed = 1;
    this.camera = "javelin";
    this.pose = new Float64Array(43);
    this.select(0);
  }

  // Seconds in the recording of this throw.
  get length() {
    return (this.throwers[this.at].recording.frames - 1) / 50;
  }

  // Earlier throws stay on the field, later ones have not happened yet.
  select(index) {
    this.at = index;
    this.throwers.forEach(({ recording, javelin, trail }, i) => {
      trail.clear();
      if (i < index) {
        placeJavelin(javelin, recording.poses[recording.frames - 1]);
        this.draw(trail, recording, Infinity);
      }
    });
    this.seek(0);
  }

  seek(time) {
    this.time = Math.min(this.length, Math.max(0, time));
    this.prints.clear();
    this.dots = 0;
    this.throwers[this.at].trail.clear();
    this.show(true);
  }

  frame(passed) {
    if (!this.active) return;
    if (this.playing) {
      this.time += passed * this.speed;
      if (this.time > this.length + PAUSE) this.select((this.at + 1) % this.throwers.length);
    }
    this.show(false);
  }

  draw(trail, recording, time) {
    const last = Math.min(time, recording.landed_at ?? (recording.frames - 1) / 50);
    let count = trail.mesh.count;
    for (; this.releaseTime + count * 0.04 <= last; count++) {
      const pose = recording.poses[Math.round((this.releaseTime + count * 0.04) * 50)];
      if (!pose) break;
      trail.add(pose[36], pose[37], pose[38]);
    }
  }

  show(snap) {
    const time = Math.min(this.time, this.length);
    const { recording, javelin, trail } = this.throwers[this.at];
    const at = Math.min(time * 50, recording.frames - 1.001);
    const first = Math.floor(at);
    const pose = blendThrow(recording.poses[first], recording.poses[first + 1], at - first, this.pose);
    this.model.setPose(pose);
    placeJavelin(javelin, pose);
    if (recording.fell_at === null || time < recording.fell_at) this.prints.update(this.model);
    this.draw(trail, recording, time);
    followThrow(this.stage, pose, time > this.releaseTime + 0.1, this.camera, snap);
    const landed = recording.landed_at !== null && time >= recording.landed_at;
    this.throwers.forEach((thrower, i) => {
      thrower.javelin.visible = this.active && i <= this.at;
      const done = i < this.at || (i === this.at && landed);
      const { position } = thrower.javelin;
      const spot = this.stage.project(new THREE.Vector3(position.x, position.y, position.z + 0.45));
      const inside = spot.front && spot.x > 40 && spot.x < this.stage.host.clientWidth - 40 && spot.y > 20;
      thrower.tag.style.display = this.active && done && inside ? "" : "none";
      thrower.tag.style.transform = `translate(${spot.x}px, ${spot.y}px) translate(-50%, -100%)`;
    });
    this.onState?.({ index: this.at, time, landed });
  }

  setActive(active) {
    this.active = active;
    this.model.root.visible = active;
    this.throwers.forEach(({ javelin, tag, trail }) => {
      javelin.visible = active;
      trail.mesh.visible = active;
      tag.style.display = "none";
    });
    this.prints.clear();
    if (active) this.seek(this.time);
  }
}

export function contestBoard(host, contest, data) {
  const best = Math.max(1, ...contest.recordings.map((r) => r.distance_m));
  const rows = contest.recordings.map((recording, i) => {
    const { training_steps: count } = data.report.results.find((r) => r.name === recording.run);
    const row = document.createElement("li");
    row.innerHTML = `
      <button type="button">
        <span class="run">${RUNS[recording.run]}</span>
        <span class="count">${count ? steps(count) : "only follows the sketch"}</span>
        <span class="now"></span>
        <span class="lane"><i></i></span>
      </button>`;
    const button = row.querySelector("button");
    button.addEventListener("click", () => contest.select(i));
    host.append(row);
    return { row, button, recording, now: row.querySelector(".now"), bar: row.querySelector("i") };
  });
  let shown = "";
  contest.onState = ({ index, landed }) => {
    const state = `${index}${landed}`;
    if (state === shown) return;
    shown = state;
    rows.forEach(({ row, button, recording, now, bar }, i) => {
      const done = i < index || (i === index && landed);
      button.setAttribute("aria-pressed", String(i === index));
      row.classList.toggle("down", done && recording.fell_at !== null);
      now.textContent = done ? result(recording) : i === index ? "throwing" : "";
      bar.style.width = done ? `${Math.max(0, recording.distance_m / best) * 100}%` : "0";
    });
  };
}
