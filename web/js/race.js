// The recorded test: every checkpoint side by side, same start, same pushes.

import { Footprints, LANE, PushArrow, RobotModel, THREE, blend } from "./scene.js";
import { RUNS, steps } from "./skills.js";

const LENGTH = 20; // s

export class Race {
  constructor(stage, shape, recordings, names) {
    this.stage = stage;
    this.recordings = recordings;
    this.time = 0;
    this.playing = true;
    this.focus = "final";
    this.active = true;
    this.runners = names.map((name, i) => {
      const model = new RobotModel(shape);
      stage.scene.add(model.root);
      const tag = document.createElement("button");
      tag.type = "button";
      tag.className = "tag";
      tag.textContent = RUNS[name];
      tag.addEventListener("click", () => this.setFocus(name));
      stage.host.append(tag);
      return {
        name, model, tag,
        lane: ((names.length - 1) / 2 - i) * LANE,
        prints: new Footprints(stage.scene, 60),
        arrow: new PushArrow().addTo(stage.scene),
      };
    });
    this.choose("pushed");
  }

  choose(label) {
    this.label = label;
    for (const runner of this.runners) {
      runner.recording = this.recordings.find((r) => r.run === runner.name && r.label === label);
      runner.model.root.position.y = runner.lane;
    }
    this.seek(0);
  }

  get pushes() {
    return this.runners.at(-1).recording.pushes;
  }

  setFocus(name) {
    this.focus = name;
    this.runners.forEach((r) => r.tag.setAttribute("aria-pressed", String(r.name === name)));
  }

  seek(time) {
    this.time = Math.min(LENGTH, Math.max(0, time));
    this.runners.forEach((r) => r.prints.clear());
    this.draw(true);
  }

  frame(passed) {
    if (!this.active) return;
    if (this.playing) {
      this.time += passed;
      if (this.time > LENGTH + 1.5) this.seek(0);
    }
    this.draw(false);
  }

  draw(snap) {
    const time = Math.min(this.time, LENGTH);
    const state = [];
    for (const runner of this.runners) {
      const { recording, model, lane } = runner;
      const at = Math.min(time * 25, recording.frames - 1.001);
      const first = Math.floor(at);
      const pose = blend(recording.poses[first], recording.poses[first + 1], at - first);
      model.setPose(pose);
      const fell = recording.fell_at !== null && time >= recording.fell_at;
      if (!fell) runner.prints.update(model);
      const chest = model.chest();
      const push = recording.pushes.find((p) => time > p.time - 0.25 && time < p.time + 1.3);
      if (push) runner.arrow.show(time - push.time, push.x, push.y, chest);
      else runner.arrow.hide();
      const start = recording.poses[0];
      state.push({
        name: runner.name,
        distance: fell ? recording.distance_m : pose[0] - start[0],
        drift: Math.hypot(pose[0] - start[0], pose[1] - start[1]),
        fellAt: fell ? recording.fell_at : null,
      });
      if (runner.name === this.focus) this.stage.follow(pose[0], lane + pose[1], snap);
      const head = this.stage.project(new THREE.Vector3(chest.x, chest.y, pose[2] + 0.68));
      const far = this.stage.camera.position.distanceTo(chest) > 13;
      const inside = head.x > 30 && head.x < this.stage.host.clientWidth - 30 && head.y > 8;
      runner.tag.style.display = head.front && !far && inside ? "" : "none";
      runner.tag.style.transform = `translate(${head.x}px, ${head.y}px) translate(-50%, -100%)`;
      runner.tag.classList.toggle("down", fell);
    }
    this.onState?.(time, state);
  }

  setActive(active) {
    this.active = active;
    for (const r of this.runners) {
      r.model.root.visible = active;
      r.tag.hidden = !active;
      r.arrow.hide();
      r.prints.clear();
    }
    if (active) this.seek(this.time);
  }
}

export function scoreboard(host, race, data) {
  const best = Math.max(1, ...race.recordings.map((r) => r.distance_m));
  const rows = race.runners.map(({ name }) => {
    const { training_steps: count } = data.report.results.find((r) => r.name === name);
    const row = document.createElement("li");
    row.innerHTML = `
      <button type="button">
        <span class="run">${RUNS[name]}</span>
        <span class="count">${name === "no policy" ? "motors hold a pose" : steps(count)}</span>
        <span class="now"></span>
        <span class="lane"><i></i></span>
      </button>`;
    const button = row.querySelector("button");
    button.addEventListener("click", () => race.setFocus(name));
    host.append(row);
    return { name, row, button, now: row.querySelector(".now"), bar: row.querySelector("i") };
  });
  race.onState = (time, state) => {
    state.forEach(({ name, distance, drift, fellAt }) => {
      const { row, button, now, bar } = rows.find((r) => r.name === name);
      button.setAttribute("aria-pressed", String(race.focus === name));
      row.classList.toggle("down", fellAt !== null);
      const fell = fellAt !== null ? `fell at ${fellAt.toFixed(1)} s` : null;
      if (data.speed > 0) {
        now.textContent = fell ?? `${Math.max(0, distance).toFixed(1)} m`;
        bar.style.width = `${Math.max(0, distance / best) * 100}%`;
      } else {
        now.textContent = fell ?? `up, moved ${drift.toFixed(2)} m`;
        bar.style.width = `${((fellAt ?? time) / LENGTH) * 100}%`;
      }
    });
  };
}
