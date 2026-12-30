import { learningCurve } from "./chart.js";
import { choice, still } from "./controls.js";
import { DuelView, Live, Recorded, outcome } from "./duel.js";
import { Stage, loadShape } from "./scene.js";
import { loadSkill, nextSkill, pageOf } from "./skills.js";
import { Strip } from "./strip.js";

const $ = (id) => document.getElementById(id);
const NAMES = {
  asleep: "Passive partner",
  stepper: "Stepping partner",
  attacker: "Attacking partner",
  parrier: "Parrying partner",
  fencer: "The coach",
  untrained: "Untrained",
  lessons: "After the lessons",
  mid: "Halfway",
  final: "Final",
  stranger1: "Stranger 1",
  stranger2: "Stranger 2",
};
const LIVE = ["untrained", "lessons", "mid", "final"];
const title = (name) => NAMES[name];
const percent = (v) => `${Math.round(v * 100)}%`;

function table(data) {
  const columns = [
    ["Won", (r) => percent(r.won)],
    ["Lost", (r) => percent(r.lost)],
    ["No right of way", (r) => percent(r.double)],
    ["Fell", (r) => percent(r.fell)],
    ["Dangerous attacks stopped", (r) => `${r.defence.stopped_by_blade} of ${r.defence.would_land}`],
    ["of these with a parry", (r) => r.defence.parried],
    ["Hits right after a parry", (r) => r.ripostes],
  ];
  $("results").innerHTML =
    `<thead><tr>${["Final fencer against", ...columns.map(([name]) => name)].map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>` +
    data.report.results
      .map((row) => `<tr><th scope="row">${title(row.opponent)}</th>${columns.map(([, value]) => `<td>${value(row)}</td>`).join("")}</tr>`)
      .join("") +
    "</tbody>";
}

function texts(data) {
  const { report } = data;
  const top = Math.max(...report.results.map((r) => r.top_joint_speed_share));
  $("motors").textContent =
    "Every motor stops at its real torque limit and gets weaker as it speeds up. " +
    `The fastest joint in all measured bouts reached ${percent(top)} of its top speed.`;
  $("measured").textContent =
    `${report.bouts_per_opponent} bouts per row, none of them used in training. The strangers learned separately from another random start, so the final fencer had never met them. ` +
    "The rest of each row are falls of the other robot and bouts that the referee stopped. " +
    "To see which attacks were dangerous, every lunge ran once more with the defender's blade made of air. If the point landed then but not in the bout, the blade had stopped it. " +
    "It counts as a parry if the defender was not lunging as well.";
  $("trained").textContent =
    `Moving took ${(data.moves.steps / 1e6).toFixed(0)} million steps and ${(data.moves.minutes / 60).toFixed(1)} hours of training, fencing another ` +
    `${(data.training_steps / 1e6).toFixed(0)} million decisions and ${(data.training_minutes / 60).toFixed(1)} hours. All of it ran on a laptop, without a GPU.`;
  $("paid").textContent =
    "It is paid for touches (little if both were just walking at each other), for threatening the other one, and for each parry that prevented a touch, which is checked by repeating the attack with a blade of air. It is charged for being touched, for lunging into an attack that is already on its way, for falling, for stepping off the strip, for hitting too hard, for waving the arm about, and for holding it stretched without attacking.";
  const other = nextSkill("fencing");
  $("other").href = pageOf(other);
  $("other").textContent = `Next skill: ${other.title}`;
}

function boutList(host, recorded) {
  const rows = recorded.films.map((film, i) => {
    const row = document.createElement("li");
    row.innerHTML = `
      <button type="button">
        <span class="run"><i class="dot-red"></i>${film.names[0]} <span class="against">against</span> <i class="dot-green"></i>${film.names[1]}</span>
        <span class="count">${film.note ?? outcome(film.result, film.names)}</span>
      </button>`;
    const button = row.querySelector("button");
    button.addEventListener("click", () => recorded.select(i));
    host.append(row);
    return button;
  });
  recorded.onSelect = (index) => {
    rows.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
    const { film, end } = recorded;
    $("time").max = end;
    $("ticks").innerHTML = film.parries.map((p) => `<i style="left:${(p.met / end) * 100}%"></i>`).join("");
  };
}

async function main() {
  const data = await loadSkill("fencing");
  table(data);
  texts(data);
  learningCurve($("curve"), data);

  const [shape, raw] = await Promise.all([
    loadShape(),
    fetch("data/fencing/recordings.bin").then((r) => r.arrayBuffer()),
  ]);
  const stage = new Stage($("stage"), { ground: new Strip(data.settings.strip), camera: [0, -4.4, 1.4], look: 0.72 });
  const view = new DuelView(stage, shape);
  const recorded = new Recorded(view, data, raw, title);
  boutList($("bouts"), recorded);
  recorded.playing = !still;
  const live = new Live(view, data, title);
  live.onChange = (event) => {
    $("fence").disabled = event.phase === "fencing";
    if (event.phase === "fencing") {
      $("live-state").textContent = "";
      return;
    }
    const text = outcome(event.result, event.names);
    $("live-state").textContent = `${text} after ${event.seconds.toFixed(1)} s.`;
    const item = document.createElement("li");
    item.innerHTML = `<span>${text}</span><b>${event.parries.length ? `${event.parries.length} ${event.parries.length === 1 ? "parry" : "parries"}` : ""}</b>`;
    $("results-live").prepend(item);
    while ($("results-live").children.length > 5) $("results-live").lastChild.remove();
  };

  const players = [recorded, live];
  document.querySelectorAll("[data-speed]").forEach((host, i) =>
    choice(host, [{ label: "Normal", value: 1 }, { label: "Slow", value: 0.3 }], 1, (value) => (players[i].speed = value)));
  const cameras = [];
  document.querySelectorAll("[data-camera]").forEach((host) =>
    cameras.push(choice(host, [
      { label: "Side", value: "side" }, { label: "Above", value: "above" }, { label: "Red's back", value: "shoulder" },
    ], "side", (value) => {
      view.look(value);
      cameras.forEach((c) => c.set(value));
    })));

  const showPlay = () => ($("play").textContent = recorded.playing ? "Pause" : "Play");
  showPlay();
  $("play").addEventListener("click", () => {
    recorded.playing = !recorded.playing;
    showPlay();
  });
  $("time").addEventListener("input", () => recorded.seek(Number($("time").value)));
  recorded.setActive(true);
  stage.start((passed) => {
    recorded.frame(passed);
    live.frame(passed);
    if (recorded.active) {
      $("time").value = recorded.time;
      $("clock").textContent = `${recorded.time.toFixed(1)} s`;
    }
  });
  $("loading").hidden = true;

  $("fence").addEventListener("click", () => live.begin());
  for (const [side, id] of ["left", "right"].entries()) {
    choice($(id), LIVE.map((name) => ({ label: title(name), value: name })), "final", (name) => live.use(side, name));
  }
  choice($("view"), [{ label: "Watch", value: "recorded" }, { label: "Fence live", value: "live" }], "recorded", async (shown) => {
    const now = shown === "live";
    $("recorded").hidden = now;
    $("live").hidden = !now;
    recorded.setActive(!now);
    if (now && !live.bout) {
      $("live-state").textContent = "Starting the simulation…";
      try {
        await live.load();
        $("fence").disabled = false;
        $("live-state").textContent = "";
      } catch (error) {
        console.error(error);
        $("live-state").textContent = "The live bout could not start in this browser.";
      }
    }
    live.setActive(!$("live").hidden);
  });
}

main().catch((error) => {
  console.error(error);
  $("loading").textContent = "This page could not load its data. Start it with serve.py.";
});
