import { learningCurve } from "./chart.js";
import { Contest, contestBoard } from "./contest.js";
import { choice, still } from "./controls.js";
import { Field } from "./field.js";
import { Stage, loadShape } from "./scene.js";
import { RUNS, loadRecordings, loadSkill, nextSkill, pageOf, steps } from "./skills.js";
import { ThrowSession } from "./thrower.js";

const $ = (id) => document.getElementById(id);
const SHOWN = ["sketch only", "early", "mid", "final"];

function table(data) {
  const percent = (v) => `${Math.round(v * 100)}%`;
  const columns = [
    ["Average distance", (r) => `${r.mean_distance_m.toFixed(2)} m`],
    ["Best that counts", (r) => (r.best_valid_m === null ? "none" : `${r.best_valid_m.toFixed(2)} m`)],
    ["Throws that count", (r) => `${r.valid_throws} of ${r.throws}`],
    ["Speed at release", (r) => `${r.mean_release_speed_m_s.toFixed(1)} m/s`],
    ["Falls", (r) => percent(r.fall_share)],
  ];
  const head = ["Robot", "Training", ...columns.map(([name]) => name)];
  $("results").innerHTML =
    `<thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>` +
    data.report.results
      .filter((row) => SHOWN.includes(row.name))
      .map((row) =>
        `<tr><th scope="row">${RUNS[row.name]}</th><td>${steps(row.training_steps)}</td>` +
        `${columns.map(([, value]) => `<td>${value(row)}</td>`).join("")}</tr>`)
      .join("") +
    "</tbody>";
}

function texts(data) {
  const seeds = data.report.held_out_seeds;
  const final = data.report.results.at(-1);
  $("motors").textContent =
    "Every motor stops at its real torque limit and gets weaker as it speeds up, down to nothing at its real top speed. " +
    `During the test throws no joint went past ${(final.top_speed_share_throw * 100).toFixed(1)}% of its top speed before the release.`;
  $("measured").textContent =
    `Averages over ${seeds.length} starts per row (seeds ${seeds[0].toLocaleString("en")} to ${seeds.at(-1).toLocaleString("en")}), none of them used in training. ` +
    "The distance runs from the line to the first mark on the ground, also for throws that do not count.";
  $("trained").textContent =
    `The whole training took ${(data.training_steps / 1e6).toFixed(0)} million steps and ${(data.training_minutes / 60).toFixed(1)} hours on a laptop, without a GPU. ` +
    "The dots mark the robots you can watch above.";
  const other = nextSkill("javelin");
  $("other").href = pageOf(other);
  $("other").textContent = `Next skill: ${other.title}`;
}

async function main() {
  const data = await loadSkill("javelin");
  table(data);
  texts(data);
  learningCurve($("curve"), data);

  const [shape, all] = await Promise.all([loadShape(), loadRecordings(data, 43)]);
  const recordings = SHOWN.map((name) => all.find((r) => r.run === name));
  const farthest = Math.max(...recordings.map((r) => r.distance_m));
  const field = new Field(data.settings.line, Math.ceil((farthest + 4) / 5) * 5);
  const stage = new Stage($("stage"), { ground: field, camera: [0.9, -5.6, 1.7], look: 0.95 });
  stage.scene.fog.far = 45;
  const contest = new Contest(stage, shape, data, recordings, data.settings.release_step * 0.02);
  contestBoard($("board"), contest, data);
  contest.playing = !still;
  if (still) contest.select(SHOWN.length - 1);

  const session = new ThrowSession(stage, shape, data, {
    onChange: (event) => {
      $("throw").disabled = event.phase === "throwing";
      if (event.phase === "throwing") {
        $("live-state").textContent = "";
        return;
      }
      const meters = `${Math.max(0, event.distance).toFixed(2)} m`;
      $("live-state").textContent = event.reasons.length
        ? `${meters}, but it does not count: ${event.reasons.join(" and ")}.`
        : `${meters}, released at ${event.speed.toFixed(1)} m/s.`;
      const item = document.createElement("li");
      const wind = event.wind ? `, ${event.wind > 0 ? "tailwind" : "headwind"}` : "";
      item.innerHTML = `<span>${RUNS[event.checkpoint]}${wind}</span><b>${event.reasons.length ? "&times;" : meters}</b>`;
      $("throws").prepend(item);
      while ($("throws").children.length > 5) $("throws").lastChild.remove();
    },
  });

  document.querySelectorAll("[data-speed]").forEach((host) =>
    choice(host, [{ label: "Normal", value: 1 }, { label: "Slow", value: 0.25 }], 1, (value) => {
      (contest.active ? contest : session).speed = value;
    }));
  document.querySelectorAll("[data-camera]").forEach((host) =>
    choice(host, [{ label: "Follow the javelin", value: "javelin" }, { label: "Stay", value: "robot" }], "javelin", (value) => {
      (contest.active ? contest : session).camera = value;
    }));

  const slider = $("time");
  stage.start((passed) => {
    contest.frame(passed);
    session.frame(passed);
    if (contest.active) {
      slider.max = contest.length;
      slider.value = Math.min(contest.length, contest.time);
      $("clock").textContent = `${Math.min(contest.length, contest.time).toFixed(1)} s`;
    }
  });
  const showPlay = () => ($("play").textContent = contest.playing ? "Pause" : "Play");
  showPlay();
  $("play").addEventListener("click", () => {
    contest.playing = !contest.playing;
    showPlay();
  });
  slider.addEventListener("input", () => contest.seek(Number(slider.value)));
  $("loading").hidden = true;

  $("throw").addEventListener("click", () => session.throw());
  choice($("checkpoint"), SHOWN.map((name) => ({ label: RUNS[name], value: name })), "final", (name) => session.use(name));
  choice($("wind"), [
    { label: "Calm", value: 0 },
    { label: "Head", value: -6, title: "6 m/s against the throw" },
    { label: "Tail", value: 6, title: "6 m/s with the throw" },
  ], 0, (value) => (session.wind = value));
  choice($("view"), [{ label: "Watch the test", value: "contest" }, { label: "Throw live", value: "live" }], "contest", async (view) => {
    const live = view === "live";
    $("contest").hidden = live;
    $("live").hidden = !live;
    contest.setActive(!live);
    session.setActive(live);
    if (!live || session.live) return;
    $("live-state").textContent = "Starting the simulation…";
    try {
      await session.use("final");
      await session.load();
      session.setActive(!$("live").hidden);
      $("throw").disabled = false;
      $("live-state").textContent = "";
    } catch (error) {
      console.error(error);
      $("live-state").textContent = "The live robot could not start in this browser.";
    }
  });
}

main().catch((error) => {
  console.error(error);
  $("loading").textContent = "This page could not load its data. Start it with serve.py.";
});
