import { learningCurve } from "./chart.js";
import { choice, pauseButton, pushControls, still } from "./controls.js";
import { Race, scoreboard } from "./race.js";
import { Stage, loadShape } from "./scene.js";
import { LiveSession } from "./session.js";
import { RUNS, SKILLS, loadRecordings, loadSkill, steps } from "./skills.js";

const $ = (id) => document.getElementById(id);
const asked = new URLSearchParams(location.search).get("skill");
const entry = SKILLS.find((s) => s.name === asked && s.status === "trained") ?? SKILLS.find((s) => s.name === "walk");

const TEXT = {
  walk: {
    title: "Learning to walk",
    intro: "The G1 should walk straight ahead at 0.5 m/s for 20 seconds. Nobody showed it how to step.",
    paid: "It is paid for moving at the right speed, staying upright, and putting its feet down in a steady rhythm. It is charged for falling, tilting, slipping, crossing its legs, and wasting motor effort.",
  },
  stand: {
    title: "Learning to stand",
    intro: "The G1 should stay on its feet for 20 seconds, even when something shoves it. Holding a stiff pose is not enough.",
    paid: "It is paid for standing still, staying upright, and keeping both feet on the ground. It is charged for falling, tilting, slipping, and wasting motor effort. When a push is too strong to absorb, it may take a step.",
  },
}[entry.name];

function table(data) {
  const walking = data.speed > 0;
  const percent = (v) => `${Math.round(v * 100)}%`;
  const columns = walking
    ? [["Distance", (r) => `${r.calm.mean_distance_m.toFixed(2)} m`],
       ["Speed", (r) => `${r.calm.mean_forward_speed.toFixed(2)} m/s`],
       ["Footsteps", (r) => Math.round(r.calm.mean_footsteps)],
       ["Falls", (r) => percent(r.calm.fall_share)],
       ["Falls with pushes", (r) => percent(r.pushed.fall_share)]]
    : [["Time up", (r) => `${r.calm.mean_seconds_up.toFixed(1)} s`],
       ["Moved", (r) => `${r.calm.mean_drift_m.toFixed(2)} m`],
       ["Falls", (r) => percent(r.calm.fall_share)],
       ["Time up with pushes", (r) => `${r.pushed.mean_seconds_up.toFixed(1)} s`],
       ["Falls with pushes", (r) => percent(r.pushed.fall_share)]];
  const head = ["Robot", "Training", ...columns.map(([name]) => name)];
  $("results").innerHTML =
    `<thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>` +
    data.report.results
      .map((row) =>
        `<tr><th scope="row">${RUNS[row.name]}</th><td>${steps(row.training_steps)}</td>` +
        `${columns.map(([, value]) => `<td>${value(row)}</td>`).join("")}</tr>`)
      .join("") +
    "</tbody>";
}

async function main() {
  document.title = `${entry.title} | Humanoid-ML-Lab`;
  $("title").textContent = TEXT.title;
  $("intro").textContent = TEXT.intro;
  $("paid").textContent = TEXT.paid;
  const other = SKILLS.find((s) => s.status === "trained" && s.name !== entry.name);
  $("other").href = other ? `skill.html?skill=${other.name}` : "./#tiles";
  $("other").textContent = other ? `Next skill: ${other.title}` : "All skills";

  const data = await loadSkill(entry.name);
  table(data);
  learningCurve($("curve"), data);
  const seeds = data.report.held_out_seeds;
  $("measured").textContent =
    `Averages over ${seeds.length} starts per row (seeds ${seeds[0].toLocaleString("en")} to ${seeds.at(-1).toLocaleString("en")}), ` +
    `none of them used in training. With pushes: every 2 to 5 seconds the robot is knocked by up to ${data.test_push} m/s in a random direction.`;
  $("trained").textContent =
    `The whole training took ${(data.training_steps / 1e6).toFixed(0)} million steps and ${Math.round(data.training_minutes)} minutes on a laptop, without a GPU. ` +
    `The dots mark the robots you can watch above.`;

  const [shape, recordings] = await Promise.all([loadShape(), loadRecordings(data)]);
  const walking = data.speed > 0;
  const stage = new Stage($("stage"), {
    lanes: 5, camera: walking ? [4.6, -3.9, 2.3] : [5.4, -3.2, 2.2], look: 0.7,
  });
  const race = new Race(stage, shape, recordings, Object.keys(RUNS));
  race.setFocus("final");
  scoreboard($("board"), race, data);
  race.seek(0);
  race.playing = !still;

  const slider = $("time");
  const ticks = () => {
    $("ticks").replaceChildren(
      ...race.pushes.map((p) => {
        const tick = document.createElement("i");
        tick.style.left = `${(p.time / 20) * 100}%`;
        tick.title = `Push of ${Math.hypot(p.x, p.y).toFixed(2)} m/s at ${p.time.toFixed(1)} s`;
        return tick;
      }),
    );
    $("tick-note").hidden = race.pushes.length === 0;
  };
  ticks();
  const play = $("play");
  const showPlay = () => (play.textContent = race.playing ? "Pause" : "Play");
  showPlay();
  play.addEventListener("click", () => {
    if (!race.playing && race.time >= 20) race.seek(0);
    race.playing = !race.playing;
    showPlay();
  });
  slider.addEventListener("input", () => race.seek(Number(slider.value)));
  choice($("condition"), [{ label: "With pushes", value: "pushed" }, { label: "Without", value: "calm" }], "pushed", (label) => {
    race.choose(label);
    ticks();
  });

  const session = new LiveSession(stage, shape, {
    onChange: ({ time, distance, pushes, fellAt }) => {
      $("live-state").textContent = fellAt === null
        ? `${time.toFixed(0)} s on its feet, ${distance.toFixed(1)} m, ${pushes} ${pushes === 1 ? "push" : "pushes"}`
        : `Fell after ${time.toFixed(1)} s. Starting again.`;
    },
  });
  session.setActive(false);
  stage.start((passed) => {
    race.frame(passed);
    session.frame(passed);
    if (race.active) {
      slider.value = Math.min(20, race.time);
      $("clock").textContent = `${Math.min(20, race.time).toFixed(1)} s`;
    }
  });
  $("loading").hidden = true;

  pushControls($("live"), session);
  pauseButton($("live-pause"), session);
  choice(
    $("checkpoint"),
    Object.entries(RUNS).map(([value, label]) => ({ label, value })),
    "final",
    (name) => session.use(data, name, { restart: true }),
  );
  choice($("view"), [{ label: "Watch the test", value: "race" }, { label: "Push it yourself", value: "live" }], "race", async (view) => {
    const live = view === "live";
    $("race").hidden = live;
    $("live").hidden = !live;
    race.setActive(!live);
    session.setActive(live);
    if (!live || session.live) return;
    $("live-state").textContent = "Starting the simulation…";
    try {
      await session.use(data, "final");
      await session.load();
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
