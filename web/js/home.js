import { choice, pauseButton, pushControls, still } from "./controls.js";
import { Stage, loadShape } from "./scene.js";
import { LiveSession } from "./session.js";
import { SKILLS, loadRecordings, loadSkill, pageOf } from "./skills.js";
import { TilePainter } from "./tiles.js";

const $ = (id) => document.getElementById(id);

function buildTiles() {
  return SKILLS.map((skill) => {
    const trained = skill.status === "trained";
    const tile = document.createElement(trained ? "a" : "article");
    tile.className = `tile ${skill.status}`;
    if (trained) tile.href = pageOf(skill);
    tile.innerHTML = `
      <canvas aria-hidden="true"></canvas>
      <div class="tile-text">
        <h3>${skill.title}</h3>
        <p>${skill.line}</p>
        <p class="tile-fact">${trained ? "&nbsp;" : skill.note ?? "Not trained yet"}</p>
      </div>`;
    $("tiles").append(tile);
    return { skill, tile, canvas: tile.querySelector("canvas"), fact: tile.querySelector(".tile-fact") };
  });
}

function fact(data) {
  if (data.name === "javelin") {
    const final = data.report.results.at(-1);
    return `${final.mean_distance_m.toFixed(1)} m on average. ${final.valid_throws} of ${final.throws} throws count.`;
  }
  if (data.name === "fencing") {
    const strangers = data.report.results.filter((r) => r.opponent.startsWith("stranger"));
    const share = strangers.reduce((sum, r) => sum + r.won, 0) / strangers.length;
    const [parried, dangerous] = ["parried", "would_land"].map((k) => strangers.reduce((sum, r) => sum + r.defence[k], 0));
    return `Wins ${Math.round(share * 100)}% of its bouts against strangers and parries ${Math.round((100 * parried) / dangerous)}% of their dangerous attacks.`;
  }
  const { calm, pushed } = data.report.results.find((r) => r.name === "final");
  const caught = Math.round((1 - pushed.fall_share) * pushed.episodes);
  const start = data.speed > 0
    ? `${calm.mean_distance_m.toFixed(1)} m in 20 s.`
    : `${calm.mean_seconds_up.toFixed(0)} s on its feet.`;
  return `${start} Stays up in ${caught} of ${pushed.episodes} runs with pushes.`;
}

async function main() {
  const tiles = buildTiles();
  const shape = await loadShape();
  const painter = new TilePainter(shape);
  const data = {};
  const pictures = tiles.map(async ({ skill, canvas, fact: line }) => {
    if (skill.status === "planned") return painter.planned(canvas, skill);
    data[skill.name] = await loadSkill(skill.name);
    line.textContent = fact(data[skill.name]);
    if (skill.name === "javelin") {
      const throws = await loadRecordings(data.javelin, 43);
      painter.throwing(canvas, throws.at(-1), data.javelin.settings);
      return;
    }
    if (skill.name === "fencing") {
      const raw = await fetch("data/fencing/recordings.bin").then((r) => r.arrayBuffer());
      const { bouts, settings } = data.fencing;
      painter.fencing(canvas, bouts.find((b) => b.result.kind === "riposte") ?? bouts.at(-1), raw, settings);
      return;
    }
    const recordings = await loadRecordings(data[skill.name]);
    painter.trained(canvas, recordings.find((r) => r.run === "final" && r.label === "pushed"));
  });

  const stage = new Stage($("stage"), { lanes: 3, camera: [2.9, -3.1, 0.82], look: 0.86 });
  stage.shift = 0.2;
  stage.resize();
  const session = new LiveSession(stage, shape, {
    onChange: ({ time, distance, pushes, fellAt }) => {
      $("distance").textContent = `${distance.toFixed(1)} m`;
      $("time").textContent = `${time.toFixed(0)} s`;
      $("pushes").textContent = pushes;
      $("fell").hidden = fellAt === null;
    },
  });
  session.paused = still;
  stage.start((passed) => session.frame(passed));
  await Promise.all(pictures);
  painter.start(!still);

  await session.use(data.walk, "final");
  choice(
    $("mode"),
    SKILLS.filter((s) => s.status === "trained" && !s.page).reverse().map((s) => ({ label: s.title, value: s.name })),
    "walk",
    (name) => session.use(data[name], "final"),
  );
  pushControls($("hero-controls"), session);
  pauseButton($("pause"), session);
  await session.load();
  $("hero-controls").hidden = false;
  $("loading").hidden = true;
}

main().catch((error) => {
  console.error(error);
  $("loading").textContent = "The live robot could not start in this browser. The skill pages still show the recorded runs.";
});
