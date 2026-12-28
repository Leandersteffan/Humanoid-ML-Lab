const names = ["standing", "untrained", "early", "mid", "final"];

const frameEl = document.getElementById("frame");
const captionEl = document.getElementById("caption");
const distanceEl = document.getElementById("distance");
const speedEl = document.getElementById("speed");
const fallEl = document.getElementById("fall");
const summaryEl = document.getElementById("summary");
const rowsEl = document.getElementById("rows");
const statusEl = document.getElementById("status");

let report = null;
let replays = {};
let current = "final";
let timer = null;
let frameIndex = 0;

function meters(value) {
  return `${value.toFixed(2)} m`;
}

function speedText(value) {
  return `${value.toFixed(2)} m/s`;
}

function showFrame() {
  const replay = replays[current];
  if (!replay || replay.frames.length === 0) return;
  const file = replay.frames[frameIndex];
  frameEl.src = `/artifacts/walk/replays/${current}/${file}`;
  frameIndex = (frameIndex + 1) % replay.frames.length;
}

function select(name) {
  current = name;
  frameIndex = 0;
  document.querySelectorAll("button[data-name]").forEach((button) => {
    button.classList.toggle("active", button.dataset.name === name);
  });
  const replay = replays[name];
  const measured = report.results.find((row) => row.name === name);
  captionEl.textContent =
    `Showing the ${name} replay from held-out seed ${replay.seed}. ` +
    `The table uses held-out seeds ${report.held_out_seeds[0]} to ${report.held_out_seeds[report.held_out_seeds.length - 1]}.`;
  distanceEl.textContent = meters(replay.distance_m);
  speedEl.textContent = speedText(replay.mean_forward_speed);
  fallEl.textContent = replay.fell ? "yes" : "no";
  if (measured) {
    summaryEl.textContent =
      `${name}: mean distance ${meters(measured.mean_distance_m)}, ` +
      `fall share ${measured.fall_share.toFixed(2)}, ` +
      `mean speed ${speedText(measured.mean_forward_speed)}.`;
  }
  showFrame();
}

function fillTable() {
  rowsEl.innerHTML = "";
  report.results.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td>${row.name}</td>` +
      `<td>${meters(row.mean_distance_m)}</td>` +
      `<td>${row.fall_share.toFixed(2)}</td>` +
      `<td>${speedText(row.mean_forward_speed)}</td>`;
    rowsEl.appendChild(tr);
  });
}

async function load() {
  const reportResponse = await fetch("/artifacts/walk/report.json");
  const indexResponse = await fetch("/artifacts/walk/replays/index.json");
  if (!reportResponse.ok || !indexResponse.ok) {
    statusEl.textContent = "No measurement yet. Train, evaluate, and record first.";
    return;
  }
  report = await reportResponse.json();
  const index = await indexResponse.json();
  index.replays.forEach((replay) => {
    replays[replay.checkpoint] = replay;
  });
  fillTable();
  statusEl.textContent = report.note;
  select(replays.final ? "final" : names.find((name) => replays[name]));
  timer = setInterval(showFrame, 40);
}

document.querySelectorAll("button[data-name]").forEach((button) => {
  button.addEventListener("click", () => select(button.dataset.name));
});

load();
