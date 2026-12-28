// Runs the website's physics and network in Node and prints the result as JSON.
// tests/test_web.py compares it with the Python simulation.

import { readFileSync } from "node:fs";

import { LiveRobot } from "../web/js/live.js";
import { Policy } from "../web/js/policy.js";
import loadMujoco from "../web/vendor/mujoco/mujoco.js";

const file = (path) => readFileSync(new URL(`../web/${path}`, import.meta.url));
const [skill, checkpoint, steps, push] = process.argv.slice(2);
const mujoco = await loadMujoco({ wasmBinary: file("vendor/mujoco/mujoco.wasm") });
const settings = JSON.parse(file(`data/${skill}/skill.json`));
const live = new LiveRobot(
  mujoco, file("data/g1/physics.xml").toString(), JSON.parse(file("data/g1/robot.json")),
);
const network = file(`data/${skill}/${checkpoint}.bin`);
const copy = network.buffer.slice(network.byteOffset, network.byteOffset + network.length);
live.use(new Policy(copy), settings);
const poses = [];
const actions = [];
const started = performance.now();
for (let i = 0; i < Number(steps); i++) {
  if (i === 100) live.push(0, Number(push));
  actions.push(Array.from(live.step()));
  poses.push(Array.from(live.data.qpos));
}
const seconds = (performance.now() - started) / 1000;
console.log(JSON.stringify({ poses, actions, seconds, fallen: live.fallen }));
