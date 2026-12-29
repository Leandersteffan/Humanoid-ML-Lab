// Runs the website's javelin throw in Node and prints the result as JSON.
// tests/test_javelin.py compares it with the Python simulation.

import { readFileSync } from "node:fs";

import { Policy } from "../web/js/policy.js";
import { ThrowRobot } from "../web/js/throw.js";
import loadMujoco from "../web/vendor/mujoco/mujoco.js";

const file = (path) => readFileSync(new URL(`../web/${path}`, import.meta.url));
const mujoco = await loadMujoco({ wasmBinary: file("vendor/mujoco/mujoco.wasm") });
const { settings } = JSON.parse(file("data/javelin/skill.json"));
const live = new ThrowRobot(mujoco, file("data/javelin/physics.xml").toString(), settings);
const network = file(`data/javelin/${process.argv[2]}.bin`);
const copy = network.buffer.slice(network.byteOffset, network.byteOffset + network.length);
live.use(new Policy(copy, 120, 29));
const poses = [];
const actions = [];
const started = performance.now();
for (let i = 0; i < settings.max_steps; i++) {
  actions.push(Array.from(live.step()));
  poses.push(Array.from(live.data.qpos));
}
const seconds = (performance.now() - started) / 1000;
const { landed, stuck, fallen, releaseSpeed } = live;
console.log(JSON.stringify({ poses, actions, landed, stuck, fallen, releaseSpeed, seconds }));
