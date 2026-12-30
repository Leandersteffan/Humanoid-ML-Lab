// Runs one bout of the website in Node and prints it as JSON.
// tests/test_fencing_web.py sends the orders in and compares the result with the Python simulation.

import { readFileSync } from "node:fs";

import { Bout } from "../web/js/bout.js";
import { Policy } from "../web/js/policy.js";
import loadMujoco from "../web/vendor/mujoco/mujoco.js";

const root = new URL("../web/", import.meta.url);
const mujoco = await loadMujoco({ wasmBinary: readFileSync(new URL("vendor/mujoco/mujoco.wasm", root)) });
const folder = process.argv[2];
const network = (name, ...sizes) => {
  const file = readFileSync(`${folder}/${name}`);
  return new Policy(file.buffer.slice(file.byteOffset, file.byteOffset + file.length), ...sizes);
};
const { settings } = JSON.parse(readFileSync(`${folder}/skill.json`));
const { orders, states, distance, middle } = JSON.parse(readFileSync(0));
settings.seen_noise = 0;
const bout = new Bout(mujoco, readFileSync(`${folder}/physics.xml`).toString(), settings);
const tactician = network("final.bin", ...settings.sizes.tactics);
bout.use(network("moves.bin", ...settings.sizes.moves), [tactician, tactician]);
bout.begin({ distance, middle, wobble: false });
const [poses, actions, views, plans] = [[], [], [], []];
const started = performance.now();
for (const pair of orders) {
  const seen = [bout.view(0), bout.view(1)];
  views.push(seen);
  plans.push(seen.map((v) => Array.from(tactician.act(v))));
  for (let i = 0; i < settings.controls; i++) {
    // Continue from the state that Python had at this moment.
    const state = states[actions.length];
    bout.data.qpos.set(state.slice(0, bout.model.nq));
    bout.data.qvel.set(state.slice(bout.model.nq, bout.model.nq + bout.model.nv));
    bout.step(pair);
    actions.push(bout.actions.map((a) => Array.from(a)));
    poses.push(Array.from(bout.data.qpos));
  }
}
const seconds = (performance.now() - started) / 1000;
const { first, parries, result, force } = bout;
console.log(JSON.stringify({
  poses, actions, views, plans, parries, result, force, seconds,
  first: first.map((t) => (Number.isFinite(t) ? t : null)),
}));
