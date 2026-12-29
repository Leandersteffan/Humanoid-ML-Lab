// Every tile of the overview. A trained skill has data in web/data/<name>.
// A planned skill has a hand-set pose, which is only an illustration.

const both = (left, right) => ({ left, right });

export const SKILLS = [
  {
    name: "stand",
    title: "Stand",
    status: "trained",
    line: "Keep both feet on the ground and catch every shove.",
    verb: "standing",
  },
  {
    name: "walk",
    title: "Walk",
    status: "trained",
    line: "Walk straight ahead at 0.5 m/s without falling over.",
    verb: "walking",
  },
  {
    name: "javelin",
    title: "Throw a javelin",
    status: "trained",
    page: "javelin.html",
    line: "Draw back, step, throw far, and stay behind the line.",
  },
  {
    name: "fencing",
    title: "Fence",
    status: "planned",
    line: "Lunge, parry, and get back on guard.",
    prop: "foil",
    pose: {
      hip_pitch: both(0.55, -1.25), knee: both(0.15, 1.35), ankle_pitch: both(-0.55, -0.1),
      shoulder_pitch: both(0.8, -1.45), shoulder_roll: both(1.0, -0.1), elbow: both(0.4, 1.35),
    },
  },
  {
    name: "drinking",
    title: "Drink",
    status: "planned",
    line: "Pick up a cup and bring it to the mouth without spilling.",
    prop: "cup",
    pose: {
      shoulder_pitch: both(0.2, -0.82), shoulder_roll: both(0.2, -0.15), shoulder_yaw: both(0, 0.3),
      elbow: both(0.9, -0.55),
    },
  },
  {
    name: "driving",
    title: "Drive a car",
    status: "planned",
    line: "Hold the wheel, work the pedals, stay in the lane.",
    prop: "wheel",
    pose: {
      hip_pitch: both(-1.45, -1.45), knee: both(1.15, 1.15), ankle_pitch: both(0.1, 0.1),
      shoulder_pitch: both(-0.95, -0.95), shoulder_roll: both(0.1, -0.1), elbow: both(0.75, 0.75),
    },
  },
];

export const pageOf = (skill) => skill.page ?? `skill.html?skill=${skill.name}`;

export function nextSkill(name) {
  const trained = SKILLS.filter((s) => s.status === "trained");
  return trained[(trained.findIndex((s) => s.name === name) + 1) % trained.length];
}

export const RUNS = {
  "no policy": "No training",
  "sketch only": "No training",
  untrained: "Untrained",
  early: "Early",
  mid: "Mid",
  final: "Final",
};

export function steps(value) {
  return value === 0 ? "0 steps" : `${(value / 1e6).toFixed(1)} M steps`;
}

export async function loadSkill(name) {
  const response = await fetch(`data/${name}/skill.json`);
  if (!response.ok) throw new Error(`No data for ${name}`);
  return response.json();
}

// Recorded poses, 36 numbers each: position, orientation, 29 joint angles.
// A throw has 7 more for the javelin's position and orientation.
export async function loadRecordings(skill, size = 36) {
  const raw = await fetch(`data/${skill.name}/recordings.bin`).then((r) => r.arrayBuffer());
  return skill.recordings.map((facts) => ({
    ...facts,
    poses: Array.from({ length: facts.frames }, (_, i) =>
      new Float32Array(raw, facts.offset + i * size * 4, size),
    ),
  }));
}
