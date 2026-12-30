// The fencing strip, the épées, and the two robots on it.

import { COLORS, RobotModel, THREE } from "./scene.js";

export const SIDES = ["left", "right"];
// The lamps of a real scoring box: red for the fencer on the left, green for the one on the right.
export const LAMPS = [0xd8321f, 0x0f8f56];
const WIDTH = 1.5; // m
const FLOOR = 0x4d6670;
const ROBOT = 42; // numbers per robot in a recorded state
const GRIP = [0.15, 0.04, 0.004]; // where the guard sits, in the frame of the right hand
const PIECES = [0, 0.16, 0.36, 0.56, 0.76]; // where the blade bends, and the point
const RADIUS = [0.007, 0.0062, 0.0052, 0.0044, 0.0036];
const QUICK = 2.0; // m/s from which a point leaves a streak
const UP = new THREE.Vector3(0, 1, 0);
const ASIDE = new THREE.Vector3(0, 0, 1);

const matt = (color, more = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.7, ...more });

// A strip of 14 m with the lines that the rules ask for.
export class Strip {
  constructor(half) {
    this.group = new THREE.Group();
    const flat = (w, h, material, x, z, y = 0) => {
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), material);
      mesh.position.set(x, y, z);
      mesh.receiveShadow = true;
      this.group.add(mesh);
    };
    flat(80, 80, matt(FLOOR, { roughness: 0.95 }), 0, -0.012);
    flat(2 * half, WIDTH, matt(0x8d999d, { metalness: 0.25, roughness: 0.6 }), 0, -0.004);
    const line = matt(COLORS.line);
    for (const side of [-1, 1]) {
      flat(2 * half, 0.04, line, 0, -0.002, side * (WIDTH / 2 - 0.02));
      flat(0.05, WIDTH, line, side * half, -0.001);
      flat(0.05, WIDTH, line, side * 2, -0.001); // where a bout begins on a real strip
      // The last two meters are marked, so that nobody steps off without noticing.
      flat(2, WIDTH - 0.08, matt(0x6f7c80, { metalness: 0.25, roughness: 0.6 }), side * (half - 1), -0.003);
    }
    for (let i = -3; i <= 3; i++) flat(0.04, 0.12, line, 0, -0.001, i * 0.2);
  }

  moveTo() {}
}

class Epee {
  constructor(color) {
    this.root = new THREE.Group();
    this.root.position.fromArray(GRIP);
    const steel = matt(0x3b4448, { metalness: 0.6, roughness: 0.35 });
    const add = (parent, mesh) => {
      mesh.castShadow = true;
      parent.add(mesh);
    };
    const bell = new THREE.Mesh(
      new THREE.SphereGeometry(0.055, 28, 10, 0, Math.PI * 2, 0, Math.PI / 2),
      matt(color, { side: THREE.DoubleSide, metalness: 0.2, roughness: 0.45 }),
    );
    bell.scale.y = 0.6;
    bell.rotation.z = -Math.PI / 2;
    bell.position.x = -0.02;
    add(this.root, bell);
    const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.014, 0.13, 12), matt(0x22282a));
    grip.rotation.z = Math.PI / 2;
    grip.position.x = -0.085;
    add(this.root, grip);
    let parent = this.root;
    this.joints = [];
    for (let i = 0; i < 4; i++) {
      const piece = new THREE.Group();
      piece.position.x = i ? PIECES[i] - PIECES[i - 1] : 0;
      parent.add(piece);
      if (i) this.joints.push(piece);
      const length = PIECES[i + 1] - PIECES[i];
      const rod = new THREE.Mesh(new THREE.CylinderGeometry(RADIUS[i + 1], RADIUS[i], length, 10), steel);
      rod.rotation.z = -Math.PI / 2;
      rod.position.x = length / 2;
      add(piece, rod);
      parent = piece;
    }
    this.button = new THREE.Mesh(new THREE.SphereGeometry(0.008, 12, 8), matt(color, { roughness: 0.4 }));
    this.button.position.x = PIECES[4] - PIECES[3] - 0.005;
    parent.add(this.button);
    this.turn = new THREE.Quaternion();
  }

  bend(q, at) {
    this.joints.forEach((piece, i) => {
      piece.quaternion.setFromAxisAngle(UP, q[at + 2 * i]);
      piece.quaternion.multiply(this.turn.setFromAxisAngle(ASIDE, q[at + 2 * i + 1]));
    });
  }
}

// The way of a point during the last moments, as a streak that gets thinner. Only quick movements leave one.
class Tail {
  constructor(scene, color, count = 12) {
    this.count = count;
    this.mesh = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.006, 0.006, 1, 6, 1, true),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.55, depthWrite: false }), count,
    );
    this.mesh.frustumCulled = false;
    this.place = new THREE.Matrix4();
    this.way = new THREE.Vector3();
    this.center = new THREE.Vector3();
    this.turn = new THREE.Quaternion();
    this.size = new THREE.Vector3();
    scene.add(this.mesh);
    this.clear();
  }

  clear() {
    this.points = [];
    this.mesh.count = 0;
  }

  add(point, time) {
    const last = this.points.at(-1);
    if (last && time - last.time < 0.0199) return;
    this.points.push({ point: point.clone(), time });
    if (this.points.length > this.count + 1) this.points.shift();
    let shown = 0;
    for (let i = 1; i < this.points.length; i++) {
      const [a, b] = [this.points[i - 1], this.points[i]];
      const length = this.way.subVectors(b.point, a.point).length();
      if (length < QUICK * (b.time - a.time)) continue;
      this.turn.setFromUnitVectors(UP, this.way.divideScalar(length));
      this.center.addVectors(a.point, b.point).multiplyScalar(0.5);
      const width = i / this.points.length;
      this.mesh.setMatrixAt(shown++, this.place.compose(this.center, this.turn, this.size.set(width, length, width)));
    }
    this.mesh.count = shown;
    this.mesh.instanceMatrix.needsUpdate = true;
  }
}

// A yellow ring that opens where a point lands.
class Mark {
  constructor(scene) {
    this.mesh = new THREE.Mesh(
      new THREE.SphereGeometry(1, 20, 14),
      new THREE.MeshBasicMaterial({ color: COLORS.push, transparent: true, depthWrite: false }),
    );
    this.mesh.visible = false;
    scene.add(this.mesh);
  }

  show(point, age) {
    this.mesh.visible = age >= 0 && age < 0.45;
    if (!this.mesh.visible) return;
    this.mesh.position.copy(point);
    this.mesh.scale.setScalar(0.02 + 0.16 * age);
    this.mesh.material.opacity = 0.65 * (1 - age / 0.45);
  }
}

const turnA = new THREE.Quaternion();
const turnB = new THREE.Quaternion();

// Both robots between two states.
export function blendBout(a, b, share, out) {
  for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * share;
  for (const at of [3, ROBOT + 3]) {
    turnA.set(a[at + 1], a[at + 2], a[at + 3], a[at]);
    turnB.set(b[at + 1], b[at + 2], b[at + 3], b[at]);
    turnA.slerp(turnB, share);
    [out[at], out[at + 1], out[at + 2], out[at + 3]] = [turnA.w, turnA.x, turnA.y, turnA.z];
  }
  return out;
}

export class Pair {
  constructor(scene, shape) {
    this.fencers = LAMPS.map((color) => {
      const model = new RobotModel(shape, { tint: color });
      const epee = new Epee(color);
      model.rightHand.add(epee.root);
      scene.add(model.root);
      return { model, epee, tail: new Tail(scene, color), tip: new THREE.Vector3(), mark: new Mark(scene) };
    });
    this.pose = new Float64Array(2 * ROBOT);
  }

  clear() {
    this.fencers.forEach(({ tail, mark }) => {
      tail.clear();
      mark.mesh.visible = false;
    });
  }

  // `touches` holds the time of each fencer's touch, or null.
  show(a, b, share, time, touches = [null, null]) {
    const q = blendBout(a, b, share, this.pose);
    this.fencers.forEach(({ model, epee, tail, tip, mark }, i) => {
      model.setPose(q, ROBOT * i);
      epee.bend(q, ROBOT * i + 36);
      model.root.updateWorldMatrix(true, true);
      epee.button.getWorldPosition(tip);
      tail.add(tip, time);
      if (touches[i] !== null && time < touches[i] + 0.04) (mark.at ??= new THREE.Vector3()).copy(tip);
      if (touches[i] !== null && mark.at) mark.show(mark.at, time - touches[i]);
      else mark.mesh.visible = false;
    });
    return q;
  }

  get middle() {
    return (this.pose[0] + this.pose[ROBOT]) / 2;
  }

  get apart() {
    return Math.abs(this.pose[ROBOT] - this.pose[0]);
  }
}

// For the overview: a camera and lights are set up there.
export const boutSize = 2 * ROBOT;
