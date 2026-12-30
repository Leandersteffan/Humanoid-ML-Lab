// The 3D parts: the robot, the track, push arrows, footprints, and the stage around them.
// MuJoCo's axes are kept: x is forward, y is to the robot's left, z is up.

import * as THREE from "../vendor/three/three.bundle.min.js";

export const COLORS = {
  sky: 0xd9e4e8,
  track: 0xa9442f,
  grass: 0x5f7f62,
  line: 0xf7f4ee,
  push: 0xffc42e,
};
export const LANE = 1.22; // m, the width of a lane on a real track

const VIEW_PIXELS = Math.min(window.devicePixelRatio || 1, 2);
const wxyz = (q, at = 0) => new THREE.Quaternion(q[at + 1], q[at + 2], q[at + 3], q[at]);

export async function loadShape() {
  const [robot, raw] = await Promise.all([
    fetch("data/g1/robot.json").then((r) => r.json()),
    fetch("data/g1/shape.bin").then((r) => r.arrayBuffer()),
  ]);
  const points = new Int16Array(raw, 0, robot.point_count * 3);
  const faces = new Uint16Array(raw, robot.point_count * 6, robot.face_count * 3);
  const parts = robot.parts.map((part) => {
    const geometry = new THREE.BufferGeometry();
    const [firstPoint, pointCount] = part.points;
    const [firstFace, faceCount] = part.faces;
    const position = Float32Array.from(
      points.subarray(firstPoint * 3, (firstPoint + pointCount) * 3),
      (v) => v * robot.merge,
    );
    geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
    const index = faces.slice(firstFace * 3, (firstFace + faceCount) * 3);
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    geometry.computeBoundingSphere();
    return { ...part, geometry };
  });
  return { robot, parts };
}

const metal = new THREE.MeshStandardMaterial({
  color: 0xc9ced1, metalness: 0.35, roughness: 0.42, flatShading: true,
});
const black = new THREE.MeshStandardMaterial({
  color: 0x24282b, metalness: 0.3, roughness: 0.5, flatShading: true,
});
const plaster = new THREE.MeshStandardMaterial({ color: 0xb4c0c4, roughness: 1, flatShading: true });

export class RobotModel {
  // tint: colors the light parts a little, to tell two robots apart.
  constructor({ robot, parts }, { silhouette = false, tint = null } = {}) {
    this.robot = robot;
    const light = tint === null ? metal : metal.clone();
    if (tint !== null) light.color.lerp(new THREE.Color(tint), 0.4);
    this.root = new THREE.Group();
    this.bodies = robot.bodies.map((body) => {
      const group = new THREE.Group();
      group.position.fromArray(body.pos);
      group.quaternion.copy(wxyz(body.quat));
      return group;
    });
    robot.bodies.forEach((body, i) => {
      if (i > 0) (i === 1 ? this.root : this.bodies[body.parent]).add(this.bodies[i]);
    });
    this.hinges = robot.bodies.flatMap((body, i) =>
      body.axis
        ? [{ group: this.bodies[i], rest: wxyz(body.quat), axis: new THREE.Vector3(...body.axis), at: body.qpos }]
        : [],
    );
    for (const part of parts) {
      const mesh = new THREE.Mesh(part.geometry, silhouette ? plaster : part.dark ? black : light);
      mesh.castShadow = true;
      this.bodies[part.body].add(mesh);
    }
    const find = (name) => this.bodies[robot.bodies.findIndex((b) => b.name === name)];
    this.feet = [find("left_ankle_roll_link"), find("right_ankle_roll_link")];
    this.rightHand = find("right_wrist_yaw_link");
    this.torso = find("torso_link");
    this.turn = new THREE.Quaternion();
    this.setPose(robot.stand_qpos);
  }

  setPose(q, at = 0) {
    const pelvis = this.bodies[1];
    pelvis.position.set(q[at], q[at + 1], q[at + 2]);
    pelvis.quaternion.copy(wxyz(q, at + 3)).normalize();
    for (const { group, rest, axis, at: joint } of this.hinges) {
      group.quaternion.copy(rest).multiply(this.turn.setFromAxisAngle(axis, q[at + joint]));
    }
  }

  // Where a push lands: the middle of the chest.
  chest(target = new THREE.Vector3()) {
    this.root.updateWorldMatrix(true, true);
    return target.set(0, 0, 0.2).applyMatrix4(this.torso.matrixWorld);
  }
}

export function blend(a, b, share, out = new Float64Array(36)) {
  let same = 0;
  for (let i = 3; i < 7; i++) same += a[i] * b[i];
  const sign = same < 0 ? -1 : 1;
  for (let i = 0; i < 36; i++) {
    out[i] = a[i] + (b[i] * (i > 2 && i < 7 ? sign : 1) - a[i]) * share;
  }
  return out;
}

export function numberTexture(text) {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 128;
  const pen = canvas.getContext("2d");
  pen.font = "800 104px Archivo, sans-serif";
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  pen.fillStyle = "#f7f4ee";
  pen.fillText(text, 128, 70);
  const texture = new THREE.CanvasTexture(canvas);
  texture.anisotropy = 8;
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

// A running track that never ends: it moves along with the camera in whole metres.
export class Track {
  constructor(lanes, { numbers = true, reach = 26 } = {}) {
    this.group = new THREE.Group();
    this.reach = reach;
    const width = lanes * LANE;
    const flat = (w, h, color, z, x = 0, y = 0) => {
      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(w, h),
        new THREE.MeshStandardMaterial({ color, roughness: 0.95 }),
      );
      mesh.position.set(x, y, z);
      mesh.receiveShadow = true;
      this.group.add(mesh);
      return mesh;
    };
    flat(160, 160, COLORS.grass, -0.012);
    flat(160, width + 0.5, COLORS.track, -0.004);
    for (let i = 0; i <= lanes; i++) flat(160, 0.05, COLORS.line, 0, 0, i * LANE - width / 2);
    const marks = new THREE.InstancedMesh(
      new THREE.PlaneGeometry(0.03, width),
      new THREE.MeshStandardMaterial({ color: COLORS.line, roughness: 1, transparent: true, opacity: 0.45 }),
      reach * 2 + 1,
    );
    const place = new THREE.Matrix4();
    for (let i = -reach; i <= reach; i++) marks.setMatrixAt(i + reach, place.makeTranslation(i, 0, -0.001));
    this.group.add(marks);
    this.textures = new Map();
    this.numbers = [];
    if (numbers) {
      for (let i = -reach; i <= reach; i++) {
        const mesh = new THREE.Mesh(
          new THREE.PlaneGeometry(1.1, 0.75),
          new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, fog: true }),
        );
        mesh.position.set(i + 0.45, -width / 2 + LANE / 2, 0.002);
        mesh.rotation.z = Math.PI / 2;
        mesh.userData.metre = i;
        this.group.add(mesh);
        this.numbers.push(mesh);
      }
    }
    this.moveTo(0, true);
  }

  moveTo(x, force = false) {
    const metre = Math.round(x);
    if (metre === this.metre && !force) return;
    this.metre = metre;
    this.group.position.x = metre;
    for (const mesh of this.numbers) {
      const value = metre + mesh.userData.metre;
      mesh.visible = value > 0;
      if (value <= 0) continue;
      if (!this.textures.has(value)) this.textures.set(value, numberTexture(String(value)));
      mesh.material.map = this.textures.get(value);
      mesh.material.needsUpdate = true;
    }
  }
}

// A yellow arrow that hits the chest, plus a ring on the ground.
export class PushArrow {
  constructor() {
    this.group = new THREE.Group();
    this.group.visible = false;
    this.material = new THREE.MeshBasicMaterial({ color: COLORS.push, transparent: true });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1, 20), this.material);
    shaft.rotation.z = -Math.PI / 2;
    shaft.position.x = -0.5;
    this.shaft = new THREE.Group();
    this.shaft.add(shaft);
    this.shaft.position.x = -0.24;
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.1, 0.24, 24), this.material);
    head.rotation.z = -Math.PI / 2;
    head.position.x = -0.12;
    this.group.add(this.shaft, head);
    this.ring = new THREE.Mesh(
      new THREE.RingGeometry(0.92, 1, 64),
      new THREE.MeshBasicMaterial({ color: COLORS.push, transparent: true, depthWrite: false }),
    );
    this.ring.visible = false;
  }

  addTo(scene) {
    scene.add(this.group, this.ring);
    return this;
  }

  // age: seconds since the push. A push shows from just before the hit until 1.3 s after it.
  show(age, x, y, chest) {
    const visible = age > -0.25 && age < 1.3;
    this.group.visible = visible;
    this.ring.visible = visible && age > 0;
    if (!visible) return;
    const strength = Math.hypot(x, y);
    const away = age < 0 ? -age * 2.4 : 0;
    const direction = Math.atan2(y, x);
    const gap = 0.14 + away;
    this.group.position.set(
      chest.x - Math.cos(direction) * gap, chest.y - Math.sin(direction) * gap, chest.z,
    );
    this.group.rotation.z = direction;
    this.shaft.scale.x = 0.25 + strength;
    const fade = age < 0.7 ? 1 : 1 - (age - 0.7) / 0.6;
    this.material.opacity = fade;
    if (age > 0) {
      this.ring.position.set(chest.x, chest.y, 0.006);
      this.ring.scale.setScalar(0.2 + age * 0.9);
      this.ring.material.opacity = Math.max(0, 0.8 * (1 - age / 1.1));
    }
  }

  hide() {
    this.group.visible = false;
    this.ring.visible = false;
  }
}

const printShape = (() => {
  const shape = new THREE.Shape();
  shape.absellipse(0.035, 0, 0.1, 0.036, 0, Math.PI * 2);
  return new THREE.ShapeGeometry(shape, 24);
})();

// A mark on the track wherever a foot lands after it was lifted.
export class Footprints {
  constructor(scene, count = 40) {
    this.prints = Array.from({ length: count }, () => {
      const mesh = new THREE.Mesh(
        printShape,
        new THREE.MeshBasicMaterial({ color: 0x3b140c, transparent: true, depthWrite: false }),
      );
      mesh.visible = false;
      scene.add(mesh);
      return mesh;
    });
    this.clear();
  }

  clear() {
    this.next = 0;
    this.up = [false, false];
    this.prints.forEach((p) => (p.visible = false));
  }

  update(model) {
    model.root.updateWorldMatrix(true, true);
    const spot = new THREE.Vector3();
    const ahead = new THREE.Vector3();
    model.feet.forEach((foot, side) => {
      spot.setFromMatrixPosition(foot.matrixWorld);
      if (spot.z > 0.055) this.up[side] = true;
      else if (this.up[side] && spot.z < 0.042) {
        this.up[side] = false;
        const print = this.prints[this.next % this.prints.length];
        this.next += 1;
        ahead.setFromMatrixColumn(foot.matrixWorld, 0);
        print.position.set(spot.x, spot.y, 0.004);
        print.rotation.z = Math.atan2(ahead.y, ahead.x);
        print.visible = true;
      }
    });
    const count = this.prints.length;
    this.prints.forEach((p, i) => {
      const age = (this.next - 1 - i + count * 1000) % count;
      p.material.opacity = 0.55 * (1 - age / count);
    });
  }
}

export function lights(scene, shadows = true) {
  scene.add(new THREE.HemisphereLight(0xffffff, 0x9a8f86, 1.7));
  const sun = new THREE.DirectionalLight(0xfff3df, 2.6);
  sun.position.set(3, -4, 7);
  if (shadows) {
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 1, far: 18 });
    sun.shadow.bias = -0.0008;
    sun.shadow.normalBias = 0.02;
  }
  scene.add(sun, sun.target);
  return sun;
}

export class Stage {
  constructor(host, { lanes = 3, ground, camera = [2.7, -2.9, 1.35], look = 0.72 } = {}) {
    this.host = host;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(COLORS.sky);
    this.scene.fog = new THREE.Fog(COLORS.sky, 9, 30);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(VIEW_PIXELS);
    this.renderer.shadowMap.enabled = true;
    host.prepend(this.renderer.domElement);
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.05, 80);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(...camera);
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    Object.assign(this.controls, {
      enableZoom: false, enablePan: false, enableDamping: true, maxPolarAngle: 1.52, minPolarAngle: 0.35,
    });
    this.renderer.domElement.style.touchAction = "pan-y"; // the page still scrolls on a phone
    this.look = look;
    this.back = 1;
    this.controls.target.set(0, 0, look);
    this.sun = lights(this.scene);
    this.track = ground ?? new Track(lanes);
    this.scene.add(this.track.group);
    this.shift = 0;
    this.resize();
    new ResizeObserver(() => this.resize()).observe(host);
    this.visible = true;
    new IntersectionObserver(([entry]) => (this.visible = entry.isIntersecting)).observe(host);
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    // A tall, narrow view needs a wider angle to keep the whole robot in frame.
    this.camera.fov = w / h < 0.9 ? 46 : 34;
    const move = w > 900 ? this.shift : 0;
    this.camera.setViewOffset(w, h, -w * move, 0, w, h);
    this.camera.updateProjectionMatrix();
  }

  follow(x, y, snap = false, share = snap ? 1 : 0.12) {
    const target = this.controls.target;
    const move = new THREE.Vector3((x - target.x) * share, (y - target.y) * share, 0);
    target.add(move);
    this.camera.position.add(move);
    this.sun.position.set(target.x + 3, target.y - 4, 7);
    this.sun.target.position.set(target.x, target.y, 0);
    this.track.moveTo(target.x);
  }

  // Looks higher and steps back, so that something this many metres up stays in the picture.
  lift(rise, share) {
    const { target } = this.controls;
    const offset = this.camera.position.clone().sub(target);
    const step = 1 + ((1 + 0.28 * rise) / this.back - 1) * share;
    target.z += (this.look + 0.68 * rise - target.z) * share;
    this.camera.position.copy(target).add(offset.multiplyScalar(step));
    this.back *= step;
  }

  // frame(seconds since the last picture) runs before every picture.
  start(frame) {
    let last = performance.now();
    this.renderer.setAnimationLoop((now) => {
      const passed = Math.min(0.1, Math.max(0, (now - last) / 1000));
      last = now;
      if (!this.visible) return;
      frame(passed);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    });
  }

  // Calls back with the direction away from the viewer when the robot is clicked.
  onRobotClick(getChest, callback) {
    const canvas = this.renderer.domElement;
    const ray = new THREE.Raycaster();
    const aim = (event) => {
      const box = canvas.getBoundingClientRect();
      const point = new THREE.Vector2(
        ((event.clientX - box.left) / box.width) * 2 - 1,
        1 - ((event.clientY - box.top) / box.height) * 2,
      );
      ray.setFromCamera(point, this.camera);
      const chest = getChest();
      const low = new THREE.Vector3(chest.x, chest.y, 0.1);
      const high = new THREE.Vector3(chest.x, chest.y, chest.z + 0.35);
      return ray.ray.distanceSqToSegment(low, high) < 0.07;
    };
    let down = null;
    canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
    canvas.addEventListener("pointermove", (e) => {
      if (e.buttons === 0) canvas.style.cursor = aim(e) ? "pointer" : "grab";
    });
    canvas.addEventListener("pointerup", (e) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 6 || !aim(e)) return;
      const away = new THREE.Vector2(ray.ray.direction.x, ray.ray.direction.y).normalize();
      callback(away.x, away.y);
    });
  }

  // Screen position of a point, for HTML labels.
  project(point) {
    const p = point.clone().project(this.camera);
    const { clientWidth: w, clientHeight: h } = this.host;
    return { x: ((p.x + 1) / 2) * w, y: ((1 - p.y) / 2) * h, front: p.z < 1 };
  }
}

export { THREE };
