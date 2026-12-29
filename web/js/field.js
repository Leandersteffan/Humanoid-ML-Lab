// The javelin field: runway, line, sector, distance marks, the javelin itself, and its trail.

import { COLORS, THREE, numberTexture } from "./scene.js";

const SECTOR = (14.48 * Math.PI) / 180; // half of the sector that the rules use
const APEX = 8; // m behind the line, where the two sector lines would meet
const RUNWAY = 1.9; // m wide, half of a full-size one for a robot of 1.3 m
const ORANGE = 0xe8551f;

const paint = (color, opacity = 1) =>
  new THREE.MeshStandardMaterial({ color, roughness: 0.95, transparent: opacity < 1, opacity });

export class Field {
  // line: where the throwing line is. reach: how many metres are marked.
  constructor(line, reach) {
    this.group = new THREE.Group();
    this.line = line;
    const flat = (geometry, material, x, y, z) => {
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.set(x, y, z);
      mesh.receiveShadow = true;
      this.group.add(mesh);
      return mesh;
    };
    flat(new THREE.PlaneGeometry(200, 200), paint(COLORS.grass), 0, 0, -0.012);
    flat(new THREE.PlaneGeometry(14, RUNWAY), paint(COLORS.track), line - 7, 0, -0.006);
    const curb = RUNWAY / 2 + 0.025;
    for (const side of [-1, 1]) flat(new THREE.PlaneGeometry(14, 0.05), paint(COLORS.line), line - 7, side * curb, -0.003);
    flat(new THREE.PlaneGeometry(0.07, RUNWAY + 0.5), paint(COLORS.line), line + 0.035, 0, -0.002);
    const far = APEX + reach + 1.5;
    for (const side of [-1, 1]) {
      const from = RUNWAY / 2 / Math.sin(SECTOR);
      const ray = flat(new THREE.PlaneGeometry(far - from, 0.05), paint(COLORS.line), 0, 0, -0.004);
      const middle = (far + from) / 2;
      ray.position.x = line - APEX + Math.cos(SECTOR) * middle;
      ray.position.y = side * Math.sin(SECTOR) * middle;
      ray.rotation.z = side * SECTOR;
    }
    for (let metre = 1; metre <= reach; metre++) {
      const strong = metre % 5 === 0;
      const radius = APEX + metre;
      const half = strong ? 0.03 : 0.012;
      flat(
        new THREE.RingGeometry(radius - half, radius + half, 48, 1, -SECTOR, 2 * SECTOR),
        paint(COLORS.line, strong ? 0.95 : 0.5), line - APEX, 0, -0.005,
      );
      const label = new THREE.Mesh(
        new THREE.PlaneGeometry(strong ? 1.1 : 0.72, strong ? 0.55 : 0.36),
        new THREE.MeshBasicMaterial({ map: numberTexture(String(metre)), transparent: true, depthWrite: false }),
      );
      label.position.set(line - APEX + Math.cos(SECTOR * 0.6) * radius + (strong ? 0.5 : 0.36), -Math.sin(SECTOR * 0.6) * radius, 0.002);
      this.group.add(label);
    }
  }

  moveTo() {}
}

// The javelin: a shaft that thins out to both ends, a cord grip, and a metal tip. It points along x.
export function javelinModel({ tip, tail }) {
  const group = new THREE.Group();
  const turned = (points, material) => {
    const mesh = new THREE.Mesh(
      new THREE.LatheGeometry(points.map(([x, r]) => new THREE.Vector2(r, x)), 14), material,
    );
    mesh.rotation.z = -Math.PI / 2;
    mesh.castShadow = true;
    group.add(mesh);
  };
  const matt = (color) => new THREE.MeshStandardMaterial({ color, roughness: 0.55 });
  turned([[-tail, 0.002], [-tail * 0.6, 0.008], [-0.08, 0.0115], [0.08, 0.0115], [tip * 0.55, 0.0105], [tip - 0.2, 0.009]], matt(ORANGE));
  turned([[-0.075, 0.0115], [-0.07, 0.0145], [0.07, 0.0145], [0.075, 0.0115]], matt(0x2b2f31));
  turned([[tip - 0.2, 0.0092], [tip - 0.06, 0.006], [tip, 0.0008]],
    new THREE.MeshStandardMaterial({ color: 0xdfe4e6, metalness: 0.7, roughness: 0.3 }));
  return group;
}

export function placeJavelin(model, q, at = 36) {
  model.position.set(q[at], q[at + 1], q[at + 2]);
  model.quaternion.set(q[at + 4], q[at + 5], q[at + 6], q[at + 3]);
}

// The path through the air as a row of small dots, one every 0.04 s.
export class Trail {
  constructor(scene, color = 0x1b2422, count = 120) {
    this.mesh = new THREE.InstancedMesh(
      new THREE.SphereGeometry(0.026, 10, 8),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.9 }),
      count,
    );
    this.mesh.frustumCulled = false;
    this.place = new THREE.Matrix4();
    scene.add(this.mesh);
    this.clear();
  }

  clear() {
    this.mesh.count = 0;
  }

  add(x, y, z) {
    if (this.mesh.count >= this.mesh.instanceMatrix.count) return;
    this.mesh.setMatrixAt(this.mesh.count, this.place.makeTranslation(x, y, z));
    this.mesh.count += 1;
    this.mesh.instanceMatrix.needsUpdate = true;
  }
}
