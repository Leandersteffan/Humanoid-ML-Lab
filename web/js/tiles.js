// The moving pictures on the overview tiles. One hidden WebGL view draws all of them.

import { blendThrow } from "./contest.js";
import { Field, javelinModel, placeJavelin } from "./field.js";
import { COLORS, PushArrow, RobotModel, THREE, Track, blend, lights } from "./scene.js";
import { Pair, Strip, boutSize } from "./strip.js";

function stick(from, to, radius, color) {
  const a = new THREE.Vector3(...from);
  const b = new THREE.Vector3(...to);
  const mesh = new THREE.Mesh(
    new THREE.CylinderGeometry(radius, radius, a.distanceTo(b), 16),
    new THREE.MeshStandardMaterial({ color, roughness: 0.6 }),
  );
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.sub(a).normalize());
  mesh.castShadow = true;
  return mesh;
}

// Props are placed in the world, at the right hand of the finished pose.
function addProp(kind, scene, hand) {
  const { x, y, z } = hand;
  if (kind === "cup") {
    scene.add(stick([x + 0.03, y, z - 0.03], [x + 0.03, y, z + 0.08], 0.037, COLORS.track));
  } else if (kind === "wheel") {
    const wheel = new THREE.Mesh(
      new THREE.TorusGeometry(0.18, 0.016, 16, 64),
      new THREE.MeshStandardMaterial({ color: COLORS.track, roughness: 0.6 }),
    );
    wheel.position.set(x + 0.02, 0, z);
    wheel.rotation.y = Math.PI / 2 - 0.45;
    scene.add(wheel);
  }
}

export class TilePainter {
  constructor(shape) {
    this.shape = shape;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.shadowMap.enabled = true;
    this.tiles = [];
  }

  view(canvas, build) {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 0.05, 60);
    camera.up.set(0, 0, 1);
    const tile = { canvas, scene, camera, visible: false, drawn: false, clock: 0, ...build(scene, camera) };
    new IntersectionObserver(([e]) => (tile.visible = e.isIntersecting)).observe(canvas);
    this.tiles.push(tile);
    return tile;
  }

  trained(canvas, recording) {
    this.view(canvas, (scene, camera) => {
      scene.background = new THREE.Color(COLORS.sky);
      scene.fog = new THREE.Fog(COLORS.sky, 7, 20);
      const sun = lights(scene);
      const track = new Track(3, { numbers: false, reach: 14 });
      const model = new RobotModel(this.shape);
      const arrow = new PushArrow().addTo(scene);
      scene.add(track.group, model.root);
      return {
        update: (time) => {
          const at = (time * 25) % (recording.frames - 1);
          const first = Math.floor(at);
          const pose = blend(recording.poses[first], recording.poses[first + 1], at - first);
          model.setPose(pose);
          track.moveTo(pose[0]);
          camera.position.set(pose[0] + 2.3, pose[1] - 2.6, 1.25);
          camera.lookAt(pose[0], pose[1], 0.68);
          sun.position.set(pose[0] + 3, pose[1] - 4, 7);
          sun.target.position.set(pose[0], pose[1], 0);
          const seconds = at / 25;
          const push = recording.pushes.find((p) => seconds > p.time - 0.25 && seconds < p.time + 1.3);
          if (push) arrow.show(seconds - push.time, push.x, push.y, model.chest());
          else arrow.hide();
        },
      };
    });
  }

  throwing(canvas, recording, settings) {
    this.view(canvas, (scene, camera) => {
      scene.background = new THREE.Color(COLORS.sky);
      scene.fog = new THREE.Fog(COLORS.sky, 9, 30);
      const sun = lights(scene);
      const model = new RobotModel(this.shape);
      const javelin = javelinModel(settings.air);
      scene.add(new Field(settings.line, 15).group, model.root, javelin);
      const pose = new Float64Array(43);
      return {
        update: (time) => {
          const at = Math.min((time % (recording.frames / 50 + 0.6)) * 50, recording.frames - 1.001);
          const first = Math.floor(at);
          blendThrow(recording.poses[first], recording.poses[first + 1], at - first, pose);
          model.setPose(pose);
          placeJavelin(javelin, pose);
          camera.position.set(1.6, -4.3, 1.35);
          camera.lookAt(0.45, 0, 0.85);
          sun.position.set(3, -4, 7);
        },
      };
    });
  }

  fencing(canvas, facts, raw, settings) {
    const state = (i) => new Float32Array(raw, facts.offset + i * boutSize * 4, boutSize);
    this.view(canvas, (scene, camera) => {
      scene.background = new THREE.Color(COLORS.sky);
      scene.fog = new THREE.Fog(COLORS.sky, 7, 20);
      const sun = lights(scene);
      const pair = new Pair(scene, this.shape);
      scene.add(new Strip(settings.strip).group);
      let before = 0;
      return {
        update: (time) => {
          const now = time % (facts.count / 50 + 0.7);
          if (now < before) pair.clear();
          before = now;
          const at = Math.min(now * 50, facts.count - 1.001);
          const first = Math.floor(at);
          pair.show(state(first), state(first + 1), at - first, now, facts.touches);
          const { middle } = pair;
          camera.position.set(middle - 0.5, -4.6, 1.5);
          camera.lookAt(middle, 0, 0.72);
          sun.position.set(middle + 3, -4, 7);
          sun.target.position.set(middle, 0, 0);
        },
      };
    });
  }

  planned(canvas, skill) {
    this.view(canvas, (scene, camera) => {
      lights(scene);
      const { robot } = this.shape;
      const pose = robot.stand_qpos.slice();
      for (const [joint, value] of Object.entries(skill.pose)) {
        const values = typeof value === "number" ? { "": value } : value;
        for (const [side, angle] of Object.entries(values)) {
          const name = `${side ? `${side}_` : ""}${joint}_joint`;
          const index = robot.joints.indexOf(name);
          if (index < 0) throw new Error(`Unknown joint ${name}`);
          pose[7 + index] = Math.min(robot.joint_high[index], Math.max(robot.joint_low[index], angle));
        }
      }
      const model = new RobotModel(this.shape, { silhouette: true });
      model.setPose(pose);
      scene.add(model.root);
      model.root.updateWorldMatrix(true, true);
      const lowest = Math.min(...model.feet.map((f) => new THREE.Box3().setFromObject(f, true).min.z));
      model.root.position.z = -lowest;
      const hand = new THREE.Vector3(0.09, 0, 0);
      model.root.updateWorldMatrix(true, true);
      hand.applyMatrix4(model.rightHand.matrixWorld);
      if (skill.prop) addProp(skill.prop, scene, hand);
      const floor = new THREE.Mesh(
        new THREE.PlaneGeometry(20, 20),
        new THREE.ShadowMaterial({ opacity: 0.16 }),
      );
      floor.receiveShadow = true;
      scene.add(floor);
      camera.position.set(2.5, -3.1, 1.3);
      camera.lookAt(0.1, 0, 0.64);
      return { still: true, update: () => {} };
    });
  }

  draw(tile) {
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(tile.canvas.clientWidth * ratio);
    const h = Math.round(tile.canvas.clientHeight * ratio);
    if (!w || !h) return;
    if (tile.canvas.width !== w || tile.canvas.height !== h) {
      tile.canvas.width = w;
      tile.canvas.height = h;
    }
    this.renderer.setSize(w, h, false);
    tile.camera.aspect = w / h;
    tile.camera.updateProjectionMatrix();
    this.renderer.render(tile.scene, tile.camera);
    const pen = tile.canvas.getContext("2d");
    pen.clearRect(0, 0, w, h);
    pen.drawImage(this.renderer.domElement, 0, 0);
    tile.drawn = true;
    tile.size = `${w}x${h}`;
  }

  start(moving = true) {
    let last = performance.now();
    const loop = (now) => {
      requestAnimationFrame(loop);
      const passed = Math.min(0.1, Math.max(0, (now - last) / 1000));
      last = now;
      for (const tile of this.tiles) {
        if (!tile.visible) continue;
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        const size = `${Math.round(tile.canvas.clientWidth * ratio)}x${Math.round(tile.canvas.clientHeight * ratio)}`;
        if (tile.drawn && tile.size === size && (tile.still || !moving)) continue;
        if (moving) tile.clock += passed;
        tile.update(tile.clock);
        this.draw(tile);
      }
    };
    requestAnimationFrame(loop);
  }
}
