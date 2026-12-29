// Air resistance of the javelin. Mirrors skills/javelin/flight.py.

const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
];

// Unit vector from the grip to the tip. q holds w, x, y, z from position `at`.
export function shaftDirection(q, at = 0) {
  const [w, x, y, z] = [q[at], q[at + 1], q[at + 2], q[at + 3]];
  return [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)];
}

function rotate(q, at, v) {
  const u = [q[at + 1], q[at + 2], q[at + 3]];
  const once = cross(u, v).map((c) => 2 * c);
  const twice = cross(u, once);
  return v.map((c, i) => c + q[at] * once[i] + twice[i]);
}

// Force and torque in the world. velocity is relative to the air; spin is in the javelin's frame.
export function airForce(air, q, at, velocity, spin) {
  const axis = shaftDirection(q, at);
  const sweep = cross(rotate(q, at, spin), axis);
  const length = (air.tip + air.tail) / air.pieces;
  const half = 0.5 * air.density * air.diameter * length;
  const force = [0, 0, 0];
  const lever = [0, 0, 0];
  for (let i = 0; i < air.pieces; i++) {
    const place = -air.tail + length * (i + 0.5);
    const speed = velocity.map((v, k) => v + sweep[k] * place);
    const along = speed[0] * axis[0] + speed[1] * axis[1] + speed[2] * axis[2];
    const across = speed.map((v, k) => v - along * axis[k]);
    const size = Math.hypot(...across);
    for (let k = 0; k < 3; k++) {
      const push = -half * air.cross_drag * size * across[k];
      const rub = -half * Math.PI * air.skin_drag * Math.abs(along) * along * axis[k];
      force[k] += push + rub;
      lever[k] += (push + rub) * place;
    }
  }
  return [...force, ...cross(axis, lever)];
}
