// Head pose helpers: small 3x3 rotation math (row-major arrays) and the split
// of a tracked head rotation into a still body plus a bending neck.

export const FRONT = [1, 0, 0, 0, -1, 0, 0, 0, -1];   // model looking at the camera
export const MAX_NECK_DEG = 75;   // beyond this the body turns too

export function mat3vec(R, v) { return [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]]; }
export function matmul3(a, b) {
  const o = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return o;
}
export function rodrigues(w) {
  const th = Math.hypot(w[0], w[1], w[2]);
  if (th < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const k = [w[0] / th, w[1] / th, w[2] / th], s = Math.sin(th), c = 1 - Math.cos(th);
  const K = [0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0];
  const K2 = matmul3(K, K);
  return [0, 1, 2, 3, 4, 5, 6, 7, 8].map((i) => (i % 4 === 0 ? 1 : 0) + s * K[i] + c * K2[i]);
}

// Rotation <-> unit quaternion [w, x, y, z]. Smoothing rotations as axis-angle
// breaks for a face looking at the camera (a ~180 deg rotation): the vector
// flips sign between frames and averaging it spins the head around.
export function rotToQuat(R) {
  const t = R[0] + R[4] + R[8];
  let w, x, y, z;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (R[7] - R[5]) / s; y = (R[2] - R[6]) / s; z = (R[3] - R[1]) / s; }
  else if (R[0] > R[4] && R[0] > R[8]) { const s = Math.sqrt(1 + R[0] - R[4] - R[8]) * 2; w = (R[7] - R[5]) / s; x = s / 4; y = (R[1] + R[3]) / s; z = (R[2] + R[6]) / s; }
  else if (R[4] > R[8]) { const s = Math.sqrt(1 + R[4] - R[0] - R[8]) * 2; w = (R[2] - R[6]) / s; x = (R[1] + R[3]) / s; y = s / 4; z = (R[5] + R[7]) / s; }
  else { const s = Math.sqrt(1 + R[8] - R[0] - R[4]) * 2; w = (R[3] - R[1]) / s; x = (R[2] + R[6]) / s; y = (R[5] + R[7]) / s; z = s / 4; }
  return [w, x, y, z];
}
export function quatToVec([w, x, y, z]) {   // stable axis-angle
  const s = Math.hypot(x, y, z);
  if (s < 1e-12) return [0, 0, 0];
  const a = 2 * Math.atan2(s, w);
  return [x / s * a, y / s * a, z / s * a];
}

// Split a tracked rotation R (model -> camera) so that
//   R = body * rodrigues(head)
// with the body facing the camera and the head joint doing the bend. GNM's
// "neck" joint is the root: it carries the whole bust, so it must stay still.
// The head joint's skin weights fade out down the neck, which bends it.
// Only the part of a turn beyond maxDeg moves the body.
export function splitHeadPose(R, maxDeg = MAX_NECK_DEG) {
  let q = rotToQuat(matmul3(FRONT, R));   // FRONT is its own inverse
  if (q[0] < 0) q = q.map((v) => -v);     // the short way round
  const w = quatToVec(q), deg = (Math.hypot(...w) * 180) / Math.PI;
  const k = deg > maxDeg ? maxDeg / deg : 1;
  return {body: matmul3(FRONT, rodrigues(w.map((v) => v * (1 - k)))), head: w.map((v) => v * k)};
}

// How far the bend moves the head: a point fixed to the head goes from p to
// rodrigues(head) * p + offset. P1: head joint position.
export function bendOffset(head, P1) {
  const a = mat3vec(rodrigues(head), P1);
  return [P1[0] - a[0], P1[1] - a[1], P1[2] - a[2]];
}
