// Run: node --test test/pose.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import {FRONT, MAX_NECK_DEG, mat3vec, matmul3, rodrigues, splitHeadPose, bendOffset} from '../pose.js';

const rad = (d) => (d * Math.PI) / 180;
const near = (a, b, eps = 1e-9) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < eps, `${a} != ${b}`));
const pose = (yaw, pitch, roll) => matmul3(FRONT, matmul3(rodrigues([0, rad(yaw), 0]), matmul3(rodrigues([rad(pitch), 0, 0]), rodrigues([0, 0, rad(roll)]))));
const joined = (s) => matmul3(s.body, rodrigues(s.head));

test('facing the camera: no bend', () => {
  const s = splitHeadPose(FRONT);
  near(s.body, FRONT); near(s.head, [0, 0, 0]);
});
test('turn, nod and tilt bend the matching axis and leave the body still', () => {
  for (const [args, axis] of [[[40, 0, 0], 1], [[0, 25, 0], 0], [[0, 0, -30], 2]]) {
    const s = splitHeadPose(pose(...args)), want = [0, 0, 0];
    want[axis] = rad(args.find((v) => v));
    near(s.body, FRONT); near(s.head, want);
  }
});
test('body * head always gives back the tracked rotation', () => {
  for (let y = -170; y <= 170; y += 20) for (let p = -60; p <= 60; p += 20) for (let r = -40; r <= 40; r += 20) {
    const R = pose(y, p, r); near(joined(splitHeadPose(R)), R, 1e-7);
  }
});
test('only the part beyond the limit moves the body', () => {
  const s = splitHeadPose(pose(MAX_NECK_DEG + 20, 0, 0));
  near(s.head, [0, rad(MAX_NECK_DEG), 0]); near(s.body, pose(20, 0, 0));
});
test('no jump when crossing the limit', () => {
  near(splitHeadPose(pose(MAX_NECK_DEG - 0.01, 0, 0)).body, splitHeadPose(pose(MAX_NECK_DEG + 0.01, 0, 0)).body, 1e-3);
});
test('mesh on face: with the offset removed, the head stays exactly on the tracked face', () => {
  const P1 = [0, 0.21, 0.018], t = [0.03, -0.1, 0.6], p = [0.02, 0.28, 0.11];
  for (const a of [[35, 10, -5], [-60, 20, 15], [110, 0, 0]]) {
    const R = pose(...a), s = splitHeadPose(R);
    // forward kinematics, as the renderer does it: rotate about the head joint
    const posed = mat3vec(rodrigues(s.head), p.map((x, i) => x - P1[i])).map((x, i) => x + P1[i]);
    const o = mat3vec(s.body, bendOffset(s.head, P1));
    const cam = mat3vec(s.body, posed).map((v, i) => v + t[i] - o[i]);
    near(cam, mat3vec(R, p).map((v, i) => v + t[i]));
  }
});
