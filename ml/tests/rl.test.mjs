import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mulberry32} from '../assets/maths.js';
import {
  ACTIONS, GRID, makeGrid, step, runEpisode, discountedReturn,
  valueIteration, greedyPolicy, GAMMA_NEAR_MAX, GAMMA_FAR_MIN,
} from '../assets/rl.js';

const w = makeGrid(GRID);

function greedyPath(gamma) {
  const {V} = valueIteration(w, gamma);
  const pi = greedyPolicy(w, V, gamma);
  let s = w.start;
  const path = [s];
  while (!w.isTerminal(s) && path.length <= 50) {
    s = step(w, s, pi[s]).s2;
    path.push(s);
  }
  return path;
}

test('grid matches the design', () => {
  assert.equal(w.states.length, 22);
  assert.equal(w.start, '4,0');
  const terminals = w.states.filter((s) => w.isTerminal(s));
  assert.equal(terminals.length, 3);
  for (const t of ['4,2', '0,4', '3,2']) assert.ok(w.isTerminal(t), t);
  assert.equal(step(w, '4,1', 'right').r, 3);
  assert.equal(step(w, '0,3', 'right').r, 10);
  assert.equal(step(w, '2,2', 'down').r, -10);
  for (const wall of ['1,1', '1,2', '3,3']) assert.ok(!w.states.includes(wall), wall);
});

test('walls and edges keep the agent in place', () => {
  assert.deepEqual(step(w, '4,0', 'left'), {s2: '4,0', r: -0.1, done: false});
  assert.deepEqual(step(w, '0,1', 'down'), {s2: '0,1', r: -0.1, done: false});
  assert.deepEqual(step(w, '0,0', 'up'), {s2: '0,0', r: -0.1, done: false});
  assert.deepEqual(step(w, '4,0', 'up'), {s2: '3,0', r: -0.1, done: false});
});

test('discountedReturn', () => {
  const g = discountedReturn([-0.1, -0.1, 10], 0.9);
  assert.ok(Math.abs(g - (-0.1 - 0.09 + 8.1)) < 1e-12);
  assert.equal(discountedReturn([-0.1, -0.1, 10], 0), -0.1);
  assert.ok(Math.abs(discountedReturn([1, 1, 1], 1) - 3) < 1e-12);
});

test('runEpisode is seeded', () => {
  const policy = (s, rng) => ACTIONS[Math.floor(rng() * 4)];
  const a = runEpisode(w, policy, mulberry32(7));
  const b = runEpisode(w, policy, mulberry32(7));
  assert.deepEqual(a, b);
  assert.ok(a.actions.length <= 50);
  assert.equal(a.states.length, a.actions.length + 1);
  assert.equal(a.rewards.length, a.actions.length);
  assert.equal(a.done, w.isTerminal(a.states[a.states.length - 1]));
  const capped = runEpisode(w, () => 'left', mulberry32(1), 5);
  assert.equal(capped.actions.length, 5);
  assert.equal(capped.done, false);
  const direct = runEpisode(w, () => 'right', mulberry32(1));
  assert.equal(direct.done, true);
  assert.equal(direct.states[direct.states.length - 1], '4,2');
});

test('value iteration satisfies the Bellman equation', () => {
  for (const gamma of [0.5, 0.9]) {
    const {V, settled} = valueIteration(w, gamma);
    assert.ok(settled);
    for (const s of w.states) {
      if (w.isTerminal(s)) { assert.equal(V[s], 0); continue; }
      let best = -Infinity;
      for (const a of ACTIONS) {
        const {s2, r, done} = step(w, s, a);
        best = Math.max(best, r + (done ? 0 : gamma * V[s2]));
      }
      assert.ok(Math.abs(V[s] - best) < 1e-5, `${s} at ${gamma}`);
    }
  }
});

test('discount story', () => {
  const p5 = greedyPath(0.5);
  assert.equal(p5.length - 1, 2);
  assert.equal(p5[p5.length - 1], '4,2');
  const p9 = greedyPath(0.9);
  assert.equal(p9.length - 1, 8);
  assert.equal(p9[p9.length - 1], '0,4');
  // At gamma 0 only the next reward counts, so the walk never reaches a goal.
  assert.ok(!['4,2', '0,4'].includes(greedyPath(0).at(-1)));
  for (let k = 1; k <= 99; k++) {
    const g = k / 100;
    const end = greedyPath(g).at(-1);
    if (g <= GAMMA_NEAR_MAX) assert.equal(end, '4,2', `gamma ${g}`);
    if (g >= GAMMA_FAR_MIN) assert.equal(end, '0,4', `gamma ${g}`);
  }
  assert.equal(Math.round((GAMMA_FAR_MIN - GAMMA_NEAR_MAX) * 100), 1);
});

test('greedy ties break in a fixed order', () => {
  const V = Object.fromEntries(w.states.map((s) => [s, 0]));
  const pi = greedyPolicy(w, V, 0.9);
  for (const s of w.states) {
    if (w.isTerminal(s)) continue;
    const rs = ACTIONS.map((a) => step(w, s, a).r);
    const best = Math.max(...rs);
    assert.equal(pi[s], ACTIONS[rs.indexOf(best)], s);
  }
});

test('value iteration stops at the cap and says so', () => {
  const r = valueIteration(w, 0.9, {maxSweeps: 3});
  assert.equal(r.settled, false);
  assert.equal(r.sweeps.length, 3);
  assert.ok(valueIteration(w, 0.9).settled);
  assert.throws(() => valueIteration(w, 1));
  assert.throws(() => valueIteration(w, -0.1));
  assert.throws(() => greedyPolicy(w, {}, 1));
});
