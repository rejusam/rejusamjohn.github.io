import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mulberry32} from '../assets/maths.js';
import {
  ACTIONS, GRID, makeGrid, step, runEpisode, discountedReturn,
  valueIteration, greedyPolicy, GAMMA_NEAR_MAX, GAMMA_FAR_MIN,
  makeBandit, epsGreedyRun, averageRegret, stuckShare, qLearning, qGreedy,
  BANDIT_MEANS, BANDIT_SD, BANDIT_STEPS, BANDIT_SEEDS, Q_DEFAULTS, Q_MATCH_SHARE,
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

const bandit = (extra = {}) => ({means: BANDIT_MEANS, sd: BANDIT_SD, eps: 0.1, steps: BANDIT_STEPS, seed: 1, ...extra});

test('bandit run is seeded and averages correctly', () => {
  const b = makeBandit(BANDIT_MEANS, BANDIT_SD, 3);
  assert.equal(b.best, 0.8);
  const b2 = makeBandit(BANDIT_MEANS, BANDIT_SD, 3);
  assert.equal(b.pull(1), b2.pull(1));
  const run = epsGreedyRun(bandit({steps: 200}));
  assert.deepEqual(run, epsGreedyRun(bandit({steps: 200})));
  assert.equal(run.estimates.length, 200);
  assert.equal(run.choices.length, 200);
  assert.equal(run.rewards.length, 200);
  assert.equal(run.regret.length, 200);
  for (let t = 0; t < 200; t++) {
    for (let i = 0; i < 4; i++) {
      const rs = [];
      for (let k = 0; k <= t; k++) if (run.choices[k] === i) rs.push(run.rewards[k]);
      assert.equal(run.counts[t][i], rs.length);
      const mean = rs.length ? rs.reduce((x, y) => x + y, 0) / rs.length : 0;
      assert.ok(Math.abs(run.estimates[t][i] - mean) < 1e-9, `step ${t} machine ${i}`);
    }
  }
  let cum = 0;
  for (let t = 0; t < 200; t++) {
    cum += 0.8 - BANDIT_MEANS[run.choices[t]];
    assert.ok(Math.abs(run.regret[t] - cum) < 1e-9);
  }
});

test('changing epsilon leaves each machine reward sequence unchanged', () => {
  const kth = (run, i, k) => {
    let n = 0;
    for (let t = 0; t < run.choices.length; t++) {
      if (run.choices[t] === i && n++ === k) return run.rewards[t];
    }
    return undefined;
  };
  const a = epsGreedyRun(bandit({eps: 0.1}));
  const b = epsGreedyRun(bandit({eps: 0.5}));
  let checked = 0;
  for (let i = 0; i < 4; i++) {
    for (let k = 0; k < 20; k++) {
      const x = kth(a, i, k);
      const y = kth(b, i, k);
      if (x !== undefined && y !== undefined) { assert.equal(x, y, `machine ${i} pull ${k}`); checked++; }
    }
  }
  assert.ok(checked >= 60);
});

test('epsilon 0 and 1 are valid', () => {
  const run = epsGreedyRun(bandit({eps: 0, steps: 300}));
  for (let t = 0; t < 300; t++) {
    const est = t === 0 ? [0, 0, 0, 0] : run.estimates[t - 1];
    assert.equal(run.choices[t], est.indexOf(Math.max(...est)), `step ${t}`);
  }
  const all = epsGreedyRun(bandit({eps: 1, steps: 4000}));
  const counts = all.counts[3999];
  for (const n of counts) assert.ok(Math.abs(n - 1000) <= 200, `count ${n}`);
});

test('greedy can get stuck', () => {
  const s0 = stuckShare({...bandit({eps: 0}), seeds: BANDIT_SEEDS});
  const s1 = stuckShare({...bandit({eps: 0.1}), seeds: BANDIT_SEEDS});
  // Computed at the page constants: eps 0 -> 0.82, eps 0.1 -> 0.125.
  assert.ok(s0 > s1);
});

test('regret story', () => {
  const at = (eps) => averageRegret({...bandit({eps}), seeds: BANDIT_SEEDS})[BANDIT_STEPS - 1];
  const r0 = at(0);
  const r1 = at(0.1);
  const r5 = at(0.5);
  // Computed at the page constants: 172.9 (eps 0), 63.7 (eps 0.1), 95.8 (eps 0.5).
  assert.ok(r1 < r0);
  assert.ok(r1 < r5);
});

test('averageRegret for the page settings runs under 200 ms', () => {
  const t0 = performance.now();
  averageRegret({...bandit({eps: 0.1}), seeds: BANDIT_SEEDS});
  const ms = performance.now() - t0;
  assert.ok(ms < 200, `${ms} ms`);
});

test('q update matches the formula', () => {
  const {Q, log} = qLearning(w, Q_DEFAULTS);
  assert.ok(log.length > 0);
  const replay = Object.fromEntries(w.states.map((s) => [s, [0, 0, 0, 0]]));
  for (const e of log) {
    const ai = ACTIONS.indexOf(e.a);
    const done = w.isTerminal(e.s2);
    assert.equal(e.before, replay[e.s][ai]);
    assert.equal(e.target, e.r + Q_DEFAULTS.gamma * Math.max(...replay[e.s2]) * (done ? 0 : 1));
    assert.equal(e.after, e.before + Q_DEFAULTS.eta * (e.target - e.before));
    replay[e.s][ai] = e.after;
  }
  assert.deepEqual(replay, Q);
  for (const s of w.states) if (w.isTerminal(s)) assert.deepEqual(Q[s], [0, 0, 0, 0]);
});

test('q-learning finds the value-iteration policy', () => {
  const {V} = valueIteration(w, Q_DEFAULTS.gamma);
  const pi = greedyPolicy(w, V, Q_DEFAULTS.gamma);
  const nonTerminal = w.states.filter((x) => !w.isTerminal(x));
  const {Q, returns} = qLearning(w, Q_DEFAULTS);
  assert.equal(returns.length, Q_DEFAULTS.episodes);
  const g = qGreedy(Q);
  for (const s of nonTerminal) assert.equal(g[s], pi[s], s);
  // Over seeds 1-20, the share of runs that match on every state.
  let match = 0;
  for (let seed = 1; seed <= 20; seed++) {
    const gs = qGreedy(qLearning(w, {...Q_DEFAULTS, seed}).Q);
    if (nonTerminal.every((x) => gs[x] === pi[x])) match += 1;
  }
  assert.equal(match / 20, Q_MATCH_SHARE);
});

test('untrained Q rows show the tie-order arrow', () => {
  const g = qGreedy({'0,0': [0, 0, 0, 0], '1,0': [0, 1, 0, 0]});
  assert.equal(g['0,0'], 'up');
  assert.equal(g['1,0'], 'right');
});
