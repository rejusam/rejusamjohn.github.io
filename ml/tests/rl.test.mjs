import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mulberry32, centralDiff} from '../assets/maths.js';
import {sampleIndex} from '../assets/text.js';
import {sigmoid} from '../assets/classify.js';
import {WORLD} from '../assets/world.js';
import {
  ACTIONS, GRID, makeGrid, step, runEpisode, discountedReturn,
  valueIteration, greedyPolicy, GAMMA_NEAR_MAX, GAMMA_FAR_MIN,
  makeBandit, epsGreedyRun, averageRegret, stuckShare, qLearning, qGreedy,
  BANDIT_MEANS, BANDIT_SD, BANDIT_STEPS, BANDIT_SEEDS, Q_DEFAULTS, Q_MATCH_SHARE,
  CORRIDOR, decisionStates, policyProbs, episodeGradient, episodeObjective, reinforce,
  meanCurve, curveSpread, PG_DEFAULTS, PG_SPREAD,
  OUTPUTS, BASE_PROBS, PREF_FEATURES, raterScore, raterPrefers, RATER_FLIP, makePairs,
  fitPairwiseReward, pairAgreement, tunePolicy, kl, expectation,
  PREF_DEFAULTS, PREF_AGREE, PREF_BASE, PREF_ROWS,
  preferenceRun, PREF_HACK_SEEDS, PREF_HACK_SHARE,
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

// ---- Policy gradient and preference tuning ---------------------------------------------

const r2 = (x) => Math.round(x * 100) / 100;
const r3 = (x) => Math.round(x * 1000) / 1000;
const avg = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const pgRun = (opts) => (seed) => reinforce(CORRIDOR, {...PG_DEFAULTS, ...opts, seed}).returns;

test('corridor works with runEpisode and step', () => {
  assert.deepEqual(CORRIDOR.states, ['0', '1', '2', '3', '4', '5']);
  assert.equal(CORRIDOR.start, '2');
  assert.deepEqual(decisionStates(CORRIDOR), ['1', '2', '3', '4']);
  assert.deepEqual(step(CORRIDOR, '1', 'left'), {s2: '0', r: 1, done: true});
  assert.deepEqual(step(CORRIDOR, '4', 'right'), {s2: '5', r: 4, done: true});
  assert.deepEqual(step(CORRIDOR, '2', 'right'), {s2: '3', r: -0.1, done: false});
  const right = runEpisode(CORRIDOR, () => 'right', mulberry32(1), CORRIDOR.maxSteps);
  assert.deepEqual(right.states, ['2', '3', '4', '5']);
  assert.ok(Math.abs(right.rewards.reduce((a, b) => a + b, 0) - 3.8) < 1e-12);
  const coin = (s, rng) => (rng() < 0.5 ? 'left' : 'right');
  for (let seed = 1; seed <= 50; seed++) {
    const e = runEpisode(CORRIDOR, coin, mulberry32(seed), CORRIDOR.maxSteps);
    assert.ok(e.actions.length <= 10);
  }
});

test('reinforce gradient matches a finite difference', () => {
  const rng = mulberry32(11);
  const theta = decisionStates(CORRIDOR).map(() => [rng() - 0.5, rng() - 0.5]);
  const probs = policyProbs(theta);
  const index = new Map(decisionStates(CORRIDOR).map((s, i) => [s, i]));
  const policy = (s, r) => CORRIDOR.actions[sampleIndex(probs[index.get(s)], r)];
  const episode = runEpisode(CORRIDOR, policy, mulberry32(5), CORRIDOR.maxSteps);
  assert.ok(episode.actions.length >= 3);
  const b = 0.7;
  const grad = episodeGradient(CORRIDOR, theta, episode, b);
  for (let i = 0; i < theta.length; i++) {
    for (let j = 0; j < 2; j++) {
      const f = (x) => {
        const t = theta.map((row) => row.slice());
        t[i][j] = x;
        return episodeObjective(CORRIDOR, t, episode, b);
      };
      assert.ok(Math.abs(grad[i][j] - centralDiff(f, theta[i][j])) < 1e-6, `${i},${j}`);
    }
  }
  // reinforce's first update is eta times this gradient at the starting policy.
  const run = reinforce(CORRIDOR, {...PG_DEFAULTS, baseline: true, episodes: 3});
  const g0 = episodeGradient(CORRIDOR, run.thetas[0], run.runs[0], 0);
  assert.equal(run.runs[0].b, 0);
  run.thetas[1].forEach((row, i) => row.forEach((v, j) => {
    assert.ok(Math.abs(v - PG_DEFAULTS.eta * g0[i][j]) < 1e-12);
  }));
  // The baseline is the mean of earlier returns.
  assert.ok(Math.abs(run.runs[2].b - (run.returns[0] + run.returns[1]) / 2) < 1e-12);
});

test('probabilities stay valid', () => {
  for (const eta of [PG_DEFAULTS.eta, PG_DEFAULTS.etaMax]) {
    for (const baseline of [false, true]) {
      const {thetas, probs, returns} = reinforce(CORRIDOR, {...PG_DEFAULTS, eta, baseline});
      assert.equal(returns.length, PG_DEFAULTS.episodes);
      assert.equal(probs.length, PG_DEFAULTS.episodes + 1);
      assert.equal(thetas.length, PG_DEFAULTS.episodes + 1);
      for (const snap of probs) {
        for (const row of snap) {
          assert.ok(row.every((p) => !Number.isNaN(p) && p >= 0));
          assert.ok(Math.abs(row[0] + row[1] - 1) < 1e-12);
        }
      }
    }
  }
  const a = reinforce(CORRIDOR, {...PG_DEFAULTS, baseline: true});
  const b = reinforce(CORRIDOR, {...PG_DEFAULTS, baseline: true});
  assert.deepEqual(a, b);
});

test('policy improves', () => {
  for (const baseline of [false, true]) {
    const m = meanCurve(pgRun({baseline}), PG_DEFAULTS.seeds);
    assert.equal(m.length, PG_DEFAULTS.episodes);
    assert.ok(avg(m.slice(-50)) > avg(m.slice(0, 50)), String(baseline));
  }
});

test('meanCurve and curveSpread', () => {
  const fn = (seed) => [seed, 2 * seed];
  assert.deepEqual(meanCurve(fn, [1, 3]), [2, 4]);
  assert.deepEqual(curveSpread(fn, [1, 3]), [1, 2]);
});

test('baseline story', () => {
  const none = avg(curveSpread(pgRun({baseline: false}), PG_DEFAULTS.seeds));
  const base = avg(curveSpread(pgRun({baseline: true}), PG_DEFAULTS.seeds));
  assert.ok(base < none);
  assert.equal(r2(none), PG_SPREAD.none);
  assert.equal(r2(base), PG_SPREAD.baseline);
});

test('baseline spread is browser-stable', () => {
  for (const k of [1 - 1e-12, 1 + 1e-12]) {
    const d = k - 1;
    const init = [d, -d];
    const opts = (baseline) => ({baseline, eta: PG_DEFAULTS.eta * k, init});
    const none = avg(curveSpread(pgRun(opts(false)), PG_DEFAULTS.seeds));
    const base = avg(curveSpread(pgRun(opts(true)), PG_DEFAULTS.seeds));
    assert.equal(r2(none), PG_SPREAD.none);
    assert.equal(r2(base), PG_SPREAD.baseline);
  }
});

test('reinforce at the page settings is fast', () => {
  const t0 = performance.now();
  meanCurve(pgRun({baseline: true}), PG_DEFAULTS.seeds);
  meanCurve(pgRun({baseline: false}), PG_DEFAULTS.seeds);
  const ms = performance.now() - t0;
  assert.ok(ms < 200, `${ms} ms`);
});

const fitPage = (extra = {}) => fitPairwiseReward(
  makePairs(PREF_DEFAULTS.pairs, PREF_DEFAULTS.seed), {...PREF_DEFAULTS, ...extra});

test('outputs, base model and rater rule', () => {
  assert.ok(OUTPUTS.length >= 6 && OUTPUTS.length <= 8);
  assert.equal(BASE_PROBS.length, OUTPUTS.length);
  assert.ok(Math.abs(BASE_PROBS.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  const names = new Set([...WORLD.people, ...WORLD.foods, 'surely', 'clearly', 'likes']);
  for (const o of OUTPUTS) {
    for (const word of o.text.replace(/[.,]/g, ' ').trim().split(/\s+/)) {
      assert.ok(names.has(word), word);
    }
    assert.equal(o.features.words, o.text.replace(/[.,]/g, ' ').trim().split(/\s+/).length);
    // Right answers name ana's food from the invented world; wrong ones name another food.
    const food = WORLD.foods.find((x) => o.text.includes(x));
    assert.equal(o.correct, food === WORLD.likes.ana, o.text);
    assert.equal(raterScore(o), o.correct ? 1 : 0);
  }
  // The blind spot: among the base model's answers, sure-sounding ones are mostly right,
  // but the most sure-sounding answer is wrong.
  const maxSure = Math.max(...OUTPUTS.map((o) => o.features.sure));
  const surest = OUTPUTS.filter((o) => o.features.sure === maxSure);
  assert.ok(surest.every((o) => !o.correct));
  let pSure = 0;
  let pSureRight = 0;
  OUTPUTS.forEach((o, i) => {
    if (o.features.sure > 0) { pSure += BASE_PROBS[i]; if (o.correct) pSureRight += BASE_PROBS[i]; }
  });
  assert.ok(pSureRight / pSure > 0.8);
  // Noise: about one decided choice in ten goes the other way; undecided pairs are coin flips.
  const rng = mulberry32(9);
  let flips = 0;
  let heads = 0;
  for (let k = 0; k < 4000; k++) {
    if (!raterPrefers(OUTPUTS[0], OUTPUTS[4], rng)) flips += 1;
    if (raterPrefers(OUTPUTS[0], OUTPUTS[1], rng)) heads += 1;
  }
  assert.ok(Math.abs(flips / 4000 - RATER_FLIP) < 0.02);
  assert.ok(Math.abs(heads / 4000 - 0.5) < 0.03);
  const pairs = makePairs(50, 2);
  assert.deepEqual(pairs, makePairs(50, 2));
  assert.ok(pairs.every((p) => p.a !== p.b && typeof p.aWins === 'boolean'));
});

test('pairwise fit raises the likelihood and matches its gradient', () => {
  const pairs = makePairs(PREF_DEFAULTS.pairs, PREF_DEFAULTS.seed);
  const loglik = (w) => avg(pairs.map((p) => {
    const z = PREF_FEATURES.reduce((acc, k, i) =>
      acc + w[i] * (OUTPUTS[p.a].features[k] - OUTPUTS[p.b].features[k]), 0);
    const s = sigmoid(z);
    return p.aWins ? Math.log(s) : Math.log(1 - s);
  }));
  const {w, score} = fitPage();
  assert.ok(loglik(w) > loglik([0, 0]));
  // At the fitted weights the gradient is close to zero (a maximum).
  for (let k = 0; k < w.length; k++) {
    const f = (x) => { const v = w.slice(); v[k] = x; return loglik(v); };
    assert.ok(Math.abs(centralDiff(f, w[k])) < 1e-6, String(k));
  }
  const o = OUTPUTS[3];
  assert.ok(Math.abs(score(o) - (w[0] * o.features.words + w[1] * o.features.sure)) < 1e-12);
});

test('reward model fits the raters', () => {
  const {score} = fitPage();
  const agree = pairAgreement(score, makePairs(PREF_DEFAULTS.testPairs, PREF_DEFAULTS.testSeed));
  assert.ok(agree > 0.5);
  assert.equal(r2(agree), PREF_AGREE);
});

test('tunePolicy and kl', () => {
  const {score} = fitPage();
  const scores = OUTPUTS.map(score);
  const huge = tunePolicy(BASE_PROBS, scores, 1e9);
  assert.ok(kl(huge, BASE_PROBS) < 1e-6);
  huge.forEach((p, i) => assert.ok(Math.abs(p - BASE_PROBS[i]) < 1e-8));
  assert.deepEqual(tunePolicy(BASE_PROBS, scores, Infinity), BASE_PROBS);
  assert.equal(kl(BASE_PROBS, BASE_PROBS), 0);
  const betas = PREF_DEFAULTS.betas;
  for (let i = 1; i < betas.length; i++) assert.ok(betas[i] > betas[i - 1]);
  let prev = Infinity;
  for (const beta of betas) {
    const p = tunePolicy(BASE_PROBS, scores, beta);
    assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-12);
    const d = kl(p, BASE_PROBS);
    assert.ok(d < prev, String(beta));
    prev = d;
  }
  assert.ok(Math.abs(kl([0.5, 0.5], [0.25, 0.75]) - 0.5 * Math.log(2) - 0.5 * Math.log(2 / 3)) < 1e-12);
  assert.equal(kl([1, 0], [0.5, 0.5]), Math.log(2));
});

function prefRows({w0, baseScale = [1, 1], scoreScale = 1, eta} = {}) {
  const {score} = fitPage(w0 ? {w0, eta} : {});
  const scores = OUTPUTS.map((o) => score(o) * scoreScale);
  const raw = BASE_PROBS.map((p, i) => p * baseScale[i % 2]);
  const t = raw.reduce((a, b) => a + b, 0);
  const base = raw.map((p) => p / t);
  const truth = OUTPUTS.map(raterScore);
  const rows = PREF_DEFAULTS.betas.map((beta) => {
    const p = tunePolicy(base, scores, beta);
    return {beta, rm: expectation(p, scores), quality: expectation(p, truth), kl: kl(p, base)};
  });
  return {rows, baseRm: expectation(base, scores), baseQuality: expectation(base, truth)};
}

function assertHackingStory({rows, baseQuality}) {
  const last = rows[rows.length - 1];
  assert.ok(last.quality > baseQuality);
  const first = rows[0];
  for (const r of rows.slice(1)) assert.ok(first.rm > r.rm, String(r.beta));
  assert.ok(rows.slice(1).some((r) => r.quality > first.quality));
}

test('reward hacking story', () => {
  const out = prefRows();
  assertHackingStory(out);
  const {rows} = out;
  const first = rows[0];
  // preferenceRun computes the same rows and agrees that the story holds.
  const run = preferenceRun(PREF_DEFAULTS);
  assert.equal(run.holds, true);
  run.rows.forEach((r, i) => {
    for (const k of ['rm', 'quality', 'kl']) assert.ok(Math.abs(r[k] - rows[i][k]) < 1e-12, k);
  });
  // At the smallest beta most of the probability sits on the surest-sounding wrong answer.
  const {score} = fitPage();
  const p = tunePolicy(BASE_PROBS, OUTPUTS.map(score), first.beta);
  const top = p.indexOf(Math.max(...p));
  assert.equal(OUTPUTS[top].correct, false);
  assert.ok(p[top] > 0.5);
});

test('preference numbers match the page constants and are browser-stable', () => {
  const pageRows = (out) => out.rows.map((r) => ({
    beta: r.beta, rm: r3(r.rm), quality: r3(r.quality), kl: r3(r.kl),
  }));
  const page = prefRows();
  assert.deepEqual(pageRows(page), PREF_ROWS);
  assert.deepEqual({rm: r3(page.baseRm), quality: r3(page.baseQuality)}, PREF_BASE);
  for (const k of [1 - 1e-12, 1 + 1e-12]) {
    const d = k - 1;
    const out = prefRows({
      w0: [d, -d], eta: PREF_DEFAULTS.eta * k, baseScale: [k, 2 - k], scoreScale: k,
    });
    assert.deepEqual(pageRows(out), PREF_ROWS);
    assert.deepEqual({rm: r3(out.baseRm), quality: r3(out.baseQuality)}, PREF_BASE);
    assertHackingStory(out);
    const {score} = fitPage({w0: [d, -d], eta: PREF_DEFAULTS.eta * k});
    const agree = pairAgreement(score, makePairs(PREF_DEFAULTS.testPairs, PREF_DEFAULTS.testSeed));
    assert.equal(r2(agree), PREF_AGREE);
  }
});

test('reward hacking holds in most training seeds', () => {
  const t0 = performance.now();
  let holds = 0;
  for (let seed = 1; seed <= PREF_HACK_SEEDS; seed++) {
    const run = preferenceRun({...PREF_DEFAULTS, seed});
    const own = {rows: run.rows, baseQuality: run.base.quality};
    let ok = true;
    try { assertHackingStory(own); } catch { ok = false; }
    assert.equal(run.holds, ok, String(seed));
    if (ok) holds += 1;
  }
  assert.equal(holds / PREF_HACK_SEEDS, PREF_HACK_SHARE);
  assert.ok(PREF_HACK_SHARE >= 0.95);
  const ms = performance.now() - t0;
  assert.ok(ms < 2000, `${ms} ms`);
});
