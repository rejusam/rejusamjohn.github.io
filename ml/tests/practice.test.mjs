import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mulberry32, randn, mean} from '../assets/maths.js';
import {sigmoid, confusion, logisticGD} from '../assets/classify.js';
import {
  FEATURES, STUDENT_RULES, students, splitRows, fitLogistic, predict,
  rocCurve, prCurve, auc, bootstrap, bootstrapCI, reliabilityBins, brier, scaleProbs, fitTemperature,
  DATA_SEED, N_TRAIN, N_TEST, BOOT_B, BOOT_SEED, TEST_SEED, pageData,
  leakageScenarios, leakageRuns, leakageSteps, leakTerms, LEAK_SEED, LEAK_SEED_COUNT, LEAK_NOISE_COLS, LEAK_K,
  LEAK_TERMS, LEAK_STABLE_TERMS,
  permutationImportance, partialDependence, shapleyExact, PERM_REPEATS, PERM_SEED,
  groupRates, baseRateFPR, makeGroups, thresholdForFPR,
  FAIR_BASE_A, FAIR_BASE_B, FAIR_N, FAIR_SEED, FAIR_THRESHOLD,
  psi, PSI_ALARM, weeklyBatches, retrain, driftTimeline,
  DRIFT_WEEKS, DRIFT_DEFAULT_SPEED, DRIFT_N, DRIFT_SEED, RETRAIN_WINDOW, ALARM_WEEK,
} from '../assets/practice.js';

const RANGES = {hours: [0, 20], attendance: [0, 100], quiz: [0, 10]};

// The page's default model: trained once at the default fail share, tested on fresh rows.
const {train, test: testRows, model} = pageData();
const yTest = testRows.map(r => r.fail);
const pTest = predict(model, testRows);

function bruteAuc(y, p) {
  let s = 0, pairs = 0;
  for (let i = 0; i < y.length; i++) {
    if (y[i] !== 1) continue;
    for (let j = 0; j < y.length; j++) {
      if (y[j] !== 0) continue;
      pairs++;
      if (p[i] > p[j]) s += 1;
      else if (p[i] === p[j]) s += 0.5;
    }
  }
  return pairs === 0 ? null : s / pairs;
}

const allFinite = obj => Object.values(obj).every(v => v === null || Number.isFinite(v));

test('pageData is the default rows and model', () => {
  assert.equal(TEST_SEED, DATA_SEED + 1);
  assert.deepEqual(train, students({n: N_TRAIN, seed: DATA_SEED}));
  assert.deepEqual(testRows, students({n: N_TEST, seed: TEST_SEED}));
  assert.deepEqual(model, fitLogistic(students({n: N_TRAIN, seed: DATA_SEED})));
});

// The fit before it was made lean: the general gradient-descent routine, keeping every
// state, and taking the last. The lean fit must give the very same model, bit for bit.
function fitByHistory(rows, {features = FEATURES, eta = 0.5, steps = 500} = {}) {
  const mu = features.map(f => mean(rows.map(r => r[f])));
  const sd = features.map((f, j) => {
    const s = Math.sqrt(mean(rows.map(r => (r[f] - mu[j]) ** 2)));
    return s === 0 ? 1 : s;
  });
  const X = rows.map(r => features.map((f, j) => (r[f] - mu[j]) / sd[j]));
  const states = logisticGD(X, rows.map(r => r.fail), {eta, steps});
  const {w0, w} = states[states.length - 1];
  return {w0, w, mu, sd, features: [...features]};
}

test('the lean fit gives the same model as the full gradient-descent history', () => {
  assert.deepEqual(fitLogistic(train), fitByHistory(train));
  assert.deepEqual(model, fitByHistory(train));
  assert.deepEqual(fitLogistic(train, {features: ['quiz']}), fitByHistory(train, {features: ['quiz']}));
  const rng = mulberry32(5);
  const four = train.map(r => ({...r, extra: randn(rng)}));
  const f4 = [...FEATURES, 'extra'];
  assert.deepEqual(fitLogistic(four, {features: f4}), fitByHistory(four, {features: f4}));
  assert.deepEqual(fitLogistic(train, {eta: 0.2, steps: 137}), fitByHistory(train, {eta: 0.2, steps: 137}));
});

test('page constants', () => {
  assert.deepEqual(FEATURES, ['hours', 'attendance', 'quiz']);
  assert.equal(BOOT_B, 1000);
  for (const k of [DATA_SEED, N_TRAIN, N_TEST, BOOT_SEED]) assert.ok(Number.isInteger(k) && k > 0);
});

test('students is seeded and honours failShare', () => {
  assert.deepEqual(students({n: 50, seed: 3}), students({n: 50, seed: 3}));
  assert.notDeepEqual(students({n: 50, seed: 3}), students({n: 50, seed: 4}));
  for (const failShare of [0.02, 0.3, 0.5]) {
    const rows = students({n: 20000, seed: 11, failShare});
    const share = rows.reduce((s, r) => s + r.fail, 0) / rows.length;
    assert.ok(Math.abs(share - failShare) < 0.01, `${failShare}: ${share}`);
    for (const r of rows) {
      assert.ok(r.fail === 0 || r.fail === 1);
      for (const f of FEATURES) {
        assert.ok(r[f] >= RANGES[f][0] && r[f] <= RANGES[f][1], `${f} ${r[f]}`);
      }
    }
  }
});

test('the three inputs carry signal of clearly different strengths, quiz strongest', () => {
  const gaps = FEATURES.map(f => {
    const g = STUDENT_RULES[f];
    return (g.pass - g.fail) / g.spread;
  });
  // quiz > hours > attendance, each gap at least 1.3 times the next
  assert.ok(gaps[2] > 1.3 * gaps[0] && gaps[0] > 1.3 * gaps[1] && gaps[1] > 0, String(gaps));
  // the generated rows show the same order of gaps
  const rows = students({n: 20000, seed: 5});
  const m = (f, c) => {
    const xs = rows.filter(r => r.fail === c).map(r => r[f]);
    return xs.reduce((s, x) => s + x, 0) / xs.length;
  };
  const obs = FEATURES.map(f => (m(f, 0) - m(f, 1)) / STUDENT_RULES[f].spread);
  assert.ok(obs[2] > obs[0] && obs[0] > obs[1] && obs[1] > 0, String(obs));
});

test('shift moves the input means', () => {
  const a = students({n: 20000, seed: 9});
  const b = students({n: 20000, seed: 9, shift: 1});
  for (const f of FEATURES) {
    const ma = a.reduce((s, r) => s + r[f], 0) / a.length;
    const mb = b.reduce((s, r) => s + r[f], 0) / b.length;
    assert.ok(Math.abs(mb - ma) > 0.5 * STUDENT_RULES[f].spread, `${f}: ${ma} -> ${mb}`);
  }
  // labels are drawn first, so the fail flags do not move with the shift
  assert.deepEqual(a.map(r => r.fail), b.map(r => r.fail));
});

test('splitRows is seeded and keeps every row once', () => {
  const rows = students({n: 100, seed: 2});
  const s1 = splitRows(rows, 0.25, 7);
  assert.deepEqual(s1, splitRows(rows, 0.25, 7));
  assert.equal(s1.test.length, 25);
  assert.equal(s1.train.length, 75);
  const seen = new Set([...s1.train, ...s1.test]);
  assert.equal(seen.size, 100);
});

test('the default model ranks well but not perfectly', () => {
  const a = auc(yTest, pTest);
  assert.ok(a > 0.78 && a < 0.92, String(a));
  assert.equal(model.w.length, 3);
  assert.equal(model.mu.length, 3);
  assert.equal(model.sd.length, 3);
  for (const p of pTest) assert.ok(p > 0 && p < 1);
});

test('auc equals the pairwise ranking probability', () => {
  assert.ok(Math.abs(auc(yTest, pTest) - bruteAuc(yTest, pTest)) < 1e-12);
  // with heavy ties
  const rng = mulberry32(17);
  const y = Array.from({length: 300}, () => (rng() < 0.4 ? 1 : 0));
  const p = y.map(v => Math.round((rng() + 0.3 * v) * 5) / 5);
  assert.ok(Math.abs(auc(y, p) - bruteAuc(y, p)) < 1e-12);
});

test('auc counts ties as half', () => {
  assert.equal(auc([1, 0], [0.5, 0.5]), 0.5);
  assert.equal(auc([1, 1], [0.3, 0.7]), null);
  assert.equal(auc([0, 0], [0.3, 0.7]), null);
});

test('roc runs from (0,0) to (1,1) and is monotone', () => {
  const roc = rocCurve(yTest, pTest);
  assert.deepEqual([roc[0].fpr, roc[0].tpr], [0, 0]);
  const last = roc[roc.length - 1];
  assert.deepEqual([last.fpr, last.tpr], [1, 1]);
  for (let i = 1; i < roc.length; i++) {
    assert.ok(roc[i].fpr >= roc[i - 1].fpr && roc[i].tpr >= roc[i - 1].tpr);
  }
  // one point per distinct score, plus the "flag nothing" end
  assert.equal(roc.length, new Set(pTest).size + 1);
  // trapezium area under the ROC points equals the pairwise auc
  let area = 0;
  for (let i = 1; i < roc.length; i++) {
    area += (roc[i].fpr - roc[i - 1].fpr) * (roc[i].tpr + roc[i - 1].tpr) / 2;
  }
  assert.ok(Math.abs(area - auc(yTest, pTest)) < 1e-9);
});

test('pr precision is null only where nothing is flagged', () => {
  const pr = prCurve(yTest, pTest);
  const roc = rocCurve(yTest, pTest);
  assert.equal(pr.length, roc.length);
  pr.forEach((pt, i) => {
    const flagged = pTest.filter(p => pt.t !== null && p >= pt.t).length;
    if (flagged === 0) assert.equal(pt.precision, null);
    else assert.ok(Number.isFinite(pt.precision));
    assert.equal(pt.recall, roc[i].tpr);
  });
  assert.equal(pr[0].precision, null);
  assert.equal(pr[pr.length - 1].recall, 1);
});

test('metrics are finite or null at the ends', () => {
  const rows = students({n: N_TEST, seed: DATA_SEED + 2, failShare: 0.02});
  const y = rows.map(r => r.fail);
  const p = predict(model, rows);
  for (const pt of rocCurve(y, p)) assert.ok(allFinite(pt), JSON.stringify(pt));
  for (const pt of prCurve(y, p)) assert.ok(allFinite(pt), JSON.stringify(pt));
  for (const t of [0, 1]) {
    const c = confusion(y, p.map(v => (v >= t ? 1 : 0)));
    assert.ok(allFinite(c), JSON.stringify(c));
  }
  // a set with no fails: curves still hold only finite numbers or null
  const y0 = y.map(() => 0);
  for (const pt of rocCurve(y0, p)) assert.ok(allFinite(pt));
  for (const pt of prCurve(y0, p)) assert.ok(allFinite(pt));
});

test('bootstrap is seeded, paired and percentile', () => {
  const pB = pTest;
  const pA = pTest.map((p, i) => (i % 3 === 0 ? 0.5 : p));
  const b1 = bootstrap(yTest, pA, pB, {B: 200, seed: 4});
  const b2 = bootstrap(yTest, pA, pB, {B: 200, seed: 4});
  assert.deepEqual(b1, b2);
  assert.ok(b1.lo <= b1.hi);
  assert.equal(b1.diffs.length + b1.skipped, 200);
  // percentile: about 2.5% of diffs below lo and above hi
  const below = b1.diffs.filter(d => d < b1.lo).length;
  const above = b1.diffs.filter(d => d > b1.hi).length;
  assert.ok(below <= 6 && above <= 6, `${below} ${above}`);
  // paired: the same model twice gives every difference 0
  const same = bootstrap(yTest, pB, pB, {B: 100, seed: 4});
  assert.ok(same.diffs.every(d => d === 0));
  assert.equal(same.lo, 0);
  assert.equal(same.hi, 0);
  // skipped equals a recount of one-class resamples (draw order: n indices per resample)
  const y = [1, 0, 0, 0, 0];
  const p = [0.9, 0.2, 0.3, 0.4, 0.1];
  const q = [0.6, 0.2, 0.7, 0.4, 0.1];
  const res = bootstrap(y, p, q, {B: 300, seed: 12});
  const rng = mulberry32(12);
  let recount = 0;
  for (let b = 0; b < 300; b++) {
    let pos = 0;
    for (let i = 0; i < y.length; i++) pos += y[Math.floor(rng() * y.length)];
    if (pos === 0 || pos === y.length) recount++;
  }
  assert.ok(recount > 0);
  assert.equal(res.skipped, recount);
  assert.equal(res.diffs.length, 300 - recount);
});

test('a page bootstrap of BOOT_B auc differences runs well under three seconds', () => {
  const pA = pTest.map((p, i) => (i % 3 === 0 ? 0.5 : p));
  const t0 = performance.now();
  const res = bootstrap(yTest, pA, pTest, {B: BOOT_B, seed: BOOT_SEED});
  const ms = performance.now() - t0;
  assert.ok(ms < 3000, `${ms} ms`);
  assert.equal(res.diffs.length + res.skipped, BOOT_B);
});

test('brier of a perfect model is 0 and of always 0.5 is 0.25', () => {
  const y = [1, 0, 1, 1, 0];
  assert.equal(brier(y, y.map(v => v)), 0);
  assert.equal(brier(y, y.map(() => 0.5)), 0.25);
});

test('reliability bins count every row once', () => {
  const bins = reliabilityBins(yTest, pTest);
  assert.equal(bins.length, 10);
  assert.equal(bins.reduce((s, b) => s + b.n, 0), yTest.length);
  bins.forEach((b, k) => {
    assert.ok(Math.abs(b.lo - k / 10) < 1e-12 && Math.abs(b.hi - (k + 1) / 10) < 1e-12);
    if (b.n === 0) {
      assert.equal(b.meanP, null);
      assert.equal(b.observed, null);
    } else {
      assert.ok(b.meanP >= b.lo && b.meanP <= b.hi);
      assert.ok(b.observed >= 0 && b.observed <= 1);
    }
  });
  // edges: 0 lands in the first bin, 1 in the last
  const e = reliabilityBins([0, 1, 1], [0, 1, 0.5], 4);
  assert.deepEqual(e.map(b => b.n), [1, 0, 1, 1]);
  assert.equal(e[1].meanP, null);
});

test('temperature keeps auc within 1e-12', () => {
  const a = auc(yTest, pTest);
  for (const T of [0.25, 0.5, 1, 2, 4]) {
    assert.ok(Math.abs(auc(yTest, scaleProbs(pTest, T)) - a) < 1e-12, String(T));
  }
  // T = 1 leaves probabilities (almost) unchanged; extreme inputs stay finite
  scaleProbs(pTest, 1).forEach((q, i) => assert.ok(Math.abs(q - pTest[i]) < 1e-12));
  for (const q of scaleProbs([0, 1], 0.25)) assert.ok(Number.isFinite(q) && q >= 0 && q <= 1);
});

function temperatureSet(n, seed) {
  const rng = mulberry32(seed);
  const y = [], p = [];
  for (let i = 0; i < n; i++) {
    const z = 1.5 * randn(rng);
    y.push(rng() < sigmoid(z) ? 1 : 0);
    p.push(sigmoid(2.5 * z));
  }
  return {y, p};
}

test('fitTemperature recovers a known temperature', () => {
  const {y, p} = temperatureSet(20000, 31);
  const T = fitTemperature(y, p);
  assert.ok(Math.abs(T - 2.5) < 0.15, String(T));
  assert.ok(T >= 0.25 && T <= 4);
});

test('fitted temperature is browser-stable', () => {
  const {y, p} = temperatureSet(20000, 31);
  const r = T => Math.round(T * 100) / 100;
  const base = r(fitTemperature(y, p));
  assert.equal(r(fitTemperature(y, p.map(v => v * (1 + 1e-12)))), base);
  assert.equal(r(fitTemperature(y, p.map(v => v * (1 - 1e-12)))), base);
  // and on the page's own model probabilities
  const own = r(fitTemperature(yTest, pTest));
  assert.equal(r(fitTemperature(yTest, pTest.map(v => v * (1 + 1e-12)))), own);
  assert.equal(r(fitTemperature(yTest, pTest.map(v => v * (1 - 1e-12)))), own);
});

// ---------------------------------------------------------------------------
// Part 2: leakage, explanation, fairness and drift.

const round = (x, dp) => Number(x.toFixed(dp));
// The test row whose prediction the Shapley checks below split up (any row would do: they
// check the arithmetic; the page's own students are chosen in interpretability/stage.js).
const SHAP_ROW = 0;

// Uneven perturbations for the stability tests. A common factor would keep every rank
// (and the sign of every logit), so rank-based numbers could never move; instead each
// value, or each weight, gets its own sign.
const uneven = (xs, eps, seed) => {
  const rng = mulberry32(seed);
  return xs.map(v => v * (1 + (rng() < 0.5 ? -eps : eps)));
};
const unevenModel = (m, eps, sign = 1) => ({
  ...m,
  w0: m.w0 * (1 + sign * eps),
  w: m.w.map((v, j) => v * (1 + (j % 2 === 0 ? -sign : sign) * eps)),
});
const unevenRows = (rows, eps, seed) => {
  const rng = mulberry32(seed);
  return rows.map(r => {
    const out = {...r};
    for (const f of FEATURES) out[f] = r[f] * (1 + (rng() < 0.5 ? -eps : eps));
    return out;
  });
};
const differs = (a, b) => a.some((v, i) => v !== b[i]);

test('part 2 page constants', () => {
  assert.equal(PSI_ALARM, 0.2);
  assert.ok(LEAK_NOISE_COLS >= 100 && LEAK_K >= 2 && LEAK_K < LEAK_NOISE_COLS);
  assert.ok(Number.isInteger(PERM_REPEATS) && PERM_REPEATS >= 5);
  assert.ok(Number.isInteger(DRIFT_WEEKS) && DRIFT_WEEKS >= 8);
  assert.ok(RETRAIN_WINDOW >= 1 && ALARM_WEEK > RETRAIN_WINDOW && ALARM_WEEK < DRIFT_WEEKS - 1);
});

// At LEAK_SEED (test AUC, leaky / honest): select 0.826 / 0.484, answer 0.948 / 0.789,
// time 0.823 / 0.752.
test('each leak inflates the score', () => {
  const s = leakageScenarios({seed: LEAK_SEED});
  for (const k of ['select', 'answer', 'time']) {
    assert.ok(s[k].leaky > s[k].honest + 0.05, `${k} ${s[k].leaky} ${s[k].honest}`);
  }
  // Noise only, chosen honestly: no better than guessing.
  assert.ok(Math.abs(s.select.honest - 0.5) < 0.05, `${s.select.honest}`);
  assert.deepEqual(leakageScenarios({seed: LEAK_SEED}), s);
});

// Over seeds 1 … LEAK_SEED_COUNT every leak beats its fix, and the honest noise-only score
// averages 0.496.
test('every seed tried shows each leak, and honest noise-only scores average a coin toss', () => {
  const honest = [];
  for (let seed = 1; seed <= LEAK_SEED_COUNT; seed++) {
    const s = leakageScenarios({seed});
    for (const k of ['select', 'answer', 'time']) assert.ok(s[k].leaky > s[k].honest, `${seed} ${k}`);
    honest.push(s.select.honest);
  }
  const m = honest.reduce((a, b) => a + b, 0) / honest.length;
  assert.ok(Math.abs(m - 0.5) < 0.02, `${m}`);
});

test('leakage scores are browser-stable', () => {
  const runs = leakageRuns({seed: LEAK_SEED});
  let moved = 0;
  for (const k of ['select', 'answer', 'time']) {
    for (const side of ['leaky', 'honest']) {
      const {y, p} = runs[k][side];
      const a = round(auc(y, p), 3);
      for (const seed of [1, 2, 3]) {
        const q = uneven(p, 1e-12, seed);
        assert.ok(differs(q, p), `${k} ${side} not perturbed`);
        assert.equal(round(auc(y, q), 3), a, `${k} ${side}`);
      }
      // The same uneven perturbation, made large, does move the score: the check can fail.
      if (round(auc(y, uneven(p, 0.5, 1)), 3) !== a) moved++;
    }
  }
  assert.equal(moved, 6);
});

// At PERM_SEED, mean drop in test AUC (± sd over PERM_REPEATS shuffles):
// quiz 0.218 ± 0.025, hours 0.054 ± 0.006, attendance 0.022 ± 0.004.
test('permutation importance is seeded and finds the strongest input', () => {
  const a = permutationImportance(model, testRows, {repeats: PERM_REPEATS, seed: PERM_SEED});
  const b = permutationImportance(model, testRows, {repeats: PERM_REPEATS, seed: PERM_SEED});
  assert.deepEqual(a, b);
  assert.deepEqual(a.map(r => r.feature), FEATURES);
  for (const r of a) {
    assert.equal(r.drops.length, PERM_REPEATS);
    assert.ok(Math.abs(r.mean - r.drops.reduce((s, v) => s + v, 0) / PERM_REPEATS) < 1e-15);
    assert.ok(r.sd >= 0);
  }
  // R5: the largest standardised class gap in students is the quiz.
  const gap = f => (STUDENT_RULES[f].pass - STUDENT_RULES[f].fail) / STUDENT_RULES[f].spread;
  const truth = [...FEATURES].sort((x, y) => gap(y) - gap(x))[0];
  const top = [...a].sort((x, y) => y.mean - x.mean)[0].feature;
  assert.equal(truth, 'quiz');
  assert.equal(top, truth);
  const c = permutationImportance(model, testRows, {repeats: PERM_REPEATS, seed: PERM_SEED + 1});
  assert.notDeepEqual(c, a);
});

test('permutation importance leaves the rows unchanged and uses the given metric', () => {
  const copy = JSON.parse(JSON.stringify(testRows));
  const brierScore = (y, p) => -brier(y, p);
  const r = permutationImportance(model, testRows, {repeats: 3, seed: 1, metric: brierScore});
  assert.deepEqual(testRows, copy);
  assert.equal(r.length, 3);
});

test('partial dependence of a linear-logit model is monotone in a feature with positive weight', () => {
  // Every weight of the page model is negative (more of any input, less likely to fail),
  // so flip the sign of one weight to get a positive-weight case, and check both.
  const grid = Array.from({length: 21}, (_, i) => i / 2);
  const down = partialDependence(model, testRows, 'quiz', grid);
  const pos = {...model, w: model.w.map((v, j) => (FEATURES[j] === 'quiz' ? -v : v))};
  const up = partialDependence(pos, testRows, 'quiz', grid);
  assert.equal(up.length, grid.length);
  for (let i = 1; i < grid.length; i++) {
    assert.ok(up[i] > up[i - 1]);
    assert.ok(down[i] < down[i - 1]);
  }
  const g = 5;
  const direct = predict(model, testRows.map(r => ({...r, quiz: g})));
  assert.ok(Math.abs(partialDependence(model, testRows, 'quiz', [g])[0] -
    direct.reduce((s, v) => s + v, 0) / direct.length) < 1e-15);
});

const f1 = r => predict(model, [r])[0];

test('shapley values sum to prediction minus base', () => {
  const bg = train.slice(0, 200);
  for (let k = 0; k < 5; k++) {
    const x = testRows[k * 37];
    const {base, phi} = shapleyExact(f1, x, bg, FEATURES);
    const sum = FEATURES.reduce((s, f) => s + phi[f], 0);
    assert.ok(Math.abs(sum - (f1(x) - base)) < 1e-12, `${sum} ${f1(x) - base}`);
  }
});

test('shapley matches the permutation definition', () => {
  const x = testRows[SHAP_ROW];
  const {phi, table} = shapleyExact(f1, x, train, FEATURES);
  const v = new Map(table.map(t => [[...t.subset].sort().join(','), t.value]));
  const key = s => [...s].sort().join(',');
  const orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  for (const f of FEATURES) {
    let s = 0;
    for (const o of orders) {
      const before = [];
      for (const j of o) {
        if (FEATURES[j] === f) break;
        before.push(FEATURES[j]);
      }
      s += v.get(key([...before, f])) - v.get(key(before));
    }
    assert.ok(Math.abs(s / 6 - phi[f]) < 1e-12, f);
  }
});

// SHAP_ROW (a student who failed: hours 8.1, attendance 79.0, quiz 4.6): prediction 0.401,
// base 0.273; φ hours −0.018, attendance 0.023, quiz 0.122. Efficiency residuals in the
// test above are of order 1e-15.
test('shapley table has 8 subsets', () => {
  const x = testRows[SHAP_ROW];
  const {base, table} = shapleyExact(f1, x, train, FEATURES);
  assert.equal(table.length, 8);
  assert.equal(new Set(table.map(t => [...t.subset].sort().join(','))).size, 8);
  assert.deepEqual(table[0].subset, []);
  assert.equal(table[0].value, base);
  const meanBg = predict(model, train).reduce((s, v) => s + v, 0) / train.length;
  assert.ok(Math.abs(base - meanBg) < 1e-15);
  assert.ok(Math.abs(table[7].value - f1(x)) < 1e-12);
});

test('importance and shapley numbers are browser-stable', () => {
  const quote = m => {
    const imp = permutationImportance(m, testRows, {repeats: PERM_REPEATS, seed: PERM_SEED});
    const g = r => predict(m, [r])[0];
    const sh = shapleyExact(g, testRows[SHAP_ROW], train, FEATURES);
    return [
      ...imp.flatMap(r => [round(r.mean, 3), round(r.sd, 3)]),
      round(sh.base, 3), round(g(testRows[SHAP_ROW]), 3),
      ...FEATURES.map(f => round(sh.phi[f], 3)),
      ...partialDependence(m, testRows, 'quiz', [0, 2, 4, 6, 8, 10]).map(v => round(v, 3)),
    ];
  };
  const shown = quote(model);
  for (const sign of [1, -1]) {
    const m = unevenModel(model, 1e-12, sign);
    assert.ok(differs(predict(m, testRows), predict(model, testRows)));
    assert.deepEqual(quote(m), shown);
  }
  // Large uneven weights change the importance numbers themselves, not only Shapley and PD.
  const big = quote(unevenModel(model, 0.5));
  assert.ok(differs(big.slice(0, 2 * FEATURES.length), shown.slice(0, 2 * FEATURES.length)));
});

test('group rates count the four cells and their rates', () => {
  const y = [1, 1, 1, 0, 0, 0, 0, 0];
  const p = [0.9, 0.6, 0.2, 0.7, 0.5, 0.3, 0.1, 0.05];
  const r = groupRates(y, p, 0.5); // flagged: p >= 0.5
  assert.deepEqual(r, {n: 8, baseRate: 3 / 8, tp: 2, fp: 2, tn: 3, fn: 1,
    fpr: 2 / 5, fnr: 1 / 3, ppv: 2 / 4});
});

test('base-rate identity holds', () => {
  for (const seed of [1, 2, 3]) {
    const g = makeGroups({baseA: 0.15, baseB: 0.45, n: 1500, seed});
    for (const k of ['A', 'B']) {
      for (const t of [0.3, 0.5, 0.7]) {
        const r = groupRates(g[k].y, g[k].p, t);
        assert.ok(r.tp > 0 && r.fp > 0 && r.fn > 0 && r.tn > 0);
        assert.ok(Math.abs(baseRateFPR(r) - r.fpr) < 1e-12);
      }
    }
  }
});

function reliabilityGap(y, p) {
  const bins = reliabilityBins(y, p).filter(b => b.n > 0);
  return bins.reduce((s, b) => s + Math.abs(b.meanP - b.observed), 0) / bins.length;
}

test('makeGroups is seeded, hits its base rates and keeps one group fixed when the other moves', () => {
  const g = makeGroups({baseA: FAIR_BASE_A, baseB: FAIR_BASE_B, n: FAIR_N, seed: FAIR_SEED});
  assert.deepEqual(makeGroups({baseA: FAIR_BASE_A, baseB: FAIR_BASE_B, n: FAIR_N, seed: FAIR_SEED}), g);
  for (const [k, b] of [['A', FAIR_BASE_A], ['B', FAIR_BASE_B]]) {
    assert.equal(g[k].y.length, FAIR_N);
    const meanP = g[k].p.reduce((s, v) => s + v, 0) / FAIR_N;
    assert.ok(Math.abs(meanP - b) < 0.02, `${k} ${meanP}`);
    assert.ok(g[k].p.every(v => v > 0 && v < 1));
  }
  const h = makeGroups({baseA: FAIR_BASE_A, baseB: 0.6, n: FAIR_N, seed: FAIR_SEED});
  assert.deepEqual(h.A, g.A);
});

test('different base rates give different error rates at one threshold', () => {
  const g = makeGroups({baseA: FAIR_BASE_A, baseB: FAIR_BASE_B, n: FAIR_N, seed: FAIR_SEED});
  const A = groupRates(g.A.y, g.A.p, FAIR_THRESHOLD);
  const B = groupRates(g.B.y, g.B.p, FAIR_THRESHOLD);
  assert.ok(Math.abs(A.fpr - B.fpr) > 0.02, `${A.fpr} ${B.fpr}`);
  assert.ok(Math.abs(A.fnr - B.fnr) > 0.02, `${A.fnr} ${B.fnr}`);
  assert.ok(reliabilityGap(g.A.y, g.A.p) < 0.05);
  assert.ok(reliabilityGap(g.B.y, g.B.p) < 0.05);
});

// At the page defaults: shared threshold 0.5 gives FPR 0.043 (A) vs 0.169 (B). Group B's
// own threshold 0.718 brings its FPR to 0.043; the false negative rates then come out close
// (0.661 vs 0.676: the two groups' scores are built the same way), but a flag means a
// different chance of failing: PPV 0.673 (A) vs 0.839 (B).
test('per-group thresholds can equalise false positive rates, and PPV then differs', () => {
  const g = makeGroups({baseA: FAIR_BASE_A, baseB: FAIR_BASE_B, n: FAIR_N, seed: FAIR_SEED});
  const A = groupRates(g.A.y, g.A.p, FAIR_THRESHOLD);
  const tB = thresholdForFPR(g.B.y, g.B.p, A.fpr);
  const B = groupRates(g.B.y, g.B.p, tB);
  assert.ok(B.fpr <= A.fpr);
  // The next lower score would push group B's FPR above the target.
  const lower = Math.max(...g.B.p.filter(v => v < tB));
  assert.ok(groupRates(g.B.y, g.B.p, lower).fpr > A.fpr);
  assert.ok(Math.abs(B.fpr - A.fpr) < 0.005);
  assert.ok(Math.abs(B.fnr - A.fnr) < 0.02, `${A.fnr} ${B.fnr}`);
  assert.ok(B.ppv - A.ppv > 0.1, `${A.ppv} ${B.ppv}`);
});

test('thresholdForFPR edge cases', () => {
  const y = [0, 1, 0, 1], p = [0.9, 0.8, 0.4, 0.2];
  assert.equal(thresholdForFPR(y, p, 1), 0.2);
  assert.equal(thresholdForFPR(y, p, 0.5), 0.8);
  assert.equal(thresholdForFPR(y, p, 0), Infinity);
  assert.equal(groupRates(y, p, Infinity).fp, 0);
  assert.equal(thresholdForFPR([1, 1], [0.3, 0.6], 0.1), null);
});

test('group rates are browser-stable', () => {
  const g = makeGroups({baseA: FAIR_BASE_A, baseB: FAIR_BASE_B, n: FAIR_N, seed: FAIR_SEED});
  const quote = (pA, pB) => {
    const A = groupRates(g.A.y, pA, FAIR_THRESHOLD), B = groupRates(g.B.y, pB, FAIR_THRESHOLD);
    const B2 = groupRates(g.B.y, pB, thresholdForFPR(g.B.y, pB, A.fpr));
    return [A, B, B2].flatMap(r => [r.fpr, r.fnr, r.ppv, r.baseRate].map(v => round(v, 3)));
  };
  const shown = quote(g.A.p, g.B.p);
  for (const seed of [1, 2, 3]) {
    const pA = uneven(g.A.p, 1e-12, seed), pB = uneven(g.B.p, 1e-12, seed + 10);
    assert.ok(differs(pA, g.A.p) && differs(pB, g.B.p));
    assert.deepEqual(quote(pA, pB), shown);
  }
  assert.ok(differs(quote(uneven(g.A.p, 0.5, 1), uneven(g.B.p, 0.5, 11)), shown));
});

test('group rates with an empty cell are null', () => {
  const r = groupRates([1, 1], [0.9, 0.2], 0.5);
  assert.equal(r.fpr, null);
  assert.equal(r.fnr, 0.5);
  const s = groupRates([0, 0], [0.1, 0.2], 0.5);
  assert.equal(s.fnr, null);
  assert.equal(s.ppv, null);
  const e = groupRates([], [], 0.5);
  assert.deepEqual(e, {n: 0, baseRate: null, tp: 0, fp: 0, tn: 0, fn: 0, fpr: null, fnr: null, ppv: null});
});

test('psi matches a hand-computed case', () => {
  // Training sample 1..8. Its quartile cut points (linear interpolation between order
  // statistics) are 2.75, 4.5 and 6.25, so each of the four bins holds 2 of 8: 0.25.
  // A value on a cut point goes in the lower bin.
  const e = [1, 2, 3, 4, 5, 6, 7, 8];
  // New sample: 1 | 3 4 | 5 | 7 7 8 9 → shares 1/8, 2/8, 1/8, 4/8.
  // PSI = (1/8 − 1/4) ln(1/2) + 0 + (1/8 − 1/4) ln(1/2) + (1/2 − 1/4) ln 2
  //     = 0.125 ln 2 + 0.125 ln 2 + 0.25 ln 2 = 0.5 ln 2 = 0.34657…
  assert.ok(Math.abs(psi(e, [1, 3, 4, 5, 7, 7, 8, 9], 4) - 0.5 * Math.log(2)) < 1e-12);
  // An empty bin's share is floored at 1e-4: 1 | – | 5 6 | 7 7 8 8 9 → 1/8, 0, 2/8, 5/8.
  const want = (0.125 - 0.25) * Math.log(0.5) + (1e-4 - 0.25) * Math.log(1e-4 / 0.25) +
    (0.625 - 0.25) * Math.log(2.5);
  assert.ok(Math.abs(psi(e, [1, 5, 6, 7, 7, 8, 8, 9], 4) - want) < 1e-12);
  // A cut point itself goes in the lower bin: 2.75 sits with 1 and 2.
  assert.ok(Math.abs(psi(e, [2.75, 2.75, 3, 4, 5, 6, 7, 8], 4) - psi(e, e, 4)) < 1e-12);
  assert.equal(psi(e, e, 4), 0);
  const x = students({n: 300, seed: 4}).map(r => r.quiz);
  assert.equal(psi(x, x), 0);
});

test('weeklyBatches is seeded, starts at the page data rule and drifts', () => {
  const b = weeklyBatches({weeks: DRIFT_WEEKS, speed: DRIFT_DEFAULT_SPEED, seed: DRIFT_SEED, n: DRIFT_N});
  assert.equal(b.length, DRIFT_WEEKS);
  assert.ok(b.every(w => w.length === DRIFT_N));
  assert.deepEqual(b, weeklyBatches({weeks: DRIFT_WEEKS, speed: DRIFT_DEFAULT_SPEED, seed: DRIFT_SEED, n: DRIFT_N}));
  // Week 0 is drawn by the plain students rule; speed 0 leaves every week on it.
  assert.deepEqual(b[0], students({n: DRIFT_N, seed: DRIFT_SEED}));
  const still = weeklyBatches({weeks: 3, speed: 0, seed: DRIFT_SEED, n: DRIFT_N});
  assert.deepEqual(still[2], students({n: DRIFT_N, seed: DRIFT_SEED + 2}));
  // Labels never move with speed; inputs do.
  const last = b[DRIFT_WEEKS - 1];
  const plain = students({n: DRIFT_N, seed: DRIFT_SEED + DRIFT_WEEKS - 1});
  assert.deepEqual(last.map(r => r.fail), plain.map(r => r.fail));
  const m = (rows, f) => rows.reduce((s, r) => s + r[f], 0) / rows.length;
  assert.ok(m(last, 'hours') > m(plain, 'hours'));
});

test('retrain fits the window of weeks before k', () => {
  const b = weeklyBatches({weeks: DRIFT_WEEKS, speed: DRIFT_DEFAULT_SPEED, seed: DRIFT_SEED, n: DRIFT_N});
  assert.deepEqual(retrain(b, 5, {window: 2}), fitLogistic([...b[3], ...b[4]]));
  assert.deepEqual(retrain(b, 1, {window: 3}), fitLogistic(b[0]));
});

// At the page defaults, accuracy weeks 1–11: 0.780 0.778 0.777 0.753 0.735 0.731 0.723 0.728
// 0.695 0.719 0.716; largest input PSI 0.03 0.09 0.10 0.15 0.23 … 1.19, so ALARM_WEEK is 5.
// Retraining at week 5 on weeks 3–4: week 5 0.780, week 6 0.767 (was 0.731).
test('drift story', () => {
  const b = weeklyBatches({weeks: DRIFT_WEEKS, speed: DRIFT_DEFAULT_SPEED, seed: DRIFT_SEED, n: DRIFT_N});
  const base = driftTimeline(b);
  assert.equal(base.length, DRIFT_WEEKS - 1);
  assert.equal(base[0].week, 1);
  const acc = w => base[w - 1].accuracy;
  assert.ok(acc(DRIFT_WEEKS - 1) < acc(1) - 0.03, `${acc(1)} → ${acc(DRIFT_WEEKS - 1)}`);
  // The alarm: the first week any input's PSI reaches PSI_ALARM.
  const first = base.find(r => r.psiMax >= PSI_ALARM);
  assert.ok(first, 'no alarm');
  assert.equal(first.week, ALARM_WEEK);
  assert.ok(base.slice(0, ALARM_WEEK - 1).every(r => r.psiMax < PSI_ALARM));
  for (const r of base) {
    assert.ok(Math.abs(r.psiMax - Math.max(...FEATURES.map(f => r.psi[f]))) < 1e-15);
  }
  // Retraining at the alarm week on the last RETRAIN_WINDOW weeks raises next week's accuracy.
  const re = driftTimeline(b, {retrainAt: ALARM_WEEK, window: RETRAIN_WINDOW});
  assert.deepEqual(re.slice(0, ALARM_WEEK - 1), base.slice(0, ALARM_WEEK - 1));
  assert.ok(re[ALARM_WEEK].accuracy > base[ALARM_WEEK].accuracy + 0.02,
    `${base[ALARM_WEEK].accuracy} → ${re[ALARM_WEEK].accuracy}`);
  // After retraining the monitor compares with the new training rows, so it drops back.
  assert.ok(re[ALARM_WEEK - 1].psiMax < PSI_ALARM);
});

test('drift numbers are browser-stable', () => {
  const b = weeklyBatches({weeks: DRIFT_WEEKS, speed: DRIFT_DEFAULT_SPEED, seed: DRIFT_SEED, n: DRIFT_N});
  const m0 = fitLogistic(b[0]);
  const m1 = retrain(b, ALARM_WEEK, {window: RETRAIN_WINDOW});
  const ref1 = b.slice(ALARM_WEEK - RETRAIN_WINDOW, ALARM_WEEK).flat();
  const accuracyOf = (m, rows) => {
    const p = predict(m, rows);
    return p.filter((v, i) => (v >= 0.5 ? 1 : 0) === rows[i].fail).length / rows.length;
  };
  const psiMaxOf = (ref, rows) => Math.max(...FEATURES.map(f => psi(ref.map(r => r[f]), rows.map(r => r[f]))));
  // The same numbers as driftTimeline, worked from its parts so each part can be perturbed.
  const quote = (models, rowsOf, retrainAt) => b.slice(1).map((_, i) => {
    const w = i + 1, late = retrainAt !== null && w >= retrainAt;
    return [round(accuracyOf(late ? models[1] : models[0], b[w]), 3),
      round(psiMaxOf(late ? rowsOf(ref1, 100) : rowsOf(b[0], 100), rowsOf(b[w], w)), 2)];
  });
  const same = rows => rows;
  for (const retrainAt of [null, ALARM_WEEK]) {
    const shown = quote([m0, m1], same, retrainAt);
    assert.deepEqual(shown, driftTimeline(b, {retrainAt}).map(r => [round(r.accuracy, 3), round(r.psiMax, 2)]));
    for (const sign of [1, -1]) {
      const models = [unevenModel(m0, 1e-12, sign), unevenModel(m1, 1e-12, sign)];
      assert.ok(differs(predict(models[0], b[1]), predict(m0, b[1])));
      const rowsOf = (rows, seed) => unevenRows(rows, 1e-12, seed + (sign > 0 ? 0 : 500));
      assert.ok(differs(rowsOf(b[1], 1).map(r => r.quiz), b[1].map(r => r.quiz)));
      assert.deepEqual(quote(models, rowsOf, retrainAt), shown);
    }
    // Made large, the same perturbations move both the accuracies and the PSI values.
    const big = quote([unevenModel(m0, 0.5), unevenModel(m1, 0.5)], (rows, seed) => unevenRows(rows, 0.2, seed), retrainAt);
    assert.ok(differs(big.map(r => r[0]), shown.map(r => r[0])));
    assert.ok(differs(big.map(r => r[1]), shown.map(r => r[1])));
  }
});

test('bootstrapCI draws the same resamples as bootstrap and scores one model', () => {
  const flat = pTest.map(() => 0.5); // a constant score has AUC exactly 0.5 on any resample
  const ci = bootstrapCI(yTest, pTest, {B: 200, seed: 4});
  assert.deepEqual(ci, bootstrapCI(yTest, pTest, {B: 200, seed: 4}));
  const paired = bootstrap(yTest, flat, pTest, {B: 200, seed: 4});
  assert.equal(ci.skipped, paired.skipped);
  assert.equal(ci.stats.length, paired.diffs.length);
  ci.stats.forEach((s, k) => assert.ok(Math.abs(s - (paired.diffs[k] + 0.5)) < 1e-12, `resample ${k}`));
  assert.ok(ci.lo <= auc(yTest, pTest) && auc(yTest, pTest) <= ci.hi);
  const sorted = [...ci.stats].sort((a, b) => a - b);
  assert.ok(sorted.filter(s => s < ci.lo).length <= 6 && sorted.filter(s => s > ci.hi).length <= 6);
});

test('leakageSteps yields in pieces: select honest first, then the rest', () => {
  const it = leakageSteps({seed: LEAK_SEED});
  const seen = [];
  let r = it.next();
  while (!r.done) {
    const v = r.value;
    seen.push([!!v.select.honest, !!v.select.leaky, !!v.answer.leaky, !!v.answer.honest, !!v.time.leaky]);
    r = it.next();
  }
  // 6 yields, then the return: 7 pieces.
  assert.equal(seen.length + 1, 7);
  assert.deepEqual(seen[0], [false, false, false, false, false]);
  assert.deepEqual(seen[1], [true, false, false, false, false]);
  assert.deepEqual(seen[2], [true, true, false, false, false]);
  assert.deepEqual(seen.at(-1), [true, true, true, true, true]);
  assert.ok(r.value.time.honest);
  assert.deepEqual(r.value, leakageRuns({seed: LEAK_SEED}));
});

test('leakTerms: terms in order, the link moves only after the stable terms', () => {
  const terms = leakTerms({seed: LEAK_SEED});
  assert.equal(terms.length, LEAK_TERMS);
  assert.ok(terms.every(t => t.length === (N_TRAIN + N_TEST) / LEAK_TERMS));
  const flat = leakTerms({seed: LEAK_SEED, drift: 0});
  // The stable terms are the same students with or without drift; later terms differ.
  for (let t = 0; t < LEAK_TERMS; t++) {
    if (t < LEAK_STABLE_TERMS) assert.deepEqual(terms[t], flat[t], `term ${t + 1}`);
    else assert.notDeepEqual(terms[t], flat[t], `term ${t + 1}`);
    // Labels never depend on drift.
    assert.deepEqual(terms[t].map(r => r.fail), flat[t].map(r => r.fail));
  }
  assert.equal(leakTerms({seed: LEAK_SEED, n: 50})[0].length, 50);
});
