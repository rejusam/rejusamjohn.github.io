import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mulberry32, randn} from '../assets/maths.js';
import {sigmoid, confusion} from '../assets/classify.js';
import {
  FEATURES, STUDENT_RULES, students, splitRows, fitLogistic, predict,
  rocCurve, prCurve, auc, bootstrap, reliabilityBins, brier, scaleProbs, fitTemperature,
  DATA_SEED, N_TRAIN, N_TEST, BOOT_B, BOOT_SEED,
} from '../assets/practice.js';

const RANGES = {hours: [0, 20], attendance: [0, 100], quiz: [0, 10]};

// The page's default model: trained once at the default fail share, tested on fresh rows.
const train = students({n: N_TRAIN, seed: DATA_SEED});
const testRows = students({n: N_TEST, seed: DATA_SEED + 1});
const model = fitLogistic(train);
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

test('a page bootstrap of BOOT_B auc differences runs well under a second', () => {
  const pA = pTest.map((p, i) => (i % 3 === 0 ? 0.5 : p));
  const t0 = performance.now();
  const res = bootstrap(yTest, pA, pTest, {B: BOOT_B, seed: BOOT_SEED});
  const ms = performance.now() - t0;
  assert.ok(ms < 1000, `${ms} ms`);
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
