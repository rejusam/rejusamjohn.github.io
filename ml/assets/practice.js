// Shared numerics for Level 8 (In practice). The students and their rules are invented
// for this page: nothing here describes real people. Every number the lessons show is
// computed from this module, and all randomness comes from mulberry32(seed).
//
// The rule of the students (stated in About the data):
// - Each student fails with probability failShare (default 0.3). The label is drawn first.
// - Then each input is drawn from a normal with a mean that depends on fail or pass and a
//   spread that does not (STUDENT_RULES), and clipped to its range.
// - The standardised gap (pass mean − fail mean) / spread is largest for the practice-quiz
//   score (1.125), then hours studied (0.6), then attendance (0.4): all three carry signal,
//   with clearly different strengths.
// - shift moves every mean of every input up by shift × that input's spread (used for
//   drift). Labels are drawn before the inputs, so a shift never changes who fails.

import {mulberry32, randn, mean, trainTestSplit} from './maths.js';
import {sigmoid, logisticGD} from './classify.js';

export const FEATURES = ['hours', 'attendance', 'quiz'];

export const STUDENT_RULES = {
  hours: {min: 0, max: 20, pass: 9, fail: 6.9, spread: 3.5},
  attendance: {min: 0, max: 100, pass: 84, fail: 80, spread: 10},
  quiz: {min: 0, max: 10, pass: 6.5, fail: 4.7, spread: 1.6},
};

// Page constants (stated in About the data).
export const DATA_SEED = 8;
export const N_TRAIN = 600;
export const N_TEST = 400;
export const BOOT_B = 1000;
export const BOOT_SEED = 21;

const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

export function students({n, seed, failShare = 0.3, shift = 0}) {
  const rng = mulberry32(seed);
  const rows = [];
  for (let i = 0; i < n; i++) {
    const fail = rng() < failShare ? 1 : 0;
    const row = {};
    for (const f of FEATURES) {
      const g = STUDENT_RULES[f];
      const mu = (fail ? g.fail : g.pass) + shift * g.spread;
      row[f] = clip(mu + g.spread * randn(rng), g.min, g.max);
    }
    row.fail = fail;
    rows.push(row);
  }
  return rows;
}

export function splitRows(rows, testFraction, seed) {
  const {train, test} = trainTestSplit(rows.length, testFraction, mulberry32(seed));
  return {train: train.map(i => rows[i]), test: test.map(i => rows[i])};
}

// Standardise with the training rows' means and (population) spreads, then batch
// gradient descent on the mean log-loss; the last state is the model. Positive class: fails.
export function fitLogistic(rows, {features = FEATURES, eta = 0.5, steps = 500} = {}) {
  const mu = features.map(f => mean(rows.map(r => r[f])));
  const sd = features.map((f, j) => {
    const s = Math.sqrt(mean(rows.map(r => (r[f] - mu[j]) ** 2)));
    return s === 0 ? 1 : s;
  });
  const X = rows.map(r => features.map((f, j) => (r[f] - mu[j]) / sd[j]));
  const y = rows.map(r => r.fail);
  const states = logisticGD(X, y, {eta, steps});
  const {w0, w} = states[states.length - 1];
  return {w0, w, mu, sd, features: [...features]};
}

// Probability of fail for each row.
export function predict(model, rows) {
  const features = model.features || FEATURES;
  return rows.map(r => sigmoid(features.reduce(
    (s, f, j) => s + model.w[j] * (r[f] - model.mu[j]) / model.sd[j], model.w0)));
}

// Counts at every threshold: a row is flagged when its score is at least t. The first
// point (t null) flags nothing; then one point per distinct score, highest first, so the
// last point flags everyone.
function sweep(y, p) {
  const order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]);
  const P = y.reduce((s, v) => s + v, 0), N = y.length - P;
  const pts = [{t: null, tp: 0, fp: 0}];
  let tp = 0, fp = 0;
  for (let k = 0; k < order.length;) {
    const t = p[order[k]];
    while (k < order.length && p[order[k]] === t) {
      if (y[order[k]] === 1) tp++; else fp++;
      k++;
    }
    pts.push({t, tp, fp});
  }
  return {pts, P, N};
}

export function rocCurve(y, p) {
  const {pts, P, N} = sweep(y, p);
  return pts.map(({t, tp, fp}) => ({
    t,
    fpr: N === 0 ? null : fp / N,
    tpr: P === 0 ? null : tp / P,
  }));
}

export function prCurve(y, p) {
  const {pts, P} = sweep(y, p);
  return pts.map(({t, tp, fp}) => ({
    t,
    recall: P === 0 ? null : tp / P,
    precision: tp + fp === 0 ? null : tp / (tp + fp),
  }));
}

// Mann–Whitney: the share of (fail, pass) pairs where the fail scores higher, ties ½.
export function auc(y, p) {
  const order = p.map((v, i) => i).sort((a, b) => p[a] - p[b]);
  let pos = 0, neg = 0, wins = 0;
  for (let k = 0; k < order.length;) {
    const t = p[order[k]];
    let gp = 0, gn = 0;
    while (k < order.length && p[order[k]] === t) {
      if (y[order[k]] === 1) gp++; else gn++;
      k++;
    }
    wins += gp * neg + 0.5 * gp * gn; // pairs against passes scored lower, ties half
    pos += gp;
    neg += gn;
  }
  return pos === 0 || neg === 0 ? null : wins / (pos * neg);
}

// Linear interpolation between order statistics (sorted xs).
function quantile(sorted, q) {
  if (sorted.length === 0) return null;
  const h = (sorted.length - 1) * q, lo = Math.floor(h), hi = Math.ceil(h);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}

// Paired bootstrap of stat(B) − stat(A): each resample draws n row indices with
// replacement (n draws of the rng, in order) and scores both models on the same rows.
// Resamples holding one class only are skipped and counted. Percentile 2.5 / 97.5.
export function bootstrap(y, pA, pB, {B, seed, stat = auc}) {
  const rng = mulberry32(seed);
  const n = y.length;
  const diffs = [];
  let skipped = 0;
  const yb = new Array(n), ab = new Array(n), bb = new Array(n);
  for (let b = 0; b < B; b++) {
    let pos = 0;
    for (let i = 0; i < n; i++) {
      const j = Math.floor(rng() * n);
      yb[i] = y[j]; ab[i] = pA[j]; bb[i] = pB[j];
      pos += y[j];
    }
    if (pos === 0 || pos === n) { skipped++; continue; }
    diffs.push(stat(yb, bb) - stat(yb, ab));
  }
  const sorted = [...diffs].sort((a, b) => a - b);
  return {diffs, lo: quantile(sorted, 0.025), hi: quantile(sorted, 0.975), skipped};
}

// Equal-width bins on [0, 1]; a score of exactly 1 goes in the last bin.
export function reliabilityBins(y, p, bins = 10) {
  const out = Array.from({length: bins}, (_, k) => ({lo: k / bins, hi: (k + 1) / bins, n: 0, sp: 0, sy: 0}));
  p.forEach((v, i) => {
    const b = out[Math.min(bins - 1, Math.max(0, Math.floor(v * bins)))];
    b.n++; b.sp += v; b.sy += y[i];
  });
  return out.map(({lo, hi, n, sp, sy}) => ({
    lo, hi, n,
    meanP: n === 0 ? null : sp / n,
    observed: n === 0 ? null : sy / n,
  }));
}

export const brier = (y, p) => mean(p.map((v, i) => (v - y[i]) ** 2));

const P_MIN = 1e-12, P_MAX = 1 - 1e-12;
const logit = q => Math.log(q / (1 - q));

// σ(logit(p) / T), with p clipped to [1e-12, 1 − 1e-12]. σ here is the sigmoid.
export const scaleProbs = (p, T) => p.map(v => sigmoid(logit(clip(v, P_MIN, P_MAX)) / T));

function meanLogLoss(y, z, T) {
  let s = 0;
  for (let i = 0; i < y.length; i++) {
    const q = clip(sigmoid(z[i] / T), P_MIN, P_MAX);
    s -= y[i] ? Math.log(q) : Math.log(1 - q);
  }
  return s / y.length;
}

// The temperature that minimises mean log-loss on validation rows: golden-section
// search over [lo, hi] until the bracket is narrower than 1e-6.
export function fitTemperature(yVal, pVal, {lo = 0.25, hi = 4} = {}) {
  const z = pVal.map(v => logit(clip(v, P_MIN, P_MAX)));
  const r = (Math.sqrt(5) - 1) / 2;
  let a = lo, b = hi;
  let c = b - r * (b - a), d = a + r * (b - a);
  let fc = meanLogLoss(yVal, z, c), fd = meanLogLoss(yVal, z, d);
  while (b - a > 1e-6) {
    if (fc < fd) {
      b = d; d = c; fd = fc;
      c = b - r * (b - a); fc = meanLogLoss(yVal, z, c);
    } else {
      a = c; c = d; fc = fd;
      d = a + r * (b - a); fd = meanLogLoss(yVal, z, d);
    }
  }
  return (a + b) / 2;
}
