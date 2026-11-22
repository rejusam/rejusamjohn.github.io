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
import {sigmoid} from './classify.js';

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
export const TEST_SEED = DATA_SEED + 1;

const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

export function students({n, seed, failShare = 0.3, shift = 0}) {
  return draw(n, seed, failShare, shift, 0);
}

// link moves the input–outcome link (drift only). The quiz's fail/pass gap shrinks by the
// factor q = max(0, 1 − link) and the hours gap grows just enough to keep the total signal
// (the length of the vector of standardised gaps) the same; attendance keeps its gap. So a
// drifted world is no harder to predict, but the signal moves from the quiz to hours.
// link 0 is the plain rule above, draw for draw.
const gapOf = f => (STUDENT_RULES[f].pass - STUDENT_RULES[f].fail) / STUDENT_RULES[f].spread;
const GAP_SCALE = {
  hours: link => {
    const q = Math.max(0, 1 - link);
    return Math.sqrt(gapOf('hours') ** 2 + gapOf('quiz') ** 2 * (1 - q * q)) / gapOf('hours');
  },
  attendance: () => 1,
  quiz: link => Math.max(0, 1 - link),
};

function draw(n, seed, failShare, shift, link) {
  const rng = mulberry32(seed);
  const rows = [];
  for (let i = 0; i < n; i++) {
    const fail = rng() < failShare ? 1 : 0;
    const row = {};
    for (const f of FEATURES) {
      const g = STUDENT_RULES[f];
      const base = link === 0 || !fail ? (fail ? g.fail : g.pass)
        : g.pass - (g.pass - g.fail) * GAP_SCALE[f](link);
      const mu = base + shift * g.spread;
      row[f] = clip(mu + g.spread * randn(rng), g.min, g.max);
    }
    row.fail = fail;
    rows.push(row);
  }
  return rows;
}

// The rows and model every lesson shares: trained once at the default fail share on
// N_TRAIN rows (DATA_SEED), tested on N_TEST fresh rows (TEST_SEED).
export function pageData() {
  const train = students({n: N_TRAIN, seed: DATA_SEED});
  const test = students({n: N_TEST, seed: TEST_SEED});
  return {train, test, model: fitLogistic(train)};
}

export function splitRows(rows, testFraction, seed) {
  const {train, test} = trainTestSplit(rows.length, testFraction, mulberry32(seed));
  return {train: train.map(i => rows[i]), test: test.map(i => rows[i])};
}

// Standardise with the training rows' means and (population) spreads, then batch
// gradient descent on the mean log-loss; the last state is the model. Positive class: fails.
export function fitLogistic(rows, opts = {}) {
  const g = fitLogisticSteps(rows, {...opts, chunk: Infinity});
  let s = g.next();
  while (!s.done) s = g.next();
  return s.value;
}

// fitLogistic in pieces, for pages that spread the work over frames: the same standardising
// and the same gradient steps, chunk at a time (yielding after each chunk). The arithmetic,
// in this order, matches the general gradient-descent routine in classify.js step for step,
// but keeps only the current weights (no per-step history or loss), so it is much cheaper.
export function* fitLogisticSteps(rows, {features = FEATURES, eta = 0.5, steps = 500, chunk = 25} = {}) {
  const mu = features.map(f => mean(rows.map(r => r[f])));
  const sd = features.map((f, j) => {
    const s = Math.sqrt(mean(rows.map(r => (r[f] - mu[j]) ** 2)));
    return s === 0 ? 1 : s;
  });
  const X = rows.map(r => features.map((f, j) => (r[f] - mu[j]) / sd[j]));
  const y = rows.map(r => r.fail);
  const n = X.length, d = features.length;
  let w0 = 0;
  const w = new Array(d).fill(0), g = new Array(d);
  for (let t = 0; t < steps; t++) {
    let g0 = 0;
    g.fill(0);
    for (let i = 0; i < n; i++) {
      const x = X[i];
      let s = 0;
      for (let j = 0; j < d; j++) s = s + x[j] * w[j];
      const e = sigmoid(w0 + s) - y[i];
      g0 += e;
      for (let j = 0; j < d; j++) g[j] += e * x[j];
    }
    w0 -= eta * g0 / n;
    for (let j = 0; j < d; j++) w[j] = w[j] - eta * g[j] / n;
    if ((t + 1) % chunk === 0 || t + 1 === steps) yield;
  }
  return {w0, w: [...w], mu, sd, features: [...features]};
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

// Bootstrap resamples: each draws n row indices with replacement (n draws of the rng, in
// order). Resamples holding one class only are skipped and counted; score(yb, ...pb) is
// called on the rest, with every score list resampled on the same rows. The generator yields
// after every `chunk` resamples (not after the last), for pages that spread the work over frames.
function* resampledSteps(y, ps, {B, seed, chunk = 50}, score) {
  const rng = mulberry32(seed);
  const n = y.length;
  const out = [];
  let skipped = 0;
  const yb = new Array(n), pb = ps.map(() => new Array(n));
  for (let b = 0; b < B; b++) {
    if (b > 0 && b % chunk === 0) yield;
    let pos = 0;
    for (let i = 0; i < n; i++) {
      const j = Math.floor(rng() * n);
      yb[i] = y[j];
      for (let m = 0; m < ps.length; m++) pb[m][i] = ps[m][j];
      pos += y[j];
    }
    if (pos === 0 || pos === n) { skipped++; continue; }
    out.push(score(yb, ...pb));
  }
  const sorted = [...out].sort((a, b) => a - b);
  return {values: out, lo: quantile(sorted, 0.025), hi: quantile(sorted, 0.975), skipped};
}
const finish = (g) => { let s; while (!(s = g.next()).done); return s.value; };
const resampled = (y, ps, opts, score) => finish(resampledSteps(y, ps, opts, score));

// Paired bootstrap of stat(B) − stat(A): both models are scored on the same resampled rows.
// Percentile 2.5 / 97.5.
export function bootstrap(y, pA, pB, {B, seed, stat = auc}) {
  const r = resampled(y, [pA, pB], {B, seed}, (yb, ab, bb) => stat(yb, bb) - stat(yb, ab));
  return {diffs: r.values, lo: r.lo, hi: r.hi, skipped: r.skipped};
}

// Bootstrap interval for one model's stat (the kit's AUC interval): the same resamples, in
// the same draw order, as bootstrap. Percentile 2.5 / 97.5.
export function bootstrapCI(y, p, {B, seed, stat = auc}) {
  const r = resampled(y, [p], {B, seed}, (yb, pb) => stat(yb, pb));
  return {stats: r.values, lo: r.lo, hi: r.hi, skipped: r.skipped};
}

// bootstrapCI in pieces: the same resamples, yielding after every `chunk` of them.
export function* bootstrapCISteps(y, p, {B, seed, stat = auc, chunk = 50}) {
  const r = yield* resampledSteps(y, [p], {B, seed, chunk}, (yb, pb) => stat(yb, pb));
  return {stats: r.values, lo: r.lo, hi: r.hi, skipped: r.skipped};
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

// ---------------------------------------------------------------------------
// Part 2: leakage, explanation, fairness and drift.

const sum = xs => xs.reduce((s, x) => s + x, 0);
const labels = rows => rows.map(r => r.fail);

// Fisher–Yates on a copy.
function shuffled(xs, rng) {
  const out = [...xs];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

// Drift level d moves the inputs (shift d) and the input–outcome link (link d) together.
const drifted = (n, seed, d) => draw(n, seed, 0.3, d, d);
const relinked = (n, seed, d) => draw(n, seed, 0.3, 0, d); // the link moves, the inputs' centre does not

// ---- Leakage (L8.3) ----

export const LEAK_SEED = 4;
export const LEAK_SEED_COUNT = 12;   // seeds 1 … 12, for "every seed we tried" claims
export const LEAK_NOISE_COLS = 500;  // invented columns with no link to the outcome
export const LEAK_K = 10;            // how many of them are kept
export const LEAK_SELECT_N = 200;    // rows in the selection scenario (half train, half test)
export const LEAK_TERMS = 5;         // terms in the time scenario, in order, 200 rows each
export const LEAK_STABLE_TERMS = 3;  // the link holds for the first three terms …
export const LEAK_TERM_DRIFT = 0.5;  // … then moves by this much per term
// "resit booked" is recorded after the result: booked for most who failed, few who passed.
export const LEAK_RESIT = {fail: 0.85, pass: 0.05};
// Each scenario's rows come from its own seed: the run's seed plus these offsets (the time
// scenario's terms use termFirst, termFirst + 1, …).
export const LEAK_OFFSETS = {select: 100, answerTrain: 200, answerTest: 201, termFirst: 300, split: 400};

const pearson = (a, b) => {
  const ma = mean(a), mb = mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) {
    const da = a[i] - ma, db = b[i] - mb;
    sab += da * db; saa += da * da; sbb += db * db;
  }
  return saa === 0 || sbb === 0 ? 0 : sab / Math.sqrt(saa * sbb);
};

// The k column names most correlated (in absolute value) with fail on the given rows.
function topColumns(rows, cols, k) {
  const y = labels(rows);
  return cols
    .map((c, i) => ({c, i, r: Math.abs(pearson(rows.map(row => row[c]), y))}))
    .sort((a, b) => b.r - a.r || a.i - b.i)
    .slice(0, k).map(o => o.c);
}

const scored = (trainRows, testRows, features) => {
  const m = fitLogistic(trainRows, {features});
  return {y: labels(testRows), p: predict(m, testRows)};
};

// The time scenario's terms, in order (LEAK_TERMS arrays of n rows). The input–outcome
// link holds for LEAK_STABLE_TERMS terms, then moves by `drift` per term (relinked: the
// inputs' centre stays put). drift 0 gives the same students with no change (for checks).
export function leakTerms({seed, drift = LEAK_TERM_DRIFT, n = (N_TRAIN + N_TEST) / LEAK_TERMS}) {
  return Array.from({length: LEAK_TERMS}, (_, t) =>
    relinked(n, seed + LEAK_OFFSETS.termFirst + t, drift * Math.max(0, t - LEAK_STABLE_TERMS + 1)));
}

// Test labels and scores for each mistake and its fix, one piece at a time, so a page can
// spread the work over several frames. Each yield hands back the runs so far; the select
// scenario's honest side comes first (it needs only the first two pieces). Each scenario has
// its own rows. Fitting draws no random numbers, so the order of the fits changes nothing.
export function* leakageSteps({seed}) {
  const rng = mulberry32(seed);
  const runs = {select: {}, answer: {}, time: {}};
  // select: the students' outcomes plus LEAK_NOISE_COLS pure-noise columns; the model sees
  // only the LEAK_K chosen noise columns. Choosing them on every row lets the test rows in.
  const sel = students({n: LEAK_SELECT_N, seed: seed + LEAK_OFFSETS.select});
  const cols = Array.from({length: LEAK_NOISE_COLS}, (_, j) => `noise${j + 1}`);
  sel.forEach(r => { for (const c of cols) r[c] = randn(rng); });
  const selTrain = sel.slice(0, LEAK_SELECT_N / 2), selTest = sel.slice(LEAK_SELECT_N / 2);
  yield runs;
  runs.select.honest = scored(selTrain, selTest, topColumns(selTrain, cols, LEAK_K));
  yield runs;
  runs.select.leaky = scored(selTrain, selTest, topColumns(sel, cols, LEAK_K));
  yield runs;
  // answer: a column written after the result, included vs dropped.
  const withResit = rows => rows.map(r => ({
    ...r, resit: rng() < (r.fail ? LEAK_RESIT.fail : LEAK_RESIT.pass) ? 1 : 0,
  }));
  const aTrain = withResit(students({n: N_TRAIN, seed: seed + LEAK_OFFSETS.answerTrain}));
  const aTest = withResit(students({n: N_TEST, seed: seed + LEAK_OFFSETS.answerTest}));
  runs.answer.leaky = scored(aTrain, aTest, [...FEATURES, 'resit']);
  yield runs;
  runs.answer.honest = scored(aTrain, aTest, FEATURES);
  yield runs;
  // time: rows in term order; the input–outcome link holds for LEAK_STABLE_TERMS terms,
  // then drifts (relinked). A random split mixes the later terms into training; the honest
  // split trains on the first three terms and tests on the last two.
  const all = leakTerms({seed}).flat();
  const nTest = N_TEST; // the last two terms
  const rand = splitRows(all, nTest / all.length, seed + LEAK_OFFSETS.split);
  runs.time.leaky = scored(rand.train, rand.test, FEATURES);
  yield runs;
  runs.time.honest = scored(all.slice(0, all.length - nTest), all.slice(all.length - nTest), FEATURES);
  return runs;
}

// The same runs, all at once.
export function leakageRuns({seed}) {
  const it = leakageSteps({seed});
  let r = it.next();
  while (!r.done) r = it.next();
  return r.value;
}

// Test AUC for each mistake (leaky) and its fix (honest).
export function leakageScenarios({seed}) {
  const runs = leakageRuns({seed});
  const out = {};
  for (const k of Object.keys(runs)) {
    out[k] = {leaky: auc(runs[k].leaky.y, runs[k].leaky.p), honest: auc(runs[k].honest.y, runs[k].honest.p)};
  }
  return out;
}

// ---- Explaining a model (L8.4) ----

export const PERM_REPEATS = 10;
export const PERM_SEED = 5;

const sdPop = xs => { const m = mean(xs); return Math.sqrt(mean(xs.map(x => (x - m) ** 2))); };

// The score drop when one column is shuffled (the others kept), repeats times per column.
// One rng runs through the columns in the model's order, repeats per column. Returned in
// the model's feature order; mean and (population) sd of the drops.
export function permutationImportance(model, rows, {repeats, seed, metric = auc}) {
  const rng = mulberry32(seed);
  const features = model.features || FEATURES;
  const y = labels(rows);
  const base = metric(y, predict(model, rows));
  return features.map(f => {
    const drops = [];
    for (let r = 0; r < repeats; r++) {
      const col = shuffled(rows.map(row => row[f]), rng);
      const mixed = rows.map((row, i) => ({...row, [f]: col[i]}));
      drops.push(base - metric(y, predict(model, mixed)));
    }
    return {feature: f, mean: mean(drops), sd: sdPop(drops), drops};
  });
}

// Mean prediction over the rows with one feature set to each grid value.
export function partialDependence(model, rows, feature, grid) {
  return grid.map(g => mean(predict(model, rows.map(r => ({...r, [feature]: g})))));
}

// Exact Shapley values of f at x. A subset S's value is the mean over background rows z of
// f(x on the features in S, z elsewhere). φᵢ = Σ over S without i of
// |S|!(n − |S| − 1)!/n! · [v(S ∪ {i}) − v(S)]. The table lists every subset, smallest first.
export function shapleyExact(f, x, background, features) {
  const n = features.length;
  const fact = k => (k <= 1 ? 1 : k * fact(k - 1));
  const masks = Array.from({length: 1 << n}, (_, m) => m);
  const size = m => features.reduce((s, _, j) => s + ((m >> j) & 1), 0);
  masks.sort((a, b) => size(a) - size(b) || a - b);
  const value = new Map();
  for (const m of masks) {
    value.set(m, mean(background.map(z => {
      const row = {...z};
      features.forEach((ft, j) => { if ((m >> j) & 1) row[ft] = x[ft]; });
      return f(row);
    })));
  }
  const phi = {};
  features.forEach((ft, i) => {
    let s = 0;
    for (const m of masks) {
      if ((m >> i) & 1) continue;
      const k = size(m);
      s += fact(k) * fact(n - k - 1) / fact(n) * (value.get(m | (1 << i)) - value.get(m));
    }
    phi[ft] = s;
  });
  const table = masks.map(m => ({subset: features.filter((_, j) => (m >> j) & 1), value: value.get(m)}));
  return {base: value.get(0), phi, table};
}

// ---- Fairness (L8.5) ----

export const FAIR_BASE_A = 0.2;
export const FAIR_BASE_B = 0.4;
export const FAIR_N = 4000; // rows per group
export const FAIR_SEED = 11;
export const FAIR_THRESHOLD = 0.5;
export const FAIR_SPREAD = 1.5; // spread of the scores on the logit scale

// Counts and rates when a row is flagged at p >= threshold. Rates with an empty
// denominator are null.
export function groupRates(y, p, threshold) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < y.length; i++) {
    if (p[i] >= threshold) y[i] === 1 ? tp++ : fp++;
    else y[i] === 1 ? fn++ : tn++;
  }
  const n = y.length;
  const div = (a, b) => (b === 0 ? null : a / b);
  return {n, baseRate: div(tp + fn, n), tp, fp, tn, fn,
    fpr: div(fp, fp + tn), fnr: div(fn, fn + tp), ppv: div(tp, tp + fp)};
}

// FPR = p/(1 − p) · (1 − PPV)/PPV · (1 − FNR), p the base rate.
export const baseRateFPR = ({baseRate, ppv, fnr}) =>
  baseRate / (1 - baseRate) * (1 - ppv) / ppv * (1 - fnr);

// Mean of σ(a + s·z) over z ~ N(0, 1): trapezium rule on [−8, 8], 1601 points.
function meanLogitNormal(a, s) {
  let tot = 0, wsum = 0;
  for (let k = 0; k <= 1600; k++) {
    const z = -8 + k / 100, w = (k === 0 || k === 1600 ? 0.5 : 1) * Math.exp(-z * z / 2);
    tot += w * sigmoid(a + s * z); wsum += w;
  }
  return tot / wsum;
}

// The offset a whose mean score equals the base rate (bisection; the mean rises with a).
function offsetFor(base, s) {
  let lo = -20, hi = 20;
  for (let it = 0; it < 80; it++) {
    const mid = (lo + hi) / 2;
    if (meanLogitNormal(mid, s) < base) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

// Two invented groups whose scores are calibrated by construction: each row's score is
// p = σ(a + FAIR_SPREAD·z), z ~ N(0, 1), and its outcome is 1 with probability p, with a
// set so the mean score is the group's base rate. Group A uses mulberry32(seed), group B
// mulberry32(seed + 1), and the draws do not depend on the base rate, so moving one
// group's slider leaves the other group unchanged.
export function makeGroups({baseA, baseB, n, seed}) {
  const one = (base, s) => {
    const rng = mulberry32(s), a = offsetFor(base, FAIR_SPREAD);
    const y = [], p = [];
    for (let i = 0; i < n; i++) {
      const z = randn(rng), u = rng();
      const q = sigmoid(a + FAIR_SPREAD * z);
      p.push(q); y.push(u < q ? 1 : 0);
    }
    return {y, p};
  };
  return {A: one(baseA, seed), B: one(baseB, seed + 1)};
}

// The lowest threshold (one of the scores) whose false positive rate is at most target:
// the most fails caught without passing that rate. Infinity (flag nobody) when even the
// top score is too many; null when there are no passes.
export function thresholdForFPR(y, p, target) {
  const roc = rocCurve(y, p);
  if (roc[0].fpr === null) return null;
  let best = Infinity;
  for (const pt of roc) if (pt.t !== null && pt.fpr <= target) best = pt.t;
  return best;
}

// ---- Drift (L8.6) ----

export const PSI_ALARM = 0.2; // a common rule of thumb, not a law
export const DRIFT_WEEKS = 12; // week 0 is the training week; weeks 1–11 come after
export const DRIFT_DEFAULT_SPEED = 0.08;
export const DRIFT_N = 1000; // students per week
export const DRIFT_SEED = 40;
export const RETRAIN_WINDOW = 2;
export const DRIFT_THRESHOLD = 0.5; // a student is predicted to fail at p >= 0.5

// Population stability index of actual against expected. Cut points are the expected
// sample's quantiles at 1/bins, 2/bins, …; a value on a cut point goes in the lower bin.
// Shares of an empty bin are floored at 1e-4. PSI = Σ (a − e) ln(a / e).
export function psi(expected, actual, bins = 10) {
  const sorted = [...expected].sort((a, b) => a - b);
  const cuts = Array.from({length: bins - 1}, (_, k) => quantile(sorted, (k + 1) / bins));
  const shares = xs => {
    const c = new Array(bins).fill(0);
    for (const x of xs) {
      let b = 0;
      while (b < cuts.length && x > cuts[b]) b++;
      c[b]++;
    }
    return c.map(v => Math.max(v / xs.length, 1e-4));
  };
  const e = shares(expected), a = shares(actual);
  return sum(e.map((ev, k) => (a[k] - ev) * Math.log(a[k] / ev)));
}

// Week w (0 … weeks − 1) holds n students drawn with mulberry32(seed + w) at drift level
// speed·w: the inputs shift by speed·w spreads and the link moves (the quiz tells fails
// apart less, hours more). Fail flags never depend on speed.
export function weeklyBatches({weeks, speed, seed, n}) {
  return Array.from({length: weeks}, (_, w) => drifted(n, seed + w, speed * w));
}

// The same weeks with only the input–outcome link moving (no shift of the inputs): passing
// students are drawn exactly as with no drift, and failing students' quiz and hours move.
export function linkOnlyBatches({weeks, speed, seed, n}) {
  return Array.from({length: weeks}, (_, w) => relinked(n, seed + w, speed * w));
}

// Fit on weeks k − window … k − 1 (from week 0 at the earliest).
export function retrain(batches, k, {window}) {
  return fitLogistic(batches.slice(Math.max(0, k - window), k).flat());
}

// One row per week after the training week: accuracy at DRIFT_THRESHOLD, and each input's
// PSI against the rows the model in use was trained on. The first model is trained on week
// 0; with retrainAt k, weeks k onwards use retrain(batches, k, {window}). perturb (tests
// only) scales the model weights. driftSteps does the work in pieces (each fit chunk by
// chunk, then one week at a time), yielding the rows so far, and returns them all.
export function* driftSteps(batches, {retrainAt = null, window = RETRAIN_WINDOW, perturb = 1} = {}) {
  const scale = m => ({...m, w0: m.w0 * perturb, w: m.w.map(v => v * perturb)});
  const out = [];
  const first = {model: scale(yield* fitPieces(batches[0], out)), rows: batches[0]};
  let later = null;
  if (retrainAt !== null) {
    const rows = batches.slice(Math.max(0, retrainAt - window), retrainAt).flat();
    later = {model: scale(yield* fitPieces(rows, out)), rows};
  }
  for (let w = 1; w < batches.length; w++) {
    const use = later && w >= retrainAt ? later : first;
    const rows = batches[w], y = labels(rows);
    const p = predict(use.model, rows);
    const accuracy = mean(p.map((v, i) => ((v >= DRIFT_THRESHOLD ? 1 : 0) === y[i] ? 1 : 0)));
    const ps = {};
    for (const f of FEATURES) ps[f] = psi(use.rows.map(r => r[f]), rows.map(r => r[f]));
    out.push({week: w, accuracy, psi: ps, psiMax: Math.max(...FEATURES.map(f => ps[f]))});
    yield out;
  }
  return out;
}
// fitLogisticSteps, yielding the (still empty) rows after each chunk.
function* fitPieces(rows, out) {
  const g = fitLogisticSteps(rows);
  for (let s = g.next(); ; s = g.next()) {
    if (s.done) return s.value;
    yield out;
  }
}
export function driftTimeline(batches, options = {}) {
  const g = driftSteps(batches, options);
  for (;;) {
    const s = g.next();
    if (s.done) return s.value;
  }
}

// The first week whose largest input PSI reaches PSI_ALARM, at the page defaults.
export const ALARM_WEEK = 5;
