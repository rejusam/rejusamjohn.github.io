// Lesson L8.1, "Choosing a metric": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l8-evaluation.test.mjs); the DOM is
// only touched inside createStage. Every score, curve and resample comes from practice.js
// (pageData, students, predict, rocCurve, prCurve, auc, groupRates, bootstrap's resample
// order), every number in the page's text from pageValues and bootValues. Text goes in with
// textContent only.

import {
  N_TEST, BOOT_B, BOOT_SEED, DATA_SEED, TEST_SEED, N_TRAIN,
  pageData, students, fitLogistic, predict, rocCurve, prCurve, auc, groupRates,
} from '../assets/practice.js';
import { mulberry32 } from '../assets/maths.js';
import { confusionGrid, curvePlot, toXY } from '../assets/practice-view.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { scheduleRun } from '../assets/grid-view.js';
import { el, linearScale, axes } from '../assets/plot.js';

// The class-balance slider (steps 1 and 5): the share of the test set who fail, left to right.
export const SHARES = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02];
export const SHARE_START = 0; // index into SHARES: 50%
// Steps 1 and 5 use their own test set of BALANCE_N students: the first k of a pool of fails
// (seed BALANCE_SEED) and the first BALANCE_N − k of a pool of passes (seed BALANCE_SEED + 1),
// so each share holds exactly k = share × BALANCE_N fails and the model never changes.
export const BALANCE_N = 2000;
export const BALANCE_SEED = 30;
// The threshold slider (steps 2, 3 and 5): a student is flagged when p >= t.
export const T_MIN = 0.05;
export const T_MAX = 0.95;
export const T_STEP = 0.05;
export const T_START = 0.5;
// The chance each training student fails (students()' default, used by pageData).
export const TRAIN_FAIL_CHANCE = 0.3;
// Step 3's "slide t down" example.
export const T_LOW = 0.3;
// Step 6: model A uses fewer inputs than model B (all three).
export const A_FEATURES = ['quiz'];
// Step 6's histogram: bins of HIST_W on [HIST_LO, HIST_HI].
export const HIST_LO = -0.06;
export const HIST_HI = 0.08;
export const HIST_W = 0.005;
// Run replays the resamples PER_TICK at a time, every TICK_MS: 1,000 in about 2 seconds.
export const PER_TICK = 20;
export const TICK_MS = 40;

const snapT = (v) => Number((Math.round(v / T_STEP) * T_STEP).toFixed(2));
export const tidyT = (v) => Math.min(T_MAX, Math.max(T_MIN, snapT(v)));

// ---- pure helpers ---------------------------------------------------------------------

let cache = null;
// The shared rows and both models, worked out once. tweak (tests only) changes both fitted
// models before they score anything, to check that quoted numbers survive tiny float changes.
export function lessonData(tweak = null) {
  if (cache && !tweak) return cache;
  const pieces = lessonPieces(tweak);
  pieces.steps.forEach((f) => f());
  return pieces.result();
}

// lessonData's work in three pieces, so the page can run one per frame and no task is long:
// the shared rows and model B, then model A, then the balance pools. result() is lessonData.
export function lessonPieces(tweak = null) {
  const out = {};
  const steps = [
    () => {
      const fitted = pageData();
      out.train = fitted.train;
      out.test = fitted.test;
      out.model = tweak ? tweak(fitted.model) : fitted.model;
      out.y = out.test.map((r) => r.fail);
      out.pB = predict(out.model, out.test);
    },
    () => {
      const modelA0 = fitLogistic(out.train, { features: A_FEATURES });
      out.modelA = tweak ? tweak(modelA0) : modelA0;
      out.pA = predict(out.modelA, out.test);
    },
    () => {
      const fails = students({ n: BALANCE_N / 2, seed: BALANCE_SEED, failShare: 1 });
      const passes = students({ n: BALANCE_N, seed: BALANCE_SEED + 1, failShare: 0 });
      out.poolFails = predict(out.model, fails);
      out.poolPasses = predict(out.model, passes);
    },
  ];
  const result = () => {
    if (cache && !tweak) return cache;
    const { train, test, model, modelA, y, pA, pB, poolFails, poolPasses } = out;
    const data = { train, test, model, modelA, y, pA, pB, poolFails, poolPasses };
    if (!tweak) cache = data;
    return data;
  };
  return { steps, result };
}

// The balance test set at one share: labels and model B's scores, fails first.
export function balanceSet(share, data = lessonData()) {
  const k = Math.round(share * BALANCE_N);
  const y = new Array(BALANCE_N).fill(0).fill(1, 0, k);
  const p = [...data.poolFails.slice(0, k), ...data.poolPasses.slice(0, BALANCE_N - k)];
  return { k, y, p };
}

// Counts and rates at threshold t (flag when p >= t), with null for an empty denominator.
export function ratesAt(y, p, t) {
  const r = groupRates(y, p, t);
  const div = (a, b) => (b === 0 ? null : a / b);
  return {
    ...r,
    flagged: r.tp + r.fp,
    fails: r.tp + r.fn,
    tpr: div(r.tp, r.tp + r.fn),
    precision: r.ppv,
    accuracy: (r.tp + r.tn) / r.n,
  };
}

// The model that always says "passes" flags nobody.
export function alwaysPasses(share) {
  const k = Math.round(share * BALANCE_N);
  return { tp: 0, fn: k, fp: 0, tn: BALANCE_N - k, accuracy: (BALANCE_N - k) / BALANCE_N, recall: 0, precision: null };
}

// AUC as a count: pairs, and wins with ties counted as half.
export function pairCounts(y, p) {
  const P = y.reduce((s, v) => s + v, 0);
  const N = y.length - P;
  const a = auc(y, p);
  return { P, N, pairs: P * N, wins: a * P * N, auc: a };
}

// Linear interpolation between order statistics (as practice.js does for bootstrap).
export function quantile(sorted, q) {
  if (sorted.length === 0) return null;
  const h = (sorted.length - 1) * q, lo = Math.floor(h), hi = Math.ceil(h);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}

// Step 6: the paired bootstrap of AUC_B − AUC_A, a few resamples at a time, drawing the
// rng in exactly the order practice.js bootstrap does, so the results are identical.
export function makeBootBuilder(data = lessonData(), { B = BOOT_B, seed = BOOT_SEED } = {}) {
  const { y, pA, pB } = data;
  const n = y.length;
  const rng = mulberry32(seed);
  const yb = new Array(n), ab = new Array(n), bb = new Array(n);
  const diffs = [];
  let b = 0;
  let skipped = 0;
  return {
    total: B,
    count: () => b,
    done: () => b >= B,
    diffs,
    skipped: () => skipped,
    step(m = 1) {
      for (let j = 0; j < m && b < B; j++, b++) {
        let pos = 0;
        for (let i = 0; i < n; i++) {
          const r = Math.floor(rng() * n);
          yb[i] = y[r]; ab[i] = pA[r]; bb[i] = pB[r];
          pos += y[r];
        }
        if (pos === 0 || pos === n) { skipped++; continue; }
        diffs.push(auc(yb, bb) - auc(yb, ab));
      }
    },
    result() {
      const sorted = [...diffs].sort((u, v) => u - v);
      return { diffs, lo: quantile(sorted, 0.025), hi: quantile(sorted, 0.975), skipped };
    },
  };
}

// Counts per histogram bin for the first k diffs.
export function histogram(diffs, k = diffs.length) {
  const bins = Math.round((HIST_HI - HIST_LO) / HIST_W);
  const c = new Array(bins).fill(0);
  for (let i = 0; i < k; i++) {
    const j = Math.min(bins - 1, Math.max(0, Math.floor((diffs[i] - HIST_LO) / HIST_W)));
    c[j]++;
  }
  return c;
}

// Step 6's replay: how many resamples the picture shows.
export function makeReplay(total = BOOT_B) {
  const s = {
    k: total,
    reset() { s.k = 0; },
    finish() { s.k = total; },
    advance(m) { s.k = Math.min(total, s.k + m); },
  };
  return s;
}

// ---- formatting -------------------------------------------------------------------------

const MINUS = '−';
const sign = (t) => (t.startsWith('-') ? MINUS + t.slice(1) : t);
export const f2 = (v) => sign(v.toFixed(2)).replace(/^−0\.00$/, '0.00');
export const f3 = (v) => sign(v.toFixed(3)).replace(/^−0\.000$/, '0.000');
export const pct = (v) => `${(100 * v).toFixed(1)}%`;
export const share = (v) => `${Number((100 * v).toFixed(1))}%`;
export const big = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
// An undefined rate prints as a dash; the caller says why.
export const rate = (v) => (v === null ? '—' : f2(v));

// ---- values written into the page ---------------------------------------------------

export function pageValues(d = lessonData()) {
  const last = SHARES.length - 1;
  const lo = SHARES[0], hi = SHARES[last];
  const bal2 = balanceSet(hi, d);
  const model2 = ratesAt(bal2.y, bal2.p, T_START);
  // The highest share at which always "passes" has the higher accuracy than the model.
  const cross = SHARES.find((s) => {
    const b = balanceSet(s, d);
    return alwaysPasses(s).accuracy > ratesAt(b.y, b.p, T_START).accuracy;
  });
  const r50 = ratesAt(d.y, d.pB, T_START);
  const rLow = ratesAt(d.y, d.pB, T_LOW);
  const pc = pairCounts(d.y, d.pB);
  const balLo = balanceSet(lo, d), balHi = bal2;
  const rbLo = ratesAt(balLo.y, balLo.p, T_START), rbHi = ratesAt(balHi.y, balHi.p, T_START);
  const aucA = auc(d.y, d.pA);
  return {
    'bal-n': big(BALANCE_N),
    'bal-seed': String(BALANCE_SEED),
    'bal-seed-2': String(BALANCE_SEED + 1),
    'share-start': share(lo),
    'share-end': share(hi),
    'acc-50': pct(alwaysPasses(lo).accuracy),
    'acc-2': pct(alwaysPasses(hi).accuracy),
    'k-2': big(bal2.k),
    'passes-2': big(BALANCE_N - bal2.k),
    'model-acc-2': pct(model2.accuracy),
    'model-caught-2': String(model2.tp),
    'cross-share': share(cross),
    'n-train': String(N_TRAIN),
    'train-chance': String(TRAIN_FAIL_CHANCE),
    'train-fail': pct(d.train.reduce((u, r) => u + r.fail, 0) / d.train.length),
    'n-test': String(N_TEST),
    'data-seed': String(DATA_SEED),
    'test-seed': String(TEST_SEED),
    'fails-test': String(pc.P),
    'passes-test': String(pc.N),
    't-start': String(T_START),
    't-low': String(T_LOW),
    't-min': String(T_MIN),
    't-max': String(T_MAX),
    'tp-50': String(r50.tp),
    'fn-50': String(r50.fn),
    'fp-50': String(r50.fp),
    'flag-50': String(r50.flagged),
    'rec-50': f2(r50.tpr),
    'prec-50': f2(r50.precision),
    'fpr-50': f2(r50.fpr),
    'tn-50': String(r50.tn),
    'rec-low': f2(rLow.tpr),
    'fpr-low': f2(rLow.fpr),
    'pairs': big(pc.pairs),
    'wins': big(Math.round(pc.wins)),
    'auc-b': f3(pc.auc),
    'auc-a': f3(aucA),
    'auc-diff': f3(pc.auc - aucA),
    'auc-bal-50': f3(auc(balLo.y, balLo.p)),
    'auc-bal-2': f3(auc(balHi.y, balHi.p)),
    'prec-bal-50': f2(rbLo.precision),
    'prec-bal-2': f2(rbHi.precision),
    'tpr-bal-50': f2(rbLo.tpr),
    'tpr-bal-2': f2(rbHi.tpr),
    'fpr-bal-50': f2(rbLo.fpr),
    'fpr-bal-2': f2(rbHi.fpr),
    'boot-b': big(BOOT_B),
    'boot-seed': String(BOOT_SEED),
  };
}

// Step 6's read-outs, from the finished bootstrap.
export function bootValues(res) {
  const ahead = res.diffs.filter((v) => v > 0).length / res.diffs.length;
  return {
    'boot-lo': f3(res.lo),
    'boot-hi': f3(res.hi),
    'boot-ahead': `${Math.round(100 * ahead)}%`,
    'boot-skipped': String(res.skipped),
  };
}

// ---- the stage ------------------------------------------------------------------------

const STRONG = '#f1f5f9';
const MUTED = '#94a3b8';
const CYAN = '#22d3ee';
const VIOLET = '#a78bfa';
const BG = '#0f172a';
const LINE = '#334155';
const HALO = { stroke: BG, 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
const W = 440;
const H = 330;

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  let data = null; // the shared rows and models, once the startup pieces have run
  let step = 0;
  let shareIdx = SHARE_START;
  let t = T_START;
  let builder = null;
  let loop = null;
  let boot = null; // the finished bootstrap
  const replay = makeReplay(BOOT_B);
  let runner = null;
  let timer = null;

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };

  // Startup, one piece per frame so no task is long: the rows and model B, model A, the
  // balance pools, then the page's text. The text spans already hold the same numbers, and
  // step 1's picture needs none of this, so it draws at once.
  const pieces = lessonPieces();
  const warm = [
    ...pieces.steps,
    () => {
      data = pieces.result();
      fill(pageValues(data));
      if (step === 5) buildBoot();
      draw();
    },
  ];
  let warmed = 0;
  const warmLoop = createTrainLoop({
    step: (n) => { for (let k = 0; k < n && warmed < warm.length; k++) warm[warmed++](); },
    render: () => {},
    done: () => warmed === warm.length,
  });

  svg.setAttribute('role', 'img');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const button = (text, cls) => mk('button', { type: 'button', textContent: text, className: cls || '' });

  const shareLabel = mk('label');
  const shareInput = mk('input', { type: 'range', min: 0, max: SHARES.length - 1, step: 1, value: SHARE_START });
  const shareOut = mk('output');
  shareOut.setAttribute('aria-hidden', 'true');
  shareLabel.append('fails', mk('span', { className: 'vh', textContent: ' in the test set' }), ' ', shareInput, ' ', shareOut);

  const tLabel = mk('label');
  const tInput = mk('input', { type: 'range', min: T_MIN, max: T_MAX, step: T_STEP, value: T_START });
  const tOut = mk('output');
  tOut.setAttribute('aria-hidden', 'true');
  tLabel.append('t', mk('span', { className: 'vh', textContent: ', the threshold' }), ' ', tInput, ' ', tOut);

  const runBar = mk('div', { className: 'trace-buttons' });
  const runBtn = button('Run', 'trace-run');
  const resetBtn = button('Reset');
  runBar.append(runBtn, resetBtn);
  const status = mk('span', { className: 'trace-status', id: 'evaluation-status' });
  const why = mk('span', { className: 'vh', id: 'evaluation-why', textContent: 'Run waits until the resamples are worked out.' });
  runBtn.setAttribute('aria-describedby', 'evaluation-why');
  controls.append(shareLabel, tLabel, runBar, status, why);

  function sync() {
    shareLabel.style.display = step === 0 || step === 4 ? '' : 'none';
    tLabel.style.display = step === 1 || step === 2 || step === 4 ? '' : 'none';
    const bootStep = step === 5;
    runBar.style.display = bootStep ? '' : 'none';
    status.style.display = bootStep ? '' : 'none';
    shareOut.textContent = share(SHARES[shareIdx]);
    shareInput.setAttribute('aria-valuetext', `${share(SHARES[shareIdx])} of students fail`);
    tOut.textContent = t.toFixed(2);
    tInput.setAttribute('aria-valuetext', `t = ${t.toFixed(2)}`);
    runBtn.disabled = !boot;
    resetBtn.disabled = !boot;
    why.textContent = boot ? '' : 'Run waits until the resamples are worked out.';
    runBtn.textContent = runner ? 'Pause' : 'Run';
    if (bootStep) {
      if (!boot) status.textContent = `working out ${builder ? builder.count() : 0} of ${BOOT_B} resamples…`;
      else if (runner) status.textContent = 'running…';
      else if (replay.k === 0) status.textContent = 'at the start: press Run';
      else if (replay.k >= BOOT_B) status.textContent = `all ${big(BOOT_B)} resamples`;
      else status.textContent = `resample ${replay.k} of ${BOOT_B}`;
    }
  }

  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 13, weight = 400 } = {}) =>
    el('text', { class: 'stage-text', x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, svg);

  const rocPts = (y, p) => toXY(rocCurve(y, p), 'fpr', 'tpr');
  const prPts = (y, p) => toXY(prCurve(y, p), 'recall', 'precision');

  // Step 1: the always-"passes" model on the balance test set.
  function drawAlways() {
    const s = SHARES[shareIdx];
    const a = alwaysPasses(s);
    label(0, 18, `test set: ${big(BALANCE_N)} students, ${share(s)} fail`, { fill: STRONG, weight: 700 });
    label(0, 40, 'model: always says "passes"');
    const g = el('g', {}, svg);
    confusionGrid(g, { x: 0, y: 58, cell: 82 }).update(a);
    const x = 262;
    label(x, 100, 'accuracy', { size: 12 });
    label(x, 128, pct(a.accuracy), { fill: STRONG, size: 24, weight: 700 });
    label(x, 172, 'fails caught', { size: 12 });
    label(x, 196, `0 of ${big(a.fn)}`, { fill: STRONG, size: 18, weight: 700 });
    label(x, 236, 'recall 0', { fill: STRONG });
    label(x, 258, 'precision —', { fill: STRONG });
    label(x, 278, '(nobody flagged)', { size: 12 });
    return `Always "passes" on ${big(BALANCE_N)} students, ${share(s)} of whom fail: caught 0, missed ${big(a.fn)}, false alarms 0, cleared ${big(a.tn)}. Accuracy ${pct(a.accuracy)}, recall 0, precision undefined because nobody is flagged.`;
  }

  // Step 2: the trained model at threshold t on the 400 test students.
  function drawThreshold() {
    const r = ratesAt(data.y, data.pB, t);
    label(0, 18, `trained model, ${N_TEST} test students, t = ${t.toFixed(2)}`, { fill: STRONG, weight: 700 });
    label(0, 40, `flagged when the probability of failing is at least ${t.toFixed(2)}`, { size: 12 });
    const g = el('g', {}, svg);
    confusionGrid(g, { x: 0, y: 58, cell: 82 }).update(r);
    const x = 262;
    label(x, 100, 'recall', { size: 12 });
    label(x, 124, rate(r.tpr), { fill: STRONG, size: 22, weight: 700 });
    label(x, 160, 'precision', { size: 12 });
    label(x, 184, rate(r.precision), { fill: STRONG, size: 22, weight: 700 });
    if (r.precision === null) label(x, 204, '(nobody flagged)', { size: 12 });
    label(x, 236, `flagged ${r.flagged}`, { fill: STRONG });
    label(x, 258, `accuracy ${pct(r.accuracy)}`, { fill: STRONG });
    const prec = r.precision === null ? 'precision undefined because nobody is flagged' : `precision ${rate(r.precision)}`;
    return `Trained model at t = ${t.toFixed(2)}: caught ${r.tp}, missed ${r.fn}, false alarms ${r.fp}, cleared ${r.tn}. Recall ${rate(r.tpr)}, ${prec}.`;
  }

  // Step 3 and 4: the ROC curve, with the threshold dot (3) or the shaded area (4).
  function drawRoc(area) {
    const pts = rocPts(data.y, data.pB);
    const box = { x: 70, y: 48, w: 220, h: 220 };
    const xs = linearScale([0, 1], [box.x, box.x + box.w]);
    const ys = linearScale([0, 1], [box.y + box.h, box.y]);
    if (area) {
      const d = `M${xs(0)},${ys(0)}` + pts.map(([u, v]) => `L${xs(u).toFixed(2)},${ys(v).toFixed(2)}`).join('') + `L${xs(1)},${ys(0)}Z`;
      el('path', { d, fill: CYAN, 'fill-opacity': 0.18, stroke: 'none' }, svg);
    }
    const g = el('g', {}, svg);
    const r = ratesAt(data.y, data.pB, t);
    curvePlot(g, box, { xLabel: 'FPR', yLabel: 'TPR', diagonal: true }).update({
      series: [{ points: pts }],
      dot: area ? null : { x: r.fpr, y: r.tpr },
    });
    const a = auc(data.y, data.pB);
    const x = 316;
    if (area) {
      label(0, 18, `ROC curve, ${N_TEST} test students`, { fill: STRONG, weight: 700 });
      label(x, 110, 'AUC', { size: 12 });
      label(x, 136, f3(a), { fill: STRONG, size: 22, weight: 700 });
      label(x, 172, 'shaded: the area', { size: 12 });
      label(x, 190, 'under the curve', { size: 12 });
      label(x, 226, 'dotted: random', { size: 12 });
      label(x, 244, 'scores (0.5)', { size: 12 });
      return `ROC curve of the trained model with the area under it shaded: AUC ${f3(a)}. The dotted diagonal is what random scores give, AUC 0.5.`;
    }
    label(0, 18, `ROC curve, ${N_TEST} test students`, { fill: STRONG, weight: 700 });
    label(x, 100, `t = ${t.toFixed(2)}`, { fill: STRONG, size: 16, weight: 700 });
    label(x, 134, 'TPR', { size: 12 });
    label(x, 156, rate(r.tpr), { fill: STRONG, size: 18, weight: 700 });
    label(x, 188, 'FPR', { size: 12 });
    label(x, 210, rate(r.fpr), { fill: STRONG, size: 18, weight: 700 });
    label(x, 244, 'ring: threshold t', { size: 12 });
    label(x, 262, 'dotted: random', { size: 12 });
    return `ROC curve of the trained model from (0, 0) to (1, 1), above the dotted diagonal of random scores. The ringed dot for t = ${t.toFixed(2)} is at FPR ${rate(r.fpr)}, TPR ${rate(r.tpr)}.`;
  }

  // Step 5: ROC and PR side by side at the slider's share; dashed violet at 50% fails.
  function drawBoth() {
    const s = SHARES[shareIdx];
    const now = balanceSet(s);
    const ref = balanceSet(SHARES[0]);
    const rn = ratesAt(now.y, now.p, t);
    label(0, 18, `${big(BALANCE_N)} students, ${share(s)} fail · t = ${t.toFixed(2)}`, { fill: STRONG, weight: 700 });
    const left = { x: 52, y: 56, w: 160, h: 160 };
    const right = { x: 270, y: 56, w: 160, h: 160 };
    label(left.x, 46, 'ROC', { fill: STRONG, weight: 700 });
    label(right.x, 46, 'precision–recall', { fill: STRONG, weight: 700 });
    // The two small plots keep every other x tick label, so they stay legible on a phone.
    const thin = (g, box) => {
      for (const n of [...g.querySelectorAll('.axes text')]) {
        if (Number(n.getAttribute('y')) > box.y + box.h && ['0.2', '0.6'].includes(n.textContent)) n.remove();
      }
    };
    const gl = el('g', {}, svg);
    const gr = el('g', {}, svg);
    curvePlot(gl, left, { xLabel: 'FPR', yLabel: 'TPR', diagonal: true }).update({
      series: [{ points: rocPts(now.y, now.p) }, { points: rocPts(ref.y, ref.p), dashed: true }],
      dot: { x: rn.fpr, y: rn.tpr },
    });
    curvePlot(gr, right, { xLabel: 'recall', yLabel: 'precision' }).update({
      series: [{ points: prPts(now.y, now.p) }, { points: prPts(ref.y, ref.p), dashed: true }],
      dot: rn.precision === null ? null : { x: rn.tpr, y: rn.precision },
    });
    thin(gl, left);
    thin(gr, right);
    const aN = auc(now.y, now.p);
    label(0, 290, `AUC ${f3(aN)} · precision at t ${rate(rn.precision)}${rn.precision === null ? ' (nobody flagged)' : ''}`, { fill: STRONG });
    label(0, 312, `solid: ${share(s)} fail · dashed: ${share(SHARES[0])} fail`, { size: 12 });
    return `ROC and precision–recall curves on ${big(BALANCE_N)} students, ${share(s)} of whom fail (solid), beside the same curves at ${share(SHARES[0])} fail (dashed). AUC ${f3(aN)}. At t = ${t.toFixed(2)}: TPR ${rate(rn.tpr)}, FPR ${rate(rn.fpr)}, precision ${rn.precision === null ? 'undefined because nobody is flagged' : rate(rn.precision)}.`;
  }

  // Step 6: histogram of AUC_B − AUC_A over the resamples, with the 95% interval.
  function drawBoot() {
    label(0, 18, `AUC of B − AUC of A, ${big(BOOT_B)} resamples`, { fill: STRONG, weight: 700 });
    const xs = linearScale([HIST_LO, HIST_HI], [44, 424]);
    if (!boot) {
      const n = builder ? builder.count() : 0;
      const counts = builder ? histogram(builder.diffs) : histogram([]);
      const ys = linearScale([0, Math.max(10, ...counts)], [246, 50]);
      drawBars(counts, xs, ys);
      label(234, 150, `working out ${n} of ${BOOT_B} resamples…`, { anchor: 'middle' });
      return `Bootstrap histogram, being worked out: ${n} of ${BOOT_B} resamples done.`;
    }
    const full = histogram(boot.diffs);
    const ys = linearScale([0, Math.max(...full)], [246, 50]);
    const k = Math.min(replay.k, boot.diffs.length);
    drawBars(histogram(boot.diffs, k), xs, ys);
    el('line', { x1: xs(0), x2: xs(0), y1: 46, y2: 246, stroke: STRONG, 'stroke-width': 1.5 }, svg);
    label(xs(0) - 4, 44, '0', { anchor: 'end', fill: STRONG, size: 12 });
    const v = bootValues(boot);
    if (k >= boot.diffs.length) {
      for (const [x, txt, anchor] of [[boot.lo, v['boot-lo'], 'end'], [boot.hi, v['boot-hi'], 'start']]) {
        el('line', { x1: xs(x), x2: xs(x), y1: 46, y2: 246, stroke: VIOLET, 'stroke-width': 2, 'stroke-dasharray': '6 4' }, svg);
        label(xs(x) + (anchor === 'end' ? -4 : 4), 62, txt, { anchor, fill: VIOLET, size: 12, weight: 700 });
      }
      label(0, 322, `dashed: middle 95%, ${v['boot-lo']} to ${v['boot-hi']} · skipped ${v['boot-skipped']}`, { size: 12, fill: STRONG });
    } else {
      label(0, 322, `resample ${k} of ${BOOT_B}`, { size: 12, fill: STRONG });
    }
    return k >= boot.diffs.length
      ? `Histogram of the AUC of B minus the AUC of A over ${BOOT_B} resamples. The middle 95% runs from ${v['boot-lo']} to ${v['boot-hi']}, which includes 0. B was ahead in ${v['boot-ahead']} of resamples.`
      : `Histogram of the AUC of B minus the AUC of A, ${k} of ${BOOT_B} resamples shown.`;
  }

  function drawBars(counts, xs, ys) {
    axes(svg, xs, ys, { xLabel: 'AUC of B − AUC of A', ticks: 5 });
    counts.forEach((c, j) => {
      if (!c) return;
      const x0 = xs(HIST_LO + j * HIST_W);
      const x1 = xs(HIST_LO + (j + 1) * HIST_W);
      el('rect', { x: x0 + 0.5, y: ys(c), width: Math.max(0.5, x1 - x0 - 1), height: ys(0) - ys(c), fill: CYAN, 'fill-opacity': 0.45, stroke: CYAN, 'stroke-width': 1 }, svg);
    });
  }

  function draw() {
    svg.replaceChildren();
    let aria;
    if (!data && step !== 0) {
      label(0, 18, 'working out the scores…');
      aria = 'Working out the scores.';
    } else if (step === 0) aria = drawAlways();
    else if (step === 1) aria = drawThreshold();
    else if (step === 2) aria = drawRoc(false);
    else if (step === 3) aria = drawRoc(true);
    else if (step === 4) aria = drawBoth();
    else aria = drawBoot();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  function stopRun() {
    if (runner) runner.cancel();
    runner = null;
    if (timer !== null) clearTimeout(timer);
    timer = null;
  }

  function run() {
    if (!boot) return;
    if (runner) { stopRun(); draw(); announce(`Paused at resample ${replay.k} of ${BOOT_B}.`); return; }
    if (replay.k >= BOOT_B) replay.reset();
    runner = scheduleRun(Math.ceil((BOOT_B - replay.k) / PER_TICK), TICK_MS, reduced);
    const tick = () => {
      timer = null;
      if (!runner) return;
      const j = runner.next();
      if (j === null || reduced) replay.finish();
      else replay.advance(PER_TICK);
      if (replay.k >= BOOT_B) {
        runner = null;
        draw();
        const v = bootValues(boot);
        announce(`All ${BOOT_B} resamples. The middle 95% runs from ${v['boot-lo']} to ${v['boot-hi']}.`);
        return;
      }
      draw();
      timer = setTimeout(tick, TICK_MS);
    };
    tick();
  }

  shareInput.addEventListener('input', () => {
    stopRun();
    shareIdx = Math.min(SHARES.length - 1, Math.max(0, Math.round(Number(shareInput.value))));
    draw();
    announce(`${share(SHARES[shareIdx])} of the test set fail.`);
  });
  tInput.addEventListener('input', () => {
    stopRun();
    t = tidyT(Number(tInput.value));
    draw();
    announce(`Threshold t = ${t.toFixed(2)}.`);
  });
  runBtn.addEventListener('click', run);
  resetBtn.addEventListener('click', () => {
    stopRun();
    replay.reset();
    draw();
    announce('Back to no resamples: press Run.');
  });

  // Built on the first show of step 6, a few resamples per frame.
  function buildBoot() {
    if (boot || !data) return;
    if (!builder) {
      builder = makeBootBuilder(data);
      loop = createTrainLoop({
        step: (n) => builder.step(n),
        render: () => { if (step === 5) draw(); },
        done: () => builder.done(),
        onStop: () => {
          if (!builder.done()) return;
          boot = builder.result();
          replay.finish();
          fill(bootValues(boot));
          if (step === 5) {
            draw();
            announce(`All ${BOOT_B} resamples worked out.`);
          }
        },
      });
    }
    loop.start();
  }
  doc.addEventListener('visibilitychange', () => {
    if (!doc.hidden && step === 5 && loop && !boot) loop.start();
    if (!doc.hidden && warmed < warm.length) warmLoop.start();
  });
  warmLoop.start();

  return {
    count: 6,
    show(i) {
      stopRun();
      if (loop) loop.pause();
      step = i;
      if (i === 5) {
        if (boot) replay.finish();
        buildBoot();
      }
      draw();
    },
  };
}
