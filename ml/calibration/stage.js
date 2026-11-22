// Lesson L8.2, "Do the probabilities mean what they say?": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l8-calibration.test.mjs); the DOM is
// only touched inside createStage. Every score, bin and fit comes from practice.js (pageData,
// students, predict, auc, reliabilityBins, brier, scaleProbs, fitTemperature), every number
// in the page's text from pageValues. Text goes in with textContent only.

import {
  N_TEST, TEST_SEED, DATA_SEED, N_TRAIN,
  pageData, students, predict, auc, reliabilityBins, brier, scaleProbs, fitTemperature,
} from '../assets/practice.js';
import { reliabilityPlot } from '../assets/practice-view.js';
import { scheduleRun } from '../assets/grid-view.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { el, linearScale, pathFrom } from '../assets/plot.js';

// A rule of this page: the over-confident model is the trained model with every log-odds
// (logit) multiplied by STRETCH, so its probabilities are pushed towards 0 and 1.
export const STRETCH = 2;
// The reliability diagram's bins: equal widths on [0, 1].
export const BINS = 10;
// Step 1 and 2's example band: bin index 8, probabilities from 80% to 90%.
export const EXAMPLE_BIN = 8;
// Step 1's story: every dot from HIGH_FROM up sits below the diagonal, every dot under LOW_UNDER above it.
export const HIGH_FROM = 0.6;
export const LOW_UNDER = 0.2;
// Step 3's worked Brier terms: a student who fails, given each of these probabilities.
export const BRIER_EX_HI = 0.9;
export const BRIER_EX_LO = 0.1;
// Step 5's story: after the fit, the LOW_BANDS lowest bands (most of the students) sit near the diagonal.
export const LOW_BANDS = 6;
// The temperature slider (steps 4 and 5).
export const T_MIN = 0.25;
export const T_MAX = 4;
export const T_STEP = 0.05;
export const T_START = 1;
// Step 4's "slide T to" example.
export const T_EXAMPLE = 2;
// Step 5: the validation students, drawn fresh, used only to fit T.
export const VAL_N = 400;
export const VAL_SEED = 12;
// The training students' chance of failing (students()' default, used by pageData).
export const TRAIN_FAIL_CHANCE = 0.3;
// "Fit on validation" slides T to the fitted value in FIT_TICKS frames, every TICK_MS.
export const FIT_TICKS = 15;
export const TICK_MS = 40;

const snapT = (v) => Number((Math.round(v / T_STEP) * T_STEP).toFixed(2));
export const tidyT = (v) => Math.min(T_MAX, Math.max(T_MIN, snapT(v)));
// Every stop of the temperature slider, lowest first.
export const T_STOPS = Array.from({ length: Math.round((T_MAX - T_MIN) / T_STEP) + 1 }, (_, i) => tidyT(T_MIN + i * T_STEP));

// ---- pure helpers ---------------------------------------------------------------------

let cache = null;
// The rows and scores, worked out once. tweak (tests only) changes the trained model's
// probabilities before anything uses them, to check that quoted numbers survive tiny float changes.
export function lessonData(tweak = null) {
  if (cache && !tweak) return cache;
  const pieces = lessonPieces(tweak);
  pieces.steps.forEach((f) => f());
  return pieces.result();
}

// lessonData's work in three pieces, so the page can run one per frame and no task is long:
// the shared rows and model, then the validation students and the stretched scores, then the
// two temperature fits. result() is lessonData.
export function lessonPieces(tweak = null) {
  const o = {};
  const steps = [
    () => {
      ({ train: o.train, test: o.test, model: o.model } = pageData());
      o.pTrained = predict(o.model, o.test);
      if (tweak) o.pTrained = tweak(o.pTrained);
    },
    () => {
      o.val = students({ n: VAL_N, seed: VAL_SEED });
      o.pValTrained = predict(o.model, o.val);
      if (tweak) o.pValTrained = tweak(o.pValTrained);
      o.y = o.test.map((r) => r.fail);
      o.yVal = o.val.map((r) => r.fail);
      o.pOver = scaleProbs(o.pTrained, 1 / STRETCH);
      o.pValOver = scaleProbs(o.pValTrained, 1 / STRETCH);
    },
    () => {
      o.tFit = fitTemperature(o.yVal, o.pValOver, { lo: T_MIN, hi: T_MAX });
      o.tTrained = fitTemperature(o.yVal, o.pValTrained, { lo: T_MIN, hi: T_MAX });
    },
  ];
  const result = () => {
    if (cache && !tweak) return cache;
    const { train, test, val, model, y, yVal, pTrained, pValTrained, pOver, pValOver, tFit, tTrained } = o;
    const out = { train, test, val, model, y, yVal, pTrained, pValTrained, pOver, pValOver, tFit, tTrained };
    if (!tweak) cache = out;
    return out;
  };
  return { steps, result };
}

// The over-confident model's test probabilities at temperature T.
export const atT = (T, d = lessonData()) => (T === 1 ? d.pOver : scaleProbs(d.pOver, T));

// Everything one picture needs at temperature T, on the test students.
export function stateAt(T, d = lessonData()) {
  const p = atT(T, d);
  return { T, p, bins: reliabilityBins(d.y, p, BINS), brier: brier(d.y, p), auc: auc(d.y, p) };
}

// Bins with students in them, as the diagram draws them.
export const liveBins = (bins) => bins.filter((b) => b.n > 0);

// The bands with a dot in both states whose dot sits further from the diagonal in the second.
export function movedAway(before, after) {
  const both = before.map((b, k) => k).filter((k) => before[k].n > 0 && after[k].n > 0);
  const gap = (b) => Math.abs(b.meanP - b.observed);
  return { of: both.length, away: both.filter((k) => gap(after[k]) > gap(before[k])).length };
}

// The count-weighted mean distance of the dots from the diagonal.
export function weightedGap(bins) {
  const n = bins.reduce((u, b) => u + b.n, 0);
  return liveBins(bins).reduce((u, b) => u + (b.n / n) * Math.abs(b.meanP - b.observed), 0);
}

// The binned parts of the Brier score (step 3's fold): reliability − resolution + uncertainty,
// over the page's bands. The sum differs from the exact Brier by `within`, the spread of p
// inside each band: Σ (n_b / n) (var_b(p) − 2 cov_b(p, y)). All parts depend on the bands.
export function brierParts(y, p, bins = BINS) {
  const n = y.length;
  const ob = y.reduce((u, v) => u + v, 0) / n;
  const groups = Array.from({ length: bins }, () => []);
  p.forEach((v, i) => groups[Math.min(bins - 1, Math.max(0, Math.floor(v * bins)))].push(i));
  let rel = 0, res = 0, within = 0;
  for (const g of groups) {
    if (!g.length) continue;
    const w = g.length / n;
    const pm = g.reduce((u, i) => u + p[i], 0) / g.length;
    const om = g.reduce((u, i) => u + y[i], 0) / g.length;
    rel += w * (pm - om) ** 2;
    res += w * (om - ob) ** 2;
    const vp = g.reduce((u, i) => u + (p[i] - pm) ** 2, 0) / g.length;
    const cv = g.reduce((u, i) => u + (p[i] - pm) * (y[i] - om), 0) / g.length;
    within += w * (vp - 2 * cv);
  }
  const unc = ob * (1 - ob);
  return { rel, res, unc, sum: rel - res + unc, within, overall: ob };
}

// The largest distance from the diagonal among the LOW_BANDS lowest bands.
export const lowBandsGap = (bins) => Math.max(...bins.slice(0, LOW_BANDS).map((b) => Math.abs(b.meanP - b.observed)));

// T for frame i of FIT_TICKS while sliding from T0 to the fitted value (even steps in log T).
export function fitPath(T0, T1, i, ticks = FIT_TICKS) {
  const u = Math.min(1, (i + 1) / ticks);
  return u >= 1 ? T1 : Math.exp(Math.log(T0) + u * (Math.log(T1) - Math.log(T0)));
}

// ---- formatting -------------------------------------------------------------------------

export const f2 = (v) => v.toFixed(2);
export const f3 = (v) => v.toFixed(3);
export const f4 = (v) => v.toFixed(4);
export const pct0 = (v) => `${Math.round(100 * v)}%`;
export const pct1 = (v) => `${(100 * v).toFixed(1)}%`;

// ---- values written into the page ---------------------------------------------------

export function pageValues(d = lessonData()) {
  const over = stateAt(1, d);
  const ex = over.bins[EXAMPLE_BIN];
  const low = over.bins[0];
  const top = over.bins[BINS - 1];
  const fit = stateAt(d.tFit, d);
  const exT = stateAt(T_EXAMPLE, d);
  const hiT = stateAt(T_MAX, d);
  const loT = stateAt(T_MIN, d);
  const best = T_STOPS.map((T) => ({ T, b: brier(d.y, atT(T, d)) })).reduce((m, s) => (s.b < m.b ? s : m));
  const partsOver = brierParts(d.y, over.p);
  const partsFit = brierParts(d.y, fit.p);
  const valFails = d.yVal.reduce((s, v) => s + v, 0);
  const testFails = d.y.reduce((s, v) => s + v, 0);
  return {
    'stretch': String(STRETCH),
    'n-test': String(N_TEST),
    'test-fails': String(testFails),
    'test-seed': String(TEST_SEED),
    'n-train': String(N_TRAIN),
    'data-seed': String(DATA_SEED),
    'train-chance': String(TRAIN_FAIL_CHANCE),
    'train-fail': pct1(d.train.reduce((u, r) => u + r.fail, 0) / d.train.length),
    'bins': String(BINS),
    'ex-lo': pct0(ex.lo),
    'ex-hi': pct0(ex.hi),
    'ex-n': String(ex.n),
    'ex-p': pct0(ex.meanP),
    'ex-fails': String(Math.round(ex.observed * ex.n)),
    'ex-obs': pct0(ex.observed),
    'low-hi': pct0(low.hi),
    'low-n': String(low.n),
    'low-p': pct0(low.meanP),
    'low-obs': pct0(low.observed),
    'top-lo': pct0(top.lo),
    'top-p': pct0(top.meanP),
    'top-obs': pct0(top.observed),
    'high-from': pct0(HIGH_FROM),
    'low-under': pct0(LOW_UNDER),
    'auc': f3(over.auc),
    'brier-over': f3(over.brier),
    'brier-trained': f3(brier(d.y, d.pTrained)),
    'ex-p-hi': String(BRIER_EX_HI),
    'ex-p-lo': String(BRIER_EX_LO),
    'ex-term-hi': f2((BRIER_EX_HI - 1) ** 2),
    'ex-term-lo': f2((BRIER_EX_LO - 1) ** 2),
    't-min': String(T_MIN),
    't-max': String(T_MAX),
    't-start': String(T_START),
    't-example': String(T_EXAMPLE),
    'brier-t-example': f3(exT.brier),
    'brier-t-max': f3(hiT.brier),
    'brier-t-min': f3(loT.brier),
    't-best': f2(best.T),
    'val-n': String(VAL_N),
    'val-seed': String(VAL_SEED),
    'val-fails': String(valFails),
    't-fit': f2(d.tFit),
    't-trained': f2(d.tTrained),
    'brier-fit': f3(fit.brier),
    'low-bands': String(LOW_BANDS),
    'low-bands-n': String(fit.bins.slice(0, LOW_BANDS).reduce((u, b) => u + b.n, 0)),
    'high-bands': String(BINS - LOW_BANDS),
    'high-bands-n': String(fit.bins.slice(LOW_BANDS).reduce((u, b) => u + b.n, 0)),
    'gap-t1': f2(weightedGap(over.bins)),
    'gap-t2': f2(weightedGap(exT.bins)),
    'away-n': String(movedAway(over.bins, exT.bins).away),
    'away-of': String(movedAway(over.bins, exT.bins).of),
    'rel-over': f4(partsOver.rel),
    'res-over': f4(partsOver.res),
    'unc': f4(partsOver.unc),
    'o-bar': f4(partsOver.overall),
    'parts-sum-over': f4(partsOver.sum),
    'brier-over-4': f4(over.brier),
    'parts-gap-over': f3(Math.abs(over.brier - partsOver.sum)),
    'rel-fit': f4(partsFit.rel),
    'res-fit': f4(partsFit.res),
    'low-bands-gap': f2(Math.ceil(100 * lowBandsGap(fit.bins)) / 100),
  };
}

// ---- the stage ------------------------------------------------------------------------

const STRONG = '#f1f5f9';
const MUTED = '#94a3b8';
const CYAN = '#22d3ee';
const VIOLET = '#a78bfa';
const BG = '#0f172a';
const HALO = { stroke: BG, 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
const W = 440;
const H = 330;
const BOX = { x: 56, y: 30, w: 232, h: 232 };

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  let data = cache; // the rows and scores; worked out in pieces below unless already done
  let fitOnReady = false; // step 5 was shown before the scores were ready
  let step = 0;
  let T = T_START;
  let runner = null;
  let timer = null;

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };

  // Startup, one piece per frame so no task is long: the rows and model, the validation
  // students, the two temperature fits, then the page's text and the picture. The text spans
  // already hold the same numbers.
  let warmLoop = null;
  let warmed = 0;
  let warm = [];
  if (data) fill(pageValues(data));
  else {
    const pieces = lessonPieces();
    warm = [
      ...pieces.steps,
      () => {
        data = pieces.result();
        fill(pageValues(data));
        if (fitOnReady) T = data.tFit;
        fitOnReady = false;
        draw();
      },
    ];
    warmLoop = createTrainLoop({
      step: (n) => { for (let k = 0; k < n && warmed < warm.length; k++) warm[warmed++](); },
      render: () => {},
      done: () => warmed === warm.length,
    });
  }

  svg.setAttribute('role', 'img');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);

  const tLabel = mk('label');
  const tInput = mk('input', { type: 'range', min: T_MIN, max: T_MAX, step: T_STEP, value: T_START });
  const tOut = mk('output');
  tOut.setAttribute('aria-hidden', 'true');
  tLabel.append('T', mk('span', { className: 'vh', textContent: ', the temperature' }), ' ', tInput, ' ', tOut);

  const fitBar = mk('div', { className: 'trace-buttons' });
  const fitBtn = mk('button', { type: 'button', textContent: 'Fit on validation', className: 'trace-run' });
  fitBar.append(fitBtn);
  const status = mk('span', { className: 'trace-status', id: 'calibration-status' });
  controls.append(tLabel, fitBar, status);

  const fitted = () => data !== null && T === data.tFit;

  function sync() {
    tLabel.style.display = step >= 3 ? '' : 'none';
    fitBar.style.display = step === 4 ? '' : 'none';
    status.style.display = step === 4 ? '' : 'none';
    tOut.textContent = f2(T);
    tInput.value = String(T);
    tInput.setAttribute('aria-valuetext', `T = ${f2(T)}`);
    fitBtn.textContent = 'Fit on validation';
    if (step === 4) {
      if (runner) status.textContent = 'fitting…';
      else if (fitted()) status.textContent = `fitted on ${VAL_N} validation students`;
      else status.textContent = 'moved by hand: press "Fit on validation"';
    }
  }

  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 13, weight = 400 } = {}) =>
    el('text', { class: 'stage-text', x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, svg);

  const xs = linearScale([0, 1], [BOX.x, BOX.x + BOX.w]);
  const ys = linearScale([0, 1], [BOX.y + BOX.h, BOX.y]);

  // The diagram for one state, with an optional dashed violet line for T = 1 (as built).
  function diagram(s, { ghost = false, band = null } = {}) {
    if (band) {
      el('rect', { x: xs(band.lo), y: BOX.y, width: xs(band.hi) - xs(band.lo), height: BOX.h, fill: VIOLET, 'fill-opacity': 0.12, stroke: VIOLET, 'stroke-opacity': 0.5, 'stroke-dasharray': '3 3' }, svg);
    }
    const g = el('g', {}, svg);
    reliabilityPlot(g, BOX).update({ bins: s.bins });
    if (ghost) {
      const pts = liveBins(stateAt(1, data).bins).map((b) => [b.meanP, b.observed]);
      el('path', { d: pathFrom(pts, xs, ys), fill: 'none', stroke: VIOLET, 'stroke-width': 2, 'stroke-dasharray': '7 4' }, svg);
    }
  }

  const describeBins = (bins) => liveBins(bins).map((b) => `${pct0(b.meanP)} said, ${pct0(b.observed)} failed (${b.n})`).join('; ');

  // Steps 1–3: the over-confident model as built (T = 1).
  function drawOver(which) {
    const s = stateAt(1, data);
    const ex = s.bins[EXAMPLE_BIN];
    const x = 312;
    label(0, 16, `over-confident model, ${N_TEST} test students`, { fill: STRONG, weight: 700 });
    if (which === 0) {
      diagram(s);
      label(x, 70, `said ${pct0(ex.lo)}–${pct0(ex.hi)}`, { size: 12 });
      label(x, 96, `mean ${pct0(ex.meanP)}`, { fill: STRONG, size: 18, weight: 700 });
      label(x, 124, `failed ${pct0(ex.observed)}`, { fill: STRONG, size: 18, weight: 700 });
      label(x, 146, `(${Math.round(ex.observed * ex.n)} of ${ex.n})`, { size: 12 });
      label(x, 196, `AUC ${f3(s.auc)}`, { fill: STRONG });
      return `Reliability diagram of the over-confident model on ${N_TEST} test students. Bands: ${describeBins(s.bins)}. In the ${pct0(ex.lo)} to ${pct0(ex.hi)} band it says ${pct0(ex.meanP)} on average and ${pct0(ex.observed)} failed. AUC ${f3(s.auc)}.`;
    }
    if (which === 1) {
      diagram(s, { band: ex });
      label(x, 70, 'shaded band:', { size: 12 });
      label(x, 88, `${pct0(ex.lo)} to ${pct0(ex.hi)}`, { fill: STRONG, weight: 700 });
      label(x, 112, `${ex.n} students`, { fill: STRONG });
      label(x, 150, 'dot: their mean', { size: 12 });
      label(x, 166, 'and share failed', { size: 12 });
      label(x, 196, 'bigger dot:', { size: 12 });
      label(x, 212, 'more students', { size: 12 });
      return `Reliability diagram with ${BINS} bands of width 0.1. The shaded band, ${pct0(ex.lo)} to ${pct0(ex.hi)}, holds ${ex.n} students; its dot sits at their mean probability, ${pct0(ex.meanP)}, and the share who failed, ${pct0(ex.observed)}. Dot size grows with the number of students.`;
    }
    diagram(s);
    label(x, 80, 'Brier score', { size: 12 });
    label(x, 108, f3(s.brier), { fill: STRONG, size: 24, weight: 700 });
    label(x, 132, '0 is perfect', { size: 12 });
    label(x, 176, 'AUC', { size: 12 });
    label(x, 200, f3(s.auc), { fill: STRONG, size: 18, weight: 700 });
    return `Reliability diagram of the over-confident model. Brier score ${f3(s.brier)} on ${N_TEST} test students; AUC ${f3(s.auc)}.`;
  }

  // Steps 4 and 5: the model at temperature T, with T = 1 dashed.
  function drawTemp() {
    const s = stateAt(T, data);
    const x = 312;
    label(0, 16, `${N_TEST} test students at T = ${f2(T)}`, { fill: STRONG, weight: 700 });
    diagram(s, { ghost: true });
    label(x, 56, `T = ${f2(T)}`, { fill: STRONG, size: 18, weight: 700 });
    if (step === 4) label(x, 76, fitted() ? 'fitted on' : 'set by hand', { size: 12 });
    if (step === 4 && fitted()) label(x, 92, `${VAL_N} validation`, { size: 12 });
    if (step === 4 && fitted()) label(x, 108, 'students', { size: 12 });
    label(x, 140, 'test Brier', { size: 12 });
    label(x, 164, f3(s.brier), { fill: STRONG, size: 20, weight: 700 });
    label(x, 194, 'test AUC', { size: 12 });
    label(x, 216, f3(s.auc), { fill: STRONG, size: 18, weight: 700 });
    label(x, 244, 'solid: at T', { fill: CYAN, size: 12 });
    label(x, 262, 'dashed: T = 1', { fill: VIOLET, size: 12 });
    const how = step === 4 && fitted() ? `, fitted on ${VAL_N} validation students` : '';
    return `Reliability diagram of the over-confident model's ${N_TEST} test students at T = ${f2(T)}${how} (solid), beside T = 1 (dashed). Bands: ${describeBins(s.bins)}. Test Brier ${f3(s.brier)}, test AUC ${f3(s.auc)}.`;
  }

  function draw() {
    svg.replaceChildren();
    let aria;
    if (!data) {
      label(0, 18, 'working out the scores…');
      aria = 'Working out the scores.';
    } else aria = step <= 2 ? drawOver(step) : drawTemp();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  function stopRun() {
    if (runner) runner.cancel();
    runner = null;
    if (timer !== null) clearTimeout(timer);
    timer = null;
  }

  function fit() {
    stopRun();
    if (!data) return;
    const T0 = T;
    runner = scheduleRun(FIT_TICKS, TICK_MS, reduced);
    const tick = () => {
      timer = null;
      if (!runner) return;
      const i = runner.next();
      T = i === null ? data.tFit : fitPath(T0, data.tFit, i);
      if (i === null || T === data.tFit) {
        T = data.tFit;
        runner = null;
        draw();
        announce(`Fitted on ${VAL_N} validation students: T = ${f2(T)}. Test Brier ${f3(stateAt(T, data).brier)}.`);
        return;
      }
      draw();
      timer = setTimeout(tick, TICK_MS);
    };
    tick();
  }

  tInput.addEventListener('input', () => {
    stopRun();
    T = tidyT(Number(tInput.value));
    fitOnReady = false;
    draw();
    if (data) announce(`T = ${f2(T)}. Test Brier ${f3(stateAt(T, data).brier)}, test AUC ${f3(stateAt(T, data).auc)}.`);
  });
  fitBtn.addEventListener('click', fit);
  if (warmLoop) {
    doc.addEventListener('visibilitychange', () => {
      if (!doc.hidden && warmed < warm.length) warmLoop.start();
    });
    warmLoop.start();
  }

  return {
    count: 5,
    show(i) {
      stopRun();
      step = i;
      // Each step arrives in the state its text describes: T = 1 up to step 4, the fit in step 5.
      T = i === 4 && data ? data.tFit : T_START;
      fitOnReady = i === 4 && !data;
      draw();
    },
  };
}
