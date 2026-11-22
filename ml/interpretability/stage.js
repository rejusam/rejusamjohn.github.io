// Lesson L8.4, "Explaining a model": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l8-interpretability.test.mjs); the DOM
// is only touched inside createStage. Every number comes from practice.js (pageData,
// permutationImportance, partialDependence, shapleyExact, fitLogistic, predict, auc), every number
// in the page's text from pageValues, liveValues and copyValues. Text goes in with textContent only.

import {
  FEATURES, STUDENT_RULES, PERM_REPEATS, PERM_SEED, N_TRAIN, N_TEST, DATA_SEED, TEST_SEED,
  pageData, predict, auc, fitLogistic, permutationImportance, partialDependence, shapleyExact,
} from '../assets/practice.js';
import { mulberry32, randn } from '../assets/maths.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { el, linearScale, axes, pathFrom, fmt } from '../assets/plot.js';
import { waterfall } from '../assets/practice-view.js';

// "Re-shuffle" steps through these seeds in turn (PERM_SEED first), then starts again.
export const RESHUFFLE_COUNT = 5;
export const PERM_SEEDS = Array.from({ length: RESHUFFLE_COUNT }, (_, i) => PERM_SEED + i);
// Bars are drawn in this order (largest drop first at PERM_SEED); the order never changes.
export const BAR_ORDER = ['quiz', 'hours', 'attendance'];
// Points on each partial-dependence line, evenly spaced over the input's range.
export const PD_POINTS = 21;
// The students in the "student" menu: test rows 2 to 5 (indices 1 to 4), named A to D.
export const STUDENT_ROWS = [1, 2, 3, 4];
export const STUDENT_NAMES = ['A', 'B', 'C', 'D'];
// Step 6: "hours copy" = hours + COPY_NOISE × a normal draw, clipped to hours' range, drawn with
// mulberry32(seed) through the training rows, then the test rows. The page shows COPY_SEED; the
// "every seed" counts use seeds 1 … COPY_SEED_COUNT.
export const COPY_NOISE = 0.5;
export const COPY_SEED = 10;
export const COPY_SEED_COUNT = 12;
export const COPY_SEEDS = Array.from({ length: COPY_SEED_COUNT }, (_, i) => i + 1);
export const COPY_FEATURES = [...FEATURES, 'copy'];

export const LABEL = { hours: 'hours', attendance: 'attendance', quiz: 'quiz', copy: 'hours copy' };
const SHORT = { hours: 'H', attendance: 'A', quiz: 'Q' };

// ---- pure helpers ---------------------------------------------------------------------

let data = null;
// The shared students and model (practice.js pageData), computed once.
export function lessonData() {
  if (!data) data = pageData();
  return data;
}

const mean = (xs) => xs.reduce((u, x) => u + x, 0) / xs.length;

// With the page's own model and rows (model and rows not given), each result is kept, so the
// page works it out once; tests pass a nudged model and get a fresh result.
const memo = new Map();
function cached(key, model, rows, make) {
  if (model !== undefined || rows !== undefined) {
    const d = lessonData();
    return make(model === undefined ? d.model : model, rows === undefined ? d.test : rows);
  }
  if (!memo.has(key)) memo.set(key, make(lessonData().model, lessonData().test));
  return memo.get(key);
}

// Permutation importance on the test students, keyed by feature: mean drop and the range
// (smallest and largest drop) over the PERM_REPEATS shuffles.
export function importanceAt(seed, model, rows) {
  return cached(`imp ${seed}`, model, rows, (m, rs) => {
    const out = {};
    for (const r of permutationImportance(m, rs, { repeats: PERM_REPEATS, seed })) {
      out[r.feature] = { mean: r.mean, lo: Math.min(...r.drops), hi: Math.max(...r.drops), drops: r.drops };
    }
    return out;
  });
}

// The input's grid (PD_POINTS values from its min to its max) and the partial dependence there.
export function pdGrid(feature) {
  const { min, max } = STUDENT_RULES[feature];
  return Array.from({ length: PD_POINTS }, (_, k) => min + ((max - min) * k) / (PD_POINTS - 1));
}
export function pdLine(feature, model, rows) {
  return cached(`pd ${feature}`, model, rows, (m, rs) => {
    const grid = pdGrid(feature);
    return { grid, values: partialDependence(m, rs, feature, grid) };
  });
}

// The average predicted chance of failing over the test students.
export const averagePrediction = (model, rows) => cached('avg', model, rows, (m, rs) => mean(predict(m, rs)));

// Shapley values of student k (0 … 3) with the test students as background.
export function studentShapley(k, model, rows) {
  return cached(`shap ${k}`, model, rows, (m, rs) => {
    const x = rs[STUDENT_ROWS[k]];
    const f = (row) => predict(m, [row])[0];
    const s = shapleyExact(f, x, rs, FEATURES);
    return { ...s, x, p: f(x) };
  });
}

// The 3! = 6 orders, each as a list of feature indices.
export const ORDERS = (() => {
  const out = [];
  const go = (rest, acc) => {
    if (!rest.length) { out.push(acc); return; }
    rest.forEach((r, i) => go([...rest.slice(0, i), ...rest.slice(i + 1)], [...acc, r]));
  };
  go(FEATURES.map((_, i) => i), []);
  return out;
})();

// For each order: how much each input moves v as it joins (v from shapleyExact's table), and
// the row's total. The column means are the Shapley values.
export function orderTable(shap) {
  const value = new Map();
  for (const t of shap.table) {
    value.set(t.subset.reduce((m, f) => m | (1 << FEATURES.indexOf(f)), 0), t.value);
  }
  return ORDERS.map((order) => {
    let mask = 0;
    const step = {};
    for (const i of order) {
      step[FEATURES[i]] = value.get(mask | (1 << i)) - value.get(mask);
      mask |= 1 << i;
    }
    return { order: order.map((i) => FEATURES[i]), step, total: FEATURES.reduce((u, f) => u + step[f], 0) };
  });
}

// Rows with the near-copy of hours added.
const clipHours = (v) => Math.min(STUDENT_RULES.hours.max, Math.max(STUDENT_RULES.hours.min, v));
export function withCopy(rows, rng) {
  return rows.map((r) => ({ ...r, copy: clipHours(r.hours + COPY_NOISE * randn(rng)) }));
}
export function copyRows(seed, d = lessonData()) {
  const rng = mulberry32(seed);
  const train = withCopy(d.train, rng);
  const test = withCopy(d.test, rng);
  return { train, test };
}
export const fitCopy = (train) => fitLogistic(train, { features: COPY_FEATURES });

// The step 6 work, one piece per step(1): for each copy seed, draw the copy and refit, then
// score the importance (PERM_SEED). Each piece is a few milliseconds.
export function makeCopyBuilder(given) {
  const data = () => given || lessonData();
  const queue = [];
  const runs = [];
  for (const seed of COPY_SEEDS) {
    const run = { seed };
    runs.push(run);
    queue.push(() => { const r = copyRows(seed, data()); run.test = r.test; run.model = fitCopy(r.train); });
    queue.push(() => { run.imp = importanceAt(PERM_SEED, run.model, run.test); });
  }
  const total = queue.length;
  let done = 0;
  return {
    total,
    count: () => done,
    done: () => done === total,
    step(n) { for (let k = 0; k < n && done < total; k++) queue[done++](); },
    result() { return done === total ? summariseCopy(runs) : null; },
  };
}

// The counts behind step 6's "every seed" sentence, from each seed's importance. alone is the
// hours importance with no copy (step 1, PERM_SEED).
export function summariseCopy(runs, alone = importanceAt(PERM_SEED).hours.mean) {
  const below = (r) => r.imp.hours.mean < alone && r.imp.copy.mean < alone && r.imp.hours.mean + r.imp.copy.mean < alone;
  return {
    runs,
    alone,
    page: runs.find((r) => r.seed === COPY_SEED),
    allBelow: runs.filter(below).length,
    sumMin: Math.min(...runs.map((r) => r.imp.hours.mean + r.imp.copy.mean)),
    sumMax: Math.max(...runs.map((r) => r.imp.hours.mean + r.imp.copy.mean)),
    hoursMore: runs.filter((r) => r.imp.hours.mean > r.imp.copy.mean).length,
  };
}

// The mean drop when hours and its copy are shuffled together (the same shuffle for both),
// over PERM_REPEATS shuffles drawn with mulberry32(seed).
export function jointDrop(run, seed = PERM_SEED) {
  const rng = mulberry32(seed);
  const y = run.test.map((r) => r.fail);
  const base = auc(y, predict(run.model, run.test));
  let total = 0;
  for (let k = 0; k < PERM_REPEATS; k++) {
    const idx = run.test.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    const mixed = run.test.map((r, i) => ({ ...r, hours: run.test[idx[i]].hours, copy: run.test[idx[i]].copy }));
    total += base - auc(y, predict(run.model, mixed));
  }
  return total / PERM_REPEATS;
}

let copyCache = null;
// The finished step 6 build, all at once (tests).
export function copyResult() {
  if (copyCache) return copyCache;
  const b = makeCopyBuilder();
  while (!b.done()) b.step(1);
  copyCache = b.result();
  return copyCache;
}

// ---- formatting -------------------------------------------------------------------------

const MINUS = '−';
export const f3 = (v) => { const t = Math.abs(v).toFixed(3); return (v < 0 && Number(t) !== 0 ? MINUS : '') + t; };
export const f2 = (v) => { const t = Math.abs(v).toFixed(2); return (v < 0 && Number(t) !== 0 ? MINUS : '') + t; };
export const f1 = (v) => v.toFixed(1);
export const abs3 = (v) => Math.abs(v).toFixed(3);
export const signed3 = (v) => { const t = Math.abs(v).toFixed(3); return Number(t) === 0 ? t : (v < 0 ? MINUS : '+') + t; };

// ---- values written into the page ---------------------------------------------------

// The values for the student shown in step 4's fold (they change with the "student" menu).
export function liveValues(k, model) {
  const s = studentShapley(k, model);
  const v = { 'fold-student': `Student ${STUDENT_NAMES[k]}` };
  s.table.forEach((t, i) => { v[`tbl-${i}`] = f3(t.value); });
  for (const f of FEATURES) v[`fold-phi-${f}`] = signed3(s.phi[f]);
  return v;
}

// The importance at every "Re-shuffle" seed, one seed per step(1) (a few milliseconds each).
export function makeShuffleBuilder(model = lessonData().model) {
  const imps = {};
  let done = 0;
  return {
    total: PERM_SEEDS.length,
    done: () => done === PERM_SEEDS.length,
    step(n) {
      for (let k = 0; k < n && done < PERM_SEEDS.length; k++) {
        const s = PERM_SEEDS[done++];
        imps[s] = importanceAt(s, model);
      }
    },
    result: () => (done === PERM_SEEDS.length ? imps : null),
  };
}

// How many of the "Re-shuffle" seeds keep the quiz first.
export function shuffleValues(imps) {
  const firsts = PERM_SEEDS.filter((s) => {
    const r = imps[s];
    return r.quiz.mean > r.hours.mean && r.quiz.mean > r.attendance.mean;
  }).length;
  return { 'quiz-first-count': String(firsts) };
}

// Everything but step 6 and the other "Re-shuffle" seeds: cheap, written at load. Student A's numbers have their own keys, so
// they never change with the menu.
export function pageValues(model) {
  const d = lessonData();
  const m = model || d.model;
  const imp = importanceAt(PERM_SEED, model);
  const pd = pdLine('hours', model);
  const a = studentShapley(0, model);
  const v = {
    'n-train': String(N_TRAIN),
    'n-test': String(N_TEST),
    'data-seed': String(DATA_SEED),
    'test-seed': String(TEST_SEED),
    'base-auc': f3(auc(d.test.map((r) => r.fail), predict(m, d.test))),
    'repeats': String(PERM_REPEATS),
    'imp-quiz': f3(imp.quiz.mean),
    'imp-hours': f3(imp.hours.mean),
    'imp-att': f3(imp.attendance.mean),
    'quiz-lo': f3(imp.quiz.lo),
    'quiz-hi': f3(imp.quiz.hi),
    'reshuffle-count': String(RESHUFFLE_COUNT),
    'perm-seed': String(PERM_SEEDS[0]),
    'perm-seed-last': String(PERM_SEEDS[PERM_SEEDS.length - 1]),
    'pd-points': String(PD_POINTS),
    'hours-min': String(STUDENT_RULES.hours.min),
    'hours-max': String(STUDENT_RULES.hours.max),
    'pd-hours-lo': f2(pd.values[0]),
    'pd-hours-hi': f2(pd.values[pd.values.length - 1]),
    'avg-pred': f3(averagePrediction(model)),
    'student-count': String(STUDENT_ROWS.length),
    'a-hours': f1(a.x.hours),
    'a-att': f1(a.x.attendance),
    'a-quiz': f1(a.x.quiz),
    'a-p': f3(a.p),
    'a-base': f3(a.base),
    'a-phi-hours': abs3(a.phi.hours),
    'a-phi-att': abs3(a.phi.attendance),
    'a-phi-quiz': abs3(a.phi.quiz),
    'a-phi-sum': f3(FEATURES.reduce((u, f) => u + a.phi[f], 0)),
    'a-gap': f3(a.p - a.base),
    'orders': String(ORDERS.length),
    'student-first-row': String(STUDENT_ROWS[0] + 1),
    'skipped-row': String(STUDENT_ROWS[0]),
    'student-last-row': String(STUDENT_ROWS[STUDENT_ROWS.length - 1] + 1),
    'copy-noise': String(COPY_NOISE),
    'copy-seed': String(COPY_SEED),
    'copy-seed-count': String(COPY_SEED_COUNT),
  };
  return { ...v, ...liveValues(0, model) };
}

// Step 6's numbers, once the build has finished.
export function copyValues(res = copyResult()) {
  const pg = res.page;
  const wAlone = lessonData().model.w[FEATURES.indexOf('hours')];
  return {
    'copy-hours': f3(pg.imp.hours.mean),
    'copy-copy': f3(pg.imp.copy.mean),
    'copy-sum': f3(pg.imp.hours.mean + pg.imp.copy.mean),
    'copy-both': f3(jointDrop(pg)),
    'copy-sum-min': f3(res.sumMin),
    'copy-sum-max': f3(res.sumMax),
    'copy-all-below': String(res.allBelow),
    'copy-hours-more': String(res.hoursMore),
    'w-hours-copy': f2(pg.model.w[COPY_FEATURES.indexOf('hours')]),
    'w-copy': f2(pg.model.w[COPY_FEATURES.indexOf('copy')]),
    'w-copy-sum': f2(pg.model.w[COPY_FEATURES.indexOf('hours')] + pg.model.w[COPY_FEATURES.indexOf('copy')]),
    'w-hours-alone': f2(wAlone),
  };
}

// ---- the stage ------------------------------------------------------------------------

const STRONG = '#f1f5f9';
const INK = '#e2e8f0';
const MUTED = '#94a3b8';
const LINE = '#334155';
const CYAN = '#22d3ee';
const VIOLET = '#a78bfa';
const BG = '#0f172a';
const HALO = { stroke: BG, 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
const W = 440;
const H = 330;
const UNIT = { hours: (v) => `${f1(v)} h`, attendance: (v) => `${f1(v)}%`, quiz: (v) => `${f1(v)} / 10` };

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  void reduced; // nothing on this page animates
  const doc = svg.ownerDocument;
  let d = null;            // the shared students and model, once the first piece has run
  let ready = false;       // step 1's numbers and the page's text are worked out
  let avg = null;
  let step = 0;
  let seedAt = 0;          // index into PERM_SEEDS
  let pdFeature = 'hours';
  let student = 0;
  let res = null;          // the finished step 6 build
  let builder = null;
  let loop = null;

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };
  const imp = () => importanceAt(PERM_SEEDS[seedAt]);
  const shap = (k) => studentShapley(k);
  const pd = (f) => pdLine(f);

  // Startup, one piece per frame so no task is long: the students and model, step 1's
  // importance, Student A and the hours line, the page's text, then the other "Re-shuffle"
  // seeds in the background. The text spans already hold the same numbers.
  const warm = [
    () => { d = lessonData(); },
    () => { importanceAt(PERM_SEED); },
    () => { studentShapley(0); pdLine('hours'); avg = averagePrediction(); },
    () => { fill(pageValues()); fill(liveValues(student)); ready = true; if (step < 5) draw(); },
    ...PERM_SEEDS.slice(1).map((s) => () => { importanceAt(s); }),
    () => { fill(shuffleValues(Object.fromEntries(PERM_SEEDS.map((s) => [s, importanceAt(s)])))); },
  ];
  let warmed = 0;
  const shuffler = {
    done: () => warmed === warm.length,
    step(n) { for (let k = 0; k < n && warmed < warm.length; k++) warm[warmed++](); },
  };
  const shuffleLoop = createTrainLoop({
    step: (n) => shuffler.step(n),
    render: () => {},
    done: () => shuffler.done(),
    onStop: () => { if (shuffler.done() && step === 5) build(); },
  });

  svg.setAttribute('role', 'img');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const row = () => {
    const r = mk('div');
    Object.assign(r.style, { display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: '8px' });
    controls.append(r);
    return r;
  };
  const shuffleRow = row();
  const shuffleBtn = mk('button', { type: 'button', textContent: 'Re-shuffle' });
  const seedNote = mk('span');
  seedNote.style.marginLeft = '8px';
  shuffleRow.append(shuffleBtn, seedNote);

  const menu = (name, options) => {
    const r = row();
    const label = mk('label');
    const sel = mk('select');
    options.forEach(([value, text]) => sel.append(mk('option', { value, textContent: text })));
    label.append(name, ' ', sel);
    r.append(label);
    return { r, sel };
  };
  const inputMenu = menu('input', FEATURES.map((f) => [f, f === 'quiz' ? 'practice-quiz score' : f === 'hours' ? 'hours studied' : 'attendance']));
  inputMenu.sel.value = pdFeature;
  const studentMenu = menu('student', STUDENT_NAMES.map((n, k) => [String(k), `Student ${n}`]));
  studentMenu.sel.value = '0';

  function sync() {
    shuffleRow.style.display = step === 0 ? '' : 'none';
    inputMenu.r.style.display = step === 1 ? '' : 'none';
    studentMenu.r.style.display = step >= 2 && step <= 4 ? '' : 'none';
    seedNote.textContent = `shuffle seed ${PERM_SEEDS[seedAt]} (${seedAt + 1} of ${RESHUFFLE_COUNT})`;
  }

  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 12, weight = 400 } = {}) =>
    el('text', { class: 'stage-text', x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, svg);
  const line = (x1, y1, x2, y2, attrs = {}) => el('line', { x1, y1, x2, y2, stroke: MUTED, 'stroke-width': 1.5, ...attrs }, svg);

  // ---- importance bars (steps 1 and 6), one shared scale so the two steps compare
  const bx = linearScale([-0.03, 0.3], [128, 392]);
  function barRows(rows, top, rh) {
    // rows: [{name, mean, lo, hi, ghost}]
    line(bx(0), top - 6, bx(0), top + rows.length * rh, { stroke: LINE, 'stroke-width': 1 });
    rows.forEach((r, i) => {
      const y = top + i * rh;
      const bh = 16;
      label(118, y + bh / 2 + 4, r.name, { anchor: 'end', fill: r.ghost ? MUTED : STRONG });
      const x0 = bx(Math.min(0, r.mean));
      const wdt = Math.abs(bx(r.mean) - bx(0));
      if (r.ghost) {
        el('rect', { x: x0, y, width: wdt, height: bh, fill: 'none', stroke: MUTED, 'stroke-width': 1.5, 'stroke-dasharray': '4 3' }, svg);
        label(Math.max(bx(r.mean), bx(0)) + 6, y + bh / 2 + 4, f3(r.mean), { fill: INK, size: 12 });
        return;
      }
      el('rect', { x: x0, y, width: Math.max(wdt, 1), height: bh, fill: CYAN, 'fill-opacity': 0.5, stroke: CYAN, 'stroke-width': 1.5 }, svg);
      const cy = y + bh / 2;
      line(bx(r.lo), cy, bx(r.hi), cy, { stroke: STRONG, 'stroke-width': 1.5 });
      line(bx(r.lo), cy - 5, bx(r.lo), cy + 5, { stroke: STRONG, 'stroke-width': 1.5 });
      line(bx(r.hi), cy - 5, bx(r.hi), cy + 5, { stroke: STRONG, 'stroke-width': 1.5 });
      label(Math.max(bx(r.hi), bx(r.mean), bx(0)) + 6, cy + 4, f3(r.mean), { fill: STRONG, size: 13, weight: 700 });
      label(bx(0) + 2, y + bh + 13, `range ${f3(r.lo)} to ${f3(r.hi)}`, { size: 10 });
    });
    const foot = top + rows.length * rh + 4;
    line(bx(-0.03), foot, bx(0.3), foot, { stroke: LINE, 'stroke-width': 1 });
    for (const t of [0, 0.1, 0.2, 0.3]) {
      line(bx(t), foot, bx(t), foot + 4, { stroke: LINE, 'stroke-width': 1 });
      label(bx(t), foot + 16, fmt(t), { anchor: 'middle', size: 11 });
    }
    label(bx(0.135), foot + 32, 'drop in test AUC when shuffled', { anchor: 'middle', size: 11 });
  }

  function drawImportance() {
    const r = imp();
    label(0, 16, 'Permutation importance', { fill: STRONG, weight: 700 });
    label(0, 34, `bar: mean drop over ${PERM_REPEATS} shuffles`, { size: 11 });
    label(0, 50, 'thin line: smallest to largest drop', { size: 11 });
    barRows(BAR_ORDER.map((f) => ({ name: LABEL[f], ...r[f] })), 76, 62);
    return `Bar chart of permutation importance, shuffle seed ${PERM_SEEDS[seedAt]}: ${BAR_ORDER.map((f) => `${LABEL[f]} ${f3(r[f].mean)} (range ${f3(r[f].lo)} to ${f3(r[f].hi)})`).join(', ')}.`;
  }

  function drawPD() {
    const f = pdFeature;
    const { min, max } = STUDENT_RULES[f];
    const xs = linearScale([min, max], [64, 420]);
    const ys = linearScale([0, 1], [262, 44]);
    const name = f === 'quiz' ? 'practice-quiz score' : f === 'hours' ? 'hours studied' : 'attendance (%)';
    label(0, 16, `Partial dependence on ${f === 'quiz' ? 'the quiz score' : f}`, { fill: STRONG, weight: 700 });
    axes(svg, xs, ys, { xLabel: name, yLabel: 'average chance of failing' });
    // The test students' own values, as short marks along the bottom.
    for (const row of d.test) {
      const px = xs(row[f]).toFixed(1);
      el('line', { x1: px, x2: px, y1: 262, y2: 254, stroke: MUTED, 'stroke-opacity': 0.35, 'stroke-width': 1 }, svg);
    }
    el('path', { d: pathFrom([[min, avg], [max, avg]], xs, ys), fill: 'none', stroke: VIOLET, 'stroke-width': 2, 'stroke-dasharray': '7 4' }, svg);
    const line1 = pd(f);
    el('path', { d: pathFrom(line1.grid.map((g, i) => [g, line1.values[i]]), xs, ys), fill: 'none', stroke: CYAN, 'stroke-width': 2.5 }, svg);
    label(418, ys(avg) - 8, `dashed: average prediction ${f3(avg)}`, { anchor: 'end', fill: VIOLET, size: 11 });
    label(418, 40, 'solid: partial dependence', { anchor: 'end', fill: CYAN, size: 11 });
    const v = line1.values;
    return `Line chart: partial dependence on ${name}. The average chance of failing goes from ${f2(v[0])} at ${min} to ${f2(v[v.length - 1])} at ${max}. Dashed line: the average prediction, ${f3(avg)}. Short marks along the bottom show the ${N_TEST} test students' values.`;
  }

  function drawStudent() {
    const s = shap(student);
    const nm = `Student ${STUDENT_NAMES[student]}`;
    label(0, 16, `${nm}: chance of failing ${f3(s.p)}`, { fill: STRONG, weight: 700 });
    const xs0 = 112, xs1 = 330;
    FEATURES.forEach((f, i) => {
      const y = 76 + i * 64;
      const { min, max } = STUDENT_RULES[f];
      const xs = linearScale([min, max], [xs0, xs1]);
      label(102, y + 4, LABEL[f], { anchor: 'end', fill: STRONG });
      line(xs0, y, xs1, y, { stroke: LINE, 'stroke-width': 3 });
      label(xs0, y + 20, String(min), { anchor: 'middle', size: 10 });
      label(xs1, y + 20, String(max), { anchor: 'middle', size: 10 });
      const m = mean(d.test.map((r) => r[f]));
      line(xs(m), y - 10, xs(m), y + 10, { stroke: MUTED, 'stroke-width': 2 });
      if (i === 0) label(xs(m), y - 14, 'average', { anchor: 'middle', size: 10 });
      el('circle', { cx: xs(s.x[f]), cy: y, r: 6, fill: CYAN, stroke: STRONG, 'stroke-width': 1.5 }, svg);
      label(xs1 + 8, y + 4, UNIT[f](s.x[f]), { fill: STRONG, size: 12, weight: 700 });
    });
    label(0, 290, `dot: ${nm} · tick: test average`, { size: 11 });
    label(0, 310, `average chance of failing: ${f3(avg)}`, { size: 11 });
    return `${nm}: hours ${f1(s.x.hours)}, attendance ${f1(s.x.attendance)}%, quiz ${f1(s.x.quiz)} out of 10. The model's chance of failing is ${f3(s.p)}; the average over the test students is ${f3(avg)}.`;
  }

  function drawWaterfall() {
    const s = shap(student);
    const nm = `Student ${STUDENT_NAMES[student]}`;
    label(0, 16, `${nm}: from the average to the prediction`, { fill: STRONG, weight: 700 });
    const g = el('g', {}, svg);
    waterfall(g, { x: 0, y: 34, w: W, h: 230 }).update({ base: s.base, phi: s.phi, features: FEATURES });
    label(0, 304, 'base = average prediction; 2 decimals', { size: 11 });
    label(0, 320, 'solid ▶ raises it · dashed ◀ lowers it', { size: 11 });
    return `Waterfall for ${nm}: base (the average prediction) ${f3(s.base)}, ${FEATURES.map((f) => `${f} ${signed3(s.phi[f])}`).join(', ')}, prediction ${f3(s.p)}.`;
  }

  function drawOrders() {
    const s = shap(student);
    const nm = `Student ${STUDENT_NAMES[student]}`;
    const rows = orderTable(s);
    label(0, 16, `${nm}: each input's effect as it joins`, { fill: STRONG, weight: 700 });
    const cols = [150, 225, 300, 385];
    const head = 46;
    label(0, head, 'order', { fill: INK, size: 11 });
    ['hours', 'attend.', 'quiz', 'total'].forEach((t, i) => label(cols[i], head, t, { anchor: 'end', fill: INK, size: 11 }));
    line(0, head + 7, 400, head + 7, { stroke: LINE, 'stroke-width': 1 });
    rows.forEach((r, k) => {
      const y = head + 26 + k * 25;
      label(0, y, r.order.map((f) => SHORT[f]).join(' → '), { fill: STRONG, size: 12 });
      FEATURES.forEach((f, i) => label(cols[i], y, signed3(r.step[f]), { anchor: 'end', fill: STRONG, size: 12 }));
      label(cols[3], y, signed3(r.total), { anchor: 'end', fill: MUTED, size: 12 });
    });
    const yAvg = head + 26 + rows.length * 25 + 8;
    line(0, yAvg - 17, 400, yAvg - 17, { stroke: LINE, 'stroke-width': 1 });
    label(0, yAvg, 'mean = φ', { fill: CYAN, size: 12, weight: 700 });
    FEATURES.forEach((f, i) => label(cols[i], yAvg, signed3(s.phi[f]), { anchor: 'end', fill: CYAN, size: 12, weight: 700 }));
    label(cols[3], yAvg, signed3(FEATURES.reduce((u, f) => u + s.phi[f], 0)), { anchor: 'end', fill: CYAN, size: 12, weight: 700 });
    label(0, yAvg + 26, 'H hours · A attendance · Q quiz', { size: 11 });
    label(0, yAvg + 42, `prediction − average = ${f3(s.p)} − ${f3(s.base)} = ${signed3(s.p - s.base)}`, { size: 11, fill: INK });
    return `Table for ${nm}: for each of the ${ORDERS.length} orders, how much each input moves the average prediction as it joins. Every row totals ${signed3(s.p - s.base)}. The means, the Shapley values: ${FEATURES.map((f) => `${f} ${signed3(s.phi[f])}`).join(', ')}.`;
  }

  function drawCopy() {
    label(0, 16, 'With a near-copy of hours added', { fill: STRONG, weight: 700 });
    if (!res) {
      label(220, 150, 'refitting and shuffling…', { anchor: 'middle' });
      return 'The model with the copy is being fitted and scored.';
    }
    const r = res.page.imp;
    label(0, 34, `bar: mean drop over ${PERM_REPEATS} shuffles`, { size: 11 });
    label(0, 50, 'dashed outline: hours with no copy', { size: 11 });
    barRows([
      { name: LABEL.quiz, ...r.quiz },
      { name: 'hours, alone', mean: res.alone, ghost: true },
      { name: LABEL.hours, ...r.hours },
      { name: LABEL.copy, ...r.copy },
      { name: LABEL.attendance, ...r.attendance },
    ], 72, 42);
    return `Bar chart of permutation importance with a near-copy of hours: quiz ${f3(r.quiz.mean)}, hours ${f3(r.hours.mean)}, hours copy ${f3(r.copy.mean)}, attendance ${f3(r.attendance.mean)}. Hours alone, with no copy, was ${f3(res.alone)}.`;
  }

  function draw() {
    svg.replaceChildren();
    if (!ready && step < 5) {
      label(220, 150, 'working out…', { anchor: 'middle' });
      svg.setAttribute('aria-label', 'The numbers are being worked out.');
      sync();
      return;
    }
    const aria = [drawImportance, drawPD, drawStudent, drawWaterfall, drawOrders, drawCopy][step]();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  const stopWork = () => { if (loop) loop.pause(); };

  // Step 6 is built on its first show, one piece per frame.
  function build() {
    if (res || !shuffler.done()) return; // the startup pieces finish first
    if (!builder) {
      builder = makeCopyBuilder();
      loop = createTrainLoop({
        step: (n) => builder.step(n),
        render: () => {},
        done: () => builder.done(),
        onStop: () => {
          if (!builder.done()) return;
          res = builder.result();
          fill(copyValues(res));
          if (step === 5) {
            draw();
            announce('The model with the copy is fitted and scored.');
          }
        },
      });
    }
    loop.start();
  }
  doc.addEventListener('visibilitychange', () => {
    if (doc.hidden) return;
    if (step === 5 && loop && !res) loop.start();
    if (!shuffler.done()) shuffleLoop.start();
  });

  shuffleBtn.addEventListener('click', () => {
    if (step !== 0) return;
    stopWork();
    seedAt = (seedAt + 1) % PERM_SEEDS.length;
    draw();
    const r = imp();
    announce(`Shuffle seed ${PERM_SEEDS[seedAt]}: ${BAR_ORDER.map((f) => `${LABEL[f]} ${f3(r[f].mean)}`).join(', ')}.`);
  });
  inputMenu.sel.addEventListener('change', () => {
    stopWork();
    pdFeature = FEATURES.includes(inputMenu.sel.value) ? inputMenu.sel.value : 'hours';
    if (step !== 1) return;
    draw();
    announce(svg.getAttribute('aria-label'));
  });
  studentMenu.sel.addEventListener('change', () => {
    stopWork();
    const k = Number(studentMenu.sel.value);
    student = k >= 0 && k < STUDENT_ROWS.length ? k : 0;
    fill(liveValues(student));
    if (step < 2 || step > 4) return;
    draw();
    announce(svg.getAttribute('aria-label'));
  });

  return {
    count: 6,
    show(i) {
      stopWork();
      step = i;
      if (i === 5) build();
      draw();
      if (!shuffler.done()) shuffleLoop.start();
    },
  };
}
