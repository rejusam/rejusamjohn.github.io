// Lesson L8.3, "Leakage and honest scores": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l8-data-leakage.test.mjs); the DOM is
// only touched inside createStage. Every score comes from practice.js (leakageSteps, the same
// pieces leakageRuns runs, and auc), every number in the page's text from pageValues and
// leakValues. Text goes in with textContent only.

import {
  N_TRAIN, N_TEST, LEAK_SEED, LEAK_SEED_COUNT, LEAK_NOISE_COLS, LEAK_K, LEAK_SELECT_N,
  LEAK_TERMS, LEAK_STABLE_TERMS, LEAK_TERM_DRIFT, LEAK_RESIT,
  leakageSteps, auc, splitRows,
} from '../assets/practice.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { el, linearScale } from '../assets/plot.js';

// The three mistakes, in step order (steps 2, 3 and 4), and practice.js's name for each.
export const SCENARIOS = ['select', 'answer', 'time'];
// Seeds 1 … LEAK_SEED_COUNT, for the select scenario's average fixed score (step 2).
export const SEEDS = Array.from({ length: LEAK_SEED_COUNT }, (_, i) => i + 1);
// Rows per term in the time scenario (practice.js: (N_TRAIN + N_TEST) / LEAK_TERMS).
export const TERM_N = (N_TRAIN + N_TEST) / LEAK_TERMS;
// practice.js's seed offsets for each scenario's students (stated in About the data).
export const OFFSETS = { select: 100, answerTrain: 200, answerTest: 201, termFirst: 300, split: 400 };

// ---- pure helpers ---------------------------------------------------------------------

// The work, one piece per step(1): the page seed's full run (all three mistakes), then the
// select scenario's fixed side for every other seed. Each piece is one yield of leakageSteps.
export function makeLeakBuilder() {
  const queue = [{ seed: LEAK_SEED, it: leakageSteps({ seed: LEAK_SEED }), full: true }];
  for (const seed of SEEDS) if (seed !== LEAK_SEED) queue.push({ seed, it: leakageSteps({ seed }), full: false });
  const total = 7 + 2 * (queue.length - 1);
  let done = 0;
  let runs = null;
  const honest = {};
  const scoreHonest = (seed, r) => { honest[seed] = auc(r.select.honest.y, r.select.honest.p); };
  return {
    total,
    count: () => done,
    done: () => queue.length === 0,
    step(n) {
      for (let k = 0; k < n && queue.length; k++) {
        const job = queue[0];
        const r = job.it.next();
        done++;
        if (job.full) {
          if (r.done) { runs = r.value; scoreHonest(job.seed, runs); queue.shift(); }
        } else if (r.value.select.honest) { scoreHonest(job.seed, r.value); queue.shift(); }
      }
    },
    result() {
      if (queue.length) return null;
      const scen = {};
      for (const k of SCENARIOS) {
        scen[k] = { leaky: auc(runs[k].leaky.y, runs[k].leaky.p), honest: auc(runs[k].honest.y, runs[k].honest.p) };
      }
      return { runs, scen, honestBySeed: SEEDS.map((s) => honest[s]) };
    },
  };
}

let cache = null;
// The finished build, all at once (tests and anything that needs it synchronously).
export function lessonResult() {
  if (cache) return cache;
  const b = makeLeakBuilder();
  while (!b.done()) b.step(1);
  cache = b.result();
  return cache;
}

// Scores worked out from given runs (tests use this to nudge the scores).
export function scoresFrom(runs, honestBySeed) {
  const scen = {};
  for (const k of SCENARIOS) {
    scen[k] = { leaky: auc(runs[k].leaky.y, runs[k].leaky.p), honest: auc(runs[k].honest.y, runs[k].honest.p) };
  }
  return { runs, scen, honestBySeed };
}

// How many of each term's TERM_N rows the random split puts in the test set. The split
// depends only on the number of rows and its seed, so splitting the term labels gives the
// same choice of rows as practice.js's split of the students.
export function termTestCounts(seed = LEAK_SEED) {
  const labels = [];
  for (let t = 0; t < LEAK_TERMS; t++) for (let i = 0; i < TERM_N; i++) labels.push(t);
  const { test } = splitRows(labels, N_TEST / labels.length, seed + OFFSETS.split);
  const counts = Array(LEAK_TERMS).fill(0);
  for (const t of test) counts[t]++;
  return counts;
}

// The share of the practice-quiz score's fail/pass gap left in term `term` (1-based), as
// practice.js draws the terms: the link moves by LEAK_TERM_DRIFT per term after
// LEAK_STABLE_TERMS, and the quiz's gap is scaled by max(0, 1 − link).
export const quizGapLeft = (term) => Math.max(0, 1 - LEAK_TERM_DRIFT * Math.max(0, term - LEAK_STABLE_TERMS));
// The first term whose link has moved, and the first whose quiz gap is gone.
export const FIRST_LATE = LEAK_STABLE_TERMS + 1;
export const QUIZ_GONE = Array.from({ length: LEAK_TERMS }, (_, i) => i + 1).find((t) => quizGapLeft(t) === 0);

// ---- formatting -------------------------------------------------------------------------

export const f3 = (v) => v.toFixed(3);
export const pct0 = (v) => `${Math.round(100 * v)}%`;

const mean = (xs) => xs.reduce((u, x) => u + x, 0) / xs.length;

// ---- values written into the page ---------------------------------------------------

// The values that need no model: cheap, written at load.
export function pageValues() {
  const counts = termTestCounts();
  const v = {
    'n-train': String(N_TRAIN),
    'n-test': String(N_TEST),
    'noise-cols': String(LEAK_NOISE_COLS),
    'keep-k': String(LEAK_K),
    'sel-n': String(LEAK_SELECT_N),
    'sel-half': String(LEAK_SELECT_N / 2),
    'resit-fail': pct0(LEAK_RESIT.fail),
    'resit-pass': pct0(LEAK_RESIT.pass),
    'terms': String(LEAK_TERMS),
    'term-n': String(TERM_N),
    'stable-terms': String(LEAK_STABLE_TERMS),
    'first-late': String(FIRST_LATE),
    'quiz-gone': String(QUIZ_GONE),
    'quiz-left-late': pct0(quizGapLeft(FIRST_LATE)),
    'time-train': String(LEAK_STABLE_TERMS * TERM_N),
    'time-test': String((LEAK_TERMS - LEAK_STABLE_TERMS) * TERM_N),
    'leak-seed': String(LEAK_SEED),
    'seed-count': String(LEAK_SEED_COUNT),
    'seed-sel': String(LEAK_SEED + OFFSETS.select),
    'seed-sel-first': String(SEEDS[0] + OFFSETS.select),
    'seed-sel-last': String(SEEDS[SEEDS.length - 1] + OFFSETS.select),
    'seed-ans-train': String(LEAK_SEED + OFFSETS.answerTrain),
    'seed-ans-test': String(LEAK_SEED + OFFSETS.answerTest),
    'seed-term-first': String(LEAK_SEED + OFFSETS.termFirst),
    'seed-term-last': String(LEAK_SEED + OFFSETS.termFirst + LEAK_TERMS - 1),
    'seed-split': String(LEAK_SEED + OFFSETS.split),
  };
  counts.forEach((c, t) => { v[`term-test-${t + 1}`] = String(c); });
  return v;
}

// The scores, once the build has finished.
export function leakValues(res = lessonResult()) {
  const { scen, honestBySeed } = res;
  const selTest = res.runs.select.honest.y;
  return {
    'sel-leaky': f3(scen.select.leaky),
    'sel-honest': f3(scen.select.honest),
    'ans-leaky': f3(scen.answer.leaky),
    'ans-honest': f3(scen.answer.honest),
    'time-leaky': f3(scen.time.leaky),
    'time-honest': f3(scen.time.honest),
    'sel-mean': f3(mean(honestBySeed)),
    'sel-min': f3(Math.min(...honestBySeed)),
    'sel-max': f3(Math.max(...honestBySeed)),
    'sel-test-fails': String(selTest.reduce((u, y) => u + y, 0)),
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

// How each version is drawn: the mistake dashed violet, the fix solid cyan.
const LOOK = {
  leaky: { stroke: VIOLET, fill: VIOLET, 'fill-opacity': 0.4, 'stroke-dasharray': '5 3', 'stroke-width': 1.5 },
  honest: { stroke: CYAN, fill: CYAN, 'fill-opacity': 0.5, 'stroke-width': 1.5 },
};

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  void reduced; // nothing on this page animates
  const doc = svg.ownerDocument;
  let step = 0;
  let fixed = false;
  let res = null;      // the finished build
  let builder = null;
  let loop = null;

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };
  const base = pageValues();
  fill(base);

  svg.setAttribute('role', 'img');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- controls: "With the mistake" / "Fixed"
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const group = mk('div');
  group.setAttribute('role', 'group');
  group.setAttribute('aria-label', 'which version to show');
  Object.assign(group.style, { display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: '6px' });
  const leakyBtn = mk('button', { type: 'button', textContent: 'With the mistake' });
  const fixedBtn = mk('button', { type: 'button', textContent: 'Fixed' });
  group.append(leakyBtn, fixedBtn);
  controls.append(group);

  function sync() {
    group.style.display = step >= 1 && step <= 3 ? '' : 'none';
    leakyBtn.setAttribute('aria-pressed', String(!fixed));
    fixedBtn.setAttribute('aria-pressed', String(fixed));
  }

  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 12, weight = 400 } = {}) =>
    el('text', { class: 'stage-text', x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, svg);
  const box = (x, y, w, h, look) => el('rect', { x, y, width: w, height: h, rx: 3, ...look }, svg);
  const line = (x1, y1, x2, y2, attrs = {}) => el('line', { x1, y1, x2, y2, stroke: MUTED, 'stroke-width': 1.5, ...attrs }, svg);
  const arrow = (x1, y1, x2, y2, colour = MUTED) => {
    line(x1, y1, x2, y2, { stroke: colour });
    const a = Math.atan2(y2 - y1, x2 - x1);
    const p = (r, t) => `${x2 - r * Math.cos(a + t)},${y2 - r * Math.sin(a + t)}`;
    el('polygon', { points: `${x2},${y2} ${p(8, 0.45)} ${p(8, -0.45)}`, fill: colour }, svg);
  };

  // ---- pairs of bars: test AUC with the mistake (dashed violet) and fixed (solid cyan)
  const ys = linearScale([0, 1], [262, 80]);
  // The coin-toss line; its key sits at (kx, ky), away from the bars' printed values.
  function coinLine(x0, x1, kx, ky, { anchor = 'middle', split = false } = {}) {
    line(x0, ys(0.5), x1, ys(0.5), { stroke: MUTED, 'stroke-dasharray': '2 4' });
    if (split) {
      label(kx, ky, 'dotted line:', { anchor, size: 11 });
      label(kx, ky + 15, '0.5, coin toss', { anchor, size: 11 });
    } else label(kx, ky, 'dotted: 0.5, coin toss', { anchor, size: 11 });
  }
  function bar(x, w, v, kind, { mark = false } = {}) {
    box(x, ys(v), w, ys(0) - ys(v), { ...LOOK[kind], 'stroke-width': mark ? 3 : LOOK[kind]['stroke-width'] });
    label(x + w / 2, ys(v) - 6, f3(v), { anchor: 'middle', fill: STRONG, size: 13, weight: 700 });
  }
  function pair(x, k, { mark = null, names = true } = {}) {
    const s = res.scen[k];
    bar(x, 40, s.leaky, 'leaky', { mark: mark === 'leaky' });
    bar(x + 62, 40, s.honest, 'honest', { mark: mark === 'honest' });
    if (names) {
      label(x + 20, 280, 'mistake', { anchor: 'middle', fill: VIOLET });
      label(x + 82, 280, 'fixed', { anchor: 'middle', fill: CYAN });
      if (mark) label(mark === 'leaky' ? x + 20 : x + 82, 298, '▲ shown', { anchor: 'middle', fill: STRONG, size: 11 });
    }
  }
  function bars(k) {
    const x = 316;
    label(x + 51, 30, 'test AUC', { anchor: 'middle', fill: STRONG, weight: 700 });
    line(x - 6, ys(0), x + 106, ys(0), { stroke: LINE });
    if (!res) {
      label(x + 50, 150, 'working out', { anchor: 'middle' });
      label(x + 50, 166, 'the scores…', { anchor: 'middle' });
      return;
    }
    coinLine(x - 6, x + 106, x + 51, 46, { split: true });
    pair(x, k, { mark: fixed ? 'honest' : 'leaky' });
  }

  const v = base;
  const scoreWords = (k) => (res ? `Test AUC with the mistake ${f3(res.scen[k].leaky)}, fixed ${f3(res.scen[k].honest)}.` : 'The scores are being worked out.');

  // Step 1: the honest way.
  function drawHonest() {
    label(0, 16, 'An honest test', { fill: STRONG, weight: 700 });
    box(20, 46, 170, 84, { fill: 'none', stroke: CYAN, 'stroke-width': 2 });
    label(105, 80, 'training rows', { anchor: 'middle', fill: STRONG, size: 13, weight: 700 });
    label(105, 100, `${v['n-train']} students`, { anchor: 'middle', fill: INK });
    arrow(190, 88, 262, 88);
    label(226, 80, 'fit', { anchor: 'middle' });
    box(264, 60, 120, 56, { fill: 'none', stroke: STRONG, 'stroke-width': 1.5 });
    label(324, 93, 'model', { anchor: 'middle', fill: STRONG, size: 13, weight: 700 });
    line(10, 160, 430, 160, { stroke: MUTED, 'stroke-dasharray': '6 4' });
    label(10, 152, 'test rows never reach training', { size: 11 });
    box(20, 188, 170, 84, { fill: 'none', stroke: VIOLET, 'stroke-width': 2, 'stroke-dasharray': '6 4' });
    label(105, 222, 'test rows', { anchor: 'middle', fill: STRONG, size: 13, weight: 700 });
    label(105, 240, `${v['n-test']} students`, { anchor: 'middle', fill: INK });
    label(105, 258, 'kept apart', { anchor: 'middle', fill: INK });
    arrow(324, 116, 324, 196);
    arrow(190, 230, 262, 230);
    box(264, 200, 120, 56, { fill: 'none', stroke: STRONG, 'stroke-width': 1.5 });
    label(324, 226, 'score once', { anchor: 'middle', fill: STRONG, weight: 700 });
    label(324, 244, 'test AUC', { anchor: 'middle' });
    return `Diagram: the model is fitted on ${v['n-train']} training students. ${v['n-test']} test students are kept apart, below a dashed line that nothing crosses into training, and are used once to score the model with the test AUC.`;
  }

  // Step 2: choosing columns.
  function drawSelect() {
    const all = !fixed;
    label(0, 16, all ? `Columns chosen on all ${v['sel-n']} rows` : `Columns chosen on the ${v['sel-half']} training rows`, { fill: STRONG, weight: 700 });
    const x = 40, top = 52, mid = 157, bot = 262;
    box(x, top, 90, mid - top, { fill: CYAN, 'fill-opacity': 0.18, stroke: CYAN, 'stroke-width': 1.5 });
    box(x, mid, 90, bot - mid, { fill: VIOLET, 'fill-opacity': 0.14, stroke: VIOLET, 'stroke-width': 1.5, 'stroke-dasharray': '5 3' });
    label(x + 45, 100, 'training', { anchor: 'middle', fill: STRONG });
    label(x + 45, 118, `${v['sel-half']} rows`, { anchor: 'middle', fill: INK });
    label(x + 45, 205, 'test', { anchor: 'middle', fill: STRONG });
    label(x + 45, 223, `${v['sel-half']} rows`, { anchor: 'middle', fill: INK });
    // The bracket: the rows used to choose the columns.
    const b1 = all ? bot : mid;
    el('path', { d: `M ${x - 6} ${top} H ${x - 16} V ${b1} H ${x - 6}`, fill: 'none', stroke: STRONG, 'stroke-width': 2.5 }, svg);
    const tx = 150;
    label(tx, 70, `${v['noise-cols']} noise`, { fill: INK });
    label(tx, 88, 'columns; keep', { fill: INK });
    label(tx, 106, `the ${v['keep-k']} that`, { fill: INK });
    label(tx, 124, 'match fail best', { fill: INK });
    label(tx, 160, 'bracket: rows', { fill: STRONG });
    label(tx, 178, 'used to choose', { fill: STRONG });
    label(tx, 214, 'test rows', { fill: all ? VIOLET : CYAN });
    label(tx, 232, all ? 'helped choose' : 'took no part', { fill: all ? VIOLET : CYAN });
    bars('select');
    return `${all ? `With the mistake: ${v['keep-k']} of ${v['noise-cols']} noise columns chosen on all ${v['sel-n']} rows, test rows included.` : `Fixed: ${v['keep-k']} of ${v['noise-cols']} noise columns chosen on the ${v['sel-half']} training rows only.`} ${scoreWords('select')}`;
  }

  // Step 3: a column that records the answer.
  function drawAnswer() {
    const inc = !fixed;
    label(0, 16, inc ? 'Inputs include "resit booked"' : '"Resit booked" left out', { fill: STRONG, weight: 700 });
    const names = ['hours', 'attendance', 'quiz', 'resit booked'];
    names.forEach((n, i) => {
      const y = 50 + i * 40;
      const isResit = i === 3;
      const used = !isResit || inc;
      box(20, y, 130, 30, used
        ? { fill: CYAN, 'fill-opacity': 0.15, stroke: CYAN, 'stroke-width': 1.5 }
        : { fill: 'none', stroke: MUTED, 'stroke-width': 1.5, 'stroke-dasharray': '4 3' });
      label(85, y + 20, n, { anchor: 'middle', fill: used ? STRONG : MUTED });
      if (used) arrow(150, y + 15, 212, 125, MUTED);
      else label(160, y + 20, '✗ left out', { fill: MUTED });
    });
    box(214, 105, 72, 40, { fill: 'none', stroke: STRONG, 'stroke-width': 1.5 });
    label(250, 130, 'model', { anchor: 'middle', fill: STRONG, weight: 700 });
    label(20, 230, 'resit booked: recorded', { fill: INK });
    label(20, 246, 'after the result', { fill: INK });
    label(20, 270, `booked: ${v['resit-fail']} chance if failed,`, { size: 11 });
    label(20, 286, `${v['resit-pass']} if passed`, { size: 11 });
    bars('answer');
    return `${inc ? 'With the mistake: the model uses hours, attendance, quiz and resit booked, a column recorded after the result.' : 'Fixed: resit booked is left out; the model uses hours, attendance and quiz.'} ${scoreWords('answer')}`;
  }

  // Step 4: shuffled time.
  function drawTime() {
    const rand = !fixed;
    label(0, 16, rand ? 'A random split of the terms' : 'Earlier terms train, later test', { fill: STRONG, weight: 700 });
    const counts = rand ? termTestCounts() : Array.from({ length: Number(v.terms) }, (_, t) => (t < LEAK_STABLE_TERMS ? 0 : TERM_N));
    const top = 74, h = 170, w = 40;
    const yh = (n) => (h * n) / TERM_N;
    // Bracket over the terms where the quiz tells less.
    const xFirst = 16 + (FIRST_LATE - 1) * 52;
    el('path', { d: `M ${xFirst} ${top - 8} V ${top - 14} H ${16 + (LEAK_TERMS - 1) * 52 + w} V ${top - 8}`, fill: 'none', stroke: STRONG, 'stroke-width': 1.5 }, svg);
    label(xFirst + 46, top - 20, 'quiz tells less', { anchor: 'middle', fill: STRONG, size: 11 });
    counts.forEach((c, t) => {
      const x = 16 + t * 52;
      const trainH = yh(TERM_N - c);
      if (trainH > 0) box(x, top, w, trainH, { fill: CYAN, 'fill-opacity': 0.4, stroke: CYAN, 'stroke-width': 1.5 });
      if (c > 0) box(x, top + trainH, w, yh(c), { fill: VIOLET, 'fill-opacity': 0.3, stroke: VIOLET, 'stroke-width': 1.5, 'stroke-dasharray': '5 3' });
      if (c > 0) label(x + w / 2, top + trainH + yh(c) / 2 + 4, String(c), { anchor: 'middle', fill: STRONG, size: 12, weight: 700 });
      label(x + w / 2, top + h + 18, String(t + 1), { anchor: 'middle', fill: INK, size: 11 });
    });
    label(16, 284, `terms 1 to ${LEAK_TERMS}, in order`, { fill: INK, size: 11 });
    label(16, 300, 'solid cyan: train', { fill: CYAN, size: 11 });
    label(16, 316, `dashed violet: test (rows of ${TERM_N})`, { fill: VIOLET, size: 11 });
    bars('time');
    return `${rand ? `With the mistake: a random split puts test rows in every term (${counts.join(', ')} of ${TERM_N} in terms 1 to ${LEAK_TERMS}).` : `Fixed: terms 1 to ${LEAK_STABLE_TERMS} train, terms ${FIRST_LATE} and ${LEAK_TERMS} test.`} The quiz tells less from term ${FIRST_LATE}. ${scoreWords('time')}`;
  }

  // Step 5: all three pairs.
  function drawSummary() {
    label(0, 16, 'Test AUC: mistake against fixed', { fill: STRONG, weight: 700 });
    line(14, ys(0), 430, ys(0), { stroke: LINE });
    if (!res) {
      label(220, 150, 'working out the scores…', { anchor: 'middle' });
      return 'The scores are being worked out.';
    }
    coinLine(14, 430, 430, 40, { anchor: 'end' });
    const names = [['choose on', 'all rows'], ['resit', 'booked'], ['random', 'split']];
    SCENARIOS.forEach((k, i) => {
      const x = 30 + i * 140;
      pair(x, k, { names: false });
      label(x + 50, 282, names[i][0], { anchor: 'middle', fill: INK });
      label(x + 50, 298, names[i][1], { anchor: 'middle', fill: INK });
    });
    label(14, 322, 'dashed violet: mistake', { fill: VIOLET, size: 11 });
    label(240, 322, 'solid cyan: fixed', { fill: CYAN, size: 11 });
    const s = res.scen;
    return `Bar chart of test AUC. Choosing columns on all rows ${f3(s.select.leaky)}, fixed ${f3(s.select.honest)}. Resit booked included ${f3(s.answer.leaky)}, left out ${f3(s.answer.honest)}. Random split ${f3(s.time.leaky)}, earlier to later ${f3(s.time.honest)}.`;
  }

  function draw() {
    svg.replaceChildren();
    const aria = [drawHonest, drawSelect, drawAnswer, drawTime, drawSummary][step]();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  // Built on the first show of step 2 or later, one piece per frame.
  function build() {
    if (res) return;
    if (!builder) {
      builder = makeLeakBuilder();
      loop = createTrainLoop({
        step: (n) => builder.step(n),
        render: () => {},
        done: () => builder.done(),
        onStop: () => {
          if (!builder.done()) return;
          res = builder.result();
          fill(leakValues(res));
          if (step >= 1) {
            draw();
            announce('The scores are worked out.');
          }
        },
      });
    }
    loop.start();
  }
  doc.addEventListener('visibilitychange', () => {
    if (!doc.hidden && step >= 1 && loop && !res) loop.start();
  });

  const choose = (isFixed) => {
    if (step < 1 || step > 3) return; // the switch shows only on steps 2–4
    fixed = isFixed;
    draw();
    const k = SCENARIOS[step - 1];
    const score = res ? ` Test AUC ${f3(fixed ? res.scen[k].honest : res.scen[k].leaky)}.` : '';
    announce(`${fixed ? 'Fixed' : 'With the mistake'}.${score}`);
  };
  leakyBtn.addEventListener('click', () => choose(false));
  fixedBtn.addEventListener('click', () => choose(true));

  return {
    count: 5,
    show(i) {
      if (loop) loop.pause();
      step = i;
      // Each mistake step arrives showing the mistake, as its text describes.
      fixed = false;
      if (i >= 1) build();
      draw();
    },
  };
}
