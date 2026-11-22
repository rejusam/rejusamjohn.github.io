// Lesson L8.5, "Fairness": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l8-fairness.test.mjs); the DOM is
// only touched inside createStage. Every score and rate comes from practice.js (makeGroups,
// groupRates, thresholdForFPR, reliabilityBins), every number in the page's text from
// pageValues and seedValues. Text goes in with textContent only.

import {
  FAIR_BASE_A, FAIR_BASE_B, FAIR_N, FAIR_SEED, FAIR_THRESHOLD, FAIR_SPREAD,
  makeGroups, groupRates, thresholdForFPR, reliabilityBins,
} from '../assets/practice.js';
import { binRadius, confusionGrid } from '../assets/practice-view.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { el, linearScale, axes, pathFrom } from '../assets/plot.js';

// The two base-rate sliders: the share of a group set to fail, from BASE_MIN to BASE_MAX.
export const BASE_MIN = 0.05;
export const BASE_MAX = 0.6;
export const BASE_STEP = 0.05;
export const BASES = Array.from({ length: Math.round((BASE_MAX - BASE_MIN) / BASE_STEP) + 1 },
  (_, k) => Number((BASE_MIN + k * BASE_STEP).toFixed(2)));
// Step 5's button sets both sliders to this base rate.
export const EQUAL_BASE = 0.3;
// Step 5's note: the lowest equal setting, where few students are flagged.
export const LOW_BASE = BASE_MIN;
// "Over SEED_COUNT seeds" sentences use draw seeds 1 … SEED_COUNT; the page shows FAIR_SEED.
export const SEED_COUNT = 20;
export const SEEDS = Array.from({ length: SEED_COUNT }, (_, i) => i + 1);

const snap = (v) => {
  const k = Math.round((Number(v) - BASE_MIN) / BASE_STEP);
  return BASES[Math.min(BASES.length - 1, Math.max(0, Number.isFinite(k) ? k : 0))];
};
export const tidyBase = snap;

// ---- pure helpers ---------------------------------------------------------------------

// One group's scores and outcomes at a base rate. Group A's draws use mulberry32(seed),
// group B's mulberry32(seed + 1) (inside makeGroups), and neither depends on the other's
// slider, so each is worked out alone and kept.
const memo = new Map();
export function groupAt(which, base, seed = FAIR_SEED) {
  const key = `${which} ${base} ${seed}`;
  if (!memo.has(key)) {
    const g = makeGroups({ baseA: base, baseB: base, n: FAIR_N, seed });
    memo.set(key, g[which]);
  }
  return memo.get(key);
}

const mean = (xs) => xs.reduce((u, x) => u + x, 0) / xs.length;

// Count-weighted gap between each reliability dot and the diagonal: Σ n·|meanP − observed| / N.
export function weightedGap(bins) {
  const live = bins.filter((b) => b.n > 0);
  const n = live.reduce((u, b) => u + b.n, 0);
  return live.reduce((u, b) => u + b.n * Math.abs(b.meanP - b.observed), 0) / n;
}

// Both groups at the given base rates (and seed): one threshold (FAIR_THRESHOLD for both), and
// own thresholds (group A keeps FAIR_THRESHOLD; group B gets the lowest threshold whose false
// positive rate is at most group A's). scores (tests only) replaces the drawn scores.
export function stateAt(baseA, baseB, { seed = FAIR_SEED, scores = null } = {}) {
  const A = groupAt('A', baseA, seed);
  const B = groupAt('B', baseB, seed);
  const pA = scores ? scores.A : A.p;
  const pB = scores ? scores.B : B.p;
  const oneA = groupRates(A.y, pA, FAIR_THRESHOLD);
  const oneB = groupRates(B.y, pB, FAIR_THRESHOLD);
  let tB = oneA.fpr === null ? null : thresholdForFPR(B.y, pB, oneA.fpr);
  if (tB === null) tB = FAIR_THRESHOLD; // no passes in a group: nothing to match
  const ownB = groupRates(B.y, pB, tB);
  return {
    baseA, baseB, seed,
    A: { y: A.y, p: pA, one: oneA, own: oneA, t: FAIR_THRESHOLD },
    B: { y: B.y, p: pB, one: oneB, own: ownB, t: tB },
  };
}

// Reliability bins and the weighted gap for each group (step 1's picture).
export function reliabilityAt(s) {
  const out = {};
  for (const k of ['A', 'B']) {
    const bins = reliabilityBins(s[k].y, s[k].p);
    out[k] = { bins, gap: weightedGap(bins) };
  }
  return out;
}

// The three factors of FPR = p/(1 − p) · (1 − PPV)/PPV · (1 − FNR), from one group's counts.
// A factor whose denominator is 0 is null, and so is the product.
export function identityRow(r) {
  const odds = r.fp + r.tn === 0 ? null : (r.tp + r.fn) / (r.fp + r.tn);
  const ppvFactor = r.ppv === null || r.ppv === 0 ? null : (1 - r.ppv) / r.ppv;
  const recall = r.fnr === null ? null : 1 - r.fnr;
  const product = odds === null || ppvFactor === null || recall === null ? null : odds * ppvFactor * recall;
  return { odds, ppvFactor, recall, product, fpr: r.fpr };
}

// The largest gap between the groups in FPR, FNR and PPV for one rule ('one' or 'own').
export function maxGap(s, rule) {
  const a = s.A[rule];
  const b = s.B[rule];
  return Math.max(Math.abs(a.fpr - b.fpr), Math.abs(a.fnr - b.fnr), Math.abs(a.ppv - b.ppv));
}

// One seed's story numbers: at the starting base rates (both rules) and at EQUAL_BASE each.
export function seedStory(seed) {
  const s = stateAt(FAIR_BASE_A, FAIR_BASE_B, { seed });
  const e = stateAt(EQUAL_BASE, EQUAL_BASE, { seed });
  return {
    seed,
    oneFprGap: s.B.one.fpr - s.A.one.fpr,
    oneFnrGap: s.A.one.fnr - s.B.one.fnr,
    ownFnrGap: Math.abs(s.B.own.fnr - s.A.own.fnr),
    ownPpvGap: s.B.own.ppv - s.A.own.ppv,
    equalGap: maxGap(e, 'one'),
  };
}

// The seeds' stories, one seed per step(1) (a few milliseconds each).
export function makeSeedBuilder() {
  const out = [];
  return {
    total: SEEDS.length,
    count: () => out.length,
    done: () => out.length === SEEDS.length,
    step(n) { for (let k = 0; k < n && out.length < SEEDS.length; k++) out.push(seedStory(SEEDS[out.length])); },
    result: () => (out.length === SEEDS.length ? out : null),
  };
}
let seedCache = null;
export function seedResult() {
  if (seedCache) return seedCache;
  const b = makeSeedBuilder();
  while (!b.done()) b.step(1);
  seedCache = b.result();
  return seedCache;
}

// Every slider pair the page offers (cached groups, so cheap once the groups are drawn):
// the largest one-threshold PPV gap and where it is, and the largest gap at each equal setting.
// SMALL_GAP splits the equal settings into "chance gaps grow" (above it) and the rest.
export const SMALL_GAP = 0.05;
export function sweep() {
  // One-threshold rates only (no per-group threshold search), so this stays cheap.
  const one = {};
  for (const k of ['A', 'B']) {
    for (const b of BASES) {
      const g = groupAt(k, b);
      one[`${k} ${b}`] = groupRates(g.y, g.p, FAIR_THRESHOLD);
    }
  }
  let worst = { gap: -1 };
  for (const x of BASES) {
    for (const y of BASES) {
      const gap = Math.abs(one[`A ${x}`].ppv - one[`B ${y}`].ppv);
      if (gap > worst.gap) worst = { gap, baseA: x, baseB: y };
    }
  }
  const equal = BASES.map((b) => {
    const a = one[`A ${b}`];
    const c = one[`B ${b}`];
    return { base: b, gap: Math.max(Math.abs(a.fpr - c.fpr), Math.abs(a.fnr - c.fnr), Math.abs(a.ppv - c.ppv)) };
  });
  const lowTop = Math.max(...equal.filter((e) => e.gap > SMALL_GAP).map((e) => e.base));
  return {
    worst,
    equal,
    lowTop,
    lowMax: Math.max(...equal.filter((e) => e.base <= lowTop).map((e) => e.gap)),
    highMax: Math.max(...equal.filter((e) => e.base > lowTop).map((e) => e.gap)),
  };
}
export function sweepValues(w = sweep()) {
  return {
    'ppv-worst-gap': f3(w.worst.gap),
    'ppv-worst-a': pct0(w.worst.baseA),
    'ppv-worst-b': pct0(w.worst.baseB),
    'eq-low-top': pct0(w.lowTop),
    'eq-low-max': f3(w.lowMax),
    'eq-high-max': f3(w.highMax),
  };
}

// ---- formatting -------------------------------------------------------------------------

export const f3 = (v) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(3));
export const f2 = (v) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(2));
export const pct0 = (v) => `${Math.round(v * 100)}%`;
export const big = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
export const flagged = (r) => r.tp + r.fp;
export const fails = (r) => r.tp + r.fn;

// Why a rate is shown as "—".
export const WHY = { fpr: 'no passes', fnr: 'no fails', ppv: 'nobody flagged' };

// ---- values written into the page ---------------------------------------------------

// Everything but the seed counts: worked out at load from the starting sliders, so the text
// never follows a slider (it says "with the sliders where they start").
export function pageValues(s = stateAt(FAIR_BASE_A, FAIR_BASE_B), e = stateAt(EQUAL_BASE, EQUAL_BASE),
  low = stateAt(LOW_BASE, LOW_BASE)) {
  const rel = reliabilityAt(s);
  const idA = identityRow(s.A.own);
  const idB = identityRow(s.B.own);
  return {
    'n-group': big(FAIR_N),
    'base-a': pct0(FAIR_BASE_A),
    'base-b': pct0(FAIR_BASE_B),
    'base-min': pct0(BASE_MIN),
    'base-max': pct0(BASE_MAX),
    'fails-a': big(fails(s.A.one)),
    'fails-b': big(fails(s.B.one)),
    'gap-a': f3(rel.A.gap),
    'gap-b': f3(rel.B.gap),
    't-one': f2(FAIR_THRESHOLD),
    'one-fpr-a': f3(s.A.one.fpr),
    'one-fpr-b': f3(s.B.one.fpr),
    'one-fnr-a': f3(s.A.one.fnr),
    'one-fnr-b': f3(s.B.one.fnr),
    'one-ppv-a': f3(s.A.one.ppv),
    'one-ppv-b': f3(s.B.one.ppv),
    'fpr-ratio': (s.B.one.fpr / s.A.one.fpr).toFixed(1),
    'one-fnr-gap': f3(s.A.one.fnr - s.B.one.fnr),
    't-own-b': f3(s.B.t),
    'own-fpr-a': f3(s.A.own.fpr),
    'own-fpr-b': f3(s.B.own.fpr),
    'own-fnr-a': f3(s.A.own.fnr),
    'own-fnr-b': f3(s.B.own.fnr),
    'own-ppv-a': f3(s.A.own.ppv),
    'own-ppv-b': f3(s.B.own.ppv),
    'own-ppv-a-100': String(Math.round(100 * s.A.own.ppv)),
    'own-ppv-b-100': String(Math.round(100 * s.B.own.ppv)),
    'odds-a': f3(idA.odds),
    'odds-b': f3(idB.odds),
    'ppvf-a': f3(idA.ppvFactor),
    'ppvf-b': f3(idB.ppvFactor),
    'rec-a': f3(idA.recall),
    'rec-b': f3(idB.recall),
    'prod-a': f3(idA.product),
    'prod-b': f3(idB.product),
    'fails-b-only': big(fails(s.B.own)),
    'passes-b': big(s.B.own.fp + s.B.own.tn),
    'equal-base': pct0(EQUAL_BASE),
    'eq-fpr-a': f3(e.A.one.fpr),
    'eq-fpr-b': f3(e.B.one.fpr),
    'eq-fnr-a': f3(e.A.one.fnr),
    'eq-fnr-b': f3(e.B.one.fnr),
    'eq-ppv-a': f3(e.A.one.ppv),
    'eq-ppv-b': f3(e.B.one.ppv),
    'eq-gap': f3(maxGap(e, 'one')),
    'eq-t-b': f3(e.B.t),
    'low-base': pct0(LOW_BASE),
    'low-flag-a': String(flagged(low.A.one)),
    'low-flag-b': String(flagged(low.B.one)),
    'seed': String(FAIR_SEED),
    'seed-b': String(FAIR_SEED + 1),
    'seed-count': String(SEED_COUNT),
    'seed-first': String(SEEDS[0]),
    'spread': String(FAIR_SPREAD),
  };
}

// The "over the seeds" numbers, once every seed is worked out.
export function seedValues(runs = seedResult()) {
  return {
    'seed-one-order': String(runs.filter((r) => r.oneFprGap > 0 && r.oneFnrGap > 0).length),
    'seed-fpr-gap-min': f3(Math.min(...runs.map((r) => r.oneFprGap))),
    'seed-fnr-gap-min': f3(Math.min(...runs.map((r) => r.oneFnrGap))),
    'seed-own-fnr-max': f3(Math.max(...runs.map((r) => r.ownFnrGap))),
    'seed-own-ppv-min': f3(Math.min(...runs.map((r) => r.ownPpvGap))),
    'seed-eq-max': f3(Math.max(...runs.map((r) => r.equalGap))),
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
const RBOX = { x: 56, y: 30, w: 232, h: 232 };
const GRID_SCALE = 0.78;

// stateFor (tests only) replaces stateAt, to check how the picture shows rates that are undefined.
export function createStage(svg, { controls, reduced = false, announce = () => {}, stateFor = stateAt }) {
  void reduced; // nothing on this page animates
  const doc = svg.ownerDocument;
  let step = 0;
  let baseA = FAIR_BASE_A;
  let baseB = FAIR_BASE_B;
  let seeds = null;
  let ready = false; // the starting groups are drawn, one piece per frame, before the first picture

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };
  const state = () => stateFor(baseA, baseB);

  // Startup in the background, one piece per frame so no task is long: the three slider
  // settings the text quotes, the text itself, then one seed per piece for the seed counts.
  // The spans already hold the same numbers.
  const seedBuilder = makeSeedBuilder();
  const warm = [
    () => { groupAt('A', FAIR_BASE_A); },
    () => { groupAt('B', FAIR_BASE_B); },
    () => { stateAt(FAIR_BASE_A, FAIR_BASE_B); ready = true; draw(); },
    () => { stateAt(EQUAL_BASE, EQUAL_BASE); },
    () => { stateAt(LOW_BASE, LOW_BASE); },
    () => { fill(pageValues()); },
    ...BASES.flatMap((b) => [() => { groupAt('A', b); }, () => { groupAt('B', b); }]),
    () => { fill(sweepValues()); },
    ...SEEDS.map(() => () => { seedBuilder.step(1); }),
    () => { seeds = seedBuilder.result(); fill(seedValues(seeds)); },
  ];
  let warmed = 0;
  const builder = {
    done: () => warmed === warm.length,
    // One piece per frame whatever n the loop asks for: the pieces differ in cost, so the
    // loop's own pacing (from the last frame's time) could stack a heavy one onto light ones.
    step() { if (warmed < warm.length) warm[warmed++](); },
  };
  const seedLoop = createTrainLoop({
    step: (n) => builder.step(n),
    render: () => {},
    done: () => builder.done(),
  });
  doc.addEventListener('visibilitychange', () => {
    if (!doc.hidden && !builder.done()) seedLoop.start();
  });

  svg.setAttribute('role', 'img');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const slider = (name, start) => {
    const label = mk('label');
    const input = mk('input', { type: 'range', min: BASE_MIN, max: BASE_MAX, step: BASE_STEP, value: start });
    const out = mk('output');
    out.setAttribute('aria-hidden', 'true');
    label.append(name, mk('span', { className: 'vh', textContent: ', share set to fail' }), ' ', input, ' ', out);
    return { label, input, out };
  };
  const sA = slider('group A fails', FAIR_BASE_A);
  const sB = slider('group B fails', FAIR_BASE_B);
  const bar = mk('div', { className: 'trace-buttons' });
  const resetBtn = mk('button', { type: 'button', textContent: `Back to ${pct0(FAIR_BASE_A)} and ${pct0(FAIR_BASE_B)}` });
  const equalBtn = mk('button', { type: 'button', textContent: `Set both to ${pct0(EQUAL_BASE)}` });
  bar.append(equalBtn, resetBtn);
  controls.append(sA.label, sB.label, bar);

  function sync() {
    equalBtn.style.display = step === 4 ? '' : 'none';
    for (const [s, v, g] of [[sA, baseA, 'A'], [sB, baseB, 'B']]) {
      s.input.value = String(v);
      s.out.textContent = pct0(v);
      s.input.setAttribute('aria-valuetext', `group ${g}: ${pct0(v)} set to fail`);
    }
  }

  // grow: false keeps dense text (legend, tables, keys) at the shared small size on a phone,
  // so it fits; titles and headline numbers grow (class "stage-text").
  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 12, weight = 400, grow = true } = {}) =>
    el('text', { class: grow ? 'stage-text' : undefined, x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, svg);
  const line = (x1, y1, x2, y2, attrs = {}) => el('line', { x1, y1, x2, y2, stroke: LINE, 'stroke-width': 1, ...attrs }, svg);

  // Step 1: both groups' reliability on one plot. Group A: cyan circles, solid line;
  // group B: violet squares, dashed line.
  function drawReliability(s) {
    const rel = reliabilityAt(s);
    const xs = linearScale([0, 1], [RBOX.x, RBOX.x + RBOX.w]);
    const ys = linearScale([0, 1], [RBOX.y + RBOX.h, RBOX.y]);
    label(0, 16, 'Calibration in each group', { fill: STRONG, weight: 700 });
    axes(svg, xs, ys, { xLabel: 'score (predicted chance)', yLabel: 'share who failed' });
    el('path', { d: pathFrom([[0, 0], [1, 1]], xs, ys), fill: 'none', stroke: MUTED, 'stroke-width': 1.5, 'stroke-dasharray': '2 4' }, svg);
    const nMax = Math.max(...['A', 'B'].flatMap((k) => rel[k].bins.map((b) => b.n)));
    for (const k of ['A', 'B']) {
      const live = rel[k].bins.filter((b) => b.n > 0);
      const colour = k === 'A' ? CYAN : VIOLET;
      el('path', { d: pathFrom(live.map((b) => [b.meanP, b.observed]), xs, ys), fill: 'none', stroke: colour, 'stroke-width': 2, ...(k === 'B' ? { 'stroke-dasharray': '6 4' } : {}) }, svg);
      for (const b of live) {
        const r = binRadius(b.n, nMax);
        const cx = xs(b.meanP);
        const cy = ys(b.observed);
        if (k === 'A') el('circle', { cx, cy, r, fill: CYAN, 'fill-opacity': 0.5, stroke: CYAN, 'stroke-width': 1.5 }, svg);
        else el('rect', { x: cx - r * 0.85, y: cy - r * 0.85, width: r * 1.7, height: r * 1.7, fill: VIOLET, 'fill-opacity': 0.35, stroke: VIOLET, 'stroke-width': 1.5 }, svg);
      }
    }
    const x = 304;
    el('circle', { cx: x + 6, cy: 52, r: 5, fill: CYAN, 'fill-opacity': 0.5, stroke: CYAN, 'stroke-width': 1.5 }, svg);
    label(x + 18, 56, 'group A, solid', { fill: CYAN, size: 11, grow: false });
    label(x, 74, `set to ${pct0(s.baseA)}`, { size: 11, grow: false });
    label(x, 90, `${big(fails(s.A.one))} of ${big(FAIR_N)} fail`, { fill: INK, size: 11, grow: false });
    label(x, 106, `gap ${f3(rel.A.gap)}`, { fill: INK, size: 11, grow: false });
    el('rect', { x: x + 1, y: 133, width: 10, height: 10, fill: VIOLET, 'fill-opacity': 0.35, stroke: VIOLET, 'stroke-width': 1.5 }, svg);
    label(x + 18, 142, 'group B, dashed', { fill: VIOLET, size: 11, grow: false });
    label(x, 160, `set to ${pct0(s.baseB)}`, { size: 11, grow: false });
    label(x, 176, `${big(fails(s.B.one))} of ${big(FAIR_N)} fail`, { fill: INK, size: 11, grow: false });
    label(x, 192, `gap ${f3(rel.B.gap)}`, { fill: INK, size: 11, grow: false });
    label(x, 222, 'dotted: perfectly', { size: 10, grow: false });
    label(x, 236, 'calibrated', { size: 10, grow: false });
    label(x, 254, 'dot size: students', { size: 10, grow: false });
    return `Reliability plot for both groups. Group A (set to ${pct0(s.baseA)}, ${fails(s.A.one)} of ${FAIR_N} fail): weighted gap from the diagonal ${f3(rel.A.gap)}. Group B (set to ${pct0(s.baseB)}, ${fails(s.B.one)} of ${FAIR_N} fail): weighted gap ${f3(rel.B.gap)}.`;
  }

  // Steps 2, 3 and 5: the two confusion grids and the rates under them.
  function drawGrids(s, rule) {
    // Each grid is drawn at the shared size (cell 82) and scaled by GRID_SCALE to fit two side by side.
    const cols = { A: 0, B: 232 };
    const mid = { A: cols.A + 1.9 * 82 * GRID_SCALE, B: cols.B + 1.9 * 82 * GRID_SCALE };
    for (const k of ['A', 'B']) {
      const t = rule === 'own' ? s[k].t : FAIR_THRESHOLD;
      label(cols[k], 14, `group ${k}, flag ≥ ${f3(t)}`, { fill: k === 'A' ? CYAN : VIOLET, weight: 700 });
      const g = el('g', { transform: `translate(${cols[k]} 22) scale(${GRID_SCALE})` }, svg);
      confusionGrid(g, { x: 0, y: 0, cell: 82 }).update(s[k][rule]);
    }
    const rows = [
      ['FPR', 'fpr', 'passes flagged'],
      ['FNR', 'fnr', 'fails missed'],
      ['PPV', 'ppv', 'flagged who fail'],
    ];
    const nulls = new Set();
    rows.forEach(([name, key, gloss], i) => {
      const y = 192 + i * 40;
      label(224, y, name, { anchor: 'middle', fill: INK, size: 12, weight: 700 });
      label(224, y + 17, gloss, { anchor: 'middle', size: 10, grow: false });
      for (const k of ['A', 'B']) {
        const v = s[k][rule][key];
        if (v === null) nulls.add(key);
        label(mid[k], y + 6, f3(v), { anchor: 'middle', fill: STRONG, size: 15, weight: 700 });
      }
    });
    let foot = 310;
    if (rule === 'own') {
      label(0, foot, `own thresholds: group B's chosen so its FPR is at most group A's`, { size: 11, grow: false });
      foot += 16;
    } else if (step === 4) {
      label(0, foot, `own threshold for group B to match FPR: ${f3(s.B.t)}`, { size: 11, grow: false });
      foot += 16;
    }
    if (nulls.size) label(0, foot, [...nulls].map((k) => `— ${WHY[k]}`).join(' · '), { size: 11, fill: INK, grow: false });
    const say = (k) => {
      const r = s[k][rule];
      const t = rule === 'own' ? s[k].t : FAIR_THRESHOLD;
      return `group ${k} (set to ${pct0(k === 'A' ? s.baseA : s.baseB)}), flagged at ${f3(t)} or more: caught ${big(r.tp)}, missed ${big(r.fn)}, false alarms ${big(r.fp)}, cleared ${big(r.tn)}; FPR ${f3(r.fpr)}, FNR ${f3(r.fnr)}, PPV ${f3(r.ppv)}`;
    };
    const why = nulls.size ? ` (— means ${[...nulls].map((k) => WHY[k]).join(', ')})` : '';
    return `${rule === 'own' ? 'Own threshold per group' : 'One threshold for both'}. ${say('A')}. ${say('B')}${why}.`;
  }

  // Step 4: the identity, row by row.
  function drawIdentity(s) {
    label(0, 16, 'FPR = p/(1−p) × (1−PPV)/PPV × (1−FNR)', { fill: STRONG, weight: 700, grow: false });
    label(0, 34, 'p: the share of the group who fail', { size: 11, grow: false });
    const cx = [178, 262, 318, 376, 434];
    const head = 66;
    ['p/(1−p)', '(1−PPV)/PPV', '1−FNR', 'product', 'FPR'].forEach((t, i) => label(cx[i], head, t, { anchor: 'end', fill: INK, size: 11, grow: false }));
    line(0, head + 8, 436, head + 8);
    const rows = [
      ['A', 'one', s.A.one, CYAN],
      ['B', 'one', s.B.one, VIOLET],
      ['A', 'own', s.A.own, CYAN],
      ['B', 'own', s.B.own, VIOLET],
    ];
    const out = [];
    label(0, head + 26, 'one threshold', { fill: STRONG, size: 11, weight: 700, grow: false });
    label(0, head + 116, 'own thresholds', { fill: STRONG, size: 11, weight: 700, grow: false });
    line(0, head + 98, 436, head + 98, { 'stroke-dasharray': '3 3' });
    rows.forEach(([g, rule, r, colour], i) => {
      const y = head + 50 + i * 26 + (i >= 2 ? 38 : 0);
      const id = identityRow(r);
      label(8, y, `group ${g}`, { fill: colour, size: 12, weight: 700 });
      [id.odds, id.ppvFactor, id.recall, id.product, id.fpr].forEach((v, j) => label(cx[j], y, f3(v), { anchor: 'end', fill: j === 3 || j === 4 ? STRONG : INK, size: 12, weight: j >= 3 ? 700 : 400 }));
      out.push(`group ${g}, ${rule} threshold: ${f3(id.odds)} × ${f3(id.ppvFactor)} × ${f3(id.recall)} = ${f3(id.product)}, FPR ${f3(id.fpr)}`);
    });
    const blank = rows.some(([, , r]) => Object.values(identityRow(r)).some((v) => v === null));
    if (blank) label(0, 282, '—: a factor would divide by 0 (no passes, no fails, or no flagged fails)', { size: 11, fill: INK, grow: false });
    label(0, 300, 'product: the three factors multiplied; FPR: from the counts', { size: 11, grow: false });
    label(0, 318, `sliders: group A ${pct0(s.baseA)}, group B ${pct0(s.baseB)}`, { size: 11, grow: false });
    return `Table of the identity FPR = p/(1−p) × (1−PPV)/PPV × (1−FNR). ${out.join('. ')}${blank ? '. — means a factor would divide by 0' : ''}.`;
  }

  // Step 6: both rules side by side, with the gap between the groups.
  function drawBoth(s) {
    label(0, 16, 'Both rules, for the sliders as set now', { fill: STRONG, weight: 700 });
    label(0, 34, `group A ${pct0(s.baseA)}, group B ${pct0(s.baseB)}`, { size: 11, grow: false });
    const cx = [210, 280, 350, 430];
    const head = 66;
    ['threshold', 'FPR', 'FNR', 'PPV'].forEach((t, i) => label(cx[i], head, t, { anchor: 'end', fill: INK, size: 11, grow: false }));
    line(0, head + 8, 436, head + 8);
    const out = [];
    const nulls = new Set();
    [['one threshold', 'one'], ['own thresholds', 'own']].forEach(([title, rule], b) => {
      const y0 = head + 30 + b * 108;
      label(0, y0, title, { fill: STRONG, size: 12, weight: 700, grow: false });
      for (const [i, k] of ['A', 'B'].entries()) {
        const r = s[k][rule];
        const t = rule === 'own' ? s[k].t : FAIR_THRESHOLD;
        const y = y0 + 22 + i * 20;
        label(16, y, `group ${k}`, { fill: k === 'A' ? CYAN : VIOLET, size: 12 });
        for (const key of ['fpr', 'fnr', 'ppv']) if (r[key] === null) nulls.add(key);
        [t, r.fpr, r.fnr, r.ppv].forEach((v, j) => label(cx[j], y, f3(v), { anchor: 'end', fill: STRONG, size: 12 }));
      }
      const gap = (key) => (s.A[rule][key] === null || s.B[rule][key] === null ? null : Math.abs(s.B[rule][key] - s.A[rule][key]));
      const y = y0 + 64;
      label(16, y, 'gap', { size: 12 });
      ['fpr', 'fnr', 'ppv'].forEach((key, j) => label(cx[j + 1], y, f3(gap(key)), { anchor: 'end', fill: MUTED, size: 12 }));
      out.push(`${title}: gaps FPR ${f3(gap('fpr'))}, FNR ${f3(gap('fnr'))}, PPV ${f3(gap('ppv'))}`);
    });
    label(0, 300, 'gap: the difference between the groups, ignoring sign', { size: 11, grow: false });
    const why = [...nulls].map((k) => `— ${WHY[k]}`).join(' · ');
    if (nulls.size) label(0, 318, why, { size: 11, fill: INK, grow: false });
    return `Both rules at group A ${pct0(s.baseA)} and group B ${pct0(s.baseB)}. ${out.join('. ')}${nulls.size ? ` (${why})` : ''}.`;
  }

  function draw() {
    svg.replaceChildren();
    if (!ready) {
      label(220, 150, 'working out…', { anchor: 'middle' });
      svg.setAttribute('aria-label', 'The groups are being worked out.');
      sync();
      return;
    }
    const s = state();
    const aria = [
      () => drawReliability(s),
      () => drawGrids(s, 'one'),
      () => drawGrids(s, 'own'),
      () => drawIdentity(s),
      () => drawGrids(s, 'one'),
      () => drawBoth(s),
    ][step]();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  const moved = () => {
    ready = true;
    draw();
    announce(svg.getAttribute('aria-label'));
  };
  sA.input.addEventListener('input', () => { baseA = snap(sA.input.value); moved(); });
  sB.input.addEventListener('input', () => { baseB = snap(sB.input.value); moved(); });
  equalBtn.addEventListener('click', () => { baseA = EQUAL_BASE; baseB = EQUAL_BASE; moved(); });
  resetBtn.addEventListener('click', () => { baseA = FAIR_BASE_A; baseB = FAIR_BASE_B; moved(); });

  return {
    count: 6,
    show(i) {
      step = i;
      draw();
      if (!builder.done()) seedLoop.start();
    },
  };
}
