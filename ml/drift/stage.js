// Lesson L8.6, "When the world changes": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l8-drift.test.mjs); the DOM is only
// touched inside createStage. Every week's accuracy and PSI comes from practice.js
// (weeklyBatches, linkOnlyBatches, driftSteps), every number in the page's text from
// pageValues. Text goes in with textContent only.

import {
  DRIFT_WEEKS, DRIFT_DEFAULT_SPEED, DRIFT_N, DRIFT_SEED, DRIFT_THRESHOLD, RETRAIN_WINDOW,
  PSI_ALARM, ALARM_WEEK, FEATURES, STUDENT_RULES,
  weeklyBatches, linkOnlyBatches, driftSteps,
} from '../assets/practice.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { el, linearScale, pathFrom } from '../assets/plot.js';

// The drift-speed slider: how far each input's average moves per week, in spreads.
export const SPEED_MAX = 0.16;
export const SPEED_STEP = 0.02;
export const SPEEDS = Array.from({ length: Math.round(SPEED_MAX / SPEED_STEP) + 1 },
  (_, k) => Number((k * SPEED_STEP).toFixed(2)));
export const SPEED_START = DRIFT_DEFAULT_SPEED;
// The "retrain at week" slider. Week 1 would refit on week 0 alone, the first model again.
export const K_MIN = 2;
export const LAST_WEEK = DRIFT_WEEKS - 1;
export const KS = Array.from({ length: LAST_WEEK - K_MIN + 1 }, (_, i) => K_MIN + i);
export const K_START = ALARM_WEEK;
// Every week's students fail with this chance (the share practice.js draws drifting weeks with).
export const FAIL_SHARE = 0.3;
// Step 2 compares the mean accuracy of the first EDGE weeks with the last EDGE weeks.
export const EDGE = 3;
// The accuracy panel's range (every setting's weeks and the always-"pass" line fit inside).
export const ACC_LO = 0.65;
export const ACC_HI = 0.85;

export const tidySpeed = (v) => {
  const k = Math.round(Number(v) / SPEED_STEP);
  return SPEEDS[Math.min(SPEEDS.length - 1, Math.max(0, Number.isFinite(k) ? k : 0))];
};
export const tidyK = (v) => {
  const k = Math.round(Number(v));
  return Math.min(LAST_WEEK, Math.max(K_MIN, Number.isFinite(k) ? k : K_MIN));
};

// ---- pure helpers ---------------------------------------------------------------------

// The weeks at one speed (memoised: a few milliseconds each).
const batchMemo = new Map();
export function batchesFor(speed, kind = 'both') {
  const key = `${kind} ${speed}`;
  if (!batchMemo.has(key)) {
    const make = kind === 'link' ? linkOnlyBatches : weeklyBatches;
    batchMemo.set(key, make({ weeks: DRIFT_WEEKS, speed, seed: DRIFT_SEED, n: DRIFT_N }));
  }
  return batchMemo.get(key);
}

// A job is one timeline: 'base' (no retrain), 'retrain' at week k, or 'link' (only the link
// moves, no retrain). jobSteps yields after the weeks are drawn and after every piece of
// driftSteps, and returns the timeline.
export const jobKey = (kind, speed, k = null) => `${kind} ${speed} ${kind === 'retrain' ? k : '-'}`;
export function* jobSteps(kind, speed, k = null) {
  const batches = batchesFor(speed, kind === 'link' ? 'link' : 'both');
  yield [];
  return yield* driftSteps(batches, { retrainAt: kind === 'retrain' ? k : null });
}
const results = new Map();
// Tests only: forget the finished timelines, as on a fresh page load.
export function clearCache() { results.clear(); }
export function timeline(kind, speed, k = null) {
  const key = jobKey(kind, speed, k);
  if (!results.has(key)) {
    const g = jobSteps(kind, speed, k);
    let s;
    while (!(s = g.next()).done);
    results.set(key, s.value);
  }
  return results.get(key);
}

const mean = (xs) => xs.reduce((u, x) => u + x, 0) / xs.length;

// The accuracy of saying "pass" for everyone, week by week (1 … LAST_WEEK): the share who pass.
export function passShares(speed) {
  return batchesFor(speed).slice(1).map((rows) => 1 - mean(rows.map((r) => r.fail)));
}
// The first week whose largest input PSI reaches PSI_ALARM (from week `from`), or null.
export function alarmWeek(rows, from = 1) {
  const r = rows.find((x) => x.week >= from && x.psiMax >= PSI_ALARM);
  return r ? r.week : null;
}
// The input whose PSI is largest in a week (ties go to the earlier input in FEATURES).
export function topInput(row) {
  return FEATURES.reduce((best, f) => (row.psi[f] > row.psi[best] ? f : best), FEATURES[0]);
}
export const firstMean = (rows) => mean(rows.slice(0, EDGE).map((r) => r.accuracy));
export const lastMean = (rows) => mean(rows.slice(-EDGE).map((r) => r.accuracy));
// The retrained line against the old one, weeks k … LAST_WEEK.
export function retrainGain(base, retr, k) {
  const d = retr.filter((r) => r.week >= k).map((r) => r.accuracy - base[r.week - 1].accuracy);
  return { mean: mean(d), above: d.filter((x) => x > 0).length, weeks: d.length };
}
// The weekly check: week w compared with the data the model in use was trained on when the
// week's inputs arrive, so week k is checked against the old data, then the retrain follows.
export function checkMarks(base, retr = null, k = null) {
  return base.map((r) => {
    const use = retr && r.week > k ? retr[r.week - 1] : r;
    return { week: r.week, psi: use.psiMax, alarm: use.psiMax >= PSI_ALARM };
  });
}

// How far each input's average has moved in week w, in spreads, against the same students at
// speed 0 (the realised move: the push, the link change and the inputs' limits together).
export function meanShift(batches, w, still = batchesFor(0)) {
  const out = {};
  for (const f of FEATURES) {
    out[f] = (mean(batches[w].map((r) => r[f])) - mean(still[w].map((r) => r[f]))) / STUDENT_RULES[f].spread;
  }
  return out;
}
// A retrained line's gain as a count of students: right answers gained over weeks k … LAST_WEEK.
export function retrainCount(base, retr, k) {
  return retr.filter((r) => r.week >= k)
    .reduce((u, r) => u + Math.round(r.accuracy * DRIFT_N) - Math.round(base[r.week - 1].accuracy * DRIFT_N), 0);
}

// The timelines the text quotes: at the starting speed (no retrain, retrain at K_START and at
// K_MIN, only the link moving) and at speed 0.
export const TEXT_JOBS = [
  ['base', SPEED_START, null],
  ['retrain', SPEED_START, K_START],
  ['base', 0, null],
  ['retrain', SPEED_START, K_MIN],
  ['link', SPEED_START, null],
];
export function textTimelines() {
  const [base, retr, still, early, link] = TEXT_JOBS.map(([kind, s, k]) => timeline(kind, s, k));
  return { base, retr, still, early, link };
}

// ---- formatting -------------------------------------------------------------------------

export const f3 = (v) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(3));
export const f2 = (v) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(2));
export const big = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');

// ---- values written into the page ---------------------------------------------------

// Worked out from the starting sliders only, so the text never follows a slider (it says
// "with the sliders where they start"). T holds the timelines (tests may pass their own).
export function pageValues(T = textTimelines(), pass = passShares(SPEED_START),
  W = { drift: batchesFor(SPEED_START), link: batchesFor(SPEED_START, 'link'), still: batchesFor(0) }) {
  const { base, retr, still, early, link } = T;
  const moved = meanShift(W.drift, LAST_WEEK, W.still);
  const linkMoved = meanShift(W.link, LAST_WEEK, W.still);
  const alarm = alarmWeek(base);
  const gain = retrainGain(base, retr, K_START);
  const earlyGain = retrainGain(base, early, K_MIN);
  const accs = (rows) => rows.map((r) => r.accuracy);
  return {
    'n-week': big(DRIFT_N),
    'threshold': f2(DRIFT_THRESHOLD),
    'acc-w1': f3(base[0].accuracy),
    'acc-w1-count': String(Math.round(base[0].accuracy * DRIFT_N)),
    'pass-w1': f3(pass[0]),
    'margin-w1': f3(base[0].accuracy - pass[0]),
    'speed': f2(SPEED_START),
    'fail-share': `${Math.round(FAIL_SHARE * 100)}%`,
    'speed-max': f2(SPEED_MAX),
    'edge': String(EDGE),
    'd-last': f2(SPEED_START * LAST_WEEK),
    'quiz-left': f2(Math.max(0, 1 - SPEED_START * LAST_WEEK)),
    'pass-lo': f3(Math.min(...pass)),
    'pass-hi': f3(Math.max(...pass)),
    'acc-first': f3(firstMean(base)),
    'acc-last': f3(lastMean(base)),
    'last-week': String(LAST_WEEK),
    'margin-last': f3(base[LAST_WEEK - 1].accuracy - pass[LAST_WEEK - 1]),
    'still-lo': f3(Math.min(...accs(still))),
    'still-hi': f3(Math.max(...accs(still))),
    'still-psi-max': f2(Math.max(...still.map((r) => r.psiMax))),
    'psi-alarm': String(PSI_ALARM),
    'alarm-week': String(alarm),
    'top-from': String(base.findIndex((r, i) => base.slice(i).every((x) => topInput(x) === 'quiz')) + 1),
    'alarm-quiz': f3(base[alarm - 1].psi.quiz),
    'alarm-attendance': f3(base[alarm - 1].psi.attendance),
    'alarm-hours': f3(base[alarm - 1].psi.hours),
    'link-psi-max': f2(Math.max(...link.map((r) => r.psiMax))),
    'link-first': f3(firstMean(link)),
    'link-last': f3(lastMean(link)),
    'k': String(K_START),
    'k-min': String(K_MIN),
    'k-max': String(LAST_WEEK),
    'k-from': String(K_START - RETRAIN_WINDOW),
    'k-to': String(K_START - 1),
    'retrain-n': big(RETRAIN_WINDOW * DRIFT_N),
    're-acc-k': f3(retr[K_START - 1].accuracy),
    'no-acc-k': f3(base[K_START - 1].accuracy),
    're-gain': f3(gain.mean),
    're-acc-last': f3(retr[LAST_WEEK - 1].accuracy),
    're-alarm': String(alarmWeek(retr, K_START)),
    'early-count': String(retrainCount(base, early, K_MIN)),
    'early-total': big(earlyGain.weeks * DRIFT_N),
    'shift-hours': f2(moved.hours),
    'shift-attendance': f2(moved.attendance),
    'shift-quiz': f2(moved.quiz),
    'link-quiz-up': f2(linkMoved.quiz),
    'link-hours-down': f2(-linkMoved.hours),
    'early-above': String(earlyGain.above),
    'early-weeks': String(earlyGain.weeks),
    'seed': String(DRIFT_SEED),
    'window': String(RETRAIN_WINDOW),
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
const X0 = 54;
const X1 = 424;
const MONO = "'JetBrains Mono', monospace";

// PSI panel top: at least 0.5, else the largest value rounded up to a half.
export const psiTop = (rows) => Math.max(0.5, Math.ceil(Math.max(0, ...rows.map((r) => r.psiMax)) * 2) / 2);

// The returned work() (tests only) reports the pieces done and the timelines part-way through.
export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  let step = 0;
  let speed = SPEED_START;
  let k = K_START;
  let textDone = false;
  const running = new Map(); // key → {gen, rows}: timelines part-way through
  let pieces = 0;

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };

  // The text's numbers, once every timeline it quotes is finished (the spans already hold them).
  const fillText = () => {
    if (textDone || !TEXT_JOBS.every((j) => results.has(jobKey(...j)))) return;
    textDone = true;
    fill(pageValues());
  };

  // What the picture needs now, then what the text needs.
  const pictureJobs = () => {
    const out = [['base', speed, null]];
    if (step >= 3) out.push(['retrain', speed, k]);
    return out;
  };
  const nextJob = () => {
    for (const j of pictureJobs()) if (!results.has(jobKey(...j))) return j;
    if (!textDone) for (const j of TEXT_JOBS) if (!results.has(jobKey(...j))) return j;
    return null;
  };
  // One piece of work: a step of the first unfinished job. Returns true if a job finished.
  function piece() {
    const j = nextJob();
    if (!j) return false;
    const key = jobKey(...j);
    if (!running.has(key)) running.set(key, { gen: jobSteps(...j), rows: [] });
    const r = running.get(key);
    const s = r.gen.next();
    pieces++;
    if (s.done) {
      results.set(key, s.value);
      running.delete(key);
      return true;
    }
    r.rows = s.value;
    return false;
  }
  let finished = false;
  const loop = createTrainLoop({
    step: (n) => {
      for (let i = 0; i < n; i++) {
        if (piece()) finished = true;
        if (!nextJob()) break;
      }
    },
    render: () => {
      fillText();
      // Reduced motion: redraw only when a timeline is finished, never part-way.
      const partial = pictureJobs().some((j) => running.has(jobKey(...j)));
      if (finished || (partial && !reduced)) draw();
      finished = false;
    },
    done: () => nextJob() === null,
    onStop: () => {
      fillText();
      draw();
    },
  });
  const work = () => {
    fillText();
    if (nextJob()) loop.start();
  };
  doc.addEventListener('visibilitychange', () => { if (!doc.hidden) work(); });

  svg.setAttribute('role', 'img');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const slider = (name, hidden, attrs) => {
    const label = mk('label');
    const input = mk('input', { type: 'range', ...attrs });
    const out = mk('output');
    out.setAttribute('aria-hidden', 'true');
    label.append(name, mk('span', { className: 'vh', textContent: hidden }), ' ', input, ' ', out);
    return { label, input, out };
  };
  const sSpeed = slider('drift speed', ', spreads per week', { min: 0, max: SPEED_MAX, step: SPEED_STEP, value: SPEED_START });
  const sK = slider('retrain at week', '', { min: K_MIN, max: LAST_WEEK, step: 1, value: K_START });
  const bar = mk('div', { className: 'trace-buttons' });
  const resetBtn = mk('button', { type: 'button', textContent: 'Sliders back to the start' });
  bar.append(resetBtn);
  controls.append(sSpeed.label, sK.label, bar);

  function sync() {
    sSpeed.label.style.display = step >= 1 ? '' : 'none';
    sK.label.style.display = step >= 3 ? '' : 'none';
    bar.style.display = step >= 1 ? '' : 'none';
    sSpeed.input.value = String(speed);
    sSpeed.out.textContent = f2(speed);
    sSpeed.input.setAttribute('aria-valuetext', `${f2(speed)} spreads per week`);
    sK.input.value = String(k);
    sK.out.textContent = String(k);
    sK.input.setAttribute('aria-valuetext', `week ${k}`);
  }

  // grow: false keeps dense text at the shared small size on a phone.
  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 12, weight = 400, grow = true } = {}) =>
    el('text', { class: grow ? 'stage-text' : undefined, x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, svg);
  const line = (x1, y1, x2, y2, attrs = {}) => el('line', { x1, y1, x2, y2, stroke: LINE, 'stroke-width': 1, ...attrs }, svg);
  const xs = linearScale([1, LAST_WEEK], [X0 + 10, X1 - 10]);

  // One panel: frame, y ticks, and the week ticks if `weeks` is a y for their labels.
  function panel(y0, y1, lo, hi, ticks, fmtTick, title, weeksAt = null) {
    const ys = linearScale([lo, hi], [y1, y0]);
    line(X0, y1, X1, y1);
    line(X0, y0, X0, y1);
    for (const t of ticks) {
      line(X0 - 4, ys(t), X0, ys(t));
      el('text', { x: X0 - 7, y: ys(t) + 4, 'text-anchor': 'end', fill: MUTED, 'font-family': MONO, 'font-size': 11, text: fmtTick(t) }, svg);
    }
    label(X0 + 6, y0 - 6, title, { fill: INK, size: 11, weight: 700, grow: false });
    if (weeksAt !== null) {
      for (let w = 1; w <= LAST_WEEK; w++) {
        line(xs(w), y1, xs(w), y1 + 4);
        el('text', { x: xs(w), y: weeksAt, 'text-anchor': 'middle', fill: MUTED, 'font-family': MONO, 'font-size': 11, text: String(w) }, svg);
      }
    }
    return ys;
  }
  const dots = (pts, ys, shape, colour) => {
    for (const [w, v] of pts) {
      const cx = xs(w);
      const cy = ys(v);
      if (shape === 'circle') el('circle', { cx, cy, r: 3.5, fill: colour, stroke: BG, 'stroke-width': 1 }, svg);
      else el('rect', { x: cx - 3.5, y: cy - 3.5, width: 7, height: 7, fill: colour, stroke: BG, 'stroke-width': 1 }, svg);
    }
  };
  const series = (pts, ys, { colour, dashed = false, shape = 'circle' }) => {
    el('path', { d: pathFrom(pts, xs, ys), fill: 'none', stroke: colour, 'stroke-width': 2, ...(dashed ? { 'stroke-dasharray': '6 4' } : {}) }, svg);
    dots(pts, ys, shape, colour);
  };

  // The rows of a timeline, finished or part-way (null if not started).
  const rowsOf = (j) => {
    const key = jobKey(...j);
    if (results.has(key)) return { rows: results.get(key), done: true };
    if (running.has(key)) return { rows: running.get(key).rows, done: false };
    return { rows: [], done: false };
  };
  const working = (rows) => `working out week ${Math.min(LAST_WEEK, rows.length + 1)} of ${LAST_WEEK}…`;

  // Steps 1 and 2: accuracy only, one tall panel.
  function drawAccuracy(onlyWeek1) {
    const { rows, done } = rowsOf(['base', speed, null]);
    const pass = passShares(speed);
    const shown = onlyWeek1 ? rows.slice(0, 1) : rows;
    label(0, 16, onlyWeek1 ? 'Week 1: the first week of new students' : 'Accuracy, week by week', { fill: STRONG, weight: 700 });
    const ys = panel(52, 254, ACC_LO, ACC_HI, [0.65, 0.7, 0.75, 0.8, 0.85], (t) => t.toFixed(2), 'accuracy', 272);
    label((X0 + X1) / 2, 292, 'week', { anchor: 'middle', size: 12 });
    const passPts = (onlyWeek1 ? pass.slice(0, 1) : pass).map((v, i) => [i + 1, v]);
    el('path', { d: pathFrom(passPts, xs, ys), fill: 'none', stroke: MUTED, 'stroke-width': 1.5, 'stroke-dasharray': '2 4' }, svg);
    for (const [w, v] of passPts) el('circle', { cx: xs(w), cy: ys(v), r: 3, fill: BG, stroke: MUTED, 'stroke-width': 1.5 }, svg);
    series(shown.map((r) => [r.week, r.accuracy]), ys, { colour: CYAN });
    if (onlyWeek1 && shown.length) {
      label(xs(1) + 10, ys(shown[0].accuracy) + 4, `model ${f3(shown[0].accuracy)}`, { fill: CYAN, size: 13, weight: 700 });
      label(xs(1) + 10, ys(pass[0]) + 4, `everyone "pass" ${f3(pass[0])}`, { fill: INK, size: 13 });
    }
    label(0, 316, 'cyan solid: the model · dotted: everyone "pass"', { size: 11, grow: false });
    if (!done) label(220, 150, working(rows), { anchor: 'middle' });
    if (!done) return `Accuracy per week at drift speed ${f2(speed)}, being worked out.`;
    if (onlyWeek1) return `Week 1 at drift speed ${f2(speed)}: the model is right about ${f3(rows[0].accuracy)} of the students; saying "pass" for everyone would be right about ${f3(pass[0])}.`;
    return `Accuracy per week at drift speed ${f2(speed)}, weeks 1 to ${LAST_WEEK}: ${rows.map((r) => f3(r.accuracy)).join(', ')}. Saying "pass" for everyone: ${pass.map(f3).join(', ')}.`;
  }

  // Steps 3 to 5: accuracy above, the largest input PSI below; with retrain from step 4.
  function drawBoth() {
    const base = rowsOf(['base', speed, null]);
    const retr = step >= 3 ? rowsOf(['retrain', speed, k]) : null;
    const pass = passShares(speed);
    label(0, 16, step >= 3 ? `Retrain at week ${k}, drift speed ${f2(speed)}` : `Watching the inputs, drift speed ${f2(speed)}`, { fill: STRONG, weight: 700 });
    const ya = panel(42, 126, ACC_LO, ACC_HI, [0.65, 0.75, 0.85], (t) => t.toFixed(2), 'accuracy');
    const top = psiTop([...base.rows, ...(retr ? retr.rows : [])]);
    const yp = panel(160, 250, 0, top, top <= 1 ? [0, 0.5, 1].filter((t) => t <= top) : [0, top / 2, top], (t) => String(Number(t.toFixed(2))), `largest input PSI · dotted line: alarm ${PSI_ALARM}`, 266);
    el('path', { d: pathFrom(pass.map((v, i) => [i + 1, v]), xs, ya), fill: 'none', stroke: MUTED, 'stroke-width': 1.5, 'stroke-dasharray': '2 4' }, svg);
    // The alarm line.
    line(X0, yp(PSI_ALARM), X1, yp(PSI_ALARM), { stroke: STRONG, 'stroke-dasharray': '2 3' });
    if (retr) {
      const xk = xs(k - 0.5);
      line(xk, 34, xk, 250, { stroke: VIOLET, 'stroke-dasharray': '1 3' });
      // Clear of the "accuracy" title for early weeks, and of the right edge for late ones.
      label(k >= 10 ? xk - 3 : xk + 3, k <= 3 ? 54 : 36, 'retrain', { anchor: k >= 10 ? 'end' : 'start', fill: VIOLET, size: 11, grow: false });
    }
    series(base.rows.map((r) => [r.week, r.accuracy]), ya, { colour: CYAN });
    series(base.rows.map((r) => [r.week, r.psiMax]), yp, { colour: CYAN });
    const after = retr ? retr.rows.filter((r) => r.week >= k) : [];
    if (retr) {
      series(after.map((r) => [r.week, r.accuracy]), ya, { colour: VIOLET, dashed: true, shape: 'square' });
      series(after.map((r) => [r.week, r.psiMax]), yp, { colour: VIOLET, dashed: true, shape: 'square' });
    }
    const alarm = base.done ? alarmWeek(base.rows) : null;
    if (alarm !== null) {
      const r = base.rows[alarm - 1];
      el('circle', { cx: xs(alarm), cy: yp(r.psiMax), r: 7, fill: 'none', stroke: STRONG, 'stroke-width': 1.5 }, svg);
      const left = alarm >= 5; // room on the left of the ring from week 5 on
      label(xs(alarm) + (left ? -9 : 9), yp(r.psiMax) - 6, `first alarm: week ${alarm}`, { anchor: left ? 'end' : 'start', fill: STRONG, size: 11, grow: false });
    } else if (base.done) {
      label(xs(7), yp(PSI_ALARM) - 6, `no week reaches ${PSI_ALARM}`, { anchor: 'middle', fill: STRONG, size: 11, grow: false });
    }
    let marks = null;
    if (step === 4 && base.done && retr && retr.done) {
      marks = checkMarks(base.rows, retr.rows, k);
      label(0, 300, 'check', { size: 11, grow: false });
      for (const m of marks) label(xs(m.week), 300, m.alarm ? '!' : '✓', { anchor: 'middle', fill: m.alarm ? STRONG : MUTED, size: 12, weight: m.alarm ? 700 : 400, grow: false });
    } else {
      label((X0 + X1) / 2, 284, 'week', { anchor: 'middle', size: 12, grow: false });
    }
    const legend = retr
      ? 'cyan: no retrain · violet dashed: retrained · dotted: all "pass"'
      : 'cyan solid: the model · dotted: everyone "pass"';
    label(0, 320, legend, { size: 11, grow: false });
    if (!base.done || (retr && !retr.done)) {
      label(240, 150, working((!base.done ? base : retr).rows), { anchor: 'middle', size: 12, fill: INK });
      return `Accuracy and input PSI per week at drift speed ${f2(speed)}, being worked out.`;
    }
    const say = (rows) => rows.map((r) => `week ${r.week} ${f3(r.accuracy)}, PSI ${f2(r.psiMax)}`).join('; ');
    const alarmText = alarm === null ? `No week reaches the alarm line at ${PSI_ALARM}.` : `The largest input PSI first reaches ${PSI_ALARM} in week ${alarm}.`;
    if (!retr) return `Accuracy and the largest input PSI per week at drift speed ${f2(speed)}: ${say(base.rows)}. ${alarmText}`;
    const again = alarmWeek(retr.rows, k);
    const marksText = marks ? ` Weekly checks: ${marks.map((m) => `week ${m.week} ${m.alarm ? 'alarm' : 'fine'}`).join(', ')}.` : '';
    return `Drift speed ${f2(speed)}. Without retraining: ${say(base.rows)}. ${alarmText} Retrained at week ${k} on weeks ${Math.max(0, k - RETRAIN_WINDOW)} to ${k - 1}: ${say(after)}. ${again === null ? 'Its PSI stays below the alarm line.' : `Its PSI reaches ${PSI_ALARM} again in week ${again}.`}${marksText}`;
  }

  function draw() {
    svg.replaceChildren();
    const aria = step <= 1 ? drawAccuracy(step === 0) : drawBoth();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  // A control change stops the work in progress (its pieces are thrown away) and starts the
  // new settings' timelines.
  const changed = (what) => {
    loop.pause();
    running.clear();
    draw();
    announce(what);
    work();
  };
  sSpeed.input.addEventListener('input', () => {
    speed = tidySpeed(sSpeed.input.value);
    changed(`Drift speed ${f2(speed)}.`);
  });
  sK.input.addEventListener('input', () => {
    k = tidyK(sK.input.value);
    changed(`Retrain at week ${k}.`);
  });
  resetBtn.addEventListener('click', () => {
    speed = SPEED_START;
    k = K_START;
    changed(`Drift speed ${f2(speed)}, retrain at week ${k}.`);
  });

  return {
    count: 5,
    show(i) {
      step = i;
      draw();
      work();
    },
    work: () => ({ pieces, running: [...running.keys()] }),
  };
}
