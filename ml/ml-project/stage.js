// Lesson L8.7, "A project, start to finish": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l8-ml-project.test.mjs); the DOM is
// only touched inside createStage. Every number comes from the take-home kit's own run
// (projectRunSteps in practice-kit.js, equal to projectRun), worked out in small pieces after
// the first show. The kit's files, its expected output and its walkthrough are shown exactly as
// practice-kit.js holds them. Text goes in with textContent only.

import { PSI_ALARM, FEATURES, predict } from '../assets/practice.js';
import {
  PROJECT_SETTINGS, PROJECT_SEEDS, LATER_SHIFT, THRESHOLD, projectRunSteps, kitFiles,
  formatOutput, WALKTHROUGH,
} from '../assets/practice-kit.js';
import { confusionGrid } from '../assets/practice-view.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { el, linearScale } from '../assets/plot.js';

export const STEP_COUNT = 7;
export const KIT_STEP = 6; // step 7: the take-home kit
// Rows of students.csv shown in step 1.
export const PREVIEW_ROWS = 5;
// The chance each invented student fails (students()' default, which the kit's data uses).
export const FAIL_CHANCE = 0.3;
// Each decision's lesson, by step (steps 2 to 6).
export const DECISION_LINKS = [
  null,
  ['/ml/train-test/', '/ml/data-leakage/'],
  ['/ml/logistic-regression/', '/ml/evaluation/'],
  ['/ml/calibration/'],
  ['/ml/interpretability/'],
  ['/ml/drift/'],
  null,
];

// ---- the run ------------------------------------------------------------------------------

// The run in pieces: the kit's own run (see practice-kit.js).
export const runSteps = () => projectRunSteps(PROJECT_SETTINGS);
let memo = null;
// The whole run at once (tests, and the stage once its pieces are done).
export function lessonRun() {
  if (!memo) {
    const g = runSteps();
    let s;
    while (!(s = g.next()).done);
    memo = s.value;
  }
  return memo;
}
// Tests only: forget the run, as on a fresh page load.
export function clearRun() { memo = null; }

// The grid's counts on the test rows, flagging at THRESHOLD (the kit's accuracy line uses the same flags).
export function confusion(model, rows, threshold = THRESHOLD) {
  const p = predict(model, rows);
  const c = { tp: 0, fn: 0, fp: 0, tn: 0 };
  rows.forEach((r, i) => {
    const flag = p[i] >= threshold;
    if (r.fail === 1) c[flag ? 'tp' : 'fn']++;
    else c[flag ? 'fp' : 'tn']++;
  });
  return c;
}

// Calibration table: the gap observed − predicted per bin, its row-weighted mean size, and the
// bin with the largest gap.
export function calibrationStory(bins) {
  const live = bins.filter((b) => b.n > 0);
  const n = live.reduce((u, b) => u + b.n, 0);
  const rows = live.map((b) => ({ ...b, gap: b.observed - b.meanP }));
  const weighted = rows.reduce((u, b) => u + b.n * Math.abs(b.gap), 0) / n;
  const top = rows.reduce((best, b) => (Math.abs(b.gap) > Math.abs(best.gap) ? b : best), rows[0]);
  return { rows, weighted, top };
}

// Importance, largest first.
export const importanceOrder = (run) => [...run.importance].sort((a, b) => b.mean - a.mean);

// ---- the kit ------------------------------------------------------------------------------

let kitMemo = null;
const kit = () => (kitMemo || (kitMemo = kitFiles()));
// One block per file, in kitFiles order.
export const kitBlocks = () => Object.entries(kit()).map(([path, text]) => ({ path, text }));
// The expected output: what python3 project.py prints, the same text as EXPECTED_OUTPUT.
export const expectedOutput = (R = lessonRun()) => formatOutput(R.run, PROJECT_SETTINGS);

// The first k data rows of a CSV text, split into cells.
export function csvPreview(text, k = PREVIEW_ROWS) {
  const [head, ...lines] = text.trimEnd().split('\n');
  return { head: head.split(','), rows: lines.slice(0, k).map((l) => l.split(',')), total: lines.length };
}

// A walkthrough note as text pieces and lesson links (/ml/<slug>/ becomes a link).
export function noteParts(note) {
  return note.split(/(\/ml\/[a-z0-9-]+\/)/).filter((t) => t !== '').map((t) => (/^\/ml\/[a-z0-9-]+\/$/.test(t) ? { href: t } : { text: t }));
}

export const COPY_LABEL = 'Copy';
export const COPIED_LABEL = 'Copied';
export const SELECTED_LABEL = 'Selected: press Ctrl+C (⌘C on Mac)';

// Copy on click. With no clipboard, or when writing to it fails, select the code instead.
export async function copyCode(text, { clipboard, select, setLabel }) {
  try {
    if (!clipboard || typeof clipboard.writeText !== 'function') throw new Error('no clipboard');
    await clipboard.writeText(text);
    setLabel(COPIED_LABEL);
    return 'copied';
  } catch {
    select();
    setLabel(SELECTED_LABEL);
    return 'selected';
  }
}

// ---- formatting ---------------------------------------------------------------------------

const MINUS = '−';
export const f3 = (v) => v.toFixed(3);
export const f2 = (v) => v.toFixed(2);
export const signed3 = (v) => { const t = Math.abs(v).toFixed(3); return Number(t) === 0 ? t : (v < 0 ? MINUS : '+') + t; };
export const big = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
const binName = (b) => `${b.lo.toFixed(1)}–${b.hi.toFixed(1)}`;

// ---- values written into the page -----------------------------------------------------------

export function pageValues(R = lessonRun()) {
  const { run, model, test } = R;
  const c = confusion(model, test);
  const cal = calibrationStory(run.calibration);
  const imp = Object.fromEntries(run.importance.map((o) => [o.feature, o.mean]));
  const order = importanceOrder(run);
  const nTest = run.rows.test;
  return {
    'n-rows': big(run.rows.train + run.rows.test),
    'n-train': big(run.rows.train),
    'n-test': big(nTest),
    'n-later': big(run.rows.later),
    'base-acc': f3(run.baselineAcc),
    'acc': f3(run.acc),
    'auc': f3(run.auc),
    'ci-lo': f3(run.ci[0]),
    'ci-hi': f3(run.ci[1]),
    'boot-b': big(PROJECT_SETTINGS.B),
    'threshold': f2(THRESHOLD),
    'tp': String(c.tp),
    'fn': String(c.fn),
    'fp': String(c.fp),
    'test-fails': String(c.tp + c.fn),
    'cal-gap': f3(cal.weighted),
    'cal-top-gap': f3(Math.abs(cal.top.gap)),
    'cal-top-bin': binName(cal.top),
    'cal-top-n': String(cal.top.n),
    'cal-one': f2(1 / cal.top.n),
    'cal-up': String(cal.rows.filter((r) => r.gap > 0).length),
    'cal-down': String(cal.rows.filter((r) => r.gap < 0).length),
    'repeats': String(PROJECT_SETTINGS.repeats),
    'imp-hours': f3(imp.hours),
    'imp-attendance': f3(imp.attendance),
    'imp-quiz': f3(imp.quiz),
    'imp-top': order[0].feature,
    'imp-low': order[order.length - 1].feature,
    'psi-hours': f3(run.psi.hours),
    'psi-attendance': f3(run.psi.attendance),
    'psi-quiz': f3(run.psi.quiz),
    'psi-max': f3(Math.max(...FEATURES.map((f) => run.psi[f]))),
    'psi-alarm': String(PSI_ALARM),
    'kit-files': String(kitBlocks().length),
    'walk-steps': String(WALKTHROUGH.length),
    'seed-data': String(PROJECT_SEEDS.data),
    'seed-later': String(PROJECT_SEEDS.later),
    'seed-split': String(PROJECT_SEEDS.split),
    'seed-boot': String(PROJECT_SEEDS.boot),
    'seed-perm': String(PROJECT_SEEDS.perm),
    'shift': String(LATER_SHIFT),
    'fail-chance': String(FAIL_CHANCE),
    'gd-steps': String(PROJECT_SETTINGS.steps),
    'eta': String(PROJECT_SETTINGS.eta),
  };
}

// ---- the stage ------------------------------------------------------------------------------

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
const MONO = "'JetBrains Mono', monospace";
const CSS_STRONG = 'var(--ml-strong, #f1f5f9)';
const CSS_MUTED = 'var(--ml-muted, #94a3b8)';
const CSS_CYAN = 'var(--ml-cyan, #22d3ee)';
const CSS_LINE = 'var(--ml-line, #334155)';
const CSS_MONO = 'var(--ml-mono, monospace)';

// The returned work() (tests only) reports whether the run is done and how many pieces it took.
export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  void controls;
  void reduced; // nothing animates: each picture is drawn once the run is done
  const doc = svg.ownerDocument;
  let step = 0;
  let result = memo; // set when the run is done
  let gen = null;
  let pieces = 0;
  let kitPick = 0;
  let filled = false;

  const fill = () => {
    if (filled || !result) return;
    filled = true;
    outPre.textContent = expectedOutput(result);
    const values = pageValues(result);
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };

  // One piece of the run. Returns true when the run is done.
  function piece() {
    if (result) return true;
    if (!gen) gen = runSteps();
    const s = gen.next();
    pieces++;
    if (s.done) {
      result = s.value;
      memo = result;
      gen = null;
      return true;
    }
    return false;
  }
  const loop = createTrainLoop({
    step: (n) => { for (let i = 0; i < n && !piece(); i++); },
    render: () => { if (result) { fill(); draw(); } },
    done: () => result !== null,
    onStop: () => { fill(); draw(); },
  });
  const work = () => {
    if (result) { fill(); return; }
    loop.start();
  };
  doc.addEventListener('visibilitychange', () => { if (!doc.hidden) work(); });

  svg.setAttribute('role', 'img');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- the kit box (step 7), built once
  const make = (tag, props = {}, css = {}) => {
    const n = Object.assign(doc.createElement(tag), props);
    Object.assign(n.style, css);
    return n;
  };
  const heading = (text) => make('h3', { textContent: text }, {
    margin: '14px 0 6px', fontFamily: CSS_MONO, fontSize: '0.75rem', fontWeight: '600',
    letterSpacing: '0.04em', textTransform: 'uppercase', color: CSS_MUTED,
  });
  const btnCss = {
    font: 'inherit', fontFamily: CSS_MONO, fontSize: '0.8125rem', padding: '5px 10px', borderRadius: '6px',
    border: `1px solid ${CSS_CYAN}`, background: 'transparent', color: CSS_CYAN, cursor: 'pointer',
    maxWidth: '100%', overflowWrap: 'anywhere',
  };
  const preCss = {
    margin: '0', padding: '8px 10px', border: `1px solid ${CSS_LINE}`, borderRadius: '6px', fontFamily: CSS_MONO,
    fontSize: '0.8125rem', whiteSpace: 'pre', overflowX: 'auto', color: CSS_STRONG,
  };
  const host = make('div', { className: 'kit-stage' }, { fontSize: '0.875rem', display: 'none' });
  svg.after(host);
  const tabs = make('div', {}, { display: 'flex', flexWrap: 'wrap', gap: '6px' });
  tabs.setAttribute('role', 'group');
  tabs.setAttribute('aria-label', 'Kit files');
  const head = make('div', {}, { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px 14px', margin: '8px 0' });
  const name = make('span', {}, { fontFamily: CSS_MONO, color: CSS_STRONG, overflowWrap: 'anywhere' });
  const copyBtn = make('button', { type: 'button', textContent: COPY_LABEL }, btnCss);
  // A fixed height, so switching files never moves what is below.
  const pre = make('pre', { tabIndex: 0 }, { ...preCss, height: '22em', overflowY: 'auto' });
  // Filled once the run is done (the run is worked out in pieces, never in one long task).
  const outPre = make('pre', { tabIndex: 0, textContent: 'working out the project…' }, preCss);
  outPre.setAttribute('aria-label', 'The expected output of python3 project.py');
  const blocks = kitBlocks();
  const pick = (k) => {
    kitPick = k;
    const b = blocks[k];
    name.textContent = b.path;
    pre.textContent = b.text;
    pre.setAttribute('aria-label', `The file ${b.path}`);
    copyBtn.textContent = COPY_LABEL;
    copyBtn.setAttribute('aria-label', `Copy ${b.path}`);
    [...tabs.children].forEach((t, j) => {
      t.setAttribute('aria-pressed', String(j === k));
      Object.assign(t.style, j === k ? { background: CSS_CYAN, color: 'var(--ml-bg, #0f172a)' } : { background: 'transparent', color: CSS_CYAN });
    });
  };
  blocks.forEach((b, k) => {
    const t = make('button', { type: 'button', textContent: b.path }, { ...btnCss, fontSize: '0.75rem', padding: '3px 8px' });
    t.addEventListener('click', () => { pick(k); announce(`Showing ${b.path}.`); });
    tabs.append(t);
  });
  const selectCode = () => {
    const range = doc.createRange();
    range.selectNodeContents(pre);
    const sel = doc.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
  };
  copyBtn.addEventListener('click', async () => {
    const nav = doc.defaultView && doc.defaultView.navigator;
    const path = blocks[kitPick].path;
    const how = await copyCode(pre.textContent, {
      clipboard: nav ? nav.clipboard : undefined,
      select: selectCode,
      setLabel: (t) => { copyBtn.textContent = t; },
    });
    announce(how === 'copied' ? `${path} copied.` : `${path} is selected: press Ctrl+C, or ⌘C on a Mac, to copy it.`);
  });
  head.append(name, copyBtn);
  const ol = make('ol', {}, { margin: '0', paddingLeft: '1.4em', display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: '10px' });
  ol.setAttribute('aria-label', 'Walkthrough');
  for (const s of WALKTHROUGH) {
    const li = make('li', {}, { minWidth: '0' });
    li.append(make('strong', { textContent: s.title }, { color: CSS_STRONG }));
    if (s.commands.length) li.append(make('pre', { textContent: s.commands.join('\n') }, { ...preCss, margin: '4px 0' }));
    const p = make('p', {}, { margin: '4px 0 0' });
    for (const part of noteParts(s.note)) p.append(part.href ? make('a', { href: part.href, textContent: part.href }) : part.text);
    li.append(p);
    ol.append(li);
  }
  host.append(heading('The kit: five files'), tabs, head, pre, heading('Expected output'), outPre, heading('Walkthrough'), ol);
  pick(0);

  // ---- SVG helpers
  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 12, weight = 400, mono = false } = {}) =>
    el('text', { x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, 'font-family': mono ? MONO : undefined, text, ...HALO }, svg);
  const line = (x1, y1, x2, y2, attrs = {}) => el('line', { x1, y1, x2, y2, stroke: LINE, 'stroke-width': 1, ...attrs }, svg);
  const title = (text) => label(0, 16, text, { fill: STRONG, weight: 700, size: 13 });

  // Horizontal bars with printed values, on a 0 … top scale, with ticks under them.
  function bars(items, { top, ticks, y0 = 70, gap = 62, mark = null }) {
    const xs = linearScale([0, top], [120, 400]);
    const yEnd = y0 + gap * (items.length - 1) + 30;
    line(xs(0), y0 - 20, xs(0), yEnd);
    for (const t of ticks) {
      line(xs(t), yEnd, xs(t), yEnd + 4);
      el('text', { x: xs(t), y: yEnd + 17, 'text-anchor': 'middle', fill: MUTED, 'font-family': MONO, 'font-size': 11, text: String(t) }, svg);
    }
    if (mark) {
      line(xs(mark.at), y0 - 24, xs(mark.at), yEnd, { stroke: STRONG, 'stroke-dasharray': '2 3' });
      label(xs(mark.at) + 4, y0 - 28, mark.text, { fill: STRONG, size: 11 });
    }
    items.forEach((it, i) => {
      const y = y0 + i * gap;
      label(112, y + 5, it.name, { anchor: 'end', fill: INK, size: 13 });
      el('rect', { x: xs(0), y: y - 11, width: Math.max(1, xs(it.value) - xs(0)), height: 22, fill: CYAN, 'fill-opacity': 0.55, stroke: CYAN, 'stroke-width': 1.5 }, svg);
      label(xs(it.value) + 6, y + 5, it.text, { fill: STRONG, size: 13, weight: 600, mono: true });
    });
    return yEnd;
  }

  const waiting = () => {
    label(W / 2, 150, 'working out the project…', { anchor: 'middle', fill: INK, size: 13 });
    return 'The project is being worked out.';
  };

  function drawQuestion() {
    const { head: cols, rows, total } = csvPreview(kit()['students.csv']);
    title(`students.csv: the first ${PREVIEW_ROWS} of ${big(total)} rows`);
    const xsCol = [70, 170, 260, 330];
    cols.forEach((c, j) => label(xsCol[j], 44, c, { anchor: 'end', fill: INK, size: 12, mono: true }));
    line(10, 52, 350, 52);
    rows.forEach((r, i) => r.forEach((v, j) => label(xsCol[j], 72 + i * 20, v, { anchor: 'end', fill: STRONG, size: 12, mono: true })));
    label(330, 72 + rows.length * 20, `… ${big(total - rows.length)} more rows`, { anchor: 'end', size: 11 });
    label(0, 210, 'The question: which students are likely to fail?', { fill: STRONG, weight: 700, size: 13 });
    label(0, 232, 'Positive class: fails (fail = 1). A flag says "likely to fail".', { fill: INK, size: 12 });
    // The two mistakes, told apart by their words and marks.
    el('rect', { x: 0, y: 248, width: 210, height: 58, rx: 4, fill: 'none', stroke: VIOLET, 'stroke-dasharray': '5 3' }, svg);
    label(10, 268, 'missed', { fill: STRONG, weight: 700 });
    label(10, 286, 'fails, not flagged:', { fill: INK, size: 11 });
    label(10, 300, 'no help offered', { fill: INK, size: 11 });
    el('rect', { x: 228, y: 248, width: 210, height: 58, rx: 4, fill: 'none', stroke: LINE }, svg);
    label(238, 268, 'false alarm', { fill: STRONG, weight: 700 });
    label(238, 286, 'passes, flagged:', { fill: INK, size: 11 });
    label(238, 300, 'some of a tutor\'s time', { fill: INK, size: 11 });
    return `students.csv: ${big(total)} rows of hours, attendance, quiz and fail (1 if the student failed). The first ${PREVIEW_ROWS} rows: ${rows.map((r) => r.join(', ')).join('; ')}. The question: which students are likely to fail? A miss is a student who fails without being flagged; a false alarm is a student who passes but is flagged.`;
  }

  function drawSplit() {
    title('Hold back test rows, then set a baseline');
    if (!result) return waiting();
    const { run } = result;
    const all = run.rows.train + run.rows.test;
    const xs = linearScale([0, all], [10, 430]);
    el('rect', { x: xs(0), y: 40, width: xs(run.rows.train) - xs(0), height: 34, fill: CYAN, 'fill-opacity': 0.55, stroke: CYAN, 'stroke-width': 1.5 }, svg);
    el('rect', { x: xs(run.rows.train), y: 40, width: xs(all) - xs(run.rows.train), height: 34, fill: 'none', stroke: VIOLET, 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }, svg);
    label((xs(0) + xs(run.rows.train)) / 2, 62, `train: ${big(run.rows.train)} rows`, { anchor: 'middle', fill: STRONG, weight: 700 });
    label((xs(run.rows.train) + xs(all)) / 2, 62, `test: ${big(run.rows.test)} rows`, { anchor: 'middle', fill: STRONG, weight: 700 });
    label(10, 94, `rows shuffled with seed ${PROJECT_SEEDS.split}, then split; the test rows are held back`, { size: 11 });
    label(10, 126, 'Fitted on the training rows only:', { fill: INK, weight: 700 });
    label(22, 146, '· each input\'s average and spread, used to scale it', { fill: INK, size: 12 });
    label(22, 164, '· the model\'s weights (step 3)', { fill: INK, size: 12 });
    // The baseline's accuracy on the test rows, on a 0 … 1 scale.
    const xa = linearScale([0, 1], [130, 420]);
    label(10, 204, `Baseline: always "${run.baseline}"`, { fill: INK, weight: 700 });
    el('rect', { x: xa(0), y: 220, width: xa(run.baselineAcc) - xa(0), height: 22, fill: 'none', stroke: MUTED, 'stroke-width': 1.5, 'stroke-dasharray': '2 3' }, svg);
    label(122, 236, 'accuracy', { anchor: 'end', fill: INK });
    label(xa(run.baselineAcc) + 6, 236, f3(run.baselineAcc), { fill: STRONG, weight: 600, mono: true });
    line(xa(0), 252, xa(1), 252);
    for (const t of [0, 0.5, 1]) {
      line(xa(t), 252, xa(t), 256);
      el('text', { x: xa(t), y: 270, 'text-anchor': 'middle', fill: MUTED, 'font-family': MONO, 'font-size': 11, text: String(t) }, svg);
    }
    label(10, 300, `on the ${big(run.rows.test)} test rows`, { size: 11 });
    return `${big(all)} rows shuffled and split: ${big(run.rows.train)} to train the model, ${big(run.rows.test)} held back for testing. The inputs' averages and spreads and the model's weights are fitted on the training rows only. The baseline, always "${run.baseline}", is right on ${f3(run.baselineAcc)} of the test rows.`;
  }

  function drawModel() {
    title(`The model on the ${big(PROJECT_SETTINGS.nTest)} test rows`);
    if (!result) return waiting();
    const { run, model, test } = result;
    const c = confusion(model, test);
    const g = el('g', {}, svg);
    confusionGrid(g, { x: 0, y: 30, cell: 78 }).update(c);
    label(0, 240, `flagging at ${f2(THRESHOLD)}`, { size: 11 });
    // Accuracy: the baseline against the model.
    const xa = linearScale([0, 1], [318, 430]);
    label(250, 50, 'accuracy', { fill: INK, weight: 700 });
    const accRow = (y, text, v, solid) => {
      label(310, y + 15, text, { anchor: 'end', fill: INK, size: 12 });
      el('rect', { x: xa(0), y, width: xa(v) - xa(0), height: 20, ...(solid ? { fill: CYAN, 'fill-opacity': 0.55, stroke: CYAN } : { fill: 'none', stroke: MUTED, 'stroke-dasharray': '2 3' }), 'stroke-width': 1.5 }, svg);
      label(xa(v) - 4, y + 15, f3(v), { anchor: 'end', fill: STRONG, size: 11, weight: 600, mono: true });
    };
    accRow(62, 'baseline', run.baselineAcc, false);
    accRow(92, 'model', run.acc, true);
    // The AUC with its bootstrap interval, on a 0.5 … 1 scale.
    const xu = linearScale([0.5, 1], [262, 430]);
    label(250, 150, 'AUC and its 95% interval', { fill: INK, weight: 700 });
    const y = 186;
    line(xu(0.5), y + 22, xu(1), y + 22);
    for (const t of [0.5, 0.75, 1]) {
      line(xu(t), y + 22, xu(t), y + 26);
      el('text', { x: xu(t), y: y + 40, 'text-anchor': 'middle', fill: MUTED, 'font-family': MONO, 'font-size': 11, text: String(t) }, svg);
    }
    line(xu(run.ci[0]), y, xu(run.ci[1]), y, { stroke: STRONG, 'stroke-width': 2 });
    for (const v of run.ci) line(xu(v), y - 7, xu(v), y + 7, { stroke: STRONG, 'stroke-width': 2 });
    el('circle', { cx: xu(run.auc), cy: y, r: 5, fill: CYAN, stroke: BG, 'stroke-width': 1 }, svg);
    label(xu(run.auc), y - 12, f3(run.auc), { anchor: 'middle', fill: CYAN, weight: 700, mono: true });
    label(250, 260, `interval ${f3(run.ci[0])} to ${f3(run.ci[1])},`, { fill: INK, size: 11 });
    label(250, 276, `from ${big(PROJECT_SETTINGS.B)} bootstrap resamples`, { fill: INK, size: 11 });
    label(0, 316, 'outlined cells: right · dashed cells: wrong · dotted bar: baseline', { size: 11 });
    return `On the ${big(run.rows.test)} test rows, flagging at ${f2(THRESHOLD)}: caught ${big(c.tp)}, missed ${big(c.fn)}, false alarms ${big(c.fp)}, cleared ${big(c.tn)}. Accuracy ${f3(run.acc)} against the baseline's ${f3(run.baselineAcc)}. AUC ${f3(run.auc)}, 95% interval ${f3(run.ci[0])} to ${f3(run.ci[1])} from ${big(PROJECT_SETTINGS.B)} bootstrap resamples.`;
  }

  function drawCalibration() {
    title('Calibration on the test rows');
    if (!result) return waiting();
    const { rows, top } = calibrationStory(result.run.calibration);
    const cols = [[4, 'bin', 'start'], [108, 'rows', 'end'], [186, 'predicted', 'end'], [262, 'observed', 'end']];
    for (const [x, t, a] of cols) label(x, 40, t, { anchor: a, fill: INK, size: 11, mono: true });
    label(350, 40, 'observed − predicted', { anchor: 'middle', fill: INK, size: 11 });
    line(0, 47, 438, 47);
    const span = Math.max(0.12, ...rows.map((b) => Math.abs(b.gap)));
    const xg = linearScale([-span, span], [290, 382]);
    const rh = 22;
    rows.forEach((b, i) => {
      const y = 64 + i * rh;
      if (b === top) el('rect', { x: 0, y: y - 15, width: 438, height: rh - 2, rx: 3, fill: 'none', stroke: STRONG, 'stroke-width': 1.5 }, svg);
      label(4, y, binName(b), { fill: STRONG, size: 12, mono: true });
      label(108, y, String(b.n), { anchor: 'end', fill: STRONG, size: 12, mono: true });
      label(186, y, f3(b.meanP), { anchor: 'end', fill: STRONG, size: 12, mono: true });
      label(262, y, f3(b.observed), { anchor: 'end', fill: STRONG, size: 12, mono: true });
      const up = b.gap >= 0;
      el('rect', {
        x: Math.min(xg(0), xg(b.gap)), y: y - 11, width: Math.max(1, Math.abs(xg(b.gap) - xg(0))), height: 13,
        fill: up ? CYAN : VIOLET, 'fill-opacity': up ? 0.55 : 0.45, stroke: up ? CYAN : VIOLET, 'stroke-width': 1, ...(up ? {} : { 'stroke-dasharray': '3 2' }),
      }, svg);
      label(436, y, signed3(b.gap), { anchor: 'end', fill: STRONG, size: 11, mono: true });
    });
    const yEnd = 64 + rows.length * rh - 12;
    line(xg(0), 50, xg(0), yEnd, { stroke: MUTED, 'stroke-dasharray': '2 3' });
    label(0, 300, 'bars right (solid): more failed than predicted', { size: 11 });
    label(0, 316, 'bars left (dashed): fewer · outlined row: the largest gap', { size: 11 });
    return `Calibration table on the test rows: ${rows.map((b) => `${binName(b)}: ${b.n} rows, predicted ${f3(b.meanP)}, observed ${f3(b.observed)}`).join('; ')}. The largest gap is in the ${binName(top)} bin.`;
  }

  function drawImportance() {
    title('What the model relies on');
    if (!result) return waiting();
    const order = importanceOrder(result.run);
    const top = Math.max(0.25, Math.ceil(order[0].mean * 20) / 20);
    const yEnd = bars(order.map((o) => ({ name: o.feature, value: o.mean, text: f3(o.mean) })), { top, ticks: [0, top / 2, top].map((t) => Number(t.toFixed(3))), y0: 80 });
    label(0, yEnd + 44, `mean drop in AUC when the input is shuffled, over ${PROJECT_SETTINGS.repeats} shuffles`, { size: 11 });
    label(0, yEnd + 60, `of the ${big(result.run.rows.test)} test rows`, { size: 11 });
    return `Permutation importance, the mean drop in AUC over ${PROJECT_SETTINGS.repeats} shuffles of the test rows: ${order.map((o) => `${o.feature} ${f3(o.mean)}`).join(', ')}.`;
  }

  function drawMonitor() {
    title(`later.csv: ${big(PROJECT_SETTINGS.nLater)} new students, no outcomes yet`);
    if (!result) return waiting();
    const { run } = result;
    const top = Math.max(0.5, Math.ceil(Math.max(...FEATURES.map((f) => run.psi[f])) * 4) / 4);
    const items = FEATURES.map((f) => ({ name: f, value: run.psi[f], text: `${f3(run.psi[f])}${run.psi[f] >= PSI_ALARM ? ' !' : ''}` }));
    const yEnd = bars(items, { top, ticks: [0, top / 2, top], y0: 80, mark: { at: PSI_ALARM, text: `alarm line ${PSI_ALARM}` } });
    label(0, yEnd + 44, 'PSI of each input against the training rows', { size: 11 });
    label(0, yEnd + 60, `"!": at or above the alarm line of ${PSI_ALARM}`, { size: 11 });
    const flagged = FEATURES.filter((f) => run.psi[f] >= PSI_ALARM);
    return `PSI of each input in later.csv against the training rows: ${FEATURES.map((f) => `${f} ${f3(run.psi[f])}`).join(', ')}. ${flagged.length ? `At or above the alarm line of ${PSI_ALARM}: ${flagged.join(', ')}.` : `Every PSI is below ${PSI_ALARM}.`}`;
  }

  const DRAW = [drawQuestion, drawSplit, drawModel, drawCalibration, drawImportance, drawMonitor];
  function draw() {
    const isKit = step === KIT_STEP;
    svg.style.display = isKit ? 'none' : '';
    host.style.display = isKit ? '' : 'none';
    svg.replaceChildren();
    if (isKit) return;
    svg.setAttribute('aria-label', DRAW[step]());
  }

  return {
    count: STEP_COUNT,
    show(i) {
      step = i;
      draw();
      work();
    },
    work: () => ({ pieces, done: result !== null }),
  };
}
