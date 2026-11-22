// Level 8 shared pictures: confusion grid, curve plot with a threshold dot, reliability
// diagram and waterfall. Each view takes an SVG group and returns {update(data), clear()};
// update() redraws from scratch, so it is safe to call as often as a slider moves.
// Pure helpers (waterfallSteps, binRadius, toXY) are tested in Node; the DOM is only touched
// inside the views. All text goes in with textContent, never as markup.
import {el, linearScale, axes, pathFrom, fmt} from './plot.js';

const MINUS = '−';
// Printed step: a step that rounds to 0.00 prints "0.00" with no sign, so it never reads as a rise.
export const signed = (v) => {
  const t = (Math.round(Math.abs(v) * 100) / 100).toFixed(2);
  if (Number(t) === 0) return t;
  return (v < 0 ? MINUS : '+') + t;
};
const plain = (v) => {
  const t = (Math.round(Math.abs(v) * 100) / 100).toFixed(2);
  return (v < 0 && Number(t) !== 0 ? MINUS : '') + t;
};

function wipe(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

// A fresh root group per view, so clear() never touches anything else in the caller's group.
function root(g, cls) {
  return el('g', {class: `pv ${cls}`}, g);
}

// ---------- pure helpers ----------

// Running totals for a waterfall: each feature moves the value from `from` to `to`.
// Order is the features list, or the keys of phi when none is given.
export function waterfallSteps(base, phi, features) {
  const names = features || Object.keys(phi || {});
  const out = [];
  let at = base;
  for (const feature of names) {
    const to = at + (phi[feature] || 0);
    out.push({feature, from: at, to});
    at = to;
  }
  return out;
}

// Dot radius for a reliability bin: grows with the square root of n,
// 0 for an empty bin so it is never drawn.
export const MIN_R = 3;
export const MAX_R = 12;
export function binRadius(n, nMax) {
  if (!(n > 0) || !(nMax > 0)) return 0;
  return MIN_R + (MAX_R - MIN_R) * Math.sqrt(Math.min(1, n / nMax));
}

// Points as [x, y] pairs from objects like {recall, precision}, skipping null or non-finite.
export function toXY(points, xKey, yKey) {
  const out = [];
  for (const p of points || []) {
    const x = p[xKey];
    const y = p[yKey];
    if (x === null || y === null || x === undefined || y === undefined) continue;
    if (Number.isFinite(x) && Number.isFinite(y)) out.push([x, y]);
  }
  return out;
}

// Positive class is "fails": rows are what actually happened, columns what the model said.
export const CONFUSION_LABELS = {rows: ['fails', 'passes'], cols: ['flagged', 'not flagged']};

// ---------- views ----------

// A count with a comma every three digits, as the lesson text writes it: 1960 → "1,960".
export const withCommas = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');

// 2x2 grid with printed counts. Cells are told apart by position and label, and the two
// correct cells (tp, tn) carry a heavier outline as well as a fill.
export function confusionGrid(g, {x = 0, y = 0, cell = 80} = {}) {
  const r = root(g, 'pv-confusion');
  const lead = cell * 0.9; // room for row labels
  const head = 34;         // room for column labels
  function clear() { wipe(r); }
  function update({tp = 0, fp = 0, tn = 0, fn = 0} = {}) {
    clear();
    const counts = [[tp, fn], [fp, tn]]; // [row][col]: row fails/passes, col flagged/not flagged
    const right = [[true, false], [false, true]];
    const names = [['true positive', 'false negative'], ['false positive', 'true negative']];
    const words = [['caught', 'missed'], ['false alarm', 'cleared']]; // short plain names under each count
    el('text', {class: 'pv-axis', x: x + lead + cell, y: y + 10, 'text-anchor': 'middle', text: 'Model said'}, r);
    CONFUSION_LABELS.cols.forEach((label, c) => {
      el('text', {class: 'pv-label', x: x + lead + c * cell + cell / 2, y: y + head - 8, 'text-anchor': 'middle', text: label}, r);
    });
    CONFUSION_LABELS.rows.forEach((label, i) => {
      const cy = y + head + i * cell + cell / 2;
      el('text', {class: 'pv-label', x: x + lead - 8, y: cy + 4, 'text-anchor': 'end', text: label}, r);
    });
    el('text', {class: 'pv-axis', x: x + 4, y: y + head + cell, transform: `rotate(-90 ${x + 4} ${y + head + cell})`, 'text-anchor': 'middle', text: 'Actually'}, r);
    for (let i = 0; i < 2; i++) {
      for (let c = 0; c < 2; c++) {
        const cx = x + lead + c * cell;
        const cy = y + head + i * cell;
        const g1 = el('g', {class: 'pv-cell' + (right[i][c] ? ' pv-right' : ' pv-wrong'), 'data-cell': names[i][c]}, r);
        el('rect', {class: 'pv-cell-bg', x: cx + 1, y: cy + 1, width: cell - 2, height: cell - 2, rx: 3}, g1);
        el('text', {class: 'pv-count', x: cx + cell / 2, y: cy + cell / 2 + 8, 'text-anchor': 'middle', text: withCommas(counts[i][c])}, g1);
        el('text', {class: 'pv-cell-name', x: cx + cell / 2, y: cy + 17, 'text-anchor': 'middle', text: words[i][c]}, g1);
      }
    }
  }
  return {update, clear};
}

// Curves in a box {x, y, w, h} on a 0..1 square. series: [{points: [[x, y], ...], dashed}].
// The first series is solid cyan; every later series is violet and always dashed, so they differ
// without colour. An optional series label is printed at the end of its line.
// dot {x, y} is the threshold marker: a ring with a cross-hair, not just a coloured blob.
export function curvePlot(g, box, {xLabel = '', yLabel = '', diagonal = false} = {}) {
  const r = root(g, 'pv-curve');
  const xs = linearScale([0, 1], [box.x, box.x + box.w]);
  const ys = linearScale([0, 1], [box.y + box.h, box.y]);
  function clear() { wipe(r); }
  function update({series = [], dot = null} = {}) {
    clear();
    axes(r, xs, ys, {xLabel, yLabel});
    if (diagonal) {
      el('path', {class: 'pv-diagonal', d: pathFrom([[0, 0], [1, 1]], xs, ys)}, r);
    }
    series.forEach((s, i) => {
      const dashed = i > 0 || s.dashed === true;
      el('path', {class: `pv-line pv-s${i % 2}` + (dashed ? ' pv-dashed' : ''), d: pathFrom(s.points || [], xs, ys)}, r);
      const last = (s.points || []).filter((p) => Number.isFinite(p[0]) && Number.isFinite(p[1])).pop();
      if (s.label && last) {
        const px = xs(last[0]);
        el('text', {class: `pv-series-label pv-s${i % 2}-text`, x: Math.min(px, box.x + box.w) - 12, y: ys(last[1]) + (i % 2 ? 16 : -8), 'text-anchor': 'end', text: s.label}, r);
      }
    });
    if (dot && Number.isFinite(dot.x) && Number.isFinite(dot.y)) {
      const px = xs(dot.x);
      const py = ys(dot.y);
      el('path', {class: 'pv-cross', d: `M${px - 9},${py}H${px + 9}M${px},${py - 9}V${py + 9}`}, r);
      el('circle', {class: 'pv-dot', cx: px, cy: py, r: 5}, r);
    }
  }
  return {update, clear};
}

// Reliability diagram: mean predicted probability against the observed share of fails.
// Dot area follows the number of students in the bin; empty bins are not drawn.
export function reliabilityPlot(g, box) {
  const r = root(g, 'pv-reliability');
  const xs = linearScale([0, 1], [box.x, box.x + box.w]);
  const ys = linearScale([0, 1], [box.y + box.h, box.y]);
  function clear() { wipe(r); }
  function update({bins = []} = {}) {
    clear();
    axes(r, xs, ys, {xLabel: 'Predicted probability of failing', yLabel: 'Share who failed'});
    el('path', {class: 'pv-diagonal', d: pathFrom([[0, 0], [1, 1]], xs, ys)}, r);
    el('text', {class: 'pv-note', x: xs(0.98), y: ys(0.08), 'text-anchor': 'end', text: 'perfectly calibrated'}, r);
    const live = bins.filter((b) => b.n > 0 && Number.isFinite(b.meanP) && Number.isFinite(b.observed));
    const nMax = live.reduce((m, b) => Math.max(m, b.n), 0);
    if (live.length > 1) {
      el('path', {class: 'pv-line pv-s0', d: pathFrom(live.map((b) => [b.meanP, b.observed]), xs, ys)}, r);
    }
    for (const b of live) {
      const c = el('circle', {class: 'pv-bin', cx: xs(b.meanP), cy: ys(b.observed), r: binRadius(b.n, nMax)}, r);
      c.setAttribute('data-n', String(b.n));
    }
  }
  return {update, clear};
}

// Waterfall of a Shapley explanation: a base row, one bar per feature, a prediction row.
// Direction is carried by the bar's pointed end (right = raises, left = lowers), the printed
// signed value, and a dashed outline on the lowering bars, as well as by colour.
export function waterfall(g, box) {
  const r = root(g, 'pv-waterfall');
  const labelW = Math.min(110, box.w * 0.34);
  function clear() { wipe(r); }
  function update({base = 0, phi = {}, features} = {}) {
    clear();
    const steps = waterfallSteps(base, phi, features);
    const end = steps.length ? steps[steps.length - 1].to : base;
    const values = [0, base, end, ...steps.flatMap((s) => [s.from, s.to])];
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const pad = (hi - lo) * 0.18 || 0.1;
    const x0 = box.x + labelW;
    const x1 = box.x + box.w - 44;
    const xs = linearScale([lo - pad * 0.2, hi + pad], [x0, x1]);
    const rows = steps.length + 2;
    const rh = box.h / rows;
    const bh = Math.min(22, rh * 0.62);
    const rowY = (i) => box.y + i * rh + (rh - bh) / 2;
    const tick = (v) => el('line', {class: 'pv-guide', x1: xs(v), x2: xs(v), y1: box.y, y2: box.y + box.h}, r);
    tick(base);
    const ends = [];
    const total = (label, v, i) => {
      const y = rowY(i);
      el('text', {class: 'pv-label', x: box.x + labelW - 8, y: y + bh / 2 + 4, 'text-anchor': 'end', text: label}, r);
      el('rect', {class: 'pv-total', x: Math.min(xs(0), xs(v)), y, width: Math.abs(xs(v) - xs(0)), height: bh, rx: 2}, r);
      el('text', {class: 'pv-value', x: Math.max(xs(0), xs(v)) + 6, y: y + bh / 2 + 4, text: plain(v)}, r);
    };
    total('base', base, 0);
    steps.forEach((s, k) => {
      const i = k + 1;
      const y = rowY(i);
      const up = Math.round((s.to - s.from) * 100) >= 0; // same rounding as the printed value
      const a = xs(s.from);
      const b = xs(s.to);
      const tip = Math.min(8, Math.abs(b - a));
      const dir = up ? 1 : -1;
      const pts = [[a, y], [b - dir * tip, y], [b, y + bh / 2], [b - dir * tip, y + bh], [a, y + bh]];
      el('text', {class: 'pv-label', x: box.x + labelW - 8, y: y + bh / 2 + 4, 'text-anchor': 'end', text: s.feature}, r);
      el('polygon', {class: 'pv-step ' + (up ? 'pv-up' : 'pv-down'), points: pts.map((p) => p.map((n) => n.toFixed(1)).join(',')).join(' ')}, r);
      el('text', {class: 'pv-value', x: Math.max(a, b) + 6, y: y + bh / 2 + 4, text: signed(s.to - s.from)}, r);
      ends.push(b);
    });
    total('prediction', end, rows - 1);
    tick(end);
    // a short scale along the foot so the bars can be read against numbers
    const foot = box.y + box.h + 14;
    for (const t of xs.ticks(4)) {
      el('text', {class: 'pv-axis', x: xs(t), y: foot, 'text-anchor': 'middle', text: fmt(t)}, r);
    }
  }
  return {update, clear};
}
