// Level 7 grid view: draws the shared grid world (rl.js) into an SVG group.
// Pure helpers (cellRect, valueFill, arrowFor, scheduleRun, inSlices) are tested in Node; the
// DOM is only touched inside createGridView. All text goes in with textContent, never as markup.
import {el} from './plot.js';

const key = (r, c) => `${r},${c}`;
const MINUS = '−';

// Pixel box of a grid cell: row 0 is the top row.
export function cellRect(r, c, cell) {
  return {x: c * cell, y: r * cell, w: cell, h: cell};
}

// Strongest fill. Capped so --ml-strong text keeps at least 4.5:1 on it (see the tests).
export const MAX_FILL = 0.4;

// Shade for a value: class picks cyan (positive) or violet (negative), opacity grows with
// |v| on one scale for both signs. The value is also printed in the cell, so colour never
// carries the meaning alone.
export function valueFill(v, vmin, vmax) {
  const m = Math.max(Math.abs(vmin), Math.abs(vmax));
  if (!(m > 0) || v === 0) return {cls: 'gw-zero', opacity: 0};
  const t = Math.min(1, Math.abs(v) / m);
  return {cls: v > 0 ? 'gw-pos' : 'gw-neg', opacity: MAX_FILL * t};
}

// A small triangle pointing the way of the action, in unit coordinates around (0, 0).
const ARROWS = {
  up: {points: [[0, -1], [-0.8, 0.7], [0.8, 0.7]], glyph: '↑', label: 'up'},
  right: {points: [[1, 0], [-0.7, -0.8], [-0.7, 0.8]], glyph: '→', label: 'right'},
  down: {points: [[0, 1], [-0.8, -0.7], [0.8, -0.7]], glyph: '↓', label: 'down'},
  left: {points: [[-1, 0], [0.7, -0.8], [0.7, 0.8]], glyph: '←', label: 'left'},
};
export function arrowFor(action) {
  return ARROWS[action] || null;
}

// A cancellable stepper over indices 0..total-1. The caller's loop owns the timer and calls
// next() once per tick (tickMs is carried for it). Reduced motion yields the last index once.
export function scheduleRun(total, tickMs, reduced) {
  let i = 0;
  let live = total > 0;
  return {
    tickMs,
    next() {
      if (!live) return null;
      if (reduced) { live = false; return total - 1; }
      const out = i++;
      if (i >= total) live = false;
      return out;
    },
    cancel() { live = false; },
  };
}

// Long work split into tasks of about budgetMs each, so a slow phone never runs one long
// task. work() does one small piece and returns true once everything is done; the pieces
// run in the same order as in one go, so the results are the same. Returns {cancel}.
export function inSlices(work, onDone = () => {}, {budgetMs = 8, now = () => performance.now(), later = (f) => setTimeout(f, 0)} = {}) {
  let live = true;
  const tick = () => {
    if (!live) return;
    const t0 = now();
    let done;
    do done = work(); while (!done && now() - t0 < budgetMs);
    if (done) { live = false; onDone(); } else later(tick);
  };
  later(tick);
  return {cancel() { live = false; }};
}

const fmtV = (v) => {
  const t = (Math.round(v * 10) / 10).toFixed(1);
  return t.startsWith('-') ? MINUS + t.slice(1) : t;
};
const fmtReward = (v) => (v < 0 ? MINUS + String(-v) : '+' + v);

// createGridView(svgGroup, world, {cell, x, y, selectable, onSelect}) -> {draw, clear}.
// draw({agent, values, policy, q, path, highlight}): states are "r,c" strings.
export function createGridView(svgGroup, world, {cell = 56, x = 0, y = 0, selectable = false, onSelect = null} = {}) {
  const root = el('g', {class: 'gw', transform: `translate(${x} ${y})`}, svgGroup);
  const centre = (s) => {
    const [r, c] = s.split(',').map(Number);
    const b = cellRect(r, c, cell);
    return [b.x + cell / 2, b.y + cell / 2];
  };

  function clear() {
    while (root.firstChild) root.removeChild(root.firstChild);
  }

  function draw({agent, values, policy, q, path, highlight} = {}) {
    clear();
    // Layers: cells (backgrounds, fills, shapes), then path and agent, then every printed
    // number and arrow on top so nothing printed is ever hidden.
    const cellsLayer = el('g', {class: 'gw-cells'}, root);
    const markLayer = el('g', {class: 'gw-marks'}, root);
    const textLayer = el('g', {class: 'gw-text'}, root);
    let vmin = 0;
    let vmax = 0;
    if (values) {
      for (const s of world.states) {
        if (world.isTerminal(s)) continue;
        vmin = Math.min(vmin, values[s]);
        vmax = Math.max(vmax, values[s]);
      }
    }
    const hi = new Set(highlight || []);
    for (let r = 0; r < world.rows; r++) {
      for (let c = 0; c < world.cols; c++) {
        const s = key(r, c);
        const b = cellRect(r, c, cell);
        const wall = world.walls.has(s);
        const term = !wall && world.isTerminal(s);
        const g = el('g', {class: 'gw-cell' + (wall ? ' gw-wall' : '') + (hi.has(s) ? ' gw-hi' : ''), 'data-state': s}, cellsLayer);
        el('rect', {class: 'gw-bg', x: b.x, y: b.y, width: b.w, height: b.h}, g);
        const cx = b.x + cell / 2;
        const cy = b.y + cell / 2;
        if (wall) {
          el('rect', {class: 'gw-wall-fill', x: b.x + 1, y: b.y + 1, width: b.w - 2, height: b.h - 2}, g);
          continue;
        }
        if (term) {
          const reward = world.terminalReward.get(s);
          const bad = reward < 0;
          const u = cell * 0.2;
          const sy = cy - cell * 0.12;
          if (bad) {
            // hazard: a cross
            el('path', {class: 'gw-shape gw-hazard', d: `M${cx - u} ${sy - u}L${cx + u} ${sy + u}M${cx + u} ${sy - u}L${cx - u} ${sy + u}`}, g);
          } else {
            // goal: a diamond
            el('polygon', {class: 'gw-shape gw-goal', points: `${cx},${sy - u * 1.2} ${cx + u * 1.2},${sy} ${cx},${sy + u * 1.2} ${cx - u * 1.2},${sy}`}, g);
          }
          el('text', {class: 'gw-reward', x: cx, y: b.y + cell * 0.8, 'text-anchor': 'middle', text: fmtReward(reward)}, textLayer);
        } else {
          if (values && values[s] !== undefined) {
            const f = valueFill(values[s], vmin, vmax);
            el('rect', {class: `gw-fill ${f.cls}`, x: b.x + 1, y: b.y + 1, width: b.w - 2, height: b.h - 2, 'fill-opacity': f.opacity}, g);
          }
          if (s === world.start) {
            el('rect', {class: 'gw-start', x: b.x + 1.5, y: b.y + 1.5, width: b.w - 3, height: b.h - 3, rx: 3}, g);
          }
          const withValue = values && values[s] !== undefined;
          if (withValue) {
            el('text', {class: 'gw-value', x: cx, y: b.y + cell * 0.82, 'text-anchor': 'middle', text: fmtV(values[s])}, textLayer);
          }
          const a = policy && arrowFor(policy[s]);
          if (a) {
            const k = cell * (q ? 0.05 : 0.13); // small beside the four Q numbers
            const ay = withValue ? cy - cell * 0.08 : cy;
            const pts = a.points.map(([px, py]) => `${(cx + px * k).toFixed(1)},${(ay + py * k).toFixed(1)}`).join(' ');
            el('polygon', {class: 'gw-arrow', points: pts}, textLayer);
          }
          if (q && q[s]) {
            const pad = 3;
            const spots = [
              [cx, b.y + 10, 'middle'], // up
              [b.x + b.w - pad, cy + 3, 'end'],  // right
              [cx, b.y + b.h - 5, 'middle'],   // down
              [b.x + pad, cy + 3, 'start'],      // left
            ];
            q[s].forEach((val, i) => {
              if (i > 3) return;
              el('text', {class: 'gw-q', x: spots[i][0], y: spots[i][1], 'text-anchor': spots[i][2], text: fmtV(val)}, textLayer);
            });
          }
        }
        if (selectable) {
          g.setAttribute('tabindex', '0');
          g.setAttribute('role', 'button');
          g.setAttribute('aria-label', `Row ${r + 1}, column ${c + 1}`);
          const pick = () => { if (onSelect) onSelect(s); };
          g.addEventListener('click', pick);
          g.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); }
          });
        }
      }
    }
    if (path && path.length > 1) {
      el('polyline', {class: 'gw-path', points: path.map((s) => centre(s).map((n) => n.toFixed(1)).join(',')).join(' ')}, markLayer);
    }
    if (agent) {
      const [ax, ay] = centre(agent);
      el('circle', {class: 'gw-agent', cx: ax, cy: ay, r: cell * 0.14}, markLayer);
    }
  }

  return {draw, clear};
}
