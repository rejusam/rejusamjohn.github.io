// Lesson L7.3, "Rewards now and later": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l7-discounting.test.mjs); the
// DOM is only touched inside createStage. Every value comes from valueIteration and
// greedyPolicy in rl.js on the shared grid. All text goes in with textContent.

import {
  GRID, ACTIONS, makeGrid, step as move, valueIteration, greedyPolicy, discountedReturn,
} from '../assets/rl.js';
import { createGridView, scheduleRun, inSlices } from '../assets/grid-view.js';
import { el } from '../assets/plot.js';

export const WORLD = makeGrid(GRID);
// The slider: 0 to GAMMA_MAX in steps of GAMMA_STEP. Every step opens at GAMMA_DEFAULT.
export const GAMMA_DEFAULT = 0.9;
export const GAMMA_MAX = 0.99;
export const GAMMA_STEP = 0.01;
// Step 5 sets this small discount beside GAMMA_DEFAULT.
export const GAMMA_LOW = 0.5;
// Step 1's table: +10 reached on move 1 to TABLE_MOVES (the far goal is 8 moves from the start).
export const TABLE_MOVES = 8;
// Value iteration stops when no square changes by TOL or more, or after SWEEP_CAP sweeps
// (the rl.js defaults). On this grid it settles in at most 9 sweeps at every slider stop.
export const TOL = 1e-6;
export const SWEEP_CAP = 200;
// Rows in step 3's chart of the biggest change per sweep.
export const MAX_SWEEPS_SHOWN = 9;
// Time between sweeps when Run plays them.
export const SWEEP_MS = 650;
// Two moves count as tied when their worth differs by less than this.
export const TIE_TOL = 1e-9;

const MINUS = '−';
const sign = (t) => (t.startsWith('-') ? MINUS + t.slice(1) : t);
const zero = (t) => (/^−0(\.0+)?$/.test(t) ? t.slice(1) : t);
// One decimal, as the grid prints it.
export const fmt1 = (v) => zero(sign((Math.round(v * 10) / 10).toFixed(1)));
const f2 = (v) => zero(sign(v.toFixed(2)));
// Up to three decimals, trailing zeros dropped: 4.846, 10, 8.9.
const f3 = (v) => zero(sign(String(Number(v.toFixed(3)))));
export const gtxt = (g) => String(Number(g.toFixed(2)));
const reward = (v) => (v < 0 ? MINUS + String(-v) : '+' + v);
const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const sup = (n) => String(n).split('').map((d) => SUP[Number(d)]).join('');

// Every slider stop, 0 to GAMMA_MAX.
export const gammaStops = () => Array.from({ length: Math.round(GAMMA_MAX / GAMMA_STEP) + 1 }, (_, i) => Number((i * GAMMA_STEP).toFixed(2)));

// ---- step 1: the same +10, later -------------------------------------------------------

// What +10 is worth now if it arrives on move k: the discounted return of k - 1 zero
// rewards and then +10, which is gamma^(k-1) x 10.
export function worthTable(gamma, n = TABLE_MOVES) {
  return Array.from({ length: n }, (_, i) => {
    const k = i + 1;
    return { k, factor: gamma ** (k - 1), worth: discountedReturn([...Array(k - 1).fill(0), 10], gamma) };
  });
}

export const tableLines = (gamma) => worthTable(gamma).map((r) => ({
  k: String(r.k),
  factor: `γ${sup(r.k - 1)} = ${f3(r.factor)}`,
  worth: f2(r.worth),
}));

// ---- value iteration --------------------------------------------------------------------

const cache = new Map();
export function solve(gamma) {
  if (!cache.has(gamma)) cache.set(gamma, valueIteration(WORLD, gamma, { tol: TOL, maxSweeps: SWEEP_CAP }));
  return cache.get(gamma);
}

// The values after k sweeps: sweep 0 is every square at 0.
export function valuesAfter(gamma, k) {
  if (k === 0) return Object.fromEntries(WORLD.states.map((s) => [s, 0]));
  return solve(gamma).sweeps[k - 1].V;
}

// The start square's value after each sweep, and whether that sweep changed it.
export function startHistory(gamma) {
  let prev = 0;
  return solve(gamma).sweeps.map((sw, i) => {
    const v = sw.V[WORLD.start];
    const out = { k: i + 1, v, changed: v !== prev };
    prev = v;
    return out;
  });
}

export function sweepStatus({ k, n, settled }) {
  if (k === 0) return 'values start at 0: press Sweep';
  if (k < n) return `sweep ${k} of ${n}`;
  return settled ? `settled after ${n} sweeps` : `did not settle in ${n} sweeps`;
}

// Each move from square s: its reward, where it lands, and reward + gamma x V(landing),
// with nothing added after an exit.
export function backups(gamma, s, V = solve(gamma).V) {
  return ACTIONS.map((action) => {
    const o = move(WORLD, s, action);
    return { action, reward: o.r, to: o.s2, done: o.done, stays: o.s2 === s, q: o.r + (o.done ? 0 : gamma * V[o.s2]) };
  });
}

// Squares (not walls or exits) where two or more moves are equally good.
export function tiedSquares(gamma) {
  return WORLD.states.filter((s) => {
    if (WORLD.isTerminal(s)) return false;
    const qs = backups(gamma, s).map((b) => b.q);
    const best = Math.max(...qs);
    return qs.filter((q) => Math.abs(q - best) < TIE_TOL).length > 1;
  });
}

const kindOf = (s) => {
  const r = WORLD.terminalReward.get(s);
  if (r === undefined) return null;
  if (r < 0) return 'hazard';
  return r === Math.max(...WORLD.terminalReward.values()) ? 'far' : 'near';
};

// Follow the greedy arrows from the start until an exit, or until a square repeats (the
// arrows then loop for ever, so no exit is reached).
export function greedyPath(gamma) {
  const pi = greedyPolicy(WORLD, solve(gamma).V, gamma);
  const states = [WORLD.start];
  const actions = [];
  const seen = new Set(states);
  let s = WORLD.start;
  for (;;) {
    const a = pi[s];
    const o = move(WORLD, s, a);
    if (!o.done && seen.has(o.s2)) return { states, actions, end: 'none', policy: pi };
    actions.push(a);
    states.push(o.s2);
    seen.add(o.s2);
    s = o.s2;
    if (o.done) return { states, actions, end: kindOf(s), policy: pi };
  }
}

export function pathWords(p) {
  if (p.end === 'none') return 'reaches no goal';
  const n = p.actions.length;
  const name = { near: '+3 goal', far: '+10 goal', hazard: 'hazard' }[p.end];
  return `${name} in ${n} ${n === 1 ? 'move' : 'moves'}`;
}

// "up 4 times, then right 4 times"
export function routeWords(actions) {
  const runs = [];
  for (const a of actions) {
    if (runs.length && runs.at(-1).a === a) runs.at(-1).n++;
    else runs.push({ a, n: 1 });
  }
  return runs.map((r) => `${r.a} ${r.n === 1 ? 'once' : `${r.n} times`}`).join(', then ');
}

// The two routes step 5 compares: the greedy paths at GAMMA_LOW and GAMMA_DEFAULT.
export const NEAR_ROUTE = greedyPath(GAMMA_LOW).actions;
export const FAR_ROUTE = greedyPath(GAMMA_DEFAULT).actions;

export function routeRewards(actions) {
  let s = WORLD.start;
  return actions.map((a) => { const o = move(WORLD, s, a); s = o.s2; return o.r; });
}
export const routeWorth = (actions, gamma) => discountedReturn(routeRewards(actions), gamma);

// Scan the slider stops above 0: the largest gamma that still goes near (with every stop
// below it near too) and the smallest that goes far.
export function findSwitch() {
  let nearMax = null;
  let farMin = null;
  for (const g of gammaStops().slice(1)) {
    const end = greedyPath(g).end;
    if (end === 'near' && farMin === null) nearMax = g;
    if (end === 'far' && farMin === null) farMin = g;
  }
  return { nearMax, farMin };
}

// Step 4's panel beside the grid.
export function policyLines(gamma) {
  const n = tiedSquares(gamma).length;
  const lines = [`γ = ${gtxt(gamma)}`, 'path from the start:', pathWords(greedyPath(gamma)), ''];
  if (n === 0) lines.push('no squares tie');
  else lines.push(`${n} ${n === 1 ? 'square ties' : 'squares tie'}: the`, 'arrow shows the first', 'of up, right, down, left');
  return lines;
}

// Step 6's panel: one line per move from square s, with its sum.
export function backupLines(gamma, s) {
  if (WORLD.isTerminal(s)) return [];
  const V = solve(gamma).V;
  const bs = backups(gamma, s, V);
  const best = Math.max(...bs.map((b) => b.q));
  return bs.map((b) => ({
    action: b.action,
    text: b.done ? `${b.action} ${reward(b.reward)} (exit)` : `${b.action} ${f3(b.reward)} + ${gtxt(gamma)} × ${f3(V[b.to])}`,
    result: f3(b.q),
    best: Math.abs(b.q - best) < TIE_TOL,
    stays: b.stays,
  }));
}

const place = (s) => {
  const [r, c] = s.split(',').map(Number);
  return `row ${r + 1}, column ${c + 1}`;
};
const at = (kind) => [...WORLD.terminalReward.keys()].find((s) => kindOf(s) === kind);

// ---- values written into the page -------------------------------------------------------

// Every number on the page: the light ones below, and the slider-wide ones (every stop solved).
export function pageValues() {
  return { ...lightValues(), ...scanValues() };
}

// The numbers that need every slider stop solved. The stage solves a few stops per task after
// load (solveStop, in stop order) and then fills these; the page already prints them.
export function scanValues() {
  const sw = findSwitch();
  return {
    'max-sweeps-slider': String(Math.max(...gammaStops().map((x) => solve(x).sweeps.length))),
    'switch-near': gtxt(sw.nearMax),
    'switch-far': gtxt(sw.farMin),
  };
}

// Solve slider stop i into solve's cache; true after the last stop.
export function solveStop(i) {
  const stops = gammaStops();
  solve(stops[i]);
  return i >= stops.length - 1;
}

export function lightValues() {
  const g = GAMMA_DEFAULT;
  const vi = solve(g);
  const far = greedyPath(g);
  const open = WORLD.states.filter((s) => !WORLD.isTerminal(s));
  const costs = discountedReturn(routeRewards(FAR_ROUTE).slice(0, -1), g);
  const goal = discountedReturn([...Array(FAR_ROUTE.length - 1).fill(0), WORLD.terminalReward.get(at('far'))], g);
  const v1 = valuesAfter(g, 1);
  const pos1 = open.filter((s) => v1[s] > 0).length;
  const d = vi.sweeps.map((sw) => sw.delta);
  const nextFar = open.find((s) => backups(g, s).some((b) => b.done && b.to === at('far')));
  const startB = backupLines(g, WORLD.start);
  const startEarly = startHistory(g).find((h) => h.v > 0);
  const startLate = startHistory(g).filter((h) => h.changed).at(-1).k;
  const bestB = startB.find((b) => b.best);
  return {
    'step-cost': reward(WORLD.stepReward),
    'near-reward': reward(WORLD.terminalReward.get(at('near'))),
    'far-reward': reward(WORLD.terminalReward.get(at('far'))),
    'hazard-reward': reward(WORLD.terminalReward.get(at('hazard'))),
    'gamma-default': gtxt(g),
    'gamma-low': gtxt(GAMMA_LOW),
    'gamma-max': gtxt(GAMMA_MAX),
    'gamma-step': gtxt(GAMMA_STEP),
    'far-low-worth': f2(worthTable(GAMMA_LOW).at(-1).worth),
    'table-moves': String(TABLE_MOVES),
    'far-worth': f2(goal),
    'v-start': f2(vi.V[WORLD.start]),
    'start-split': `${f2(costs)} + ${f2(goal)} = ${f2(costs + goal)}`,
    'v-next-far': f3(vi.V[nextFar]),
    'sweep1-pos': String(pos1),
    'sweep1-rest': String(open.length - pos1),
    'sweeps-default': String(vi.sweeps.length),
    'start-early': f2(startEarly.v),
    'start-early-sweep': String(startEarly.k),
    'start-late-sweep': String(startLate),
    'delta-first': f2(d[0]),
    'delta-second': f2(d[1]),
    'delta-third': f2(d[2]),
    'tol': '0.000001',
    'sweep-cap': String(SWEEP_CAP),
    'path-default': routeWords(far.actions),
    'ties-default': String(tiedSquares(g).length),
    'ties-zero': String(tiedSquares(0).length),
    'open-squares': String(open.length),
    'near-moves': String(NEAR_ROUTE.length),
    'far-moves': String(FAR_ROUTE.length),
    'far-costs': String(FAR_ROUTE.length - 1),
    'near-low': f2(routeWorth(NEAR_ROUTE, GAMMA_LOW)),
    'far-low': f2(routeWorth(FAR_ROUTE, GAMMA_LOW)),
    'near-high': f2(routeWorth(NEAR_ROUTE, g)),
    'far-high': f2(routeWorth(FAR_ROUTE, g)),
    'bellman-best': startB.filter((b) => b.best).map((b) => b.action).join(' and ').replace(/^./, (c) => c.toUpperCase()),
    'bellman-start': `${bestB.text.slice(bestB.action.length + 1)} = ${bestB.result}`,
    'start-at': place(WORLD.start),
  };
}

// ---- the stage --------------------------------------------------------------------------

const STRONG = '#f1f5f9';
const MUTED = '#94a3b8';
const CYAN = '#22d3ee';
const BG = '#0f172a';
const HALO = { stroke: BG, 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
const W = 440;
const H = 330;
// Grids are 40 units a square, so the panel beside them has 226 units: 25 characters of
// the 15-unit monospace text used at phone width.
const CELL = 40;
const PANEL_X = 214;

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  let step = 0;
  let gamma = GAMMA_DEFAULT;
  let k = 0;
  let picked = WORLD.start;
  let runner = null;
  let timer = null;

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };
  fill(lightValues());
  // The slider-wide numbers: one stop per piece, a few pieces per task, then fill them.
  let stop = 0;
  inSlices(() => solveStop(stop++), () => fill(scanValues()));

  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const button = (text, cls) => mk('button', { type: 'button', textContent: text, className: cls || '' });

  const gLabel = mk('label');
  const gInput = mk('input', { type: 'range', min: '0', max: String(GAMMA_MAX), step: String(GAMMA_STEP) });
  gInput.value = String(GAMMA_DEFAULT);
  const gOut = mk('output');
  gOut.setAttribute('aria-hidden', 'true');
  gLabel.append('γ', mk('span', { className: 'vh', textContent: ', the discount' }), ' ', gInput, ' ', gOut);

  const bar = mk('div', { className: 'trace-buttons' });
  const sweepBtn = button('Sweep');
  const runBtn = button('Run', 'trace-run');
  const resetBtn = button('Reset');
  bar.append(sweepBtn, runBtn, resetBtn);
  const status = mk('span', { className: 'trace-status', id: 'discounting-status' });
  controls.append(gLabel, bar, status);

  const n = () => solve(gamma).sweeps.length;

  function sync() {
    gLabel.style.display = step === 0 || step === 2 || step === 3 ? '' : 'none';
    // .trace-buttons sets display, which would beat the hidden attribute.
    bar.style.display = step === 2 ? '' : 'none';
    status.style.display = step === 2 ? '' : 'none';
    gOut.textContent = gtxt(gamma);
    gInput.setAttribute('aria-valuetext', `γ = ${gtxt(gamma)}`);
    runBtn.textContent = runner ? 'Pause' : 'Run';
    const over = k >= n();
    sweepBtn.disabled = over;
    if (over) sweepBtn.setAttribute('aria-describedby', status.id);
    else sweepBtn.removeAttribute('aria-describedby');
    status.textContent = runner ? 'sweeping…' : sweepStatus({ k, n: n(), settled: solve(gamma).settled });
  }

  // Sizes are in viewBox units. At phone width ml.css sets class stage-text to 15 units,
  // so every line here is laid out to fit at 15 units too.
  const label = (parent, x, y, text, { anchor = 'start', fill: colour = MUTED, size = 13, weight = 400 } = {}) =>
    el('text', { class: 'stage-text', x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, parent);

  const key = (y) => label(svg, 0, y, 'shade: cyan above 0, violet below 0', { size: 12 });

  // Step 1: the table.
  function drawTable() {
    label(svg, 0, 18, `what +10 is worth now, at γ = ${gtxt(gamma)}`, { fill: STRONG, weight: 700 });
    label(svg, 0, 46, 'move', { size: 12 });
    label(svg, 56, 46, 'multiplied by', { size: 12 });
    label(svg, W, 46, 'worth now', { anchor: 'end', size: 12 });
    const rows = worthTable(gamma);
    const lines = tableLines(gamma);
    rows.forEach((r, i) => {
      const y = 74 + i * 30;
      label(svg, 0, y, lines[i].k, { fill: STRONG });
      label(svg, 56, y, lines[i].factor);
      const w = (r.worth / 10) * 170;
      if (w > 0) el('rect', { x: 196, y: y - 13, width: w, height: 16, fill: CYAN, 'fill-opacity': 0.35, stroke: CYAN, 'stroke-width': 1.5 }, svg);
      label(svg, W, y, lines[i].worth, { anchor: 'end', fill: STRONG, weight: 700 });
    });
    label(svg, 0, 322, 'the +10 alone: move costs are not counted here', { size: 12 });
    return `Table: what +10 is worth now if it arrives on move 1 to ${TABLE_MOVES}, at γ = ${gtxt(gamma)}: ${lines.map((l) => `move ${l.k}, ${l.worth}`).join('; ')}.`;
  }

  // Steps 2, 3, 4 and 6: one grid with values and a panel beside it.
  function gridView(opts) {
    const g = el('g', {}, svg);
    return createGridView(g, WORLD, { cell: CELL, ...opts });
  }

  function drawValues() {
    const V = solve(gamma).V;
    gridView().draw({ values: V });
    label(svg, PANEL_X, 22, `γ = ${gtxt(gamma)}`, { fill: STRONG, weight: 700 });
    label(svg, PANEL_X, 50, 'the values once');
    label(svg, PANEL_X, 70, 'the sweeps settled');
    label(svg, PANEL_X, 104, `start: ${f2(V[WORLD.start])}`, { fill: STRONG, weight: 700 });
    label(svg, PANEL_X, 132, 'exits show their');
    label(svg, PANEL_X, 152, 'reward, not a value');
    key(300);
    return `The grid at γ = ${gtxt(gamma)}, each square showing its settled value and shaded by it. The start square's value is ${f2(V[WORLD.start])}. Exits show their reward.`;
  }

  function drawSweeps() {
    const sol = solve(gamma);
    const V = valuesAfter(gamma, k);
    gridView().draw({ values: V });
    label(svg, PANEL_X, 22, `γ = ${gtxt(gamma)}`, { fill: STRONG, weight: 700 });
    label(svg, PANEL_X, 46, sweepStatus({ k, n: sol.sweeps.length, settled: sol.settled }).replace(': press Sweep', ''));
    label(svg, PANEL_X, 76, 'biggest change', { fill: STRONG });
    label(svg, PANEL_X, 94, 'in each sweep', { fill: STRONG });
    const from = Math.max(0, k - MAX_SWEEPS_SHOWN);
    const shown = sol.sweeps.slice(from, k);
    shown.forEach((sw, i) => {
      const y = 118 + i * 18;
      label(svg, PANEL_X, y, String(from + i + 1), { size: 12 });
      const w = (sw.delta / 10) * 100;
      if (w > 0) el('rect', { x: PANEL_X + 22, y: y - 11, width: Math.min(100, w), height: 12, fill: CYAN, 'fill-opacity': 0.35, stroke: CYAN, 'stroke-width': 1 }, svg);
      label(svg, W, y, f2(sw.delta), { anchor: 'end', size: 12, fill: STRONG });
    });
    key(300);
    const ds = shown.map((sw) => f2(sw.delta)).join(', ');
    return `The grid at γ = ${gtxt(gamma)} after ${k} of ${sol.sweeps.length} sweeps, each square showing its value. ${k ? `Biggest change in each sweep so far: ${ds}.` : 'All values start at 0.'}`;
  }

  function drawPolicy() {
    const p = greedyPath(gamma);
    gridView().draw({ values: solve(gamma).V, policy: p.policy, path: p.states });
    policyLines(gamma).forEach((t, i) => label(svg, PANEL_X, 22 + i * 22, t, { fill: i === 0 || i === 2 ? STRONG : MUTED, weight: i === 0 || i === 2 ? 700 : 400 }));
    key(300);
    return `The grid at γ = ${gtxt(gamma)} with settled values, the greedy arrows and the path from the start, dashed: ${pathWords(p)}. ${policyLines(gamma).slice(4).join(' ')}`;
  }

  function drawNearFar() {
    const sides = [[GAMMA_LOW, 0], [GAMMA_DEFAULT, 240]];
    const words = [];
    for (const [g, x] of sides) {
      const p = greedyPath(g);
      const view = createGridView(el('g', {}, svg), WORLD, { cell: CELL, x, y: 30 });
      view.draw({ policy: p.policy, path: p.states });
      label(svg, x, 18, `γ = ${gtxt(g)}`, { fill: STRONG, weight: 700 });
      label(svg, x, 256, pathWords(p), { fill: STRONG, weight: 700 });
      label(svg, x, 280, `near route: ${f2(routeWorth(NEAR_ROUTE, g))}`, { fill: p.end === 'near' ? STRONG : MUTED });
      label(svg, x, 302, `far route: ${f2(routeWorth(FAR_ROUTE, g))}`, { fill: p.end === 'far' ? STRONG : MUTED });
      words.push(`At γ = ${gtxt(g)} the path from the start goes to the ${pathWords(p)}; the near route is worth ${f2(routeWorth(NEAR_ROUTE, g))} and the far route ${f2(routeWorth(FAR_ROUTE, g))}.`);
    }
    return `Two grids with greedy arrows and dashed paths. ${words.join(' ')}`;
  }

  function drawBellman() {
    const V = solve(gamma).V;
    gridView({ selectable: true, onSelect: (s) => { picked = s; draw(); refocus(s); announce(pickWords()); } }).draw({ values: V, highlight: [picked] });
    label(svg, PANEL_X, 22, place(picked), { fill: STRONG, weight: 700 });
    if (WORLD.isTerminal(picked)) {
      ['an exit: entering it', 'gives its reward and', 'ends the episode, so', 'it needs no value'].forEach((t, i) => label(svg, PANEL_X, 50 + i * 20, t));
    } else {
      label(svg, PANEL_X, 46, `V = ${f3(V[picked])}`, { fill: STRONG, weight: 700 });
      backupLines(gamma, picked).forEach((b, i) => {
        const y = 76 + i * 44;
        label(svg, PANEL_X, y, b.text, { fill: b.best ? STRONG : MUTED, size: 12, weight: b.best ? 700 : 400 });
        label(svg, PANEL_X + 12, y + 18, `= ${b.result}${b.best ? ' (best)' : ''}`, { fill: b.best ? STRONG : MUTED, size: 12, weight: b.best ? 700 : 400 });
      });
    }
    label(svg, 0, 300, 'pick a square to check it', { size: 12 });
    return `The grid at γ = ${gtxt(gamma)} with settled values; squares can be picked. ${pickWords()}`;
  }

  // Redrawing replaces the cells, so put keyboard focus back on the picked one.
  function refocus(s) {
    const cell = svg.querySelector ? svg.querySelector(`[data-state="${s}"]`) : null;
    if (cell && cell.focus) cell.focus();
  }

  function pickWords() {
    if (WORLD.isTerminal(picked)) return `${place(picked)} is an exit: entering it gives its reward and ends the episode.`;
    const lines = backupLines(gamma, picked);
    return `${place(picked)}, value ${f3(solve(gamma).V[picked])}. ${lines.map((b) => `${b.text} = ${b.result}${b.best ? ', best' : ''}`).join('; ')}.`;
  }

  function draw() {
    svg.replaceChildren();
    svg.setAttribute('role', step === 5 ? 'group' : 'img');
    const aria = [drawTable, drawValues, drawSweeps, drawPolicy, drawNearFar, drawBellman][step]();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  function stopRun() {
    if (runner) runner.cancel();
    runner = null;
    if (timer !== null) clearTimeout(timer);
    timer = null;
  }

  const sweepWords = () => {
    const sol = solve(gamma);
    if (k === 0) return 'All values back at 0.';
    return `${sweepStatus({ k, n: sol.sweeps.length, settled: sol.settled })}; biggest change ${f2(sol.sweeps[k - 1].delta)}.`;
  };

  function run() {
    if (runner) { stopRun(); draw(); announce(`Paused. ${sweepWords()}`); return; }
    if (k >= n()) k = 0;
    const startK = k;
    runner = scheduleRun(n() - startK, SWEEP_MS, reduced);
    const tick = () => {
      timer = null;
      if (!runner) return;
      const j = runner.next();
      if (j !== null) k = startK + j + 1;
      if (j === null || k >= n()) { runner = null; draw(); announce(sweepWords()); return; }
      draw();
      timer = setTimeout(tick, SWEEP_MS);
    };
    tick();
  }

  sweepBtn.addEventListener('click', () => {
    stopRun();
    if (k < n()) k++;
    draw();
    announce(sweepWords());
  });
  runBtn.addEventListener('click', run);
  resetBtn.addEventListener('click', () => {
    stopRun();
    k = 0;
    draw();
    announce(sweepWords());
  });
  gInput.addEventListener('input', () => {
    stopRun();
    gamma = Number(gInput.value);
    k = 0;
    draw();
    if (step === 0) announce(`γ = ${gtxt(gamma)}. +10 on move ${TABLE_MOVES} is worth ${tableLines(gamma).at(-1).worth} now.`);
    else if (step === 2) announce(`γ = ${gtxt(gamma)}. The values start again from 0: press Sweep or Run.`);
    else announce(`γ = ${gtxt(gamma)}. Path from the start: ${pathWords(greedyPath(gamma))}. ${policyLines(gamma).slice(4).join(' ')}`);
  });

  return {
    count: 6,
    show(i) {
      stopRun();
      step = i;
      // Every step opens at the default discount; step 3 starts from values of 0, the
      // others show the settled values (worked out in well under a millisecond).
      gamma = GAMMA_DEFAULT;
      gInput.value = String(GAMMA_DEFAULT);
      k = 0;
      picked = WORLD.start;
      draw();
    },
  };
}
