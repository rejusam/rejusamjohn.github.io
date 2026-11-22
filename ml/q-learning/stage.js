// Lesson L7.4, "Q-learning": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l7-q-learning.test.mjs); the
// DOM is only touched inside createStage. Every number comes from qLearning, qGreedy and
// valueIteration in rl.js on the shared grid. All text goes in with textContent.

import {
  GRID, ACTIONS, makeGrid, step as move, runEpisode, valueIteration, greedyPolicy,
  qLearning, qGreedy, Q_DEFAULTS,
} from '../assets/rl.js';
import { mulberry32 } from '../assets/maths.js';
import { createGridView, arrowFor, inSlices } from '../assets/grid-view.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { el } from '../assets/plot.js';

export const WORLD = makeGrid(GRID);
// Squares that are not walls or exits: the ones with four Q numbers on the page.
export const OPEN = WORLD.states.filter((s) => !WORLD.isTerminal(s));
// rl.js's cap on moves per episode (qLearning's default); the arrows' path uses it too.
export const MAX_STEPS = 50;
// The sliders on step 5. Every step opens at Q_DEFAULTS.
export const EPS_STEP = 0.1;
export const EPS_MAX = 1;
export const ETA_MIN = 0.1;
export const ETA_MAX = 1;
export const ETA_STEP = 0.1;
// Step 5's low exploration rate, and the seeds behind MATCH_COUNT.
export const EPS_LOW = 0.1;
export const MATCH_SEEDS = 20;
// The training return on step 4 is averaged over the last SMOOTH episodes.
export const SMOOTH = 100;
// Episodes trained per animation frame while Run plays (about 8 seconds for 2000).
export const PER_FRAME = 4;
// Step 3 can step through the updates of the first STEP3_EPISODES episodes.
export const STEP3_EPISODES = 10;
// After load the page trains its story runs SLICE_EPISODES episodes per piece, a few pieces
// per task, so no task runs long on a slow phone.
export const SLICE_EPISODES = 10;

// Value iteration's greedy arrows at the same discount: what Q-learning is compared with.
export const VI = valueIteration(WORLD, Q_DEFAULTS.gamma);
export const VI_POLICY = greedyPolicy(WORLD, VI.V, Q_DEFAULTS.gamma);
// Two moves count as equally good when their one-step values differ by less than this.
export const TIE_TOL = 1e-9;
// Value iteration's best moves on each square: on a few squares two moves tie.
export const VI_BEST = Object.fromEntries(OPEN.map((s) => {
  const q = ACTIONS.map((a) => {
    const o = move(WORLD, s, a);
    return o.r + (o.done ? 0 : Q_DEFAULTS.gamma * VI.V[o.s2]);
  });
  const top = Math.max(...q);
  return [s, ACTIONS.filter((_, i) => Math.abs(q[i] - top) < TIE_TOL)];
}));
export const VI_TIES = OPEN.filter((s) => VI_BEST[s].length > 1);
// Seeds 1..MATCH_SEEDS at Q_DEFAULTS whose arrows are on a best move on every square
// (counted tie-aware; pinned by a test against matchCount(), which takes about 0.3 s).
export const MATCH_COUNT = 18;
// The Q numbers' size in viewBox units: larger at phone width, where the stage shrinks.
// 10.5 keeps a gap between "4.3" and "−10.0" on one 60-unit square (11 does not).
export const Q_FONT = { wide: 9, narrow: 10.5 };

const MINUS = '−';
const sign = (t) => (t.startsWith('-') ? MINUS + t.slice(1) : t);
const zero = (t) => (/^−0(\.0+)?$/.test(t) ? t.slice(1) : t);
export const f1 = (v) => zero(sign(v.toFixed(1)));
const f2 = (v) => zero(sign(v.toFixed(2)));
export const num = (v) => String(Number(v.toFixed(2)));
const reward = (v) => (v < 0 ? MINUS + String(-v) : '+' + v);
const zeros = () => Object.fromEntries(WORLD.states.map((s) => [s, [0, 0, 0, 0]]));

export const place = (s) => {
  const [r, c] = s.split(',').map(Number);
  return `row ${r + 1}, column ${c + 1}`;
};

const kindOf = (s) => {
  const r = WORLD.terminalReward.get(s);
  if (r === undefined) return null;
  if (r < 0) return 'hazard';
  return r === Math.max(...WORLD.terminalReward.values()) ? 'far' : 'near';
};
const at = (kind) => [...WORLD.terminalReward.keys()].find((s) => kindOf(s) === kind);

// ---- training, a few episodes at a time ---------------------------------------------------

// The same updates as rl.js qLearning, episode by episode and without the per-update log,
// so the page can train in slices. After each episode it also records the return of
// following the arrows from the start (no random moves), and the last episode so far after
// which any arrow on the 19 squares changed (settleAt).
const arrowSig = (g) => OPEN.map((s) => g[s]).join();
export function createTrainer({ gamma, eta, eps, episodes, seed, maxSteps = MAX_STEPS }) {
  const rng = mulberry32(seed);
  const Q = zeros();
  const returns = [];
  const arrowReturns = [];
  // How each training episode ended: 'near', 'far', 'hazard' or 'none' (hit the cap).
  const ends = [];
  let sig = arrowSig(qGreedy(Q));
  let settleAt = 0;
  const t = {
    Q,
    returns,
    arrowReturns,
    ends,
    settings: { gamma, eta, eps, episodes, seed },
    get episode() { return returns.length; },
    get settleAt() { return settleAt; },
    done: () => returns.length >= episodes,
    run(n) {
      for (let k = 0; k < n && returns.length < episodes; k++) {
        let s = WORLD.start;
        let total = 0;
        let end = 'none';
        for (let i = 0; i < maxSteps; i++) {
          const u = rng();
          const pick = rng();
          const ai = u < eps ? Math.min(3, Math.floor(pick * 4)) : Q[s].indexOf(Math.max(...Q[s]));
          const { s2, r, done } = move(WORLD, s, ACTIONS[ai]);
          const before = Q[s][ai];
          const target = r + gamma * Math.max(...Q[s2]) * (done ? 0 : 1);
          Q[s][ai] = before + eta * (target - before);
          total += r;
          s = s2;
          if (done) { end = kindOf(s2); break; }
        }
        returns.push(total);
        ends.push(end);
        const g = qGreedy(Q);
        arrowReturns.push(arrowPath(Q, g).ret);
        const now = arrowSig(g);
        if (now !== sig) settleAt = returns.length;
        sig = now;
      }
    },
    finish() { t.run(episodes); },
  };
  return t;
}

// Follow the arrows (the biggest Q number, first of up, right, down, left on a tie) from the
// start until an exit or MAX_STEPS moves.
export function arrowPath(Q, g = qGreedy(Q)) {
  const ep = runEpisode(WORLD, (s) => g[s], null, MAX_STEPS);
  const end = ep.done ? kindOf(ep.states.at(-1)) : 'none';
  return { states: ep.states, actions: ep.actions, ret: ep.rewards.reduce((a, b) => a + b, 0), end };
}

export function pathWords(p) {
  if (p.end === 'none') return `no exit, ${MAX_STEPS} moves`;
  const n = p.actions.length;
  const name = { near: '+3 goal', far: '+10 goal', hazard: 'hazard' }[p.end];
  return `${name}, ${n} ${n === 1 ? 'move' : 'moves'}`;
}

// Squares (not walls or exits) whose arrow is one of value iteration's best moves.
export function agreement(Q) {
  const g = qGreedy(Q);
  return OPEN.filter((s) => VI_BEST[s].includes(g[s]));
}

// Mean of the last SMOOTH training returns at each episode (fewer at the start).
export function smoothed(returns, w = SMOOTH) {
  const out = [];
  let sum = 0;
  returns.forEach((r, i) => {
    sum += r;
    if (i >= w) sum -= returns[i - w];
    out.push(sum / Math.min(i + 1, w));
  });
  return out;
}

// The trained table at Q_DEFAULTS in one go, worked out once (for pageValues and the tests;
// the stage trains its own copy in slices).
let trainedCache = null;
export function trainedDefault() {
  if (!trainedCache) {
    trainedCache = createTrainer(Q_DEFAULTS);
    trainedCache.finish();
  }
  return trainedCache;
}

// Seeds 1..MATCH_SEEDS at Q_DEFAULTS whose arrows are on a best move everywhere.
export function matchCount() {
  let n = 0;
  for (let seed = 1; seed <= MATCH_SEEDS; seed++) {
    const t = createTrainer({ ...Q_DEFAULTS, seed });
    t.finish();
    if (agreement(t.Q).length === OPEN.length) n++;
  }
  return n;
}

// ---- step 1: the first episode, as the agent meets it -------------------------------------

export const FIRST = qLearning(WORLD, { ...Q_DEFAULTS, episodes: 1 }).log;

export const firstLines = () => FIRST.map((e, i) => `${i + 1} ${e.a} ${reward(e.r)}${e.s2 === e.s ? ' stays' : ''}`);

// ---- step 3: one update up close ----------------------------------------------------------

export const LOG3 = qLearning(WORLD, { ...Q_DEFAULTS, episodes: STEP3_EPISODES }).log;

// The table after the first k updates of the log.
export function tableAfter(k, log = LOG3) {
  const Q = zeros();
  for (let i = 0; i < k; i++) Q[log[i].s][ACTIONS.indexOf(log[i].a)] = log[i].after;
  return Q;
}

// Update i (0-based) with its parts: the biggest number on the landing square before it,
// whether it ended the episode, and which episode it was in (1-based).
export function updateParts(i, log = LOG3) {
  const e = log[i];
  const Q = tableAfter(i, log);
  const done = WORLD.isTerminal(e.s2);
  let episode = 1;
  for (let j = 0; j < i; j++) if (WORLD.isTerminal(log[j].s2)) episode++;
  return { ...e, i, n: i + 1, episode, done, maxNext: done ? 0 : Math.max(...Q[e.s2]) };
}

// The update step 3 opens at: the first whose landing square already holds a number above 0,
// so the target carries a value back from where the move lands.
export const STEP3_INDEX = LOG3.findIndex((e, i) => !WORLD.isTerminal(e.s2) && updateParts(i).maxNext > 0);

export function updateLines(p, eta = Q_DEFAULTS.eta, gamma = Q_DEFAULTS.gamma) {
  const target = p.done
    ? `target = r = ${f1(p.r)} (the move ends the episode)`
    : `target = ${f1(p.r)} + ${num(gamma)} × ${f1(p.maxNext)} = ${f1(p.target)}`;
  const after = `new Q = ${f1(p.before)} + ${num(eta)} × (${f1(p.target)} − ${f1(p.before)}) = ${f1(p.after)}`;
  return [target, after];
}

// ---- values written into the page ---------------------------------------------------------

// Episode from which a list of arrow returns stays at value v to the end, and the first
// episode it reaches v.
const firstAt = (list, v) => list.findIndex((x) => Math.abs(x - v) < 1e-9) + 1;
export function settledFrom(list) {
  let i = list.length - 1;
  while (i > 0 && Math.abs(list[i - 1] - list.at(-1)) < 1e-9) i--;
  return i + 1;
}

// The last episode after which any arrow on the 19 squares changed (the trainer tracks it).
export function arrowsSettleAt(settings = Q_DEFAULTS) {
  const t = createTrainer(settings);
  t.finish();
  return t.settleAt;
}

// What a run at a low exploration rate shows: arrows on a best move, the arrows' path, and
// how many training episodes reached the far goal.
export const lowSummary = (t) => ({ agree: agreement(t.Q).length, path: arrowPath(t.Q), far: t.ends.filter((e) => e === 'far').length });
const lowCache = new Map();
export function lowRun(eps) {
  if (!lowCache.has(eps)) {
    const t = createTrainer({ ...Q_DEFAULTS, eps });
    t.finish();
    lowCache.set(eps, lowSummary(t));
  }
  return lowCache.get(eps);
}

// Step 5's story numbers from an extra training run at EPS_LOW. (The quiz says the ε 0 run
// gives the same two counts; a test pins that.)
export function lowValues(run = lowRun(EPS_LOW)) {
  return { 'low-agree': String(run.agree), 'low-far': String(run.far) };
}

// Every number on the page. The stage fills lightValues at load; the trained and low-ε
// values need full training runs, which it spreads over short tasks after load (the page
// already prints them).
export function pageValues() {
  return { ...lightValues(), ...trainedValues(), ...lowValues() };
}

// The near route: one move's cost, then the +3.
const NEAR_RET = WORLD.stepReward + WORLD.terminalReward.get(at('near'));

// The numbers from the table trained at Q_DEFAULTS.
export function trainedValues(tr = trainedDefault()) {
  const p3 = updateParts(STEP3_INDEX);
  const arr = tr.arrowReturns;
  const sm = smoothed(tr.returns);
  return {
    'ret-far': f1(arrowPath(tr.Q).ret),
    'near-from': String(firstAt(arr, NEAR_RET)),
    'far-from': String(settledFrom(arr)),
    'settle-at': String(tr.settleAt),
    'smooth-max': f1(Math.max(...sm)),
    'u-final': f1(tr.Q[p3.s][ACTIONS.indexOf(p3.a)]),
    'agree-default': String(agreement(tr.Q).length),
  };
}

export function lightValues() {
  const d = Q_DEFAULTS;
  const p3 = updateParts(STEP3_INDEX);
  const first = FIRST;
  const firstRet = first.reduce((a, e) => a + e.r, 0);
  // where the max on the landing square came from: an earlier move into the goal
  const src = LOG3.slice(0, STEP3_INDEX).findLast((e) => e.s === p3.s2 && e.after === p3.maxNext);
  return {
    'step-cost': reward(WORLD.stepReward),
    'near-reward': reward(WORLD.terminalReward.get(at('near'))),
    'far-reward': reward(WORLD.terminalReward.get(at('far'))),
    'hazard-reward': reward(WORLD.terminalReward.get(at('hazard'))),
    'gamma': num(d.gamma),
    'eta': num(d.eta),
    'eps': num(d.eps),
    'eps-tenths': String(Math.round(d.eps * 10)),
    'episodes': String(d.episodes),
    'seed': String(d.seed),
    'max-steps': String(MAX_STEPS),
    'open-squares': String(OPEN.length),
    'q-count': String(OPEN.length * ACTIONS.length),
    'first-moves': String(first.length),
    'first-bumps': String(first.filter((e) => e.s2 === e.s).length),
    'first-return': f1(firstRet),
    'u-n': String(p3.n),
    'u-episode': String(p3.episode),
    'u-from': place(p3.s),
    'u-move': p3.a,
    'u-r': f1(p3.r),
    'u-max': f1(p3.maxNext),
    'u-target': f1(p3.target),
    'u-before': f1(p3.before),
    'u-after': f1(p3.after),
    'u-source': `${f1(src.before)} + ${num(d.eta)} × (${f1(src.target)} − ${f1(src.before)}) = ${f1(src.after)}`,
    'ret-none': f1(MAX_STEPS * WORLD.stepReward),
    'ret-near': f1(NEAR_RET),
    'smooth': String(SMOOTH),
    'match-seeds': String(MATCH_SEEDS),
    'match-count': String(MATCH_COUNT),
    'vi-ties': String(VI_TIES.length),
    'eps-low': num(EPS_LOW),
    'eps-max': num(EPS_MAX),
    'eps-step': num(EPS_STEP),
    'eta-min': num(ETA_MIN),
    'eta-max': num(ETA_MAX),
    'start-at': place(WORLD.start),
  };
}

// ---- the stage ----------------------------------------------------------------------------

const STRONG = '#f1f5f9';
const MUTED = '#94a3b8';
const CYAN = '#22d3ee';
const VIOLET = '#a78bfa';
const LINE = '#334155';
const BG = '#0f172a';
const HALO = { stroke: BG, 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
const W = 480;
const H = 420;
// Squares are 60 units so the four Q numbers fit; the panel beside the grid has 164 units,
// 18 characters of the 15-unit monospace text used at phone width.
const CELL = 60;
const PANEL_X = 316;
const BAND_Y = 318;

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  let step = 0;
  let upd = STEP3_INDEX;
  let trainer = createTrainer(Q_DEFAULTS);
  let eps = Q_DEFAULTS.eps;
  let eta = Q_DEFAULTS.eta;

  // Phone width, as in ml.css: the stage shrinks, so the Q numbers are drawn larger.
  const view = doc.defaultView;
  const narrow = view && view.matchMedia ? view.matchMedia('(max-width: 760px)') : null;
  if (narrow && narrow.addEventListener) narrow.addEventListener('change', () => draw());

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };
  fill(lightValues());
  // The runs behind the other numbers, trained a slice at a time after load: first the table
  // at Q_DEFAULTS (steps 5 and 6 open with it), then step 5's low-ε run.
  let trained = null;
  // True while step 5 or 6 waits for that table.
  let waiting = false;
  const jobs = [
    { t: createTrainer(Q_DEFAULTS), then: (t) => {
      trained = t;
      fill(trainedValues(t));
      if (waiting) { waiting = false; trainer = cloneTrainer(t); draw(); }
    } },
    { t: createTrainer({ ...Q_DEFAULTS, eps: EPS_LOW }), then: (t) => fill(lowValues(lowSummary(t))) },
  ];
  inSlices(() => {
    const job = jobs[0];
    job.t.run(SLICE_EPISODES);
    if (job.t.done()) { jobs.shift(); job.then(job.t); }
    return jobs.length === 0;
  });

  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const button = (text, cls) => mk('button', { type: 'button', textContent: text, className: cls || '' });
  const slider = (sym, words, min, max, stepv, value) => {
    const label = mk('label');
    const input = mk('input', { type: 'range', min: String(min), max: String(max), step: String(stepv) });
    input.value = String(value);
    const out = mk('output');
    out.setAttribute('aria-hidden', 'true');
    label.append(sym, mk('span', { className: 'vh', textContent: words }), ' ', input, ' ', out);
    return { label, input, out };
  };
  const epsS = slider('ε', ', the exploration rate', 0, EPS_MAX, EPS_STEP, Q_DEFAULTS.eps);
  const etaS = slider('η', ', the step size', ETA_MIN, ETA_MAX, ETA_STEP, Q_DEFAULTS.eta);

  const updBar = mk('div', { className: 'trace-buttons' });
  const nextBtn = button('Next update', 'trace-run');
  const backBtn = button(`Back to update ${STEP3_INDEX + 1}`);
  updBar.append(nextBtn, backBtn);

  const runBar = mk('div', { className: 'trace-buttons' });
  const runBtn = button('Run', 'trace-run');
  const resetBtn = button('Reset');
  runBar.append(runBtn, resetBtn);
  const status = mk('span', { className: 'trace-status', id: 'q-learning-status' });
  controls.append(epsS.label, etaS.label, updBar, runBar, status);

  const loop = createTrainLoop({
    step: (n) => trainer.run(Math.min(n, PER_FRAME)),
    render: () => draw(),
    done: () => trainer.done(),
    onStop: () => { draw(); announce(runWords()); },
  });

  const runStatus = () => {
    if (waiting) return 'working out the trained table…';
    if (loop.running()) return 'training…';
    if (trainer.done()) return `finished: ${trainer.episode} episodes`;
    if (trainer.episode === 0) return 'table at 0: press Run';
    return `paused at episode ${trainer.episode}: press Run`;
  };

  function sync() {
    const sliders = step === 4;
    epsS.label.style.display = sliders ? '' : 'none';
    etaS.label.style.display = sliders ? '' : 'none';
    // .trace-buttons sets display, which would beat the hidden attribute.
    updBar.style.display = step === 2 ? '' : 'none';
    runBar.style.display = step === 3 || step === 4 ? '' : 'none';
    status.style.display = step === 2 || step === 3 || step === 4 ? '' : 'none';
    epsS.out.textContent = num(eps);
    etaS.out.textContent = num(eta);
    epsS.input.setAttribute('aria-valuetext', `ε = ${num(eps)}`);
    etaS.input.setAttribute('aria-valuetext', `η = ${num(eta)}`);
    runBtn.textContent = loop.running() ? 'Pause' : 'Run';
    const last = upd >= LOG3.length - 1;
    nextBtn.disabled = last;
    if (last) nextBtn.setAttribute('aria-describedby', status.id);
    else nextBtn.removeAttribute('aria-describedby');
    if (step === 2) status.textContent = last ? `end of the first ${STEP3_EPISODES} episodes` : `update ${upd + 1}, episode ${updateParts(upd).episode}`;
    else status.textContent = runStatus();
  }

  // Sizes are in viewBox units. At phone width ml.css sets class stage-text to 15 units,
  // so every line here is laid out to fit at 15 units too.
  const label = (parent, x, y, text, { anchor = 'start', fill: colour = MUTED, size = 13, weight = 400 } = {}) =>
    el('text', { class: 'stage-text', x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, parent);
  const panel = (lines, y0 = 22) => lines.forEach((t, i) => {
    const strong = typeof t === 'object';
    const text = strong ? t.t : t;
    if (text) label(svg, PANEL_X, y0 + i * 21, text, { fill: strong ? STRONG : MUTED, weight: strong ? 700 : 400 });
  });

  // Walk an SVG subtree (works on the page and on the test stand-in).
  const walk = (n, f) => { f(n); for (const c of n.children ? [...n.children] : []) walk(c, f); };

  // The grid with Q numbers by each edge and an arrow on the biggest one. The shared view
  // prints the numbers small; here they are a little larger and the arrow sits above the
  // middle, clear of the numbers.
  function qGrid({ Q, arrows = true, highlight = [], path = null, agent = null }) {
    const g = el('g', {}, svg);
    createGridView(g, WORLD, { cell: CELL }).draw({ q: Q, highlight, path, agent });
    walk(g, (n) => {
      if (n.getAttribute && (n.getAttribute('class') || '') === 'gw-q') n.style.fontSize = `${narrow && narrow.matches ? Q_FONT.narrow : Q_FONT.wide}px`;
    });
    if (arrows) {
      const pol = qGreedy(Q);
      const layer = el('g', { class: 'q-arrows' }, g);
      for (const s of OPEN) {
        const [r, c] = s.split(',').map(Number);
        const cx = c * CELL + CELL / 2;
        const cy = r * CELL + CELL / 2 - 11;
        const k = 5;
        const pts = arrowFor(pol[s]).points.map(([px, py]) => `${(cx + px * k).toFixed(1)},${(cy + py * k).toFixed(1)}`).join(' ');
        el('polygon', { class: 'q-arrow', 'data-state': s, 'data-action': pol[s], points: pts, fill: STRONG, stroke: BG, 'stroke-width': 1.5, 'paint-order': 'stroke' }, layer);
      }
    }
    return g;
  }

  function drawFirst() {
    const last = FIRST.at(-1).s2;
    const g = el('g', {}, svg);
    createGridView(g, WORLD, { cell: CELL }).draw({ path: [WORLD.start, ...FIRST.map((e) => e.s2)], agent: last });
    const ret = f1(FIRST.reduce((a, e) => a + e.r, 0));
    panel([{ t: 'episode 1' }, 'what comes back', 'after each move:', '', ...firstLines(), '', { t: `return ${ret}` }]);
    label(svg, 0, BAND_Y + 22, 'dashed: episode 1\'s path; dot: where it ended', { size: 12 });
    label(svg, 0, BAND_Y + 44, 'the agent gets only each landing square and reward', { size: 12 });
    return `The grid with the dashed path of the first training episode: ${firstLines().join('; ')}. It ends in the hazard at ${place(last)} with return ${ret}.`;
  }

  function drawTable() {
    qGrid({ Q: trainer.Q });
    panel([{ t: 'the Q-table' }, '', `${OPEN.length} squares`, `× ${ACTIONS.length} moves`, `= ${OPEN.length * ACTIONS.length} numbers`, '', 'all 0.0 at first,', 'so every arrow', 'shows the first', 'of up, right,', 'down, left: up']);
    label(svg, 0, BAND_Y + 22, 'each small number: Q for the move towards that edge', { size: 12 });
    label(svg, 0, BAND_Y + 44, 'the arrow: the move with the biggest number', { size: 12 });
    return `The grid with four Q numbers on each of the ${OPEN.length} squares that are not walls or exits, ${OPEN.length * ACTIONS.length} numbers, all 0.0. Every arrow points up, the first of up, right, down, left.`;
  }

  function drawUpdate() {
    const p = updateParts(upd);
    const Q = tableAfter(upd + 1);
    qGrid({ Q, highlight: [p.s] });
    panel([{ t: `update ${p.n}` }, `episode ${p.episode}`, '', `from row ${p.s.split(',').map(Number)[0] + 1}, col ${Number(p.s.split(',')[1]) + 1}`, `move ${p.a}, lands`, `on row ${Number(p.s2.split(',')[0]) + 1}, col ${Number(p.s2.split(',')[1]) + 1}`, '', `reward r ${f1(p.r)}`, p.done ? 'the episode ends' : `max Q there ${f1(p.maxNext)}`, `old Q ${f1(p.before)}`, { t: `new Q ${f1(p.after)}` }]);
    const [a, b] = updateLines(p);
    label(svg, 0, BAND_Y + 24, a, { fill: STRONG, size: 13 });
    label(svg, 0, BAND_Y + 48, b, { fill: STRONG, size: 13, weight: 700 });
    label(svg, 0, BAND_Y + 76, 'dashed outline: the square whose number changed', { size: 12 });
    return `Update ${p.n}, in episode ${p.episode}: from ${place(p.s)} the move ${p.a} lands on ${place(p.s2)} with reward ${f1(p.r)}. ${a}. ${b}.`;
  }

  function drawCurve() {
    const x0 = 34;
    const x1 = W - 6;
    const y0 = BAND_Y + 8;
    const y1 = H - 22;
    const lo = -11;
    const hi = 10;
    const n = Q_DEFAULTS.episodes;
    const X = (i) => x0 + ((x1 - x0) * i) / (n - 1);
    const Y = (v) => y1 - ((y1 - y0) * (v - lo)) / (hi - lo);
    for (const v of [-10, 0, 10]) {
      el('line', { x1: x0, x2: x1, y1: Y(v), y2: Y(v), stroke: LINE, 'stroke-width': 1 }, svg);
      label(svg, x0 - 4, Y(v) + 4, v < 0 ? MINUS + String(-v) : String(v), { anchor: 'end', size: 11 });
    }
    label(svg, x0, H - 4, 'episode 1', { size: 11 });
    label(svg, x1, H - 4, String(n), { anchor: 'end', size: 11 });
    label(svg, (x0 + x1) / 2, H - 4, 'return per episode', { anchor: 'middle', size: 11 });
    const pts = (list) => list.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
    if (trainer.episode > 0) {
      el('polyline', { class: 'q-train', points: pts(smoothed(trainer.returns)), fill: 'none', stroke: VIOLET, 'stroke-width': 1.5, 'stroke-dasharray': '4 3' }, svg);
      el('polyline', { class: 'q-arrow-return', points: pts(trainer.arrowReturns), fill: 'none', stroke: CYAN, 'stroke-width': 2 }, svg);
    }
  }

  function drawTrain() {
    qGrid({ Q: trainer.Q });
    const p = arrowPath(trainer.Q);
    const e = trainer.episode;
    panel([{ t: `episode ${e}` }, `of ${trainer.settings.episodes}`, `ε ${num(trainer.settings.eps)} · η ${num(trainer.settings.eta)}`, '', 'from the start,', 'the arrows reach', { t: pathWords(p) }, { t: `return ${f1(p.ret)}` }, '', 'cyan line: that', 'return per episode', 'violet dashes:', 'training return,', `mean of last ${SMOOTH}`]);
    drawCurve();
    return `Training at ε ${num(trainer.settings.eps)} and η ${num(trainer.settings.eta)}: episode ${e} of ${trainer.settings.episodes}. Following the arrows from the start: ${pathWords(p)}, return ${f1(p.ret)}.${e ? ` The training return averaged over the last ${SMOOTH} episodes is ${f2(smoothed(trainer.returns).at(-1))}.` : ''}`;
  }

  function drawCompare() {
    const agree = agreement(trainer.Q);
    const differ = OPEN.filter((s) => !agree.includes(s));
    qGrid({ Q: trainer.Q, highlight: differ });
    const p = arrowPath(trainer.Q);
    panel([{ t: `ε ${num(eps)} · η ${num(eta)}` }, `episode ${trainer.episode}`, `of ${trainer.settings.episodes}`, '', 'arrows on one of', 'value iteration\'s', 'best moves', `(γ ${num(Q_DEFAULTS.gamma)}) on`, { t: `${agree.length} of ${OPEN.length} squares` }, '', 'from the start:', { t: pathWords(p) }]);
    if (differ.length) {
      label(svg, 0, BAND_Y + 22, `dashed outline: ${differ.length === 1 ? 'the arrow' : `the ${differ.length} arrows`} not on one`, { size: 12 });
      label(svg, 0, BAND_Y + 44, 'of value iteration\'s best moves', { size: 12 });
    } else {
      label(svg, 0, BAND_Y + 22, 'every arrow is one of value iteration\'s', { size: 12 });
      label(svg, 0, BAND_Y + 44, `best moves (${VI_TIES.length} squares have two)`, { size: 12 });
    }
    return `Trained at ε ${num(eps)} and η ${num(eta)}, episode ${trainer.episode} of ${trainer.settings.episodes}: the arrow is one of value iteration's best moves on ${agree.length} of ${OPEN.length} squares${differ.length ? `; it is not at ${differ.map(place).join('; ')}` : ''}. From the start the arrows reach the ${pathWords(p)}.`;
  }

  function drawEnd() {
    qGrid({ Q: trainer.Q });
    panel([{ t: 'this table' }, `${OPEN.length} squares`, `× ${ACTIONS.length} moves`, `= ${OPEN.length * ACTIONS.length} numbers`, '', 'too many states', 'for a table?', 'a neural network', 'can stand in:', 'state in, one', 'number per move', 'out']);
    return `The trained grid at the page's settings, ${OPEN.length * ACTIONS.length} Q numbers on ${OPEN.length} squares. With far more states, a neural network can stand in for the table.`;
  }

  // Steps 5 and 6 before the trained table is ready (a moment after load on a slow phone).
  function drawWaiting() {
    label(svg, W / 2, 200, 'working out the trained table…', { anchor: 'middle' });
    return `Working out the table trained at the page's settings (${trainer.settings.episodes} episodes).`;
  }

  function draw() {
    svg.replaceChildren();
    svg.setAttribute('role', 'img');
    const aria = (waiting ? drawWaiting : [drawFirst, drawTable, drawUpdate, drawTrain, drawCompare, drawEnd][step])();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  const runWords = () => {
    const p = arrowPath(trainer.Q);
    const base = `Episode ${trainer.episode} of ${trainer.settings.episodes}. From the start the arrows reach the ${pathWords(p)}.`;
    return step === 4 ? `${base} On ${agreement(trainer.Q).length} of ${OPEN.length} squares the arrow is one of value iteration's best moves.` : base;
  };

  function stopRun() {
    loop.pause();
  }

  function fresh() {
    stopRun();
    waiting = false;
    trainer = createTrainer({ ...Q_DEFAULTS, eps, eta });
  }

  runBtn.addEventListener('click', () => {
    if (loop.running()) { stopRun(); draw(); announce(`Paused. ${runWords()}`); return; }
    if (trainer.done()) fresh();
    waiting = false;
    if (reduced) {
      // Reduced motion: no animation, the end state at once (a few milliseconds of work).
      trainer.finish();
      draw();
      announce(runWords());
      return;
    }
    loop.start();
    sync();
    announce('Training…');
  });
  resetBtn.addEventListener('click', () => {
    fresh();
    draw();
    announce('The table is back at 0: press Run.');
  });
  nextBtn.addEventListener('click', () => {
    if (upd < LOG3.length - 1) upd++;
    draw();
    const p = updateParts(upd);
    announce(`Update ${p.n}. ${updateLines(p).join('. ')}.`);
  });
  backBtn.addEventListener('click', () => {
    upd = STEP3_INDEX;
    draw();
    announce(`Back to update ${STEP3_INDEX + 1}.`);
  });
  const onSlider = () => {
    eps = Number(epsS.input.value);
    eta = Number(etaS.input.value);
    fresh();
    draw();
    announce(`ε ${num(eps)}, η ${num(eta)}. The table is back at 0: press Run.`);
  };
  epsS.input.addEventListener('input', onSlider);
  etaS.input.addEventListener('input', onSlider);

  return {
    count: 6,
    show(i) {
      stopRun();
      step = i;
      upd = STEP3_INDEX;
      eps = Q_DEFAULTS.eps;
      eta = Q_DEFAULTS.eta;
      epsS.input.value = String(eps);
      etaS.input.value = String(eta);
      // Steps 1 to 4 start from a table of zeros (step 4 trains it); steps 5 and 6 open
      // with the table trained at Q_DEFAULTS, or wait for it if it is still being worked out.
      waiting = i >= 4 && !trained;
      trainer = i >= 4 && trained ? cloneTrainer(trained) : createTrainer(Q_DEFAULTS);
      draw();
    },
  };
}

// A finished copy of a trainer (so the cached one is never changed by later runs).
function cloneTrainer(t) {
  const c = createTrainer(t.settings);
  for (const s of Object.keys(t.Q)) c.Q[s] = t.Q[s].slice();
  c.returns.push(...t.returns);
  c.arrowReturns.push(...t.arrowReturns);
  c.ends.push(...t.ends);
  return c;
}
