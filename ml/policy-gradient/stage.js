// Lesson L7.5, "Learning a policy directly": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l7-policy-gradient.test.mjs); the
// DOM is only touched inside createStage. Every probability, nudge and curve comes from
// reinforce, returnsToGo, meanCurve and curveSpread in rl.js on the shared corridor.
// All text goes in with textContent.

import {
  CORRIDOR, CORRIDOR_SPEC, PG_ACTIONS, decisionStates, returnsToGo, runEpisode, reinforce,
  meanCurve, curveSpread, PG_DEFAULTS,
} from '../assets/rl.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { inSlices } from '../assets/grid-view.js';
import { el } from '../assets/plot.js';

export const CELLS = decisionStates(CORRIDOR);
// The run of steps 2, 3 and 5: seed 10, whose first episode goes straight to the +4, so the
// first nudge is easy to follow (pinned by the tests).
export const RUN_SEED = 10;
export const EPISODES = PG_DEFAULTS.episodes;
export const ETA = PG_DEFAULTS.eta;
// The "η" slider on step 3.
export const ETA_MIN = 0.1;
export const ETA_MAX = PG_DEFAULTS.etaMax;
export const ETA_STEP = 0.1;
// Step 4's chart and the counts of runs use these seeds (1 to 30); its Note compares
// OTHER_SEEDS (31 to 60).
export const SEEDS = PG_DEFAULTS.seeds;
export const OTHER_SEEDS = Array.from({ length: 30 }, (_, i) => i + 31);
// Step 4's Note: the spread is lower with the baseline in each of SPREAD_SETS sets of
// SET_SIZE seeds (1 to 300). Too slow to work out in the page (about 0.2 s), so the page
// quotes these constants; spreadSets() checks them in the tests.
export const SPREAD_SETS = 10;
export const SET_SIZE = 30;
// Step 3: the probability a cell's bar must pass, and how many recent episodes count as late.
export const PASS = 0.9;
export const LATE = 100;
// Episodes shown per animation frame while Run plays (about 3 seconds for 200).
export const PER_FRAME = 1;

const MINUS = '−';
const sign = (t) => (t.startsWith('-') ? MINUS + t.slice(1) : t);
export const f1 = (v) => sign(v.toFixed(1));
export const f2 = (v) => sign(v.toFixed(2));
export const f3 = (v) => sign(v.toFixed(3));
export const num = (v) => String(Number(v.toFixed(2)));
const reward = (v) => (v < 0 ? MINUS + String(-v) : '+' + v);
const ends = Object.fromEntries(CORRIDOR_SPEC.ends.map((e) => [String(e.at), e.reward]));
const SMALL_END = String(CORRIDOR_SPEC.ends[0].at);
const BIG_END = String(CORRIDOR_SPEC.ends[1].at);
const RIGHT = PG_ACTIONS.indexOf('right');
const LEFT = PG_ACTIONS.indexOf('left');
const sum = (a) => a.reduce((x, y) => x + y, 0);
const mean = (a) => sum(a) / a.length;

// ---- runs ------------------------------------------------------------------------------

// One REINFORCE run on the corridor at the page's settings. `init` is only for the tests,
// which nudge the starting numbers by a hair to check that quoted numbers do not move.
export function runFor({ eta = ETA, baseline = false, seed = RUN_SEED, episodes = EPISODES, init } = {}) {
  return reinforce(CORRIDOR, { ...PG_DEFAULTS, eta, baseline, seed, episodes, init });
}

// Runs used for counts and curves, worked out once each (about 0.3 ms a run).
const cache = new Map();
// The cache's size, and a way to empty it (the tests check that the stage's slices cover
// every run the heavy values need).
export const cachedCount = () => cache.size;
export const clearCache = () => cache.clear();
export function cachedRun(eta, baseline, seed) {
  const k = `${eta}|${baseline}|${seed}`;
  if (!cache.has(k)) cache.set(k, runFor({ eta, baseline, seed }));
  return cache.get(k);
}

// Where following the more likely move in each cell from the start leads (ties go right),
// within the episode cap.
export function likelyEnd(probs) {
  let s = CORRIDOR.start;
  for (let n = 0; n < CORRIDOR.maxSteps && !CORRIDOR.isTerminal(s); n++) {
    const p = probs[CELLS.indexOf(s)];
    s = CORRIDOR.move(s, p[RIGHT] >= p[LEFT] ? 'right' : 'left').s2;
  }
  return s;
}

// A run "settles on the +1 end" when, after its last episode, the more likely moves from the
// start lead to the +1.
export const settlesSmall = (run) => likelyEnd(run.probs.at(-1)) === SMALL_END;

// Seeds whose run settles on the +1 end.
export function smallSeeds({ eta = ETA, baseline = false, seeds = SEEDS, init } = {}) {
  return seeds.filter((seed) => settlesSmall(init ? runFor({ eta, baseline, seed, init }) : cachedRun(eta, baseline, seed)));
}

// First episode after which a cell's P(right) is above p (0 if never).
export function passAt(run, cell = CORRIDOR.start, p = PASS) {
  const i = CELLS.indexOf(cell);
  return run.probs.findIndex((snap) => snap[i][RIGHT] > p);
}

// The episode from which every return equals the run's last return.
export function steadyFrom(returns) {
  let i = returns.length - 1;
  while (i > 0 && Math.abs(returns[i - 1] - returns.at(-1)) < 1e-9) i--;
  return i + 1;
}

// How many times episodes start a move in `cell`, over episodes from..end (0-based).
export const visits = (run, cell, from = 0) =>
  sum(run.runs.slice(from).map((e) => e.states.slice(0, -1).filter((s) => s === cell).length));

// Return of always making one move from the start, to the end it reaches.
export function straightReturn(move) {
  const e = runEpisode(CORRIDOR, () => move, null, CORRIDOR.maxSteps);
  return { moves: e.actions.length, rewards: e.rewards, ret: sum(e.rewards), G: returnsToGo(e.rewards) };
}

// ---- step 2: one episode, one nudge ----------------------------------------------------

// The first update of the run: for each cell, whether episode 1 visited it, G at that move,
// and P(right) and θ(right) before and after. Equal to reinforce's first update.
export function firstNudge(opts = {}) {
  const run = runFor({ ...opts, episodes: 1 });
  const ep = run.runs[0];
  const G = returnsToGo(ep.rewards);
  return {
    episode: ep,
    ret: sum(ep.rewards),
    b: ep.b,
    cells: CELLS.map((s, i) => {
      const t = ep.states.slice(0, -1).indexOf(s);
      return {
        cell: s,
        visited: t >= 0,
        move: t >= 0 ? ep.actions[t] : null,
        G: t >= 0 ? G[t] : null,
        before: run.probs[0][i][RIGHT],
        after: run.probs[1][i][RIGHT],
        dTheta: run.thetas[1][i][RIGHT] - run.thetas[0][i][RIGHT],
      };
    }),
  };
}

// ---- step 4: averaged curves, with and without the baseline ----------------------------

// Builds the 60 runs a few at a time (each about 0.3 ms), then the curves with rl.js's
// meanCurve and curveSpread.
export function createAverager(seeds = SEEDS, eta = ETA) {
  const jobs = [];
  for (const baseline of [false, true]) for (const seed of seeds) jobs.push([baseline, seed]);
  let k = 0;
  let out = null;
  const a = {
    get progress() { return k / jobs.length; },
    done: () => k >= jobs.length,
    step(n) {
      for (let i = 0; i < n && k < jobs.length; i++, k++) cachedRun(eta, jobs[k][0], jobs[k][1]);
    },
    finish() { a.step(jobs.length); return a.result(); },
    result() {
      if (!a.done()) return null;
      if (!out) {
        const fn = (baseline) => (seed) => cachedRun(eta, baseline, seed).returns;
        out = {
          none: { mean: meanCurve(fn(false), seeds), spread: curveSpread(fn(false), seeds) },
          base: { mean: meanCurve(fn(true), seeds), spread: curveSpread(fn(true), seeds) },
        };
      }
      return out;
    },
  };
  return a;
}

// The spread (per-episode standard deviation of the returns across seeds) averaged over the
// episodes.
export function averageSpread({ baseline, seeds = SEEDS, init, eta = ETA }) {
  const fn = (seed) => (init ? runFor({ eta, baseline, seed, init }) : cachedRun(eta, baseline, seed)).returns;
  return mean(curveSpread(fn, seeds));
}

// The average spread without and with the baseline for each set of SET_SIZE seeds.
export function spreadSets({ init, eta = ETA } = {}) {
  return Array.from({ length: SPREAD_SETS }, (_, k) => {
    const seeds = Array.from({ length: SET_SIZE }, (_, i) => i + 1 + k * SET_SIZE);
    return { from: seeds[0], none: averageSpread({ baseline: false, seeds, init, eta }), base: averageSpread({ baseline: true, seeds, init, eta }) };
  });
}

// ---- values written into the page ------------------------------------------------------

export function lightValues() {
  const n = firstNudge();
  const c = (s) => n.cells[CELLS.indexOf(s)];
  const run = cachedRun(ETA, false, RUN_SEED);
  const fast = cachedRun(ETA_MAX, false, RUN_SEED);
  const last = run.probs.at(-1);
  const right = straightReturn('right');
  const left = straightReturn('left');
  return {
    'cells': String(CORRIDOR_SPEC.cells),
    'last-cell': String(CORRIDOR_SPEC.cells - 1),
    'start': CORRIDOR.start,
    'small-end': reward(ends[SMALL_END]),
    'big-end': reward(ends[BIG_END]),
    'step-cost': reward(CORRIDOR_SPEC.stepReward),
    'max-moves': String(CORRIDOR.maxSteps),
    'p-start': f2(0.5),
    'right-moves': String(right.moves),
    'right-return': f1(right.ret),
    'left-moves': String(left.moves),
    'left-return': f1(left.ret),
    'eta': num(ETA),
    'eta-min': num(ETA_MIN),
    'eta-max': num(ETA_MAX),
    'eta-step': num(ETA_STEP),
    'episodes': String(EPISODES),
    'seed': String(RUN_SEED),
    'g-2': f1(c('2').G),
    'g-3': f1(c('3').G),
    'g-4': f1(c('4').G),
    'p-before': f3(c('2').before),
    'nudge-2': f3(c('2').dTheta),
    'after-2': f3(c('2').after),
    'after-3': f3(c('3').after),
    'after-4': f3(c('4').after),
    'pass': num(PASS),
    'end-1': f2(last[0][RIGHT]),
    'end-2': f2(last[1][RIGHT]),
    'end-3': f2(last[2][RIGHT]),
    'end-4': f2(last[3][RIGHT]),
    'steady-from': String(steadyFrom(run.returns)),
    'pass-at-fast': String(passAt(fast)),
    'seeds-n': String(SEEDS.length),
    'seed-first': String(SEEDS[0]),
    'seed-last': String(SEEDS.at(-1)),
    'other-first': String(OTHER_SEEDS[0]),
    'other-last': String(OTHER_SEEDS.at(-1)),
    'theta-count': String(CELLS.length * PG_ACTIONS.length),
    'cap-return': f1(CORRIDOR.maxSteps * CORRIDOR_SPEC.stepReward),
    'sets': String(SPREAD_SETS),
    'sets-last': String(SPREAD_SETS * SET_SIZE),
  };
}

// Story numbers that need 30 to 60 extra runs. The page already prints them; after load the
// stage works out the runs below one per piece, a few pieces per task (into cachedRun's
// cache), and then fills these from the cache, so no task runs long.
export const HEAVY_RUNS = [
  ...SEEDS.map((seed) => [ETA_MAX, false, seed]),
  ...SEEDS.map((seed) => [ETA, false, seed]),
  ...SEEDS.map((seed) => [ETA, true, seed]),
  ...OTHER_SEEDS.map((seed) => [ETA, false, seed]),
  ...OTHER_SEEDS.map((seed) => [ETA, true, seed]),
];
export const HEAVY = {
  'small-fast': () => String(smallSeeds({ eta: ETA_MAX }).length),
  'small-slow': () => String(smallSeeds().length),
  'small-base': () => String(smallSeeds({ baseline: true }).length),
  'small-seed': () => smallSeeds().join(', '),
  'spread-no-small': () => {
    const small = smallSeeds();
    return f2(averageSpread({ baseline: false, seeds: SEEDS.filter((x) => !small.includes(x)) }));
  },
  'spread-none': () => f2(averageSpread({ baseline: false })),
  'spread-base': () => f2(averageSpread({ baseline: true })),
  'other-none': () => f2(averageSpread({ baseline: false, seeds: OTHER_SEEDS })),
  'other-base': () => f2(averageSpread({ baseline: true, seeds: OTHER_SEEDS })),
};

export function pageValues() {
  const out = lightValues();
  for (const [k, f] of Object.entries(HEAVY)) out[k] = f();
  return out;
}

// ---- the stage -------------------------------------------------------------------------

const STRONG = '#f1f5f9';
const MUTED = '#94a3b8';
const CYAN = '#22d3ee';
const VIOLET = '#a78bfa';
const LINE = '#334155';
const SURFACE = '#1e293b';
const BG = '#0f172a';
const HALO = { stroke: BG, 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
export const W = 600;
export const H = 360;
const X0 = 30;
const CW = 90;
const CY = 12;
const CH = 54;
const BAR_TOP = 102;
const BAR_BOTTOM = 206;
const BAR_W = 30;
const BOTTOM_Y = 244;
const cellX = (s) => X0 + CW * Number(s);
const cellMid = (s) => cellX(s) + CW / 2;

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  let step = 0;
  let eta = ETA;
  let baseline = false;
  // Step 3's run and how many of its episodes are shown.
  let run = cachedRun(eta, false, RUN_SEED);
  let k = 0;
  let averager = null;
  let avgLoop = null;

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };
  fill(lightValues());
  // The runs behind the heavier story numbers, one per piece; then the numbers, one per task.
  let r = 0;
  inSlices(() => { cachedRun(...HEAVY_RUNS[r++]); return r >= HEAVY_RUNS.length; }, () => {
    const heavy = Object.entries(HEAVY);
    const next = () => {
      const item = heavy.shift();
      if (!item) return;
      fill({ [item[0]]: item[1]() });
      setTimeout(next, 0);
    };
    next();
  });

  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const etaLab = mk('label');
  const etaIn = mk('input', { type: 'range', min: String(ETA_MIN), max: String(ETA_MAX), step: String(ETA_STEP) });
  etaIn.value = String(ETA);
  const etaOut = mk('output');
  etaOut.setAttribute('aria-hidden', 'true');
  etaLab.append('η', mk('span', { className: 'vh', textContent: ', the step size' }), ' ', etaIn, ' ', etaOut);

  const runBar = mk('div', { className: 'trace-buttons' });
  const runBtn = mk('button', { type: 'button', textContent: 'Run', className: 'trace-run' });
  const resetBtn = mk('button', { type: 'button', textContent: 'Reset' });
  runBar.append(runBtn, resetBtn);

  const baseIn = mk('input', { type: 'checkbox', checked: false });
  baseIn.setAttribute('role', 'switch');
  baseIn.style.accentColor = CYAN;
  const baseLab = mk('label');
  baseLab.append(baseIn, ' ', 'baseline');

  const status = mk('span', { className: 'trace-status', id: 'policy-gradient-status' });
  controls.append(etaLab, runBar, baseLab, status);

  const loop = createTrainLoop({
    step: (n) => { k = Math.min(EPISODES, k + Math.min(n, PER_FRAME)); },
    render: () => draw(),
    done: () => k >= EPISODES,
    onStop: () => { draw(); announce(runWords()); },
  });

  const runStatus = () => {
    if (loop.running()) return `episode ${k} of ${EPISODES}`;
    if (k >= EPISODES) return `finished: ${EPISODES} episodes`;
    if (k === 0) return 'bars at the start: press Run';
    return `paused at episode ${k}: press Run`;
  };

  function sync() {
    etaLab.style.display = step === 2 ? '' : 'none';
    runBar.style.display = step === 2 ? '' : 'none';
    baseLab.style.display = step === 3 ? '' : 'none';
    status.style.display = step === 2 || step === 3 ? '' : 'none';
    etaOut.textContent = num(eta);
    etaIn.setAttribute('aria-valuetext', `η = ${num(eta)}`);
    baseIn.checked = baseline;
    runBtn.textContent = loop.running() ? 'Pause' : 'Run';
    if (step === 2) status.textContent = runStatus();
    if (step === 3) status.textContent = averager && averager.done() ? `averaged over ${SEEDS.length} runs each` : 'working out the runs…';
  }

  // Sizes are in viewBox units. At phone width ml.css sets class stage-text to 15 units, so
  // every line here is laid out to fit at 15 units too.
  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 13, weight = 400, cls = '', plain = false } = {}) =>
    el('text', { class: `${plain ? '' : 'stage-text'}${cls ? ` ${cls}` : ''}`.trim(), x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, svg);

  // The corridor: six cells, the ends with their rewards, the start marked.
  function corridor() {
    for (const s of CORRIDOR.states) {
      const end = ends[s];
      el('rect', { class: end === undefined ? 'pg-cell' : 'pg-end', x: cellX(s) + 2, y: CY, width: CW - 4, height: CH, rx: 6, fill: end === undefined ? SURFACE : BG, stroke: end === undefined ? LINE : MUTED, 'stroke-width': end === undefined ? 1 : 1.5, 'stroke-dasharray': end === undefined ? null : '4 3' }, svg);
      label(cellMid(s), CY + 20, `cell ${s}`, { anchor: 'middle', size: 12 });
      if (end !== undefined) label(cellMid(s), CY + 44, reward(end), { anchor: 'middle', size: 16, fill: STRONG, weight: 700 });
      else if (s === CORRIDOR.start) label(cellMid(s), CY + 44, 'start', { anchor: 'middle', size: 12, fill: STRONG });
    }
  }

  // Two bars under each cell where a choice is made: P(left) violet with a dashed edge,
  // P(right) cyan, each with its value printed above and an arrow (← or →) drawn below.
  function bars(probs, { before = null } = {}) {
    for (const [i, s] of CELLS.entries()) {
      const cx = cellMid(s);
      [[LEFT, cx - 24, VIOLET, 'left', '←'], [RIGHT, cx + 24, CYAN, 'right', '→']].forEach(([a, bx, colour, name, arrow]) => {
        const p = probs[i][a];
        const h = (BAR_BOTTOM - BAR_TOP) * p;
        const was = before ? before[i][a] : null;
        el('rect', { class: `pg-bar pg-${name}`, 'data-cell': s, 'data-p': String(p), x: bx - BAR_W / 2, y: BAR_BOTTOM - h, width: BAR_W, height: h, fill: colour, 'fill-opacity': a === RIGHT ? 0.85 : 0.35, stroke: colour, 'stroke-width': 1.5, 'stroke-dasharray': a === LEFT ? '3 2' : null }, svg);
        if (was !== null) {
          const y = BAR_BOTTOM - (BAR_BOTTOM - BAR_TOP) * was;
          el('line', { class: 'pg-before', x1: bx - BAR_W / 2 - 4, x2: bx + BAR_W / 2 + 4, y1: y, y2: y, stroke: STRONG, 'stroke-width': 1.5, 'stroke-dasharray': '2 2' }, svg);
        }
        // the value sits above the bar, or above the dotted "before" line when that is higher
        const top = BAR_BOTTOM - (BAR_BOTTOM - BAR_TOP) * Math.max(p, was ?? 0);
        // fixed sizes (no stage-text), so neighbouring values keep a gap at phone width
        label(bx, top - 6, f2(p), { anchor: 'middle', size: 14, fill: STRONG, cls: 'pg-p', plain: true });
        // the move's direction as a drawn arrow (a glyph is too small on a phone), named for screen readers
        const d = a === RIGHT ? 1 : -1;
        const ay = BAR_BOTTOM + 14;
        el('polygon', { class: 'pg-arrow', 'aria-label': arrow, points: `${bx - 9 * d},${ay - 2} ${bx + 2 * d},${ay - 2} ${bx + 2 * d},${ay - 6} ${bx + 10 * d},${ay} ${bx + 2 * d},${ay + 6} ${bx + 2 * d},${ay + 2} ${bx - 9 * d},${ay + 2}`, fill: STRONG }, svg);
      });
    }
    el('line', { x1: X0, x2: W - X0, y1: BAR_BOTTOM, y2: BAR_BOTTOM, stroke: LINE, 'stroke-width': 1 }, svg);
  }

  // An episode's moves as arrows under the corridor, one row per move.
  function path(ep) {
    ep.actions.forEach((a, t) => {
      const s = ep.states[t];
      const s2 = ep.states[t + 1];
      const y = CY + CH + 10 + 6 * t;
      const xa = cellMid(s);
      const xb = cellMid(s2) + (a === 'right' ? -12 : 12);
      el('line', { class: 'pg-move', x1: xa, x2: xb, y1: y, y2: y, stroke: STRONG, 'stroke-width': 1.5 }, svg);
      const d = a === 'right' ? 1 : -1;
      el('polygon', { points: `${xb},${y - 3} ${xb + 6 * d},${y} ${xb},${y + 3}`, fill: STRONG }, svg);
    });
  }

  const probsText = (probs) => CELLS.map((s, i) => `cell ${s}: left ${f2(probs[i][LEFT])}, right ${f2(probs[i][RIGHT])}`).join('; ');

  function drawPolicy() {
    corridor();
    bars(run.probs[0]);
    const r = straightReturn('right');
    const l = straightReturn('left');
    const sumText = (e) => `${e.rewards.map(reward).join(' ')} = ${f1(e.ret)}`;
    label(0, BOTTOM_Y + 20, `right ×${r.moves}: ${sumText(r)}`, { fill: STRONG });
    label(0, BOTTOM_Y + 44, `left ×${l.moves}: ${sumText(l)}`, { fill: STRONG });
    label(0, BOTTOM_Y + 72, 'bars: P(← left) and P(→ right) in each cell,', { size: 12 });
    label(0, BOTTOM_Y + 94, 'all 0.50 at the start', { size: 12 });
    return `A corridor of ${CORRIDOR_SPEC.cells} cells: cell ${SMALL_END} gives ${reward(ends[SMALL_END])}, cell ${BIG_END} gives ${reward(ends[BIG_END])}, the start is cell ${CORRIDOR.start}. Under cells 1 to 4, bars show the probability of left and right: ${probsText(run.probs[0])}. Right ${r.moves} times returns ${f1(r.ret)}; left ${l.moves} times returns ${f1(l.ret)}.`;
  }

  function drawNudge() {
    const n = firstNudge();
    corridor();
    path(n.episode);
    const before = runFor({ episodes: 0 }).probs[0];
    const after = runFor({ episodes: 1 }).probs[1];
    bars(after, { before });
    label(0, BOTTOM_Y + 18, `episode 1: ${n.episode.actions.join(', ')}, return ${f1(n.ret)}`, { fill: STRONG, weight: 700 });
    const lines = n.cells.map((c) => (c.visited
      ? `cell ${c.cell}: G ${f1(c.G)}, P(right) ${f3(c.before)} → ${f3(c.after)}`
      : `cell ${c.cell}: not visited, stays ${f3(c.after)}`));
    lines.forEach((t, i) => label(0, BOTTOM_Y + 40 + 20 * i, t, { size: 12, fill: STRONG }));
    label(W, BOTTOM_Y + 18, 'dotted: before', { anchor: 'end', size: 12 });
    return `Episode 1 of seed ${RUN_SEED}: ${n.episode.actions.join(', ')}, return ${f1(n.ret)}. After its nudge: ${lines.join('; ')}.`;
  }

  // Step 3's chart: one dot per episode's return.
  function returnChart() {
    const x0 = 40;
    const x1 = W - 8;
    const y0 = BOTTOM_Y + 10;
    const y1 = H - 22;
    const lo = -1.5;
    const hi = 4.5;
    const X = (i) => x0 + ((x1 - x0) * i) / (EPISODES - 1);
    const Y = (v) => y1 - ((y1 - y0) * (v - lo)) / (hi - lo);
    for (const v of [0, 4]) {
      el('line', { x1: x0, x2: x1, y1: Y(v), y2: Y(v), stroke: LINE, 'stroke-width': 1 }, svg);
      label(x0 - 4, Y(v) + 4, v < 0 ? MINUS + String(-v) : String(v), { anchor: 'end', size: 11 });
    }
    label(x0, H - 4, 'episode 1', { size: 11 });
    label(x1, H - 4, String(EPISODES), { anchor: 'end', size: 11 });
    label((x0 + x1) / 2, H - 4, 'return per episode (dots)', { anchor: 'middle', size: 11 });
    const g = el('g', { class: 'pg-dots' }, svg);
    for (let i = 0; i < k; i++) el('circle', { cx: X(i).toFixed(1), cy: Y(run.returns[i]).toFixed(1), r: 1.8, fill: CYAN }, g);
  }

  function drawRun() {
    corridor();
    bars(run.probs[k]);
    returnChart();
    const tail = k ? ` Episode ${k} returned ${f1(run.returns[k - 1])}.` : '';
    return `Run at η ${num(eta)}, seed ${RUN_SEED}: ${k} of ${EPISODES} episodes played. ${probsText(run.probs[k])}.${tail}`;
  }

  // Step 4: the averaged returns with and without the baseline, and the band of spread
  // (average ± one standard deviation across the runs) for the setting the switch picks.
  function drawBaseline() {
    corridor();
    const x0 = 44;
    const x1 = W - 8;
    const y0 = 138;
    const y1 = H - 26;
    const lo = -1;
    const hi = 4.5;
    const X = (i) => x0 + ((x1 - x0) * i) / (EPISODES - 1);
    const Y = (v) => y1 - ((y1 - y0) * (Math.min(hi, Math.max(lo, v)) - lo)) / (hi - lo);
    for (const v of [-1, 0, 1, 2, 3, 4]) {
      el('line', { x1: x0, x2: x1, y1: Y(v), y2: Y(v), stroke: LINE, 'stroke-width': 1 }, svg);
      label(x0 - 4, Y(v) + 4, v < 0 ? MINUS + String(-v) : String(v), { anchor: 'end', size: 11 });
    }
    label(x0, H - 6, 'episode 1', { size: 11 });
    label(x1, H - 6, String(EPISODES), { anchor: 'end', size: 11 });
    label((x0 + x1) / 2, H - 6, 'return per episode', { anchor: 'middle', size: 11 });
    // legend, above the chart
    const ly = CY + CH + 28;
    el('line', { x1: 0, x2: 26, y1: ly - 4, y2: ly - 4, stroke: CYAN, 'stroke-width': 2.5 }, svg);
    label(32, ly, 'solid: baseline', { size: 12, fill: STRONG });
    el('line', { x1: 0, x2: 26, y1: ly + 18, y2: ly + 18, stroke: VIOLET, 'stroke-width': 2, 'stroke-dasharray': '5 3' }, svg);
    label(32, ly + 22, 'dashed: no baseline', { size: 12, fill: STRONG });
    const res = averager && averager.result();
    if (!res) {
      label((x0 + x1) / 2, (y0 + y1) / 2, `working out ${2 * SEEDS.length} runs…`, { anchor: 'middle', fill: STRONG });
      return `Working out ${SEEDS.length} runs with the baseline and ${SEEDS.length} without.`;
    }
    const pick = baseline ? res.base : res.none;
    const colour = baseline ? CYAN : VIOLET;
    const pts = (list) => list.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`);
    const upper = pts(pick.mean.map((m, i) => m + pick.spread[i]));
    const lower = pts(pick.mean.map((m, i) => m - pick.spread[i])).reverse();
    el('polygon', { class: 'pg-band', points: [...upper, ...lower].join(' '), fill: colour, 'fill-opacity': 0.16, stroke: 'none' }, svg);
    el('polyline', { class: 'pg-mean-none', points: pts(res.none.mean).join(' '), fill: 'none', stroke: VIOLET, 'stroke-width': 2, 'stroke-dasharray': '5 3' }, svg);
    el('polyline', { class: 'pg-mean-base', points: pts(res.base.mean).join(' '), fill: 'none', stroke: CYAN, 'stroke-width': 2.5 }, svg);
    const sNone = f2(mean(res.none.spread));
    const sBase = f2(mean(res.base.spread));
    label(W, ly, `band: spread, ${baseline ? 'baseline' : 'no baseline'}`, { anchor: 'end', size: 12, fill: STRONG });
    label(W, ly + 22, `mean spread ${baseline ? sBase : sNone}`, { anchor: 'end', size: 12, fill: STRONG, weight: 700 });
    return `Return per episode averaged over ${SEEDS.length} runs, seeds ${SEEDS[0]} to ${SEEDS.at(-1)}: with the baseline (solid) it ends at ${f2(res.base.mean.at(-1))}, without (dashed) at ${f2(res.none.mean.at(-1))}. The band shows the spread for ${baseline ? 'the baseline' : 'no baseline'}. Spread averaged over the episodes: ${sNone} without the baseline, ${sBase} with it.`;
  }

  function drawCompare() {
    const end = cachedRun(ETA, false, RUN_SEED);
    corridor();
    bars(end.probs.at(-1));
    label(0, BOTTOM_Y + 22, 'the policy after the run of step 3', { fill: STRONG, weight: 700 });
    label(0, BOTTOM_Y + 46, 'Q-learning: a value per move,', { size: 12 });
    label(0, BOTTOM_Y + 66, 'then choose the biggest', { size: 12 });
    label(0, BOTTOM_Y + 90, 'here: the probabilities themselves,', { size: 12 });
    label(0, BOTTOM_Y + 110, 'nudged by returns', { size: 12 });
    return `The policy after the step 3 run, ${EPISODES} episodes at η ${num(ETA)}: ${probsText(end.probs.at(-1))}. Q-learning keeps a value per move and chooses the biggest; this method keeps the probabilities themselves.`;
  }

  function draw() {
    svg.replaceChildren();
    svg.setAttribute('role', 'img');
    const aria = [drawPolicy, drawNudge, drawRun, drawBaseline, drawCompare][step]();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  const runWords = () => {
    const p = run.probs[k];
    return `Episode ${k} of ${EPISODES}. P(right): ${CELLS.map((s, i) => `cell ${s} ${f2(p[i][RIGHT])}`).join(', ')}.`;
  };

  function fresh() {
    loop.pause();
    run = cachedRun(eta, false, RUN_SEED);
    k = 0;
  }

  runBtn.addEventListener('click', () => {
    if (loop.running()) { loop.pause(); draw(); announce(`Paused. ${runWords()}`); return; }
    if (k >= EPISODES) fresh();
    if (reduced) {
      // Reduced motion: no animation, the end of the run at once.
      k = EPISODES;
      draw();
      announce(runWords());
      return;
    }
    loop.start();
    sync();
    announce('Running…');
  });
  resetBtn.addEventListener('click', () => {
    fresh();
    draw();
    announce('The bars are back at the start: press Run.');
  });
  etaIn.addEventListener('input', () => {
    eta = Number(etaIn.value);
    fresh();
    draw();
    announce(`η ${num(eta)}. The bars are back at the start: press Run.`);
  });
  baseIn.addEventListener('change', () => {
    baseline = baseIn.checked;
    draw();
    const res = averager && averager.result();
    announce(`Baseline ${baseline ? 'on' : 'off'}.${res ? ` Spread averaged over the episodes: ${f2(mean((baseline ? res.base : res.none).spread))}.` : ''}`);
  });

  // Step 4's runs, built a few per frame on its first show.
  function buildAverages() {
    if (!averager) {
      averager = createAverager();
      avgLoop = createTrainLoop({
        step: (n) => averager.step(n),
        render: () => {},
        done: () => averager.done(),
        onStop: () => {
          if (!averager.done()) return;
          const res = averager.result();
          fill({ 'spread-none': f2(mean(res.none.spread)), 'spread-base': f2(mean(res.base.spread)) });
          if (step === 3) {
            draw();
            announce(`Averaged over ${SEEDS.length} runs each.`);
          }
        },
      });
    }
    if (!averager.done()) avgLoop.start();
  }
  if (doc.addEventListener) {
    doc.addEventListener('visibilitychange', () => {
      if (!doc.hidden && step === 3 && averager && !averager.done()) avgLoop.start();
    });
  }

  return {
    count: 5,
    show(i) {
      loop.pause();
      if (avgLoop) avgLoop.pause();
      step = i;
      eta = ETA;
      etaIn.value = String(ETA);
      baseline = false;
      // Step 3 opens at the start of its run; Run plays it.
      run = cachedRun(eta, false, RUN_SEED);
      k = 0;
      if (i === 3) buildAverages();
      draw();
    },
  };
}
