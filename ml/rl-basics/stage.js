// Lesson L7.1, "Learning from reward": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l7-rl-basics.test.mjs); the
// DOM is only touched inside createStage. Every episode comes from runEpisode in rl.js on
// the shared grid, every number in the page's text from pageValues and averageValues.
// All text goes in with textContent.

import { GRID, ACTIONS, makeGrid, runEpisode, discountedReturn } from '../assets/rl.js';
import { mulberry32 } from '../assets/maths.js';
import { createGridView, scheduleRun } from '../assets/grid-view.js';
import { el } from '../assets/plot.js';

export const WORLD = makeGrid(GRID);
// The random walker's seed: a short episode that wanders, bumps into a wall and ends in
// the hazard (pinned by the tests).
export const WALK_SEED = 13;
// Step 4 averages over seeds 1 to EPISODES_AVG.
export const EPISODES_AVG = 1000;
// An episode that reaches no exit is stopped after this many moves (the rl.js default).
export const MAX_MOVES = 50;
// Time between moves when Run plays an episode.
export const RUN_MS = 450;

// The hand-written policy: on every square that is not a wall or an exit, one move along
// a shortest route to the +10 goal that never enters the hazard or the +3 goal.
export const HAND_POLICY = {
  '0,0': 'right', '0,1': 'right', '0,2': 'right', '0,3': 'right',
  '1,0': 'up', '1,3': 'up', '1,4': 'up',
  '2,0': 'up', '2,1': 'right', '2,2': 'right', '2,3': 'up', '2,4': 'up',
  '3,0': 'up', '3,1': 'up', '3,4': 'up',
  '4,0': 'up', '4,1': 'up', '4,3': 'right', '4,4': 'up',
};

// Uniform over the four moves: each has chance 1/4.
export const randomPolicy = (s, rng) => ACTIONS[Math.floor(rng() * ACTIONS.length)];
export const handPolicy = (s) => HAND_POLICY[s];

export const walkEpisode = (seed = WALK_SEED) => runEpisode(WORLD, randomPolicy, mulberry32(seed), MAX_MOVES);
// The hand policy uses no random draws; the generator is passed only because runEpisode takes one.
export const handEpisode = (seed = 0) => runEpisode(WORLD, handPolicy, mulberry32(seed), MAX_MOVES);

// Moves that left the agent where it was (into a wall or the edge).
export const bumps = (ep) => ep.actions.filter((_, i) => ep.states[i + 1] === ep.states[i]).length;

const kindOf = (s) => {
  const r = WORLD.terminalReward.get(s);
  if (r === undefined) return null;
  if (r < 0) return 'hazard';
  return r === Math.max(...WORLD.terminalReward.values()) ? 'far' : 'near';
};

// Where an episode ended: 'hazard', 'near' (the +3 goal), 'far' (the +10 goal) or 'stopped'.
export const endOf = (ep) => (ep.done ? kindOf(ep.states.at(-1)) : 'stopped');

// The return with gamma = 1: the plain sum of the rewards.
export const returnOf = (ep) => discountedReturn(ep.rewards, 1);

// Average return and how the episodes ended, over seeds 1..n.
export function averages(n = EPISODES_AVG) {
  const one = (make) => {
    let sum = 0;
    const ends = { hazard: 0, near: 0, far: 0, stopped: 0 };
    for (let seed = 1; seed <= n; seed++) {
      const ep = make(seed);
      sum += returnOf(ep);
      ends[endOf(ep)]++;
    }
    return { mean: sum / n, ends };
  };
  return { n, walk: one(walkEpisode), hand: one(handEpisode) };
}

// ---- formatting -------------------------------------------------------------------------

const MINUS = '−';
const sign = (t) => (t.startsWith('-') ? MINUS + t.slice(1) : t);
const num = (v, dp = 1) => sign((Math.round(v * 10 ** dp) / 10 ** dp).toFixed(dp).replace(/\.0+$/, '').replace(/^-0$/, '0'));
const fixed = (v, dp) => sign(v.toFixed(dp));
const reward = (v) => (v < 0 ? MINUS + String(-v) : '+' + v);
const paren = (v) => (v < 0 ? `(${reward(v)})` : String(v));
const pct = (count, n) => `${(100 * count / n).toFixed(1)}%`;

// "8 × (−0.1) + (−10) = −10.8": the step costs, then the exit's reward if there is one.
export function sumText(ep) {
  const costs = ep.rewards.filter((r) => r === WORLD.stepReward).length;
  const parts = [`${costs} × ${paren(WORLD.stepReward)}`];
  if (ep.done) parts.push(paren(ep.rewards.at(-1)));
  return `${parts.join(' + ')} = ${num(returnOf(ep))}`;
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

const END_WORDS = { hazard: 'hazard', near: 'goal', far: 'goal' };

// The three lines of the panel beside the grid after k moves of an episode.
export function readout(ep, k) {
  const n = ep.actions.length;
  if (k === 0) return ['at the start', 'no moves yet', 'total so far: 0'];
  const r = ep.rewards[k - 1];
  const last = k === n;
  const kind = last && ep.done ? kindOf(ep.states[k]) : null;
  let second = `reward ${reward(r)}`;
  if (kind) second += `: ${END_WORDS[kind]}`;
  else if (ep.states[k] === ep.states[k - 1]) second += ', stayed put';
  const total = discountedReturn(ep.rewards.slice(0, k), 1);
  const third = last ? `return G = ${num(total)}` : `total so far: ${num(total)}`;
  return [`move ${k} of ${n}: ${ep.actions[k - 1]}`, second, third];
}

// The rewards of the first k moves, as printed under the grid.
export const strip = (ep, k) => ep.rewards.slice(0, k).map(reward);

const place = (s) => {
  const [r, c] = s.split(',').map(Number);
  return `row ${r + 1}, column ${c + 1}`;
};
const listText = (xs) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`);

// The walls in words, grouped by row: "row 2, columns 2 and 3, and row 4, column 4".
function wallsText() {
  const rows = new Map();
  for (const [r, c] of GRID.walls) {
    if (!rows.has(r)) rows.set(r, []);
    rows.get(r).push(c + 1);
  }
  const parts = [...rows].sort((a, b) => a[0] - b[0])
    .map(([r, cs]) => `row ${r + 1}, ${cs.length === 1 ? 'column' : 'columns'} ${listText(cs.sort((a, b) => a - b))}`);
  return parts.length < 2 ? parts.join('') : `${parts.slice(0, -1).join(', ')}, and ${parts.at(-1)}`;
}

const at = (kind) => [...WORLD.terminalReward.keys()].find((s) => kindOf(s) === kind);

// ---- values written into the page ---------------------------------------------------

export function pageValues() {
  const walk = walkEpisode();
  const hand = handEpisode();
  const handCosts = hand.rewards.filter((r) => r === WORLD.stepReward).length;
  return {
    'step-cost': reward(WORLD.stepReward),
    'near-reward': reward(WORLD.terminalReward.get(at('near'))),
    'far-reward': reward(WORLD.terminalReward.get(at('far'))),
    'hazard-reward': reward(WORLD.terminalReward.get(at('hazard'))),
    'near-at': place(at('near')),
    'far-at': place(at('far')),
    'hazard-at': place(at('hazard')),
    'walls-list': wallsText(),
    'grid-size': `${GRID.rows} rows by ${GRID.cols} columns`,
    'start-at': place(WORLD.start),
    'action-chance': `1/${ACTIONS.length}`,
    'walk-first': walk.actions[0],
    'walk-moves': String(walk.actions.length),
    'walk-bumps': String(bumps(walk)),
    'walk-end': { hazard: 'the hazard', near: 'the +3 goal', far: 'the +10 goal', stopped: 'no exit' }[endOf(walk)],
    'walk-sum': sumText(walk),
    'walk-return': num(returnOf(walk)),
    'walk-seed': String(WALK_SEED),
    'hand-route': routeWords(hand.actions),
    'hand-moves': String(hand.actions.length),
    'hand-cost-moves': String(handCosts),
    'hand-sum': sumText(hand),
    'hand-return': num(returnOf(hand)),
    'hand-arrows': String(Object.keys(HAND_POLICY).length),
    'episodes': String(EPISODES_AVG),
    'max-moves': String(MAX_MOVES),
    'stopped-return': `${MAX_MOVES} × ${paren(WORLD.stepReward)} = ${num(MAX_MOVES * WORLD.stepReward)}`,
  };
}

// Step 4's numbers, from averages() (worked out when step 4 is first shown).
export function averageValues(avg) {
  const n = avg.n;
  const e = avg.walk.ends;
  return {
    'avg-walk': fixed(avg.walk.mean, 2),
    'avg-hand': fixed(avg.hand.mean, 2),
    'share-hazard': pct(e.hazard, n),
    'share-near': pct(e.near, n),
    'share-far': pct(e.far, n),
    'share-stopped': pct(e.stopped, n),
  };
}

// ---- the stage ------------------------------------------------------------------------

const STRONG = '#f1f5f9';
const MUTED = '#94a3b8';
const CYAN = '#22d3ee';
const VIOLET = '#a78bfa';
const BG = '#0f172a';
const LINE = '#334155';
const HALO = { stroke: BG, 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
const W = 440;
const H = 330;
const CELL = 50;
const PANEL_X = 264;
const SLOT = 56;
const PER_ROW = 5;
const MAX_SHOWN = 10;

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  const walk = walkEpisode();
  const hand = handEpisode();
  let step = 0;
  let k = 0;
  let avg = null;
  let runner = null;
  let timer = null;

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };
  fill(pageValues());

  svg.setAttribute('role', 'img');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;
  svg.style.maxWidth = '540px';
  svg.style.marginInline = 'auto';

  // Controls: Step, Run and Reset for the episode steps (1 to 3), with a status line.
  const mk = (tag, cls, text) => {
    const n = doc.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const bar = mk('div', 'trace-buttons');
  const stepBtn = mk('button', null, 'Step');
  const runBtn = mk('button', 'trace-run', 'Run');
  const resetBtn = mk('button', null, 'Reset');
  for (const b of [stepBtn, runBtn, resetBtn]) b.type = 'button';
  const status = mk('span', 'trace-status');
  status.id = 'rl-basics-status';
  bar.append(stepBtn, runBtn, resetBtn);
  controls.append(bar, status);

  const episode = () => (step === 2 || step === 4 ? hand : walk);
  const total = () => episode().actions.length;

  const statusText = () => {
    if (runner) return 'running…';
    if (k === 0) return 'at the start';
    if (k >= total()) return 'episode over: Reset or Run';
    return `move ${k} of ${total()}`;
  };

  function sync() {
    const episodeStep = step <= 2;
    // .trace-buttons sets display, which would beat the hidden attribute.
    bar.style.display = episodeStep ? '' : 'none';
    status.style.display = episodeStep ? '' : 'none';
    runBtn.textContent = runner ? 'Pause' : 'Run';
    const over = k >= total();
    stepBtn.disabled = over;
    if (over) stepBtn.setAttribute('aria-describedby', status.id);
    else stepBtn.removeAttribute('aria-describedby');
    status.textContent = statusText();
  }

  // Sizes are in viewBox units. At phone width ml.css sets class stage-text to 15 units,
  // so every line here is laid out to fit at 15 units too.
  const label = (parent, x, y, text, { anchor = 'start', fill: colour = MUTED, size = 13, weight = 400 } = {}) =>
    el('text', { class: 'stage-text', x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, parent);

  const tag = (parent, x, y, n) => {
    el('circle', { cx: x, cy: y, r: 8, fill: BG, stroke: CYAN, 'stroke-width': 1.5 }, parent);
    el('text', { x, y: y + 4, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: STRONG, text: String(n) }, parent);
  };

  // Steps 1, 2, 3 and 5: the grid, the panel beside it and the rewards strip under it.
  function drawEpisode() {
    svg.replaceChildren();
    const ep = episode();
    const arrows = step === 2 || step === 4;
    const gridG = el('g', {}, svg);
    const view = createGridView(gridG, WORLD, { cell: CELL });
    const shown = step === 4 ? ep.actions.length : k;
    view.draw({
      // Step 5 draws no agent dot: tag 1 marks the state.
      agent: step === 4 ? null : ep.states[shown],
      path: ep.states.slice(0, shown + 1),
      policy: arrows ? HAND_POLICY : null,
    });

    const side = el('g', {}, svg);
    const stripY = CELL * WORLD.rows + 22;
    label(svg, 0, stripY, 'rewards, move by move');
    // Two rows of five, so each number keeps its room at phone width.
    const rewards = strip(ep, shown);
    const from = Math.max(0, rewards.length - MAX_SHOWN);
    const rowY = (i) => stripY + 26 + Math.floor(i / PER_ROW) * 24;
    rewards.slice(from).forEach((t, i) => label(svg, (i % PER_ROW) * SLOT, rowY(i), t, { fill: STRONG }));
    const ended = shown === ep.actions.length;
    const lastI = Math.max(0, rewards.length - from - 1);
    const sumX = ((lastI % PER_ROW) + 1) * SLOT;
    const sumY = rowY(lastI);

    if (step === 4) {
      // The six words, numbered as the tags on the picture.
      const words = ['state', 'action', 'reward', 'episode', `return G = ${num(returnOf(ep))}`, 'policy'];
      words.forEach((w, i) => {
        tag(side, PANEL_X + 8, 22 + i * 30 - 4, i + 1);
        label(side, PANEL_X + 24, 22 + i * 30, w, { fill: STRONG });
      });
      const centre = (s) => s.split(',').map(Number);
      const corner = (s) => { const [r, c] = centre(s); return [c * CELL + 10, r * CELL + 10]; };
      // Tight in the top-left of the goal's square, clear of the diamond and of the +10 label.
      const goalCorner = (s) => { const [r, c] = centre(s); return [c * CELL + 8, r * CELL + 8]; };
      tag(svg, ...corner(ep.states[0]), 1);
      tag(svg, ...corner('3,0'), 2);
      tag(svg, ...goalCorner(at('far')), 3);
      tag(svg, ...corner('0,2'), 4);
      tag(svg, sumX + 6, sumY - 5, 5);
      label(svg, sumX + 18, sumY, `= ${num(returnOf(ep))}`, { fill: STRONG, weight: 700 });
      tag(svg, ...corner('2,3'), 6);
      return `The grid with the hand-written arrows and their episode, a dashed line from the start to the +10 goal. Tags name the parts: 1 state, the square the agent is on; 2 action, one move; 3 reward, +10 at this goal; 4 episode, the dashed line; 5 return, the rewards added up, ${num(returnOf(ep))}; 6 policy, the arrows.`;
    }

    if (ended && shown > 0) label(svg, sumX, sumY, `= ${num(returnOf(ep))}`, { fill: STRONG, weight: 700 });
    const lines = readout(ep, shown);
    label(side, PANEL_X, 22, arrows ? 'following the arrows' : 'random walker', { fill: STRONG, weight: 700 });
    lines.forEach((t, i) => label(side, PANEL_X, 52 + i * 24, t, { fill: i === 2 ? STRONG : MUTED, weight: i === 2 && ended ? 700 : 400 }));
    const who = arrows ? 'Following the hand-written arrows' : 'The random walker';
    const arrowsNote = arrows ? ' Arrows on every square that is not a wall, goal or the hazard show the policy.' : '';
    return `${who} on the grid: start bottom left, walls in grey, goals +3 and +10 as diamonds, the hazard −10 as a cross.${arrowsNote} ${lines.join('; ')}.`;
  }

  // Step 4: average returns and how the walker's episodes ended.
  function drawAverages() {
    svg.replaceChildren();
    if (!avg) {
      avg = averages();
      fill(averageValues(avg));
    }
    const v = averageValues(avg);
    const n = avg.n;
    label(svg, 0, 18, `average return over ${n} episodes each`, { fill: STRONG, weight: 700 });
    const x0 = 200;
    const scale = 19;
    el('line', { x1: x0, y1: 32, x2: x0, y2: 132, stroke: MUTED, 'stroke-width': 1 }, svg);
    label(svg, x0, 148, '0', { anchor: 'middle', size: 12 });
    const bar = (y, mean, text, name, colour, dashed) => {
      label(svg, 0, y - 6, name, { fill: STRONG });
      const x = mean < 0 ? x0 + mean * scale : x0;
      el('rect', {
        x, y, width: Math.abs(mean) * scale, height: 18,
        fill: colour, 'fill-opacity': 0.35, stroke: colour, 'stroke-width': 1.5,
        'stroke-dasharray': dashed ? '4 3' : undefined,
      }, svg);
      const tx = mean < 0 ? x - 4 : x + Math.abs(mean) * scale + 4;
      label(svg, tx, y + 14, text, { anchor: mean < 0 ? 'end' : 'start', fill: STRONG, weight: 700 });
    };
    bar(58, avg.walk.mean, v['avg-walk'], 'random walker', VIOLET, true);
    bar(108, avg.hand.mean, v['avg-hand'], 'following the arrows', CYAN, false);

    label(svg, 0, 180, "how the walker's episodes ended", { fill: STRONG, weight: 700 });
    const rows = [
      ['hazard (−10)', avg.walk.ends.hazard, v['share-hazard']],
      ['+3 goal', avg.walk.ends.near, v['share-near']],
      ['+10 goal', avg.walk.ends.far, v['share-far']],
      [`stopped at ${MAX_MOVES} moves`, avg.walk.ends.stopped, v['share-stopped']],
    ];
    rows.forEach(([name, count, share], i) => {
      const y = 196 + i * 28;
      label(svg, 0, y + 13, name);
      const w = (count / n) * 230;
      el('rect', { x: 200, y, width: w, height: 16, fill: VIOLET, 'fill-opacity': 0.35, stroke: VIOLET, 'stroke-width': 1.5, 'stroke-dasharray': '4 3' }, svg);
      label(svg, 200 + w + 4, y + 13, share, { fill: STRONG });
    });
    el('line', { x1: 200, y1: 192, x2: 200, y2: 304, stroke: LINE, 'stroke-width': 1 }, svg);
    return `Average return over ${n} episodes each: random walker ${v['avg-walk']}, following the arrows ${v['avg-hand']}. The walker's episodes ended in the hazard ${v['share-hazard']}, at the +3 goal ${v['share-near']}, at the +10 goal ${v['share-far']}, and ${v['share-stopped']} were stopped at ${MAX_MOVES} moves.`;
  }

  function draw() {
    const aria = step === 3 ? drawAverages() : drawEpisode();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  function stopRun() {
    if (runner) runner.cancel();
    runner = null;
    if (timer !== null) clearTimeout(timer);
    timer = null;
  }

  const moveText = () => readout(episode(), k).join(', ');

  function finishRun() {
    runner = null;
    timer = null;
    draw();
    announce(`Episode over. ${moveText()}.`);
  }

  function run() {
    if (runner) { stopRun(); draw(); announce(`Paused. ${moveText()}.`); return; }
    if (k >= total()) k = 0;
    const startK = k;
    runner = scheduleRun(total() - startK, RUN_MS, reduced);
    const tick = () => {
      timer = null;
      if (!runner) return;
      const j = runner.next();
      if (j === null) { finishRun(); return; }
      k = startK + j + 1;
      if (k >= total()) { finishRun(); return; }
      draw();
      timer = setTimeout(tick, RUN_MS);
    };
    tick();
  }

  stepBtn.addEventListener('click', () => {
    stopRun();
    if (k < total()) k++;
    draw();
    announce(`${moveText()}.`);
  });
  runBtn.addEventListener('click', run);
  resetBtn.addEventListener('click', () => {
    stopRun();
    k = 0;
    draw();
    announce('Back at the start.');
  });

  return {
    count: 5,
    show(i) {
      stopRun();
      step = i;
      // Step 1 starts before any move; steps 2 and 3 arrive with their episode finished.
      k = i === 0 ? 0 : total();
      draw();
    },
  };
}
