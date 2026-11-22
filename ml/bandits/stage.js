// Lesson L7.2, "Explore or exploit": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l7-bandits.test.mjs); the DOM is
// only touched inside createStage. Every pull comes from rl.js (makeBandit for the hand
// pulls, epsGreedyRun for the runs, averageRegret's sum for the curves), every number in the
// page's text from pageValues, stuckValues and regretValues. All text goes in with textContent.

import {
  BANDIT_MEANS, BANDIT_SD, BANDIT_STEPS, BANDIT_SEEDS,
  makeBandit, epsGreedyRun, endsStuck,
} from '../assets/rl.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { scheduleRun, inSlices } from '../assets/grid-view.js';
import { el, linearScale, axes, pathFrom } from '../assets/plot.js';

export const NAMES = ['A', 'B', 'C', 'D'];
// Step 1: machine i pays from its own stream, makeBandit(means, sd, HAND_SEED + i), so its
// k-th pull pays the same whatever order the buttons are pressed in.
export const HAND_SEED = 23;
// Steps 2, 3 and 5: one run of BANDIT_STEPS pulls with this seed. With epsilon 0 it settles
// on C after D's one poor pull (pinned by the tests).
export const GREEDY_SEED = 11;
// The epsilon slider: 0 to EPS_MAX in steps of EPS_STEP, starting at EPS_DEFAULT.
export const EPS_DEFAULT = 0.1;
export const EPS_MAX = 0.5;
export const EPS_STEP = 0.05;
// Step 4's three curves.
export const CURVE_EPS = [0, 0.1, 0.5];
// stuckShare in rl.js counts the most-pulled machine in the last 100 pulls; the regret
// read-out compares the rise over the same last 100.
export const TAIL = 100;
// Every estimate starts here (epsGreedyRun's default init, and makeHand's).
export const Q_START = 0;
// Run replays a run PER_TICK pulls at a time, every TICK_MS: 500 pulls in about 4 seconds.
export const PER_TICK = 5;
export const TICK_MS = 40;

const BEST = BANDIT_MEANS.indexOf(Math.max(...BANDIT_MEANS));
const snap = (v) => Math.round(v / EPS_STEP) * EPS_STEP;
const tidy = (v) => Number(snap(v).toFixed(2));

// ---- pure helpers ---------------------------------------------------------------------

export const runFor = (eps) => epsGreedyRun({
  means: BANDIT_MEANS, sd: BANDIT_SD, eps: tidy(eps), steps: BANDIT_STEPS, seed: GREEDY_SEED,
});

// Step 1's hand pulls: estimates (running averages), counts and the last pull.
export function makeHand() {
  let streams;
  const hand = {
    est: [], cnt: [], last: null,
    pull(i) {
      const r = streams[i].pull(i);
      hand.cnt[i] += 1;
      hand.est[i] += (r - hand.est[i]) / hand.cnt[i];
      hand.last = { i, r };
      return r;
    },
    // Back to no pulls; each machine's stream starts again from its first payout.
    reset() {
      streams = NAMES.map((_, i) => makeBandit(BANDIT_MEANS, BANDIT_SD, HAND_SEED + i));
      hand.est = NAMES.map(() => Q_START);
      hand.cnt = NAMES.map(() => 0);
      hand.last = null;
    },
  };
  hand.reset();
  return hand;
}

// Steps 2 and 3: one run and how far the picture has got through it (k pulls shown).
// Changing epsilon makes a new run and goes back to the start.
export function makeSession(eps = EPS_DEFAULT) {
  const s = {
    eps: tidy(eps), run: runFor(eps), k: 0,
    setEps(v) { s.eps = tidy(v); s.run = runFor(s.eps); s.k = 0; },
    reset() { s.k = 0; },
    finish() { s.k = BANDIT_STEPS; },
    advance(n) { s.k = Math.min(BANDIT_STEPS, s.k + n); },
  };
  return s;
}

// What the machines show after k pulls of a run.
export function snapshot(run, k) {
  if (k <= 0) return { est: NAMES.map(() => Q_START), cnt: NAMES.map(() => 0), last: null };
  return { est: run.estimates[k - 1], cnt: run.counts[k - 1], last: { i: run.choices[k - 1], r: run.rewards[k - 1] } };
}

// Step 4: the three regret curves, built one seeded run at a time in the same order as
// averageRegret (seeds 1 to BANDIT_SEEDS, summed, then divided), so the numbers are equal.
export function makeRegretBuilder() {
  const sums = CURVE_EPS.map(() => new Array(BANDIT_STEPS).fill(0));
  const total = CURVE_EPS.length * BANDIT_SEEDS;
  let n = 0;
  return {
    total,
    count: () => n,
    done: () => n >= total,
    step(m) {
      for (let j = 0; j < m && n < total; j++, n++) {
        const c = Math.floor(n / BANDIT_SEEDS);
        const seed = (n % BANDIT_SEEDS) + 1;
        const { regret } = epsGreedyRun({ means: BANDIT_MEANS, sd: BANDIT_SD, eps: CURVE_EPS[c], steps: BANDIT_STEPS, seed });
        for (let t = 0; t < BANDIT_STEPS; t++) sums[c][t] += regret[t];
      }
    },
    curves: () => CURVE_EPS.map((eps, c) => ({ eps, mean: sums[c].map((x) => x / BANDIT_SEEDS) })),
  };
}

// The same curves in one go (for tests).
export function regretCurves() {
  const b = makeRegretBuilder();
  b.step(b.total);
  return b.curves();
}

// ---- formatting -------------------------------------------------------------------------

const MINUS = '−';
const sign = (t) => (t.startsWith('-') ? MINUS + t.slice(1) : t);
export const f2 = (v) => sign(v.toFixed(2)).replace(/^−0\.00$/, '0.00');
const f1 = (v) => sign(v.toFixed(1));
const epsText = (v) => String(tidy(v));
const pullsText = (n) => `${n} ${n === 1 ? 'pull' : 'pulls'}`;

// ---- values written into the page ---------------------------------------------------

export function pageValues() {
  const h = makeHand();
  const a1 = h.pull(0), d1 = h.pull(3), a2 = h.pull(0), d2 = h.pull(3);
  const greedy = runFor(0);
  const dAt = greedy.choices.indexOf(3);
  const e = runFor(EPS_DEFAULT);
  const eCnt = e.counts.at(-1);
  const others = eCnt.filter((_, i) => i !== BEST);
  const sweep = (eps) => String(runFor(eps).counts.at(-1)[BEST]);
  return {
    'steps': String(BANDIT_STEPS),
    'seeds': String(BANDIT_SEEDS),
    'tail': String(TAIL),
    'sd': String(BANDIT_SD),
    'hand-seed': String(HAND_SEED),
    'hand-seed-last': String(HAND_SEED + NAMES.length - 1),
    'hand-a1': f2(a1),
    'hand-d1': f2(d1),
    'hand-a2': f2(a2),
    'hand-d2': f2(d2),
    'hand-qa2': f2(h.est[0]),
    'hand-qd2': f2(h.est[3]),
    'hand-update': `${f2(a1)} + (${f2(a2)} − ${f2(a1)})/2 = ${f2(h.est[0])}`,
    'q-start': String(Q_START),
    'eps-greedy': String(CURVE_EPS[0]),
    'greedy-seed': String(GREEDY_SEED),
    'greedy-d-at': String(dAt + 1),
    'greedy-d-reward': f2(greedy.rewards[dAt]),
    'greedy-c-pulls': String(greedy.counts.at(-1)[2]),
    'pick-chance': `1/${NAMES.length}`,
    'eps-default': epsText(EPS_DEFAULT),
    'eps-step': epsText(EPS_STEP),
    'eps-max': epsText(EPS_MAX),
    'e01-d-pulls': String(eCnt[BEST]),
    'e01-d-est': f2(e.estimates.at(-1)[BEST]),
    'sweep-lo-d': sweep(EPS_STEP),
    'sweep-hi-d': sweep(EPS_MAX),
    'few-lo': String(Math.min(...others)),
    'few-hi': String(Math.max(...others)),
    'mean-a': String(BANDIT_MEANS[0]),
    'mean-b': String(BANDIT_MEANS[1]),
    'mean-c': String(BANDIT_MEANS[2]),
    'mean-d': String(BANDIT_MEANS[3]),
  };
}

// Steps 2 and 3: the share of seeded runs that end on a machine other than the best, as
// rl.js stuckShare counts it (seeds 1 to BANDIT_SEEDS with epsilon 0, then the same with
// EPS_DEFAULT). One step is one seeded run, so the stage can spread the 400 runs over many
// short tasks when step 2 or later is first shown.
export const STUCK_EPS = [0, EPS_DEFAULT];
export function makeStuckBuilder() {
  const stuck = STUCK_EPS.map(() => 0);
  const total = STUCK_EPS.length * BANDIT_SEEDS;
  let n = 0;
  return {
    total,
    count: () => n,
    done: () => n >= total,
    step(m = 1) {
      for (let j = 0; j < m && n < total; j++, n++) {
        const c = Math.floor(n / BANDIT_SEEDS);
        const seed = (n % BANDIT_SEEDS) + 1;
        if (endsStuck({ means: BANDIT_MEANS, sd: BANDIT_SD, eps: STUCK_EPS[c], steps: BANDIT_STEPS, seed })) stuck[c] += 1;
      }
    },
    values() {
      const share = (c) => 100 * (stuck[c] / BANDIT_SEEDS);
      return {
        'stuck-0': `${Math.round(share(0))}%`,
        'stuck-01': `${share(1).toFixed(1)}%`,
      };
    },
  };
}

// The same values in one go (for tests).
export function stuckValues() {
  const b = makeStuckBuilder();
  b.step(b.total);
  return b.values();
}

// Step 4's read-outs, from the curves.
export function regretValues(curves) {
  const by = (eps) => curves.find((c) => c.eps === eps).mean;
  const end = (eps) => by(eps)[BANDIT_STEPS - 1];
  const rise = (eps) => end(eps) - by(eps)[BANDIT_STEPS - TAIL - 1];
  return {
    'regret-0': f1(end(0)),
    'regret-01': f1(end(0.1)),
    'regret-05': f1(end(0.5)),
    'rise-01': f1(rise(0.1)),
    'rise-05': f1(rise(0.5)),
  };
}

// ---- the stage ------------------------------------------------------------------------

const STRONG = '#f1f5f9';
const MUTED = '#94a3b8';
const CYAN = '#22d3ee';
const VIOLET = '#a78bfa';
const INK = '#e2e8f0';
const BG = '#0f172a';
const LINE = '#334155';
const HALO = { stroke: BG, 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
const W = 440;
const H = 330;
const COL = W / NAMES.length;
const ZERO_Y = 160;
const PER_UNIT = 25;
const Q_LABEL_Y = 100;
const Q_LIMIT = 2;
const ROW_Y = 278;
const ROW_H = 10;
const ROW_GAP = 13;
const MARK_X0 = 24;
const MARK_W = 410;
// How each regret curve is drawn: colour plus dash, and a label at its end.
const CURVE_STYLE = {
  0: { stroke: VIOLET, dash: '7 4', name: 'ε = 0' },
  0.1: { stroke: CYAN, dash: null, name: 'ε = 0.1' },
  0.5: { stroke: INK, dash: '1.5 4', name: 'ε = 0.5' },
};

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  const hand = makeHand();
  const greedy = makeSession(0);
  const session = makeSession(EPS_DEFAULT);
  const reveal = runFor(EPS_DEFAULT);
  let step = 0;
  let runner = null;
  let timer = null;
  let stuckJob = null;
  let builder = null;
  let loop = null;
  let curves = null;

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

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const button = (text, cls) => mk('button', { type: 'button', textContent: text, className: cls || '' });

  // Step 1: a Pull button per machine, and Reset.
  const pullBar = mk('div', { className: 'trace-buttons' });
  const pullBtns = NAMES.map((n) => button(`Pull ${n}`));
  const pullReset = button('Reset');
  pullBar.append(...pullBtns, pullReset);

  // Steps 2 and 3: Run and Reset, with a status line.
  const runBar = mk('div', { className: 'trace-buttons' });
  const runBtn = button('Run', 'trace-run');
  const resetBtn = button('Reset');
  runBar.append(runBtn, resetBtn);
  const status = mk('span', { className: 'trace-status', id: 'bandits-status' });

  // Step 3: the epsilon slider.
  const epsLabel = mk('label');
  const epsInput = mk('input', { type: 'range', min: 0, max: EPS_MAX, step: EPS_STEP, value: EPS_DEFAULT });
  const epsOut = mk('output');
  epsOut.setAttribute('aria-hidden', 'true');
  epsLabel.append('ε', mk('span', { className: 'vh', textContent: ', the exploration rate' }), ' ', epsInput, ' ', epsOut);
  controls.append(pullBar, runBar, epsLabel, status);

  const current = () => (step === 1 ? greedy : session);

  function sync() {
    // .trace-buttons sets display, which would beat the hidden attribute.
    pullBar.style.display = step === 0 ? '' : 'none';
    const runStep = step === 1 || step === 2;
    runBar.style.display = runStep ? '' : 'none';
    status.style.display = runStep ? '' : 'none';
    epsLabel.style.display = step === 2 ? '' : 'none';
    epsOut.textContent = epsText(session.eps);
    epsInput.setAttribute('aria-valuetext', `ε = ${epsText(session.eps)}`);
    runBtn.textContent = runner ? 'Pause' : 'Run';
    if (runStep) {
      const s = current();
      if (runner) status.textContent = 'running…';
      else if (s.k === 0) status.textContent = 'at the start: press Run';
      else if (s.k >= BANDIT_STEPS) status.textContent = 'run over: Reset or Run';
      else status.textContent = `pull ${s.k} of ${BANDIT_STEPS}`;
    }
  }

  // Sizes are in viewBox units. At phone width ml.css sets class stage-text to 15 units,
  // so every line here is laid out to fit at 15 units too.
  const label = (parent, x, y, text, { anchor = 'start', fill: colour = MUTED, size = 13, weight = 400 } = {}) =>
    el('text', { class: 'stage-text', x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, parent);

  const qY = (q) => ZERO_Y - Math.max(-Q_LIMIT, Math.min(Q_LIMIT, q)) * PER_UNIT;

  // The four machines: a box per machine (outlined in cyan if it paid last), its estimate
  // Q as a bar from the 0 line, its number of pulls, and in step 5 its hidden average.
  function drawMachines({ est, cnt, last }, { means = false } = {}) {
    el('line', { x1: 0, y1: ZERO_Y, x2: W, y2: ZERO_Y, stroke: LINE, 'stroke-width': 1 }, svg);
    NAMES.forEach((name, i) => {
      const cx = COL * i + COL / 2;
      const hot = last && last.i === i;
      el('rect', { x: cx - 30, y: 52, width: 60, height: 30, rx: 6, fill: BG, stroke: hot ? CYAN : LINE, 'stroke-width': hot ? 2.5 : 1.5 }, svg);
      el('text', { x: cx, y: 73, 'text-anchor': 'middle', 'font-size': 16, 'font-weight': 700, fill: STRONG, text: name }, svg);
      const q = est[i];
      const y = qY(q);
      if (cnt[i] > 0) {
        el('rect', {
          x: cx - 17, y: Math.min(y, ZERO_Y), width: 34, height: Math.max(1, Math.abs(ZERO_Y - y)),
          fill: CYAN, 'fill-opacity': 0.35, stroke: CYAN, 'stroke-width': 1.5,
        }, svg);
      }
      if (means) {
        const my = qY(BANDIT_MEANS[i]);
        el('line', { x1: cx - 27, y1: my, x2: cx + 27, y2: my, stroke: VIOLET, 'stroke-width': 2.5, 'stroke-dasharray': '5 3' }, svg);
      }
      // Read-outs in fixed rows, clear of the bars and the dashed marks.
      label(svg, cx, Q_LABEL_Y, `Q ${f2(q)}`, { anchor: 'middle', fill: STRONG });
      label(svg, cx, 230, pullsText(cnt[i]), { anchor: 'middle' });
      if (means) label(svg, cx, 249, `μ ${BANDIT_MEANS[i]}`, { anchor: 'middle', fill: VIOLET, weight: 700 });
    });
  }

  // Under the machines: one row per machine, one mark per pull, left to right.
  function drawRows(run, k) {
    label(svg, 0, ROW_Y - 8, `every pull, in order (1 to ${BANDIT_STEPS})`, { size: 12 });
    const dx = MARK_W / BANDIT_STEPS;
    NAMES.forEach((name, i) => {
      const y = ROW_Y + i * ROW_GAP;
      el('text', { x: 6, y: y + 9, 'font-size': 10, fill: MUTED, text: name }, svg);
      el('rect', { x: MARK_X0, y, width: MARK_W, height: ROW_H, fill: 'none', stroke: LINE, 'stroke-width': 0.5 }, svg);
      let d = '';
      let t = 0;
      while (t < k) {
        if (run.choices[t] !== i) { t++; continue; }
        const from = t;
        while (t < k && run.choices[t] === i) t++;
        d += `M${(MARK_X0 + from * dx).toFixed(2)},${y}h${((t - from) * dx).toFixed(2)}v${ROW_H}h${(-(t - from) * dx).toFixed(2)}z`;
      }
      if (d) el('path', { d, fill: CYAN }, svg);
    });
  }

  const machineWords = ({ est, cnt }, means) => NAMES.map((n, i) =>
    `${n}: estimate ${f2(est[i])}, ${pullsText(cnt[i])}${means ? `, hidden average ${BANDIT_MEANS[i]}` : ''}`).join('; ');

  function drawHand() {
    const total = hand.cnt.reduce((a, b) => a + b, 0);
    label(svg, 0, 18, `your pulls: ${total}`, { fill: STRONG, weight: 700 });
    const line = hand.last ? `${NAMES[hand.last.i]} paid ${f2(hand.last.r)}` : 'press a Pull button';
    label(svg, 0, 40, line);
    drawMachines(hand);
    label(svg, 0, 270, 'each payout: the hidden average plus noise', { size: 12 });
    return `Four machines, A to D, after ${total} hand pulls. ${hand.last ? `${line}. ` : ''}${machineWords(hand)}.`;
  }

  function drawRun() {
    const s = current();
    const snapNow = snapshot(s.run, s.k);
    const title = step === 1 ? `greedy, ε = 0, seed ${GREEDY_SEED}` : `ε = ${epsText(s.eps)}, seed ${GREEDY_SEED}`;
    label(svg, 0, 18, title, { fill: STRONG, weight: 700 });
    const line = snapNow.last
      ? `pull ${s.k} of ${BANDIT_STEPS}: ${NAMES[snapNow.last.i]} paid ${f2(snapNow.last.r)}`
      : `pull 0 of ${BANDIT_STEPS}: press Run`;
    label(svg, 0, 40, line);
    drawMachines(snapNow);
    drawRows(s.run, s.k);
    return `${title}. ${line}. ${machineWords(snapNow)}.`;
  }

  function drawReveal() {
    const snapNow = snapshot(reveal, BANDIT_STEPS);
    label(svg, 0, 18, `the ε = ${epsText(EPS_DEFAULT)} run, with the hidden averages`, { fill: STRONG, weight: 700 });
    label(svg, 0, 40, 'bars: estimates Q · dashed: hidden averages μ');
    drawMachines(snapNow, { means: true });
    drawRows(reveal, BANDIT_STEPS);
    return `After the ε = ${epsText(EPS_DEFAULT)} run of ${BANDIT_STEPS} pulls, seed ${GREEDY_SEED}, with each machine's hidden average shown as a dashed line. ${machineWords(snapNow, true)}.`;
  }

  // Step 4: regret against pulls for three values of epsilon, averaged over the seeds.
  function drawRegret() {
    label(svg, 0, 16, `regret, averaged over ${BANDIT_SEEDS} runs`, { fill: STRONG, weight: 700 });
    const xs = linearScale([0, BANDIT_STEPS], [56, 424]);
    const ys = linearScale([0, 180], [282, 34]);
    axes(svg, xs, ys, { xLabel: 'pull', ticks: 5 });
    if (!curves) {
      const n = builder ? builder.count() : 0;
      const total = builder ? builder.total : CURVE_EPS.length * BANDIT_SEEDS;
      label(svg, 240, 160, `working out ${n} of ${total} runs…`, { anchor: 'middle' });
      return `Regret chart, being worked out: ${n} of ${total} seeded runs done.`;
    }
    const v = regretValues(curves);
    const read = { 0: v['regret-0'], 0.1: v['regret-01'], 0.5: v['regret-05'] };
    for (const c of curves) {
      const st = CURVE_STYLE[c.eps];
      const pts = c.mean.map((m, t) => [t + 1, m]);
      el('path', {
        d: pathFrom([[0, 0], ...pts], xs, ys), fill: 'none', stroke: st.stroke, 'stroke-width': 2.5,
        'stroke-dasharray': st.dash || undefined, 'stroke-linecap': 'round',
      }, svg);
      // The lowest line's label goes under it, the others above theirs.
      const lowest = c.mean.at(-1) === Math.min(...curves.map((o) => o.mean.at(-1)));
      const yEnd = ys(c.mean.at(-1)) + (lowest ? 38 : -8);
      label(svg, xs(BANDIT_STEPS) - 4, yEnd, `${st.name}: ${read[c.eps]}`, { anchor: 'end', fill: STRONG, weight: 700 });
    }
    return `Regret against pulls, averaged over ${BANDIT_SEEDS} seeded runs. At pull ${BANDIT_STEPS}: ε = 0 (dashed) ${v['regret-0']}, ε = 0.1 (solid) ${v['regret-01']}, ε = 0.5 (dotted) ${v['regret-05']}.`;
  }

  function draw() {
    svg.replaceChildren();
    let aria;
    if (step === 0) aria = drawHand();
    else if (step === 3) aria = drawRegret();
    else if (step === 4) aria = drawReveal();
    else aria = drawRun();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  function stopRun() {
    if (runner) runner.cancel();
    runner = null;
    if (timer !== null) clearTimeout(timer);
    timer = null;
  }

  const runWords = () => {
    const s = current();
    const sn = snapshot(s.run, s.k);
    return `Pull ${s.k} of ${BANDIT_STEPS}. ${machineWords(sn)}.`;
  };

  function run() {
    if (runner) { stopRun(); draw(); announce(`Paused. ${runWords()}`); return; }
    const s = current();
    if (s.k >= BANDIT_STEPS) s.reset();
    runner = scheduleRun(Math.ceil((BANDIT_STEPS - s.k) / PER_TICK), TICK_MS, reduced);
    const tick = () => {
      timer = null;
      if (!runner) return;
      const j = runner.next();
      if (j === null || reduced) s.finish();
      else s.advance(PER_TICK);
      if (s.k >= BANDIT_STEPS) {
        runner = null;
        draw();
        announce(`Run over. ${runWords()}`);
        return;
      }
      draw();
      timer = setTimeout(tick, TICK_MS);
    };
    tick();
  }

  pullBtns.forEach((b, i) => b.addEventListener('click', () => {
    const r = hand.pull(i);
    draw();
    announce(`${NAMES[i]} paid ${f2(r)}. ${NAMES[i]}'s estimate is ${f2(hand.est[i])} after ${pullsText(hand.cnt[i])}.`);
  }));
  pullReset.addEventListener('click', () => {
    hand.reset();
    draw();
    announce('Back to no pulls; the machines will pay the same amounts again.');
  });
  runBtn.addEventListener('click', run);
  resetBtn.addEventListener('click', () => {
    stopRun();
    current().reset();
    draw();
    announce('Back at the start of the run.');
  });
  epsInput.addEventListener('input', () => {
    stopRun();
    session.setEps(Number(epsInput.value));
    draw();
    announce(`ε = ${epsText(session.eps)}. The run starts again: press Run.`);
  });

  function buildRegret() {
    if (curves) return;
    if (!builder) {
      builder = makeRegretBuilder();
      loop = createTrainLoop({
        step: (n) => builder.step(n),
        render: () => { if (step === 3) draw(); },
        done: () => builder.done(),
        onStop: () => {
          if (!builder.done()) return;
          curves = builder.curves();
          fill(regretValues(curves));
          if (step === 3) {
            draw();
            announce(`Regret worked out over ${BANDIT_SEEDS} runs each.`);
          }
        },
      });
    }
    loop.start();
  }
  // The loop stops itself when the tab is hidden; carry on when the reader comes back.
  doc.addEventListener('visibilitychange', () => {
    if (!doc.hidden && step === 3 && loop && !curves) loop.start();
  });

  return {
    count: 5,
    show(i) {
      stopRun();
      if (loop) loop.pause();
      step = i;
      // The page already prints the shares; confirm them a few runs per task.
      if (i >= 1 && !stuckJob) {
        const b = makeStuckBuilder();
        stuckJob = inSlices(() => { b.step(1); return b.done(); }, () => fill(b.values()));
      }
      // Steps 2 and 3 arrive with their run finished; Run replays it pull by pull.
      if (i === 1) greedy.finish();
      if (i === 2) session.finish();
      if (i === 3) buildRegret();
      draw();
    },
  };
}
