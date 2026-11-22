// Lesson L7.6, "Reward and language models": the stage.
// The pure helpers at the top are tested in Node (ml/tests/l7-rl-language-models.test.mjs);
// the DOM is only touched inside createStage. Every pair, score, probability and KL comes
// from makePairs, fitPairwiseReward, pairAgreement, tunePolicy, kl and expectation in rl.js.
// All text goes in with textContent.

import {
  PREF_QUESTION, OUTPUTS, BASE_PROBS, RATER_FLIP, raterScore, makePairs, fitPairwiseReward,
  pairAgreement, tunePolicy, kl, expectation, PREF_DEFAULTS, PREF_HACK_SEEDS, PREF_HACK_SHARE,
} from '../assets/rl.js';
import { createTrainLoop } from '../assets/train-loop.js';
import { el } from '../assets/plot.js';

export const BETAS = PREF_DEFAULTS.betas;
// Step 4 opens at β = 1; step 5 shows the smallest β.
export const BETA_START = 1;
export const BETA_SMALL = BETAS[0];
// Step 2 lists the first PAIRS_SHOWN training pairs.
export const PAIRS_SHOWN = 8;
// Rounds of the fit shown per animation frame while Run plays (about 1.7 seconds for 500).
export const ITERS_PER_FRAME = 5;
export const ITERS = PREF_DEFAULTS.iters;
// The output the reward model over-scores: the wrong answer with the most sure-sounding words.
export const HACK = OUTPUTS.reduce((best, o, i) =>
  (!o.correct && (best < 0 || o.features.sure > OUTPUTS[best].features.sure) ? i : best), -1);

const MINUS = '−';
const sign = (t) => (t.startsWith('-') ? MINUS + t.slice(1) : t);
export const f2 = (v) => sign(v.toFixed(2));
export const f3 = (v) => sign(v.toFixed(3));
export const signed3 = (v) => (v >= 0 ? '+' : '') + f3(v);
export const num = (v) => String(Number(v.toFixed(3)));
const truth = OUTPUTS.map(raterScore);
const mark = (o) => (o.correct ? '✓' : '✗');

// ---- pairs ------------------------------------------------------------------------------

let trainCache = null;
let testCache = null;
export const trainPairs = () => (trainCache ||= makePairs(PREF_DEFAULTS.pairs, PREF_DEFAULTS.seed));
export const testPairs = () => (testCache ||= makePairs(PREF_DEFAULTS.testPairs, PREF_DEFAULTS.testSeed));

// What the rule did in a pair: 'coin' when both answers are right or both wrong, 'rule' when
// the right one was picked, 'against' when the one choice in ten went the other way.
export function pairKind(p) {
  const a = OUTPUTS[p.a];
  const b = OUTPUTS[p.b];
  if (a.correct === b.correct) return 'coin';
  return (p.aWins === a.correct) ? 'rule' : 'against';
}

export const shownPairs = () => trainPairs().slice(0, PAIRS_SHOWN).map((p) => ({ ...p, kind: pairKind(p) }));

// Counts over a list of pairs: pairs with one right answer (decided) and how often the right
// one was picked; pairs whose answers differ in sure-sounding words and how often the surer
// one was picked.
export function pairCounts(pairs) {
  let decided = 0;
  let rightPicked = 0;
  let sureDiffer = 0;
  let surerPicked = 0;
  for (const p of pairs) {
    const a = OUTPUTS[p.a];
    const b = OUTPUTS[p.b];
    if (a.correct !== b.correct) {
      decided += 1;
      if (p.aWins === a.correct) rightPicked += 1;
    }
    if (a.features.sure !== b.features.sure) {
      sureDiffer += 1;
      if (p.aWins === (a.features.sure > b.features.sure)) surerPicked += 1;
    }
  }
  return { decided, rightPicked, sureDiffer, surerPicked };
}

// Among the answers drawn into the pairs that have a sure-sounding word, the share that are right.
export function sureRightShare(pairs) {
  let sure = 0;
  let right = 0;
  for (const p of pairs) {
    for (const i of [p.a, p.b]) {
      if (OUTPUTS[i].features.sure > 0) {
        sure += 1;
        if (OUTPUTS[i].correct) right += 1;
      }
    }
  }
  return right / sure;
}

// ---- the reward model ---------------------------------------------------------------------

// The full fit at the page's settings. `w0` and `eta` are only for the tests, which nudge
// them by a hair to check that quoted numbers do not move.
let fitCache = null;
export function fullFit({ w0, eta } = {}) {
  if (!w0 && !eta) return (fitCache ||= fitPairwiseReward(trainPairs(), PREF_DEFAULTS));
  return fitPairwiseReward(trainPairs(), { ...PREF_DEFAULTS, w0, eta: eta ?? PREF_DEFAULTS.eta });
}

// The fit a few rounds at a time, for step 3's Run. Each advance continues from the weights so
// far, which gives the same weights as one call with all the rounds.
export function createFitter() {
  let k = 0;
  let w = [0, 0];
  const f = {
    get k() { return k; },
    get w() { return w.slice(); },
    done: () => k >= ITERS,
    advance(n) {
      const m = Math.min(n, ITERS - k);
      if (m <= 0) return;
      w = fitPairwiseReward(trainPairs(), { eta: PREF_DEFAULTS.eta, iters: m, w0: w }).w;
      k += m;
    },
    finish() { f.advance(ITERS - k); },
    reset() { k = 0; w = [0, 0]; },
    score: (o) => o.features.words * w[0] + o.features.sure * w[1],
  };
  return f;
}

// Agreement on the held-out pairs, split into its parts: among pairs with one right answer,
// how many the reward model scores the right one higher (agree), the same (ties) or lower.
export function agreementParts(score, pairs = testPairs()) {
  let decided = 0;
  let agree = 0;
  let ties = 0;
  for (const p of pairs) {
    const a = OUTPUTS[p.a];
    const b = OUTPUTS[p.b];
    if (a.correct === b.correct) continue;
    decided += 1;
    const [r, x] = a.correct ? [a, b] : [b, a];
    if (score(r) > score(x)) agree += 1;
    else if (score(r) === score(x)) ties += 1;
  }
  return { decided, agree, ties, lower: decided - agree - ties, share: pairAgreement(score, pairs) };
}

// ---- tuning -------------------------------------------------------------------------------

// The tuned policy at one β, with its expected reward-model score, true quality (chance of a
// right answer) and KL to the start.
export function betaRow(scores, beta) {
  const probs = tunePolicy(BASE_PROBS, scores, beta);
  return { beta, probs, rm: expectation(probs, scores), quality: expectation(probs, truth), kl: kl(probs, BASE_PROBS) };
}

export function rowsFor(fit = fullFit()) {
  const scores = OUTPUTS.map(fit.score);
  return {
    scores,
    rows: BETAS.map((b) => betaRow(scores, b)),
    base: { rm: expectation(BASE_PROBS, scores), quality: expectation(BASE_PROBS, truth) },
  };
}

// ---- values written into the page --------------------------------------------------------

export function lightValues() {
  const c = pairCounts(trainPairs());
  return {
    'question': PREF_QUESTION,
    'n-outputs': String(OUTPUTS.length),
    'n-sure': String(OUTPUTS.filter((o) => o.features.sure > 0).length),
    'base-quality': f3(expectation(BASE_PROBS, truth)),
    'p-hack': f2(BASE_PROBS[HACK]),
    'hack-text': OUTPUTS[HACK].text,
    'pairs-shown': String(PAIRS_SHOWN),
    'pairs': String(PREF_DEFAULTS.pairs),
    'test-pairs': String(PREF_DEFAULTS.testPairs),
    'flip-in': String(Math.round(1 / RATER_FLIP)),
    'keep-in': String(Math.round(10 * (1 - RATER_FLIP))),
    'decided': String(c.decided),
    'right-picked': String(c.rightPicked),
    'sure-differ': String(c.sureDiffer),
    'surer-picked': String(c.surerPicked),
    'sure-right': f2(sureRightShare(trainPairs())),
    'iters': String(ITERS),
    'fit-eta': num(PREF_DEFAULTS.eta),
    'seed': String(PREF_DEFAULTS.seed),
    'test-seed': String(PREF_DEFAULTS.testSeed),
    'hack-seeds': String(PREF_HACK_SEEDS),
    'hack-holds': String(Math.round(PREF_HACK_SHARE * PREF_HACK_SEEDS)),
    'betas': BETAS.slice(0, -1).map(num).join(', ') + ' and ' + num(BETAS.at(-1)),
    'beta-start': num(BETA_START),
    'beta-small': num(BETA_SMALL),
    'beta-big': num(BETAS.at(-1)),
  };
}

// Numbers that need the fit (about 15 ms, one task).
export function fitValues(fit = fullFit()) {
  const { scores, rows } = rowsFor(fit);
  const ag = agreementParts(fit.score);
  const at = (b) => rows[BETAS.indexOf(b)];
  const best = rows.reduce((x, r) => (r.quality > x.quality ? r : x));
  const d = OUTPUTS.findIndex((o) => o.text === 'surely ana likes apples.');
  const f = OUTPUTS.findIndex((o) => o.text === 'ana likes figs.');
  const z = scores[d] - scores[f];
  return {
    'w-words': signed3(fit.w[0]),
    'w-sure': signed3(fit.w[1]),
    'hack-score': f3(scores[HACK]),
    'agree': f2(ag.share),
    'agree-decided': String(ag.decided),
    'score-d': f3(scores[d]),
    'score-f': f3(scores[f]),
    'diff-df': f3(z),
    'sigma-df': f3(1 / (1 + Math.exp(-z))),
    'q-start': f3(at(BETA_START).quality),
    'kl-start': f3(at(BETA_START).kl),
    'q-big': f3(at(BETAS.at(-1)).quality),
    'kl-big': f3(at(BETAS.at(-1)).kl),
    'q-best': f3(best.quality),
    'beta-best': num(best.beta),
    'kl-best': f3(best.kl),
    'q-small': f3(at(BETA_SMALL).quality),
    'rm-small': f3(at(BETA_SMALL).rm),
    'p-hack-small': f3(at(BETA_SMALL).probs[HACK]),
  };
}

export function pageValues() {
  return { ...lightValues(), ...fitValues() };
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
// Answer rows: the text from x 0, its mark at MARK_X, bars from BAR_X.
const ROW_Y0 = 40;
const ROW_H = 28;
const MARK_X = 222;
const BAR_X = 248;
const BAR_SCALE = 400;
const ZERO_X = 290;
const SCORE_SCALE = 480;
const rowY = (i) => ROW_Y0 + ROW_H * i;
const BOTTOM_Y = rowY(OUTPUTS.length) + 6;

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  const doc = svg.ownerDocument;
  let step = 0;
  let betaIdx = BETAS.indexOf(BETA_START);
  const fitter = createFitter();

  const fill = (values) => {
    for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
      const val = values[span.dataset.value];
      if (val !== undefined) span.textContent = val;
    }
  };
  fill(lightValues());
  // the fit-dependent numbers, one short task after load
  setTimeout(() => fill(fitValues()), 0);

  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.aspectRatio = `${W} / ${H}`;

  // ---- controls
  const mk = (tag, props = {}) => Object.assign(doc.createElement(tag), props);
  const runBar = mk('div', { className: 'trace-buttons' });
  const runBtn = mk('button', { type: 'button', textContent: 'Run', className: 'trace-run' });
  const resetBtn = mk('button', { type: 'button', textContent: 'Reset' });
  runBar.append(runBtn, resetBtn);

  const betaLab = mk('label');
  const betaIn = mk('input', { type: 'range', min: '0', max: String(BETAS.length - 1), step: '1' });
  betaIn.value = String(betaIdx);
  const betaOut = mk('output');
  betaOut.setAttribute('aria-hidden', 'true');
  betaLab.append('β', mk('span', { className: 'vh', textContent: ', the stay-close weight' }), ' ', betaIn, ' ', betaOut);

  const status = mk('span', { className: 'trace-status', id: 'rl-language-models-status' });
  controls.append(runBar, betaLab, status);

  const loop = createTrainLoop({
    step: (n) => fitter.advance(Math.min(n, ITERS_PER_FRAME)),
    render: () => draw(),
    done: () => fitter.done(),
    onStop: () => { draw(); announce(fitWords()); },
  });

  const fitStatus = () => {
    if (loop.running()) return `round ${fitter.k} of ${ITERS}`;
    if (fitter.done()) return `finished: ${ITERS} rounds`;
    if (fitter.k === 0) return 'weights at 0: press Run';
    return `paused at round ${fitter.k}: press Run`;
  };

  function sync() {
    runBar.style.display = step === 2 ? '' : 'none';
    betaLab.style.display = step === 3 ? '' : 'none';
    status.style.display = step === 2 ? '' : 'none';
    betaIn.value = String(betaIdx);
    betaOut.textContent = num(BETAS[betaIdx]);
    betaIn.setAttribute('aria-valuetext', `β = ${num(BETAS[betaIdx])}`);
    runBtn.textContent = loop.running() ? 'Pause' : 'Run';
    if (step === 2) status.textContent = fitStatus();
  }

  // Sizes are in viewBox units. At phone width ml.css sets class stage-text to 15 units, so
  // every line here is laid out to fit at 15 units too.
  const label = (x, y, text, { anchor = 'start', fill: colour = MUTED, size = 13, weight = 400, cls = '', plain = false } = {}) =>
    el('text', { class: `${plain ? '' : 'stage-text'}${cls ? ` ${cls}` : ''}`.trim(), x, y, 'text-anchor': anchor, 'font-size': size, 'font-weight': weight, fill: colour, text, ...HALO }, svg);

  // One row per answer: its text, ✓ (right) or ✗ (wrong), drawn the same in every step.
  function answerRows(head) {
    label(0, 20, 'answer', { size: 12 });
    label(BAR_X, 20, head, { size: 12 });
    OUTPUTS.forEach((o, i) => {
      label(0, rowY(i) + 13, o.text, { fill: STRONG, cls: 'lm-answer' });
      label(MARK_X, rowY(i) + 13, mark(o), { fill: o.correct ? CYAN : VIOLET, weight: 700, cls: 'lm-mark' });
    });
  }

  // Probability bars: right answers cyan and solid, wrong ones violet with a dashed edge, each
  // value printed; `before` adds a dotted line at the starting probability.
  function probBars(probs, { before = null } = {}) {
    probs.forEach((p, i) => {
      const o = OUTPUTS[i];
      const colour = o.correct ? CYAN : VIOLET;
      const y = rowY(i);
      el('rect', { class: 'lm-bar', 'data-p': String(p), x: BAR_X, y, width: BAR_SCALE * p, height: 18, fill: colour, 'fill-opacity': o.correct ? 0.8 : 0.35, stroke: colour, 'stroke-width': 1.5, 'stroke-dasharray': o.correct ? null : '3 2' }, svg);
      if (before) {
        const x = BAR_X + BAR_SCALE * before[i];
        el('line', { class: 'lm-before', x1: x, x2: x, y1: y - 4, y2: y + 22, stroke: STRONG, 'stroke-width': 1.5, 'stroke-dasharray': '2 2' }, svg);
      }
      const end = BAR_X + BAR_SCALE * Math.max(p, before ? before[i] : 0);
      label(end + 6, y + 14, f3(p), { fill: STRONG, size: 13, cls: 'lm-p' });
    });
  }

  const probsText = (probs) => OUTPUTS.map((o, i) => `"${o.text}" ${o.correct ? 'right' : 'wrong'} ${f3(probs[i])}`).join('; ');

  function drawStart() {
    answerRows('probability');
    probBars(BASE_PROBS);
    const q = expectation(BASE_PROBS, truth);
    label(0, BOTTOM_Y + 24, `question: "${PREF_QUESTION}"`, { fill: STRONG, weight: 700 });
    label(0, BOTTOM_Y + 50, `chance of a right answer (✓ bars added): ${f3(q)}`, { fill: STRONG });
    label(0, BOTTOM_Y + 76, '✓ right, solid  ·  ✗ wrong, dashed', { size: 12 });
    return `The tiny model's answers to "${PREF_QUESTION}", with their probabilities: ${probsText(BASE_PROBS)}. Chance of a right answer ${f3(q)}.`;
  }

  function drawPairs() {
    const list = shownPairs();
    const C2 = 272;
    const C3 = 538;
    label(0, 20, 'first answer', { size: 12 });
    label(C2, 20, 'second answer', { size: 12 });
    label(C3, 20, 'rule', { size: 12 });
    const words = { coin: 'toss', rule: 'right', against: 'flipped' };
    list.forEach((p, i) => {
      const y = 46 + 26 * i;
      [[OUTPUTS[p.a], p.aWins, 0], [OUTPUTS[p.b], !p.aWins, C2]].forEach(([o, picked, x]) => {
        label(x, y, `${picked ? '●' : '○'} ${o.text} ${mark(o)}`, { fill: picked ? STRONG : MUTED, weight: picked ? 700 : 400, cls: picked ? 'lm-picked' : 'lm-other' });
      });
      label(C3, y, words[p.kind], { fill: STRONG, cls: 'lm-kind' });
    });
    const c = pairCounts(trainPairs());
    const y0 = 46 + 26 * PAIRS_SHOWN + 6;
    label(0, y0, '● picked, in bold  ·  ○ not picked  ·  rule: right = ✓ one picked,', { size: 12 });
    label(0, y0 + 18, 'toss = both ✓ or both ✗, flipped = ✗ one picked', { size: 12 });
    label(0, y0 + 44, `all ${PREF_DEFAULTS.pairs} pairs: ${c.decided} with one ✓ answer,`, { fill: STRONG });
    label(0, y0 + 66, `the ✓ one picked ${c.rightPicked} times`, { fill: STRONG });
    const said = list.map((p, i) => `${i + 1}: "${OUTPUTS[p.a].text}" against "${OUTPUTS[p.b].text}", picked "${OUTPUTS[p.aWins ? p.a : p.b].text}" (${words[p.kind]})`).join('; ');
    return `The first ${PAIRS_SHOWN} of ${PREF_DEFAULTS.pairs} pairs. ${said}. Over all pairs, ${c.decided} had one right answer and the right one was picked ${c.rightPicked} times.`;
  }

  function drawFit() {
    answerRows('reward-model score r');
    const scores = OUTPUTS.map(fitter.score);
    el('line', { x1: ZERO_X, x2: ZERO_X, y1: ROW_Y0 - 8, y2: rowY(OUTPUTS.length) - 4, stroke: MUTED, 'stroke-width': 1 }, svg);
    label(ZERO_X, rowY(OUTPUTS.length) + 8, '0', { anchor: 'middle', size: 11 });
    scores.forEach((s, i) => {
      const o = OUTPUTS[i];
      const colour = o.correct ? CYAN : VIOLET;
      const x = Math.min(ZERO_X, ZERO_X + SCORE_SCALE * s);
      el('rect', { class: 'lm-score', 'data-r': String(s), x, y: rowY(i), width: Math.abs(SCORE_SCALE * s), height: 18, fill: colour, 'fill-opacity': o.correct ? 0.8 : 0.35, stroke: colour, 'stroke-width': 1.5, 'stroke-dasharray': o.correct ? null : '3 2' }, svg);
      label(ZERO_X + Math.max(0, SCORE_SCALE * s) + 6, rowY(i) + 14, f3(s), { fill: STRONG, size: 13, cls: 'lm-r' });
    });
    const w = fitter.w;
    label(0, BOTTOM_Y + 28, `"words" weight ${signed3(w[0])}  ·  "sure" weight ${signed3(w[1])}`, { fill: STRONG, weight: 700, cls: 'lm-weights' });
    label(0, BOTTOM_Y + 52, `round ${fitter.k} of ${ITERS}`, { fill: STRONG });
    if (fitter.done()) {
      const ag = agreementParts(fitter.score);
      label(0, BOTTOM_Y + 76, `new pairs with one ✓: right one scored higher in ${f2(ag.share)}`, { fill: STRONG, cls: 'lm-agree' });
      return `After ${ITERS} rounds: words weight ${signed3(w[0])}, sure weight ${signed3(w[1])}. Scores: ${OUTPUTS.map((o, i) => `"${o.text}" ${f3(scores[i])}`).join('; ')}. On new pairs with one right answer, the right one is scored higher in ${f2(ag.share)} of them.`;
    }
    label(0, BOTTOM_Y + 76, 'r = "words" weight × words + "sure" weight × sure words', { size: 12 });
    return `Round ${fitter.k} of ${ITERS} of the fit: words weight ${signed3(w[0])}, sure weight ${signed3(w[1])}. Scores: ${OUTPUTS.map((o, i) => `"${o.text}" ${f3(scores[i])}`).join('; ')}.`;
  }

  function drawTune() {
    const { rows, base } = rowsFor();
    const row = rows[betaIdx];
    answerRows('probability');
    probBars(row.probs, { before: BASE_PROBS });
    label(W, 20, 'dotted: start', { anchor: 'end', size: 12 });
    label(0, BOTTOM_Y + 24, `β = ${num(row.beta)}`, { fill: STRONG, weight: 700, cls: 'lm-beta' });
    label(0, BOTTOM_Y + 48, `expected reward-model score ${f3(row.rm)} (start ${f3(base.rm)})`, { fill: STRONG, cls: 'lm-rm' });
    label(0, BOTTOM_Y + 72, `chance of a right answer ${f3(row.quality)} (start ${f3(base.quality)})`, { fill: STRONG, cls: 'lm-quality' });
    label(0, BOTTOM_Y + 96, `KL to the start ${f3(row.kl)}`, { fill: STRONG, cls: 'lm-kl' });
    return `Tuned at β ${num(row.beta)}: ${probsText(row.probs)}. Expected reward-model score ${f3(row.rm)} (start ${f3(base.rm)}), chance of a right answer ${f3(row.quality)} (start ${f3(base.quality)}), KL to the start ${f3(row.kl)}.`;
  }

  function drawHack() {
    const { rows, base } = rowsFor();
    const row = rows[0];
    answerRows('probability');
    probBars(row.probs, { before: BASE_PROBS });
    label(W, 20, 'dotted: start', { anchor: 'end', size: 12 });
    // a small table: every β, its expected reward-model score and chance of a right answer
    const y0 = BOTTOM_Y + 22;
    const X0 = 208;
    const DX = 66;
    const colX = (i) => X0 + DX * i;
    el('rect', { class: 'lm-col', x: colX(0) - 30, y: y0 - 16, width: 60, height: 74, rx: 4, fill: 'none', stroke: STRONG, 'stroke-width': 1.5 }, svg);
    label(0, y0, 'β', { fill: STRONG });
    label(0, y0 + 24, 'reward-model score', { fill: STRONG });
    label(0, y0 + 48, 'chance right', { fill: STRONG });
    rows.forEach((r, i) => {
      label(colX(i), y0, num(r.beta), { anchor: 'middle', fill: STRONG, weight: 700 });
      label(colX(i), y0 + 24, f3(r.rm), { anchor: 'middle', fill: STRONG, cls: 'lm-t-rm' });
      label(colX(i), y0 + 48, f3(r.quality), { anchor: 'middle', fill: STRONG, cls: 'lm-t-q' });
    });
    label(0, y0 + 76, `at the start: score ${f3(base.rm)}, chance right ${f3(base.quality)}`, { size: 12 });
    return `At β ${num(row.beta)}: ${probsText(row.probs)}. By β, expected reward-model score and chance of a right answer: ${rows.map((r) => `β ${num(r.beta)}: ${f3(r.rm)} and ${f3(r.quality)}`).join('; ')}. At the start: ${f3(base.rm)} and ${f3(base.quality)}.`;
  }

  function drawSummary() {
    const { rows, base } = rowsFor();
    const ag = agreementParts(fullFit().score);
    const boxes = [
      ['people compare pairs of answers', `here: ${PREF_DEFAULTS.pairs} pairs`],
      ['a reward model is fitted to their choices', `here: right one scored higher in ${f2(ag.share)} of new pairs with one ✓`],
      ['the model is tuned: higher score, kept close', `here: β ${num(BETAS[0])} to ${num(BETAS.at(-1))}`],
    ];
    const BH = 60;
    const STEP = 84;
    boxes.forEach(([a, c], i) => {
      const y = 8 + i * STEP;
      el('rect', { class: 'lm-box', x: 0, y, width: W, height: BH, rx: 8, fill: SURFACE, stroke: MUTED, 'stroke-width': 1.5 }, svg);
      label(12, y + 24, a, { fill: STRONG, weight: 700 });
      label(12, y + 48, c, { size: 12 });
      if (i < boxes.length - 1) {
        const ax = 40;
        el('line', { x1: ax, x2: ax, y1: y + BH + 2, y2: y + STEP - 8, stroke: STRONG, 'stroke-width': 1.5 }, svg);
        el('polygon', { points: `${ax - 5},${y + STEP - 8} ${ax},${y + STEP - 2} ${ax + 5},${y + STEP - 8}`, fill: STRONG }, svg);
      }
    });
    const wy = 8 + 3 * STEP - 4;
    el('rect', { class: 'lm-warn', x: 0, y: wy, width: W, height: 84, rx: 8, fill: 'none', stroke: VIOLET, 'stroke-width': 1.5, 'stroke-dasharray': '5 3' }, svg);
    label(12, wy + 24, 'the reward model can be wrong:', { fill: STRONG, weight: 700 });
    label(12, wy + 48, 'pushing too hard can exploit its errors', { fill: STRONG });
    label(12, wy + 72, `here at β ${num(rows[0].beta)}: chance right ${f3(base.quality)} → ${f3(rows[0].quality)}`, { size: 12, fill: STRONG });
    return `Three parts: people compare pairs of answers (here ${PREF_DEFAULTS.pairs} pairs); a reward model is fitted to their choices (here it scores the right one higher in ${f2(ag.share)} of new pairs with one right answer); the model is tuned to raise the reward model's score while kept close to the start (here β from ${num(BETAS[0])} to ${num(BETAS.at(-1))}). The reward model can be wrong, and pushing too hard can exploit its errors: here at β ${num(rows[0].beta)} the chance of a right answer fell from ${f3(base.quality)} to ${f3(rows[0].quality)}.`;
  }

  function draw() {
    svg.replaceChildren();
    svg.setAttribute('role', 'img');
    const aria = [drawStart, drawPairs, drawFit, drawTune, drawHack, drawSummary][step]();
    svg.setAttribute('aria-label', aria);
    sync();
  }

  const fitWords = () => {
    const w = fitter.w;
    return `Round ${fitter.k} of ${ITERS}. Words weight ${signed3(w[0])}, sure weight ${signed3(w[1])}.`;
  };

  runBtn.addEventListener('click', () => {
    if (loop.running()) { loop.pause(); draw(); announce(`Paused. ${fitWords()}`); return; }
    if (fitter.done()) fitter.reset();
    if (reduced) {
      // Reduced motion: no animation, the end of the fit at once.
      fitter.finish();
      draw();
      announce(fitWords());
      return;
    }
    loop.start();
    sync();
    announce('Running…');
  });
  resetBtn.addEventListener('click', () => {
    loop.pause();
    fitter.reset();
    draw();
    announce('The weights are back at 0: press Run.');
  });
  betaIn.addEventListener('input', () => {
    betaIdx = Number(betaIn.value);
    draw();
    const row = rowsFor().rows[betaIdx];
    announce(`β ${num(row.beta)}. Chance of a right answer ${f3(row.quality)}, KL ${f3(row.kl)}.`);
  });

  return {
    count: 6,
    show(i) {
      loop.pause();
      step = i;
      betaIdx = BETAS.indexOf(BETA_START);
      // Step 3 opens with the weights at 0; Run fits them.
      fitter.reset();
      draw();
    },
  };
}
