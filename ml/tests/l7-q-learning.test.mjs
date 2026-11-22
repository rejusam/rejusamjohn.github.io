import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  GRID, ACTIONS, makeGrid, step, valueIteration, greedyPolicy, qLearning, qGreedy, Q_DEFAULTS, Q_MATCH_SHARE,
} from '../assets/rl.js';
import * as S from '../q-learning/stage.js';

const html = readFileSync(new URL('../q-learning/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../q-learning/stage.js', import.meta.url), 'utf8');
const world = makeGrid(GRID);
const close = (a, b, msg, tol = 1e-9) => assert.ok(Math.abs(a - b) < tol, `${msg}: ${a} vs ${b}`);
const open = world.states.filter((s) => !world.isTerminal(s));
const stepText = (n) => {
  const a = html.indexOf(`id="step-${n}"`);
  const b = n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  const part = html.slice(a, b);
  const end = part.indexOf('<details');
  return end < 0 ? part : part.slice(0, end);
};
const words = (h) => h.replace(/<span class="katex">[\s\S]*?<\/annotation><\/semantics><\/math><\/span><span class="katex-html"[\s\S]*?<\/span><\/span><\/span>/g, ' x ')
  .replace(/<[^>]+>/g, ' ').split(/\s+/).filter(Boolean).length;
const viPolicy = greedyPolicy(world, valueIteration(world, Q_DEFAULTS.gamma).V, Q_DEFAULTS.gamma);
const full = qLearning(world, Q_DEFAULTS);

test('main story: Q-learning at the page settings reaches value iteration\'s arrows', () => {
  assert.deepEqual(Q_DEFAULTS, { gamma: 0.9, eta: 0.5, eps: 0.8, episodes: 2000, seed: 1 });
  // the best number on the start square is the start's value from value iteration
  close(Math.max(...full.Q[world.start]), 4.2612659, 'max Q(start)', 1e-7); // the one literal
  close(Math.max(...full.Q[world.start]), valueIteration(world, 0.9).V[world.start], 'equals V(start)', 1e-6);
  // the page's sliced trainer gives exactly rl.js's table and returns
  const t = S.createTrainer(Q_DEFAULTS);
  while (!t.done()) t.run(7);
  assert.deepEqual(t.Q, full.Q);
  assert.deepEqual(t.returns, full.returns);
  assert.equal(t.episode, 2000);
  assert.deepEqual(S.trainedDefault().Q, full.Q);
  // every arrow on the 19 squares agrees with value iteration
  const g = qGreedy(full.Q);
  for (const s of open) assert.equal(g[s], viPolicy[s], s);
  assert.equal(S.agreement(full.Q).length, 19);
  assert.equal(S.OPEN.length, 19);
  // exits keep their numbers at 0
  for (const s of world.states.filter((x) => world.isTerminal(x))) assert.deepEqual(full.Q[s], [0, 0, 0, 0]);
  const p = S.arrowPath(full.Q);
  assert.equal(p.end, 'far');
  assert.deepEqual(p.actions, ['up', 'up', 'up', 'up', 'right', 'right', 'right', 'right']);
  close(p.ret, 9.3, 'return following the arrows');
});

test('step 1: the first episode as listed', () => {
  assert.deepEqual(S.FIRST, full.log.slice(0, S.FIRST.length));
  assert.equal(S.FIRST.length, 7);
  assert.ok(S.FIRST.slice(0, -1).every((e) => !world.isTerminal(e.s2)));
  assert.equal(S.FIRST.at(-1).s2, '3,2'); // the hazard
  assert.equal(S.FIRST.at(-1).r, -10);
  assert.equal(S.FIRST.filter((e) => e.s2 === e.s).length, 2);
  close(S.FIRST.reduce((a, e) => a + e.r, 0), full.returns[0], 'first return');
  const v = S.pageValues();
  assert.equal(v['first-return'], '−10.6');
  assert.equal(v['first-bumps'], '2');
  // ε 0.8: "most moves are picked at random" during training (share of random picks, all episodes)
  assert.ok(Q_DEFAULTS.eps > 0.5);
  // every listed line fits the 18-character panel
  for (const l of S.firstLines()) assert.ok(l.length <= 18, l);
});

test('step-3 numbers equal the log entry', () => {
  const i = S.STEP3_INDEX;
  assert.equal(i, 70);
  const e = full.log[i];
  const p = S.updateParts(i);
  for (const k of ['s', 'a', 'r', 's2', 'before', 'target', 'after']) assert.equal(p[k], e[k], k);
  // the max on the landing square, from the table just before the update
  let Q = Object.fromEntries(world.states.map((s) => [s, [0, 0, 0, 0]]));
  for (const x of full.log.slice(0, i)) Q[x.s][ACTIONS.indexOf(x.a)] = x.after;
  assert.equal(p.maxNext, Math.max(...Q[e.s2]));
  assert.equal(e.target, e.r + 0.9 * p.maxNext);
  assert.equal(e.after, e.before + 0.5 * (e.target - e.before));
  // it is the first update whose landing square held a number above 0
  Q = Object.fromEntries(world.states.map((s) => [s, [0, 0, 0, 0]]));
  for (let j = 0; j < i; j++) {
    const x = full.log[j];
    assert.ok(world.isTerminal(x.s2) || Math.max(...Q[x.s2]) <= 0, `update ${j + 1}`);
    Q[x.s][ACTIONS.indexOf(x.a)] = x.after;
  }
  // the numbers as printed, and they add up at one decimal
  const v = S.pageValues();
  assert.equal(v['u-n'], '71');
  assert.equal(v['u-episode'], '4');
  assert.equal(v['u-from'], 'row 2, column 4');
  assert.equal(S.place(p.s2), 'row 1, column 4');
  assert.equal(v['u-move'], 'up');
  assert.deepEqual([v['u-r'], v['u-max'], v['u-target'], v['u-before'], v['u-after']], ['−0.1', '5.0', '4.4', '0.0', '2.2']);
  close(-0.1 + 0.9 * 5.0, e.target, 'target adds up');
  close(0 + 0.5 * (4.4 - 0), e.after, 'after adds up');
  assert.deepEqual(S.updateLines(p), ['target = −0.1 + 0.9 × 5.0 = 4.4', 'new Q = 0.0 + 0.5 × (4.4 − 0.0) = 2.2']);
  // the landing square is next to the +10 goal; its 5.0 came from one earlier move into the goal
  assert.equal(step(world, e.s2, 'right').s2, '0,4');
  assert.equal(v['u-source'], '0.0 + 0.5 × (10.0 − 0.0) = 5.0');
  assert.equal(full.log.slice(0, i).filter((x) => x.s === e.s2 && x.a === 'right').length, 1);
  // episode 4: three episodes ended before it
  assert.equal(full.log.slice(0, i).filter((x) => world.isTerminal(x.s2)).length, 3);
  // later updates change the same number: 8.9 after training (misconception)
  assert.equal(v['u-final'], '8.9');
  close(full.Q[e.s][ACTIONS.indexOf(e.a)], -0.1 + 0.9 * 10, 'final number', 1e-6);
  // a move into an exit has the reward alone as target
  const exit = S.updateParts(S.LOG3.findIndex((x) => world.isTerminal(x.s2)));
  assert.equal(exit.target, exit.r);
  assert.match(S.updateLines(exit)[0], /target = r = /);
});

test('training story: the arrows\' return and the training return', () => {
  const t = S.trainedDefault();
  const runs = [];
  t.arrowReturns.forEach((v, i) => {
    const r = Math.round(v * 10) / 10;
    if (!runs.length || runs.at(-1).v !== r) runs.push({ v: r, from: i + 1 });
  });
  assert.deepEqual(runs, [{ v: -5, from: 1 }, { v: 2.9, from: 5 }, { v: 9.3, from: 275 }]);
  // −5.0 is 50 moves at −0.1 with no exit; 2.9 the +3 in 2 moves; 9.3 the +10 in 8
  close(50 * -0.1, -5, 'cap return');
  const v = S.pageValues();
  assert.equal(v['ret-none'], '−5.0');
  assert.equal(v['ret-near'], '2.9');
  assert.equal(v['ret-far'], '9.3');
  assert.equal(v['near-from'], '5');
  assert.equal(v['far-from'], '275');
  // no arrow changes after episode 602
  assert.equal(S.arrowsSettleAt(), 602);
  assert.equal(v['settle-at'], '602');
  // the averaged training return never rises above 2.2
  const sm = S.smoothed(t.returns);
  assert.equal(sm.length, 2000);
  close(sm[0], t.returns[0], 'first average');
  close(sm[1999], t.returns.slice(1900).reduce((a, b) => a + b, 0) / 100, 'last average', 1e-9);
  assert.ok(Math.max(...sm) <= 2.2);
  assert.equal(v['smooth-max'], '2.2');
  assert.equal(v['eps-tenths'], '8');
});

test('agreement with value iteration as quoted', () => {
  const v = S.pageValues();
  // value iteration's best moves: on 5 squares, up and right tie (the start is one)
  assert.deepEqual(S.VI_TIES, ['1,3', '2,0', '2,3', '3,0', '4,0']);
  for (const s of S.VI_TIES) assert.deepEqual(S.VI_BEST[s], ['up', 'right']);
  for (const s of open) assert.ok(S.VI_BEST[s].includes(viPolicy[s]), s);
  assert.equal(v['vi-ties'], '5');
  // agreement counts a square when its arrow is one of the best moves
  const tiedRight = Object.fromEntries(world.states.map((s) => [s, [0, 0, 0, 0]]));
  tiedRight[world.start] = [0, 1, 0, 0];
  assert.ok(S.agreement(tiedRight).includes(world.start));
  assert.equal(v['agree-default'], '19');
  // 18 of 20 seeds have every arrow on a best move (the same share as rl.js's strict count)
  assert.equal(S.MATCH_SEEDS, 20);
  assert.equal(S.matchCount(), S.MATCH_COUNT);
  assert.equal(S.MATCH_COUNT, 18);
  assert.equal(S.MATCH_COUNT / S.MATCH_SEEDS, Q_MATCH_SHARE);
  assert.equal(v['match-count'], '18');
  // ε 0.1 and ε 0 at the other settings: the arrows from the start take the +3 in 2 moves,
  // the +10 is reached only twice in training, and its value never reaches the start
  for (const eps of [0.1, 0]) {
    const r = S.lowRun(eps);
    assert.equal(r.path.end, 'near', `ε ${eps}`);
    assert.equal(r.path.actions.length, 2);
    assert.equal(r.agree, 9, `ε ${eps}`);
    assert.equal(r.far, 2, `ε ${eps}`);
    const t = S.createTrainer({ ...Q_DEFAULTS, eps });
    t.finish();
    assert.ok(Math.max(...t.Q[world.start]) < 2.9 + 1e-9, `max Q(start) at ε ${eps}`);
    // the start's arrow (right) is one of the tied best moves, so it counts
    assert.equal(qGreedy(t.Q)[world.start], 'right');
    assert.ok(S.agreement(t.Q).includes(world.start));
  }
  assert.equal(v['low-agree'], '9');
  assert.equal(v['low-far'], '2');
  // the quiz quotes one count for both runs ("only 2 times in each run", "9 of 19 … in each")
  assert.equal(S.lowRun(0).far, S.lowRun(S.EPS_LOW).far);
  assert.equal(S.lowRun(0).agree, S.lowRun(S.EPS_LOW).agree);
  assert.ok(S.trainedDefault().ends.filter((e) => e === 'far').length > 100);
  // every slider setting trains to finite numbers
  for (let e = 0; e <= 10; e++) {
    for (let h = 1; h <= 10; h++) {
      const t = S.createTrainer({ ...Q_DEFAULTS, eps: e / 10, eta: h / 10 });
      t.finish();
      assert.ok(Object.values(t.Q).flat().every(Number.isFinite), `ε ${e / 10}, η ${h / 10}`);
    }
  }
});

// ---- the stage in a small stand-in for the browser document -------------------------------

function fakeDocument(spans) {
  const make = (tag) => ({
    tagName: tag, children: [], attrs: {}, style: {}, dataset: {}, listeners: {}, textContent: '', className: '',
    get firstChild() { return this.children[0] || null; },
    appendChild(c) { this.children.push(c); c.parent = this; return c; },
    append(...cs) { for (const c of cs) if (typeof c === 'object') this.appendChild(c); },
    removeChild(c) { this.children = this.children.filter((x) => x !== c); },
    replaceChildren() { this.children = []; },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k]; },
    removeAttribute(k) { delete this.attrs[k]; },
    addEventListener(t, f) { (this.listeners[t] ||= []).push(f); },
    fire(t) { for (const f of this.listeners[t] || []) f({ key: 'Enter', preventDefault() {} }); },
  });
  return {
    createElement: make,
    createElementNS: (_, tag) => make(tag),
    querySelectorAll: () => spans,
    addEventListener() {},
  };
}
const all = (n, out = []) => { out.push(n); for (const c of n.children) all(c, out); return out; };
const ofClass = (root, cls) => all(root).filter((n) => (n.attrs.class || '').split(' ').includes(cls));
let frames = [];
globalThis.requestAnimationFrame = (f) => { frames.push(f); return frames.length; };
globalThis.cancelAnimationFrame = () => { frames = []; };
const tick = (n) => { for (let i = 0; i < n; i++) { const f = frames.shift(); if (f) f(); } };

function stageFor(reduced = true) {
  const doc = fakeDocument([]);
  globalThis.document = doc;
  frames = [];
  const svg = doc.createElementNS('', 'svg');
  svg.ownerDocument = doc;
  const controls = doc.createElement('div');
  const announced = [];
  const stage = S.createStage(svg, { controls, reduced, announce: (t) => announced.push(t) });
  const buttons = all(controls).filter((n) => n.tagName === 'button');
  const byText = (t) => buttons.find((b) => b.textContent === t);
  const sliders = all(controls).filter((n) => n.tagName === 'input');
  return { stage, svg, controls, announced, byText, sliders, buttons };
}
const fmtQ = (v) => { const t = (Math.round(v * 10) / 10).toFixed(1); return t.startsWith('-') ? '−' + t.slice(1) : t; };
const shownQ = (svg) => ofClass(svg, 'gw-q').map((n) => n.textContent);
const expectQ = (Q) => {
  const out = [];
  for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
    const s = `${r},${c}`;
    if (world.walls.has(s) || world.isTerminal(s)) continue;
    out.push(...Q[s].map(fmtQ));
  }
  return out;
};
// Steps 5 and 6 wait for the trained table, which the stage trains in slices after load.
const untilTrained = async (svg) => {
  for (let i = 0; i < 1000 && /^Working out/.test(svg.attrs['aria-label'] || ''); i++) await new Promise((r) => setTimeout(r, 2));
  assert.doesNotMatch(svg.attrs['aria-label'], /^Working out/);
};
const shownArrows = (svg) => Object.fromEntries(ofClass(svg, 'q-arrow').map((n) => [n.attrs['data-state'], n.attrs['data-action']]));

test('step 2 draws 19 squares × 4 numbers, all 0, with up arrows', () => {
  const { stage, svg } = stageFor();
  assert.equal(stage.count, 6);
  stage.show(1);
  const q = shownQ(svg);
  assert.equal(q.length, 76);
  assert.ok(q.every((t) => t === '0.0'));
  const arrows = shownArrows(svg);
  assert.equal(Object.keys(arrows).length, 19);
  assert.ok(Object.values(arrows).every((a) => a === 'up'));
});

test('trained arrows equal qGreedy at Q_DEFAULTS', () => {
  const { stage, svg, byText } = stageFor(true);
  stage.show(3);
  assert.ok(shownQ(svg).every((t) => t === '0.0'));
  // reduced motion: Run jumps to the trained table
  byText('Run').fire('click');
  assert.deepEqual(shownQ(svg), expectQ(full.Q));
  const g = qGreedy(full.Q);
  const arrows = shownArrows(svg);
  for (const s of open) assert.equal(arrows[s], g[s], s);
  assert.equal(ofClass(svg, 'q-arrow-return').length, 1);
  assert.equal(ofClass(svg, 'q-train').length, 1);
  // a new show starts step 4 from zeros again
  stage.show(3);
  assert.ok(shownQ(svg).every((t) => t === '0.0'));
});

test('run in slices: training animates a few episodes per frame and matches the full run', () => {
  const { stage, svg, byText } = stageFor(false);
  stage.show(3);
  byText('Run').fire('click');
  assert.equal(byText('Pause').textContent, 'Pause');
  tick(3);
  const partial = shownQ(svg);
  assert.notDeepEqual(partial, expectQ(full.Q));
  for (let i = 0; i < 2000 && frames.length; i++) tick(1);
  assert.deepEqual(shownQ(svg), expectQ(full.Q));
  assert.equal(byText('Run').textContent, 'Run');
  // show() stops a running loop
  byText('Run').fire('click'); // finished: starts again from zeros
  tick(2);
  stage.show(1);
  const before = shownQ(svg);
  tick(5);
  assert.deepEqual(shownQ(svg), before);
});

test('direct load of step 5 shows the trained table', async () => {
  const { stage, svg, controls } = stageFor(false);
  let t0 = performance.now();
  stage.show(4);
  let ms = performance.now() - t0;
  assert.ok(ms < 50, `${ms} ms`);
  // straight after load the table is still being trained, and the stage says so
  assert.match(svg.attrs['aria-label'], /^Working out the table trained at the page's settings \(2000 episodes\)\.$/);
  assert.equal(shownQ(svg).length, 0);
  const statusOf = () => all(controls).find((n) => (n.id || n.attrs.id) === 'q-learning-status').textContent;
  assert.equal(statusOf(), 'working out the trained table…');
  await untilTrained(svg);
  assert.doesNotMatch(statusOf(), /working out/);
  assert.match(statusOf(), /^paused at episode \d+: press Run$|^finished: \d+ episodes$/);
  assert.deepEqual(shownQ(svg), expectQ(full.Q));
  assert.deepEqual(shownArrows(svg), Object.fromEntries(open.map((s) => [s, qGreedy(full.Q)[s]])));
  // no square differs: no dashed outline
  assert.equal(ofClass(svg, 'gw-hi').length, 0);
  // once trained, steps 5 and 6 arrive trained at once
  t0 = performance.now();
  stage.show(4);
  ms = performance.now() - t0;
  assert.ok(ms < 50, `${ms} ms`);
  assert.deepEqual(shownQ(svg), expectQ(full.Q));
  stage.show(5);
  assert.deepEqual(shownQ(svg), expectQ(full.Q));
  // a slider moved while step 5 waits starts a fresh table, which the finished training
  // does not overwrite
  const { stage: st2, svg: svg2, sliders } = stageFor(false);
  st2.show(4);
  sliders[0].value = '0.1';
  sliders[0].fire('input');
  assert.ok(shownQ(svg2).length > 0 && shownQ(svg2).every((x) => x === '0.0'));
  await new Promise((r) => setTimeout(r, 300));
  assert.ok(shownQ(svg2).every((x) => x === '0.0'));
});

test('changing a slider resets the run', async () => {
  const { stage, svg, byText, sliders } = stageFor(false);
  const [epsIn, etaIn] = sliders;
  stage.show(4);
  await untilTrained(svg);
  assert.equal(epsIn.value, '0.8');
  assert.equal(etaIn.value, '0.5');
  for (const [input, value] of [[epsIn, '0.1'], [etaIn, '0.3']]) {
    byText('Run').fire('click'); // finished table: starts a fresh run
    tick(4);
    assert.ok(frames.length > 0);
    input.value = value;
    input.fire('input');
    assert.equal(frames.length, 0, 'loop stopped');
    assert.ok(shownQ(svg).every((t) => t === '0.0'));
    assert.equal(byText('Run').textContent, 'Run');
    tick(5);
    assert.ok(shownQ(svg).every((t) => t === '0.0'));
  }
  // with ε 0.1 and η 0.3, Run trains at those settings
  const { stage: st2, svg: svg2, byText: b2, sliders: s2 } = stageFor(true);
  st2.show(4);
  await untilTrained(svg2);
  s2[0].value = '0.1';
  s2[0].fire('input');
  b2('Run').fire('click');
  const low = S.createTrainer({ ...Q_DEFAULTS, eps: 0.1 });
  low.finish();
  assert.deepEqual(shownQ(svg2), expectQ(low.Q));
  assert.equal(ofClass(svg2, 'gw-hi').length, 19 - 9);
  // Reset sets the table back to 0
  b2('Reset').fire('click');
  assert.ok(shownQ(svg2).every((t) => t === '0.0'));
  // a new show puts the sliders back
  st2.show(4);
  assert.equal(s2[0].value, '0.8');
  assert.deepEqual(shownQ(svg2), expectQ(full.Q));
});

test('step 3 controls: next update and back', () => {
  const { stage, svg, byText } = stageFor();
  stage.show(2);
  assert.deepEqual(shownQ(svg), expectQ(S.tableAfter(71)));
  assert.equal(ofClass(svg, 'gw-hi').length, 1);
  byText('Next update').fire('click');
  assert.deepEqual(shownQ(svg), expectQ(S.tableAfter(72)));
  byText('Back to update 71').fire('click');
  assert.deepEqual(shownQ(svg), expectQ(S.tableAfter(71)));
  // the last update of the first episodes greys Next out, with a reason
  for (let i = 0; i < S.LOG3.length; i++) byText('Next update').fire('click');
  assert.equal(byText('Next update').disabled, true);
  assert.ok(byText('Next update').attrs['aria-describedby']);
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.equal(v['q-count'], '76');
  assert.equal(v['open-squares'], '19');
  assert.equal(v['episodes'], '2000');
  assert.equal(v['max-steps'], '50');
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 40);
  for (const [, key, text] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(text, v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  // the light values, the trained ones and the low-ε ones are all of them, with no overlap
  const parts = [S.lightValues(), S.trainedValues(), S.lowValues()].flatMap((o) => Object.keys(o));
  assert.deepEqual(parts.sort(), Object.keys(v).sort());
});

test('nothing slow at load: the story runs are trained in slices after load', () => {
  const ctor = src.slice(src.indexOf('export function createStage'));
  // no full training run at load or on show: the stage never calls the one-go helpers
  assert.doesNotMatch(ctor, /trainedDefault\(|pageValues\(|arrowsSettleAt\(|lowRun\(|matchCount\(/);
  assert.match(ctor, /fill\(lightValues\(\)\)/);
  assert.match(ctor, /inSlices\(/);
  assert.match(ctor, /run\(SLICE_EPISODES\)/);
  // a slice is a few episodes: training in slices gives the same table, returns and settle point
  assert.ok(S.SLICE_EPISODES <= 20);
  const t = S.createTrainer(Q_DEFAULTS);
  while (!t.done()) t.run(S.SLICE_EPISODES);
  const one = S.trainedDefault();
  assert.deepEqual(t.Q, one.Q);
  assert.deepEqual(t.arrowReturns, one.arrowReturns);
  assert.equal(t.settleAt, 602);
  assert.deepEqual(S.trainedValues(t), S.trainedValues());
  const lo = S.createTrainer({ ...Q_DEFAULTS, eps: S.EPS_LOW });
  while (!lo.done()) lo.run(S.SLICE_EPISODES);
  assert.deepEqual(S.lowValues(S.lowSummary(lo)), S.lowValues());
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 6);
  assert.match(html, /<title>Q-learning · ML Explorer<\/title>/);
  assert.match(html, /<h1>Q-learning<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="q-learning">/);
  assert.match(html, /Level 7 · Reinforcement learning/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/q-learning\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/q-learning\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/policy-gradient\/">Next lesson: Learning a policy directly →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /What does the target in the update use that the agent has only guessed\?/);
  assert.match(html, /Why keep ε above 0 while training\?/);
  // further reading, checked against the DOI record and the authors' book contents
  assert.match(html, /Watkins &amp; Dayan, "Q-learning", <cite>Machine Learning<\/cite> 8 \(3–4\), 279–292 \(1992\)\./);
  assert.match(html, /Chapter 6, "Temporal-Difference Learning", whose section 6\.5 is Q-learning\./);
  // maths rendered: the update and the ε-greedy choice; α named for the step size
  assert.match(html, /data-tex="Q\(s,a\) \\leftarrow Q\(s,a\) \+ \\eta \\big\[ r \+ \\gamma \\max_\{a'\} Q\(s',a'\) - Q\(s,a\) \\big\]"/);
  assert.match(html, /data-tex="a = \\arg\\max_\{a\} Q\(s,a\)"/);
  assert.match(html, /data-tex="\\alpha"/);
  assert.match(html, /class="katex"/);
  // R2: prose counts what is drawn, 19 squares × 4 moves
  assert.match(stepText(2), /<span data-value="open-squares">19<\/span> squares × 4 moves/);
  assert.doesNotMatch(html, /\b(22|25) squares/);
  // key terms glossed in step text
  assert.match(stepText(3), /η \(eta\)/);
  assert.match(stepText(4), /ε \(epsilon\)/);
  assert.match(stepText(5), /off-policy/);
  assert.match(stepText(5), /In most runs, not all/);
  assert.match(stepText(6), /href="\/ml\/neurons\/"/);
  assert.match(stepText(6), /Learning a policy directly/);
  // step text length (the part under the lede): about 80 words, never more than about 110
  for (let n = 1; n <= 6; n++) {
    const happening = stepText(n).match(/<div class="happening">([\s\S]*?)<\/div>/)[1];
    assert.ok(words(happening) <= 110, `step ${n}: ${words(happening)} words`);
  }
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|prefers?|tries|decides|understands?|learns to love|feels?|greedy for)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  assert.doesNotMatch(body, /aligned|honest|safe AI/i);
});

test('Q numbers are larger at phone width', () => {
  const doc = fakeDocument([]);
  doc.defaultView = { matchMedia: () => ({ matches: true, addEventListener() {} }) };
  globalThis.document = doc;
  const svg = doc.createElementNS('', 'svg');
  svg.ownerDocument = doc;
  const stage = S.createStage(svg, { controls: doc.createElement('div'), reduced: true });
  stage.show(1);
  assert.ok(ofClass(svg, 'gw-q').every((n) => n.style.fontSize === `${S.Q_FONT.narrow}px`));
  const { stage: wide, svg: svg2 } = stageFor();
  wide.show(1);
  assert.ok(ofClass(svg2, 'gw-q').every((n) => n.style.fontSize === `${S.Q_FONT.wide}px`));
});
