import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  CORRIDOR, decisionStates, returnsToGo, episodeGradient, reinforce, meanCurve, curveSpread,
  PG_DEFAULTS, PG_SPREAD,
} from '../assets/rl.js';
import * as S from '../policy-gradient/stage.js';

const html = readFileSync(new URL('../policy-gradient/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../policy-gradient/stage.js', import.meta.url), 'utf8');
const close = (a, b, msg, tol = 1e-9) => assert.ok(Math.abs(a - b) < tol, `${msg}: ${a} vs ${b}`);
const avg = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const r2 = (x) => Math.round(x * 100) / 100;
const stepText = (n) => {
  const a = html.indexOf(`id="step-${n}"`);
  const b = n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  const part = html.slice(a, b);
  const end = part.indexOf('<details');
  return end < 0 ? part : part.slice(0, end);
};
const words = (h) => h.replace(/<span class="katex">[\s\S]*?<\/annotation><\/semantics><\/math><\/span><span class="katex-html"[\s\S]*?<\/span><\/span><\/span>/g, ' x ')
  .replace(/<[^>]+>/g, ' ').split(/\s+/).filter(Boolean).length;
const RIGHT = CORRIDOR.actions.indexOf('right');
const LEFT = CORRIDOR.actions.indexOf('left');
const pageRun = (opts = {}) => reinforce(CORRIDOR, { ...PG_DEFAULTS, seed: S.RUN_SEED, baseline: false, ...opts });
const pgRun = (opts) => (seed) => reinforce(CORRIDOR, { ...PG_DEFAULTS, ...opts, seed }).returns;
// The starting numbers nudged by a hair, for the browser-stability checks.
const hair = [1 - 1e-12, 1 + 1e-12].map((k) => ({ init: [k - 1, 1 - k], k }));

test('main story: the run of steps 2 to 5 pushes P(right) up in cells 2 to 4', () => {
  assert.deepEqual(PG_DEFAULTS, { eta: 0.1, etaMax: 0.5, episodes: 200, seed: 1, seeds: PG_DEFAULTS.seeds });
  assert.equal(S.RUN_SEED, 10);
  const run = pageRun();
  // the page's run is reinforce at seed 10, no baseline
  assert.deepEqual(S.runFor(), run);
  assert.deepEqual(S.cachedRun(0.1, false, 10), run);
  close(run.probs.at(-1)[1][RIGHT], 0.98650, 'P(right) in cell 2 after 200 episodes', 1e-5); // the one literal
  assert.deepEqual(S.CELLS, ['1', '2', '3', '4']);
  assert.deepEqual(decisionStates(CORRIDOR), S.CELLS);
  // every bar starts at 0.50
  for (const row of run.probs[0]) assert.deepEqual(row, [0.5, 0.5]);
  const v = S.pageValues();
  assert.equal(v['p-start'], '0.50');
  // after the run, right is likely in cells 2, 3, 4, and the likely moves lead to the +4
  assert.deepEqual([v['end-2'], v['end-3'], v['end-4'], v['end-1']], ['0.99', '0.99', '0.98', '0.62']);
  assert.equal(S.likelyEnd(run.probs.at(-1)), '5');
});

test('step 1: the corridor and its two straight returns', () => {
  const v = S.pageValues();
  assert.deepEqual([v.cells, v['last-cell'], v.start, v['small-end'], v['big-end'], v['step-cost'], v['max-moves']],
    ['6', '5', '2', '+1', '+4', '−0.1', '10']);
  const r = S.straightReturn('right');
  const l = S.straightReturn('left');
  assert.equal(r.moves, 3);
  close(r.ret, 3.8, 'right return');
  assert.equal(l.moves, 2);
  close(l.ret, 0.9, 'left return');
  assert.equal(v['right-return'], '3.8');
  assert.equal(v['left-return'], '0.9');
  // a softmax of two zeros is a half each
  assert.deepEqual(S.runFor({ episodes: 0 }).probs[0], [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]);
});

test('step-2 nudge numbers equal reinforce\'s first update', () => {
  const run = pageRun({ episodes: 1 });
  const ep = run.runs[0];
  assert.deepEqual(ep.actions, ['right', 'right', 'right']);
  assert.deepEqual(ep.states, ['2', '3', '4', '5']);
  assert.equal(ep.b, 0);
  // reinforce's first update is η times the episode's gradient at θ = 0, with b = 0
  const g = episodeGradient(CORRIDOR, run.thetas[0], ep, 0);
  const n = S.firstNudge();
  n.cells.forEach((c, i) => {
    close(c.dTheta, run.thetas[1][i][RIGHT] - run.thetas[0][i][RIGHT], `dθ cell ${c.cell}`, 1e-15);
    close(c.dTheta, PG_DEFAULTS.eta * g[i][RIGHT], `η × gradient, cell ${c.cell}`, 1e-15);
    // the other move goes down by the same amount
    close(run.thetas[1][i][LEFT], -c.dTheta, `left, cell ${c.cell}`, 1e-15);
    assert.equal(c.before, run.probs[0][i][RIGHT]);
    assert.equal(c.after, run.probs[1][i][RIGHT]);
  });
  // G is the reward from that move to the end: 3.8, 3.9, 4.0
  assert.deepEqual(returnsToGo(ep.rewards).map((x) => Math.round(x * 10) / 10), [3.8, 3.9, 4]);
  const c2 = n.cells[1];
  close(c2.dTheta, 0.1 * (1 - 0.5) * 3.8, 'the step-2 sum', 1e-12);
  assert.equal(n.cells[0].visited, false);
  assert.equal(n.cells[0].after, 0.5);
  const v = S.pageValues();
  assert.deepEqual(
    [v['g-2'], v['g-3'], v['g-4'], v['p-before'], v['nudge-2'], v['after-2'], v['after-3'], v['after-4']],
    ['3.8', '3.9', '4.0', '0.500', '0.190', '0.594', '0.596', '0.599'],
  );
  // bigger G, bigger rise: cells nearer the +4 rise a little more
  assert.ok(n.cells[1].after < n.cells[2].after && n.cells[2].after < n.cells[3].after);
  // the printed numbers do not move when the start is nudged by a hair
  for (const { init, k } of hair) {
    const m = S.firstNudge({ init, eta: PG_DEFAULTS.eta * k });
    assert.deepEqual(m.episode.actions, ['right', 'right', 'right']);
    assert.deepEqual(m.cells.map((c) => S.f3(c.after)), ['0.500', '0.594', '0.596', '0.599']);
    assert.equal(S.f3(m.cells[1].dTheta), '0.190');
  }
});

test('step-2 note: with b = 0, a +1 episode pushes its moves up; a capped one pushes them down', () => {
  // left twice to the +1: every G above 0
  const l = S.straightReturn('left');
  assert.ok(l.G.every((g) => g > 0));
  close(l.G[0], 0.9, 'G at the first move');
  // a seeded first episode that goes left to the +1 raises P(left) in the cells it visits
  const seed7 = reinforce(CORRIDOR, { ...PG_DEFAULTS, seed: 7, baseline: false, episodes: 1 });
  assert.deepEqual(seed7.runs[0].actions, ['left', 'left']);
  assert.ok(seed7.probs[1][1][LEFT] > 0.5 && seed7.probs[1][0][LEFT] > 0.5);
  // an episode stopped at 10 moves has every G below 0, so each nudge pushes its move down
  let capped = 0;
  for (let seed = 1; seed <= 30; seed++) {
    const r = reinforce(CORRIDOR, { ...PG_DEFAULTS, seed, baseline: false, episodes: 1 });
    const ep = r.runs[0];
    if (ep.done) {
      assert.ok(returnsToGo(ep.rewards).every((g) => g > 0), `seed ${seed}`);
      continue;
    }
    capped++;
    assert.equal(ep.actions.length, 10);
    assert.ok(returnsToGo(ep.rewards).every((g) => g < 0), `seed ${seed}`);
    const grad = episodeGradient(CORRIDOR, r.thetas[0], { ...ep, actions: [ep.actions[0]], states: [ep.states[0]], rewards: ep.rewards }, 0);
    const i = S.CELLS.indexOf(ep.states[0]);
    const a = CORRIDOR.actions.indexOf(ep.actions[0]);
    assert.ok(grad[i][a] < 0, `first move pushed down, seed ${seed}`);
  }
  assert.ok(capped > 0);
});

test('step 3 story: the run at η 0.1 and at η 0.5', () => {
  const run = pageRun();
  const v = S.pageValues();
  assert.equal(S.passAt(run), 32);
  assert.ok(run.probs[31][1][RIGHT] <= 0.9 && run.probs[32][1][RIGHT] > 0.9);
  // from episode 154 every return is 3.8, straight to the +4; episode 153 is not
  assert.equal(S.steadyFrom(run.returns), 154);
  assert.ok(Math.abs(run.returns[152] - 3.8) > 1e-9);
  for (const g of run.returns.slice(153)) close(g, 3.8, 'straight to the +4');
  for (const e of run.runs.slice(153)) assert.deepEqual(e.actions, ['right', 'right', 'right']);
  assert.equal(v['steady-from'], '154');
  // cell 1: 2 visits in the last 100 episodes
  assert.equal(S.visits(run, '1', 100), 2);
  assert.ok(S.visits(run, '1') < S.visits(run, '2'));
  // η 0.5: cell 2 passes 0.9 by episode 2, but 7 of 30 runs end up favouring the +1, against 1 at 0.1
  const fast = pageRun({ eta: 0.5 });
  assert.equal(S.passAt(fast), 2);
  assert.equal(v['pass-at-fast'], '2');
  assert.equal(S.smallSeeds({ eta: 0.5 }).length, 7);
  assert.deepEqual(S.smallSeeds(), [22]);
  assert.equal(v['small-fast'], '7');
  assert.equal(v['small-slow'], '1');
  // "favouring the +1" agrees with the returns: those runs' last 20 episodes average under 2
  for (const eta of [0.1, 0.5]) {
    for (const seed of PG_DEFAULTS.seeds) {
      const r = S.cachedRun(eta, false, seed);
      assert.equal(S.settlesSmall(r), avg(r.returns.slice(-20)) < 2, `η ${eta}, seed ${seed}`);
    }
  }
  // the quoted step-3 numbers do not move when the start is nudged by a hair
  for (const { init, k } of hair) {
    const r = pageRun({ init, eta: 0.1 * k });
    assert.equal(S.passAt(r), 32);
    assert.equal(S.steadyFrom(r.returns), 154);
    assert.equal(S.visits(r, '1', 100), 2);
    assert.deepEqual(r.probs.at(-1).map((row) => S.f2(row[RIGHT])), ['0.62', '0.99', '0.99', '0.98']);
    assert.equal(S.passAt(pageRun({ init, eta: 0.5 * k })), 2);
    assert.equal(S.smallSeeds({ eta: 0.5 * k, init }).length, 7);
    assert.equal(S.smallSeeds({ eta: 0.1 * k, init }).length, 1);
    assert.equal(S.smallSeeds({ eta: 0.1 * k, init, baseline: true }).length, 0);
  }
  // every slider stop gives valid probabilities
  for (let e = 1; e <= 5; e++) {
    const r = pageRun({ eta: e / 10 });
    assert.ok(r.probs.flat(2).every((p) => Number.isFinite(p) && p >= 0 && p <= 1), `η ${e / 10}`);
  }
});

test('averaged curves equal meanCurve', () => {
  const t0 = performance.now();
  const a = S.createAverager();
  let slices = 0;
  while (!a.done()) {
    const s0 = performance.now();
    a.step(4);
    slices++;
    assert.ok(performance.now() - s0 < 50, 'one slice stays short');
  }
  const res = a.result();
  assert.ok(performance.now() - t0 < 500);
  assert.equal(slices, 15);
  const seeds = PG_DEFAULTS.seeds;
  assert.deepEqual(seeds, Array.from({ length: 30 }, (_, i) => i + 1));
  assert.deepEqual(res.none.mean, meanCurve(pgRun({ baseline: false }), seeds));
  assert.deepEqual(res.base.mean, meanCurve(pgRun({ baseline: true }), seeds));
  assert.deepEqual(res.none.spread, curveSpread(pgRun({ baseline: false }), seeds));
  assert.deepEqual(res.base.spread, curveSpread(pgRun({ baseline: true }), seeds));
  // the two curves start together: b = 0 in episode 1
  assert.equal(res.none.mean[0], res.base.mean[0]);
  assert.equal(res.none.spread[0], res.base.spread[0]);
});

test('baseline claim matches PG_SPREAD', () => {
  const v = S.pageValues();
  const none = S.averageSpread({ baseline: false });
  const base = S.averageSpread({ baseline: true });
  assert.ok(base < none);
  assert.equal(r2(none), PG_SPREAD.none);
  assert.equal(r2(base), PG_SPREAD.baseline);
  assert.equal(v['spread-none'], '0.81');
  assert.equal(v['spread-base'], '0.45');
  // seeds 31 to 60: a smaller gap, the same direction
  assert.deepEqual(S.OTHER_SEEDS, Array.from({ length: 30 }, (_, i) => i + 31));
  const oNone = S.averageSpread({ baseline: false, seeds: S.OTHER_SEEDS });
  const oBase = S.averageSpread({ baseline: true, seeds: S.OTHER_SEEDS });
  assert.ok(oBase < oNone);
  assert.ok(oNone - oBase < none - base);
  assert.equal(v['other-none'], '0.60');
  assert.equal(v['other-base'], '0.47');
  // the spread also shrinks as runs settle: lower over the last 50 episodes than the first 50
  for (const baseline of [false, true]) {
    const sp = curveSpread(pgRun({ baseline }), PG_DEFAULTS.seeds);
    assert.ok(avg(sp.slice(-50)) < avg(sp.slice(0, 50)), String(baseline));
  }
  // fold: 1 run of 30 ends up favouring the +1 without the baseline, none with it
  assert.equal(v['small-base'], '0');
  // browser-stable: the other-seed numbers (PG_SPREAD's own check is in rl.test.mjs)
  for (const { init, k } of hair) {
    assert.equal(S.f2(S.averageSpread({ baseline: false, seeds: S.OTHER_SEEDS, init, eta: 0.1 * k })), '0.60');
    assert.equal(S.f2(S.averageSpread({ baseline: true, seeds: S.OTHER_SEEDS, init, eta: 0.1 * k })), '0.47');
    assert.equal(S.f2(S.averageSpread({ baseline: false, init, eta: 0.1 * k })), '0.81');
    assert.equal(S.f2(S.averageSpread({ baseline: true, init, eta: 0.1 * k })), '0.45');
  }
});

test('step-3 dots: 3.8 straight to the +4, 0.9 or less at the +1, −1.0 when stopped', () => {
  for (const eta of [0.1, 0.5]) {
    for (const seed of PG_DEFAULTS.seeds) {
      for (const baseline of [false, true]) {
        for (const e of S.cachedRun(eta, baseline, seed).runs) {
          const g = e.rewards.reduce((a, b) => a + b, 0);
          const end = e.states.at(-1);
          if (!e.done) close(g, -1, 'stopped at 10 moves');
          else if (end === '5') { assert.ok(g <= 3.8 + 1e-9); if (e.actions.length === 3) close(g, 3.8, 'straight'); }
          else { assert.equal(end, '0'); assert.ok(g <= 0.9 + 1e-9, String(g)); }
        }
      }
    }
  }
  assert.equal(S.pageValues()['cap-return'], '−1.0');
});

test('step-4 note: one run is most of the gap; the direction holds in 10 sets of 30 seeds', () => {
  const v = S.pageValues();
  const seeds = PG_DEFAULTS.seeds;
  assert.deepEqual(S.smallSeeds(), [22]);
  assert.equal(v['small-seed'], '22');
  const rest = seeds.filter((x) => x !== 22);
  const noneRest = S.averageSpread({ baseline: false, seeds: rest });
  const baseRest = S.averageSpread({ baseline: true, seeds: rest });
  assert.equal(v['spread-no-small'], '0.55');
  assert.equal(S.f2(noneRest), '0.55');
  // most of the gap: without seed 22 the gap is under half of the full one
  const full = S.averageSpread({ baseline: false }) - S.averageSpread({ baseline: true });
  assert.ok(noneRest - baseRest < full / 2);
  // the same run pulls the dashed line down: over the last 50 episodes the gap between the
  // averaged curves is more than halved without it
  const tail = (baseline, list) => avg(meanCurve(pgRun({ baseline }), list).slice(-50));
  const gapAll = tail(true, seeds) - tail(false, seeds);
  const gapRest = tail(true, rest) - tail(false, rest);
  assert.ok(gapAll > 0.1 && gapRest < gapAll / 2, `${gapAll} ${gapRest}`);
  // 10 sets of 30 seeds: lower with the baseline in each, and by less than seeds 1-30 in the other 9
  assert.equal(S.SPREAD_SETS, 10);
  assert.equal(S.SET_SIZE, 30);
  assert.equal(v.sets, '10');
  assert.equal(v['sets-last'], '300');
  const sets = S.spreadSets();
  assert.equal(sets.length, 10);
  assert.equal(sets.at(-1).from, 271);
  for (const x of sets) assert.ok(x.base < x.none, `seeds from ${x.from}`);
  for (const x of sets.slice(1)) assert.ok(x.none - x.base < sets[0].none - sets[0].base);
  // browser-stable: the quoted numbers and the direction in every set
  for (const { init, k } of hair) {
    const eta = 0.1 * k;
    assert.deepEqual(S.smallSeeds({ eta, init }), [22]);
    assert.equal(S.f2(S.averageSpread({ baseline: false, seeds: rest, init, eta })), '0.55');
    for (const x of S.spreadSets({ init, eta })) assert.ok(x.base < x.none, `seeds from ${x.from}`);
  }
});

test('the baseline is the average of the earlier returns', () => {
  const run = pageRun({ baseline: true, episodes: 5 });
  assert.equal(run.runs[0].b, 0);
  for (let e = 1; e < 5; e++) close(run.runs[e].b, avg(run.returns.slice(0, e)), `b in episode ${e + 1}`, 1e-12);
});

// ---- the stage in a small stand-in for the browser document ---------------------------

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
  const inputs = all(controls).filter((n) => n.tagName === 'input');
  const slider = inputs.find((n) => n.type === 'range');
  const toggle = inputs.find((n) => n.type === 'checkbox');
  return { stage, svg, controls, announced, byText, slider, toggle };
}
const shownRight = (svg) => ofClass(svg, 'pg-right').map((n) => Number(n.attrs['data-p']));
const dots = (svg) => ofClass(svg, 'pg-dots')[0]?.children.length ?? 0;

test('step 1 bars all start at 0.50; step 2 shows the first nudge', () => {
  const { stage, svg } = stageFor();
  assert.equal(stage.count, 5);
  stage.show(0);
  assert.deepEqual(shownRight(svg), [0.5, 0.5, 0.5, 0.5]);
  assert.deepEqual(ofClass(svg, 'pg-p').map((n) => n.textContent), Array(8).fill('0.50'));
  stage.show(1);
  const run = pageRun({ episodes: 1 });
  assert.deepEqual(shownRight(svg), run.probs[1].map((r) => r[RIGHT]));
  assert.equal(ofClass(svg, 'pg-move').length, 3);
  assert.equal(ofClass(svg, 'pg-before').length, 8);
  assert.match(svg.attrs['aria-label'], /0\.500 → 0\.594/);
});

test('step 3: Run plays the run, reduced motion jumps to the end', () => {
  const { stage, svg, byText } = stageFor(true);
  stage.show(2);
  assert.deepEqual(shownRight(svg), [0.5, 0.5, 0.5, 0.5]);
  assert.equal(dots(svg), 0);
  byText('Run').fire('click');
  const run = pageRun();
  assert.deepEqual(shownRight(svg), run.probs[200].map((r) => r[RIGHT]));
  assert.equal(dots(svg), 200);
  // a new show starts from the beginning again
  stage.show(2);
  assert.equal(dots(svg), 0);
});

test('step 3: Run animates a few episodes per frame; show() and the slider stop it', () => {
  const { stage, svg, byText, slider } = stageFor(false);
  stage.show(2);
  byText('Run').fire('click');
  assert.equal(byText('Pause').textContent, 'Pause');
  tick(5);
  assert.equal(dots(svg), 5);
  for (let i = 0; i < 400 && frames.length; i++) tick(1);
  assert.equal(dots(svg), 200);
  assert.equal(byText('Run').textContent, 'Run');
  // moving the slider mid-run stops it and starts again from the bars at 0.50
  byText('Run').fire('click'); // finished: starts again
  tick(4);
  assert.ok(frames.length > 0);
  slider.value = '0.5';
  slider.fire('input');
  assert.equal(frames.length, 0, 'loop stopped');
  assert.equal(dots(svg), 0);
  assert.deepEqual(shownRight(svg), [0.5, 0.5, 0.5, 0.5]);
  tick(5);
  assert.equal(dots(svg), 0);
  // Run now plays the η 0.5 run
  const { stage: st2, svg: svg2, byText: b2, slider: sl2 } = stageFor(true);
  st2.show(2);
  sl2.value = '0.5';
  sl2.fire('input');
  b2('Run').fire('click');
  assert.deepEqual(shownRight(svg2), pageRun({ eta: 0.5 }).probs[200].map((r) => r[RIGHT]));
  b2('Reset').fire('click');
  assert.equal(dots(svg2), 0);
  // show() stops a running loop and puts the slider back
  byText('Run').fire('click');
  tick(2);
  stage.show(0);
  const before = shownRight(svg);
  tick(5);
  assert.deepEqual(shownRight(svg), before);
  stage.show(2);
  assert.equal(slider.value, '0.1');
});

test('step 4 builds its runs in slices on first show; the switch moves the band', () => {
  const { stage, svg, toggle, announced } = stageFor(false);
  stage.show(3);
  assert.equal(ofClass(svg, 'pg-mean-base').length, 0, 'not built yet');
  for (let i = 0; i < 200 && frames.length; i++) tick(1);
  const res = S.createAverager().finish();
  const none = ofClass(svg, 'pg-mean-none');
  const base = ofClass(svg, 'pg-mean-base');
  assert.equal(none.length, 1);
  assert.equal(base.length, 1);
  assert.equal(none[0].attrs.points.split(' ').length, 200);
  assert.equal(none[0].attrs['stroke-dasharray'], '5 3');
  assert.equal(base[0].attrs['stroke-dasharray'], undefined);
  assert.match(svg.attrs['aria-label'], /0\.81 without the baseline, 0\.45 with it/);
  const bandOff = ofClass(svg, 'pg-band')[0].attrs.points;
  assert.equal(toggle.checked, false);
  toggle.checked = true;
  toggle.fire('change');
  const bandOn = ofClass(svg, 'pg-band')[0].attrs.points;
  assert.notEqual(bandOn, bandOff);
  assert.match(announced.at(-1), /Baseline on\. Spread averaged over the episodes: 0\.45/);
  assert.ok(avg(res.base.spread) < avg(res.none.spread));
  // a direct load of step 5 shows the trained policy at once
  const t0 = performance.now();
  stage.show(4);
  assert.ok(performance.now() - t0 < 50);
  assert.deepEqual(shownRight(svg), pageRun().probs[200].map((r) => r[RIGHT]));
  // back on step 4 the switch is off again and the curves are kept
  stage.show(3);
  assert.equal(toggle.checked, false);
  assert.equal(ofClass(svg, 'pg-mean-base').length, 1);
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 40);
  for (const [, key, text] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(text, v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  assert.deepEqual(Object.keys(v).sort(), [...Object.keys(S.lightValues()), ...Object.keys(S.HEAVY)].sort());
  // each heavy value is one short task
  for (const [k, f] of Object.entries(S.HEAVY)) {
    const t0 = performance.now();
    f();
    assert.ok(performance.now() - t0 < 50, k);
  }
  // the stage works out HEAVY_RUNS one per piece first: after them, no heavy value needs
  // another run, so each one only reads the cache
  const ctor = src.slice(src.indexOf('export function createStage'));
  assert.match(ctor, /inSlices\(\(\) => \{ cachedRun\(\.\.\.HEAVY_RUNS\[r\+\+\]\)/);
  S.clearCache();
  for (const r of S.HEAVY_RUNS) S.cachedRun(...r);
  assert.equal(S.cachedCount(), S.HEAVY_RUNS.length);
  const size = S.cachedCount();
  for (const f of Object.values(S.HEAVY)) f();
  assert.equal(S.cachedCount(), size);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 5);
  assert.match(html, /<title>Learning a policy directly · ML Explorer<\/title>/);
  assert.match(html, /<h1>Learning a policy directly<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="policy-gradient">/);
  assert.match(html, /Level 7 · Reinforcement learning/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/policy-gradient\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/policy-gradient\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/rl-language-models\/">Next lesson: Reward and language models →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /When is a move that was made pushed up\?/);
  assert.match(html, /What does the baseline change\?/);
  // further reading, checked against the DOI record and the authors' book contents
  assert.match(html, /Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", <cite>Machine Learning<\/cite> 8 \(3–4\), 229–256 \(1992\)\./);
  assert.match(html, /Chapter 13, "Policy Gradient Methods", whose sections 13\.3 and 13\.4 are REINFORCE and REINFORCE with baseline\./);
  // maths rendered: the REINFORCE update, the softmax gradient, α named for the step size
  assert.match(html, /data-tex="\\boldsymbol\{\\theta\} \\leftarrow \\boldsymbol\{\\theta\} \+ \\eta \\sum_t \\nabla_\{\\boldsymbol\{\\theta\}\} \\log \\pi\(a_t \\mid s_t\)\\,\(G_t - b\)"/);
  assert.match(html, /data-tex="\\frac\{\\partial \\log \\pi\(a \\mid s\)\}\{\\partial \\theta_\{s,a'\}\} = \\mathbb\{1\}\[a' = a\] - \\pi\(a' \\mid s\)"/);
  assert.match(html, /data-tex="\\alpha"/);
  assert.match(html, /class="katex"/);
  // key terms glossed in step text, and the links
  assert.match(stepText(1), /θ \(theta\)/);
  assert.match(stepText(1), /softmax/);
  assert.match(stepText(1), /href="\/ml\/language-models\/"/);
  assert.match(stepText(1), /π\(a \| s\)/);
  assert.match(stepText(2), /η \(eta\)/);
  assert.match(stepText(2), /G is the rewards added up from that move to the episode's end/);
  assert.match(stepText(1), /\(rewards added up\)/);
  assert.match(stepText(3), /After "Run", the dots are each episode's return/);
  assert.match(stepText(4), /A move made is pushed up only if G beats b/);
  assert.match(stepText(4), /mostly narrows/);
  assert.match(stepText(4), /standard deviation/);
  assert.match(stepText(4), /runs vary less from seed to seed with the baseline/);
  assert.match(stepText(5), /Q-learning/);
  assert.match(stepText(5), /Reward and language models/);
  // the ledger's wording rules for the baseline claim
  assert.doesNotMatch(html, /halves|half the noise|much faster|gradient variance/i);
  // step text length (the part under the lede): about 80 words, never more than about 110
  for (let n = 1; n <= 5; n++) {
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
