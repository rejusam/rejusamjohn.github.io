import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  GRID, ACTIONS, makeGrid, step, valueIteration, greedyPolicy, discountedReturn,
  GAMMA_NEAR_MAX, GAMMA_FAR_MIN,
} from '../assets/rl.js';
import * as S from '../discounting/stage.js';

const html = readFileSync(new URL('../discounting/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../discounting/stage.js', import.meta.url), 'utf8');
const world = makeGrid(GRID);
const close = (a, b, msg, tol = 1e-9) => assert.ok(Math.abs(a - b) < tol, `${msg}: ${a} vs ${b}`);
const NEAR = '4,2';
const FAR = '0,4';
const HAZARD = '3,2';
const open = world.states.filter((s) => !world.isTerminal(s));
const stops = Array.from({ length: 100 }, (_, i) => i / 100);
const stepText = (n) => {
  const a = html.indexOf(`id="step-${n}"`);
  const b = n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  const part = html.slice(a, b);
  // step text only: the h2, lede and happening, not The maths
  const end = part.indexOf('<details');
  return end < 0 ? part : part.slice(0, end);
};
const words = (h) => h.replace(/<span class="katex">[\s\S]*?<\/annotation><\/semantics><\/math><\/span><span class="katex-html"[\s\S]*?<\/span><\/span><\/span>/g, ' x ')
  .replace(/<[^>]+>/g, ' ').split(/\s+/).filter(Boolean).length;

test('main story: the value of the start square at γ 0.9 and 0.5', () => {
  const vi = valueIteration(world, 0.9);
  close(vi.V[world.start], 4.2612659, 'V(start) at 0.9', 1e-7); // the one literal
  close(S.solve(0.9).V[world.start], vi.V[world.start], 'stage solve');
  close(valueIteration(world, 0.5).V[world.start], 1.4, 'V(start) at 0.5');
  // 4.26 is the far route: seven costs of -0.1, each shrunk once more per move, then +10 after 8 moves.
  const costs = discountedReturn(Array(7).fill(-0.1), 0.9);
  const goal = 0.9 ** 7 * 10;
  close(costs + goal, vi.V[world.start], 'split of V(start)');
  const v = S.pageValues();
  assert.equal(v['v-start'], '4.26');
  assert.equal(v['start-split'], '−0.52 + 4.78 = 4.26');
  // The rounded parts add up to the rounded total.
  close(-0.52 + 4.78, 4.26, 'rounded split adds up');
  // Squares next to the +10 goal hold exactly 10: one move, counted in full.
  assert.equal(vi.V['0,3'], 10);
  assert.equal(vi.V['1,4'], 10);
  assert.equal(v['v-next-far'], '10');
  // At γ 0.9 every square that is not a wall or an exit has a value above 0 (no violet in step 2).
  assert.ok(open.every((s) => vi.V[s] > 0));
  assert.equal(S.GAMMA_DEFAULT, 0.9);
  assert.equal(S.GAMMA_LOW, 0.5);
});

test('table values equal γ^(k−1)·10', () => {
  assert.equal(S.TABLE_MOVES, 8);
  for (const g of stops) {
    const rows = S.worthTable(g);
    assert.equal(rows.length, 8);
    rows.forEach((row, i) => {
      const k = i + 1;
      assert.equal(row.k, k);
      close(row.factor, g ** (k - 1), `factor at γ ${g}, k ${k}`);
      close(row.worth, g ** (k - 1) * 10, `worth at γ ${g}, k ${k}`);
      // the same number as rl.js's discounted return of k - 1 zero rewards and then +10
      close(row.worth, discountedReturn([...Array(k - 1).fill(0), 10], g), 'matches discountedReturn');
    });
    // Move 1 counts in full at every γ; at γ = 0 every later move is worth 0.
    close(rows[0].worth, 10, 'move 1');
    if (g === 0) assert.ok(rows.slice(1).every((r) => r.worth === 0));
  }
  const v = S.pageValues();
  assert.equal(v['table-moves'], '8');
  assert.equal(v['far-worth'], '4.78');
  close(0.9 ** 7 * 10, 4.7829690, 'γ^7·10 at 0.9', 1e-6);
  // The far goal is 8 moves from the start: the table's last row is its distance.
  assert.equal(S.greedyPath(0.9).actions.length, S.TABLE_MOVES);
  // table text at the slider's ends stays finite and printable
  for (const g of [0, 0.99]) for (const r of S.worthTable(g)) assert.ok(Number.isFinite(r.worth));
  assert.deepEqual(S.tableLines(0.9).map((r) => r.worth), ['10.00', '9.00', '8.10', '7.29', '6.56', '5.90', '5.31', '4.78']);
  assert.deepEqual(S.tableLines(0).map((r) => r.worth), ['10.00', '0.00', '0.00', '0.00', '0.00', '0.00', '0.00', '0.00']);
});

test('sweep deltas fall and match valueIteration', () => {
  for (const g of stops) {
    const vi = valueIteration(world, g, { tol: 1e-6, maxSweeps: 200 });
    const mine = S.solve(g);
    assert.deepEqual(mine.sweeps.map((s) => s.delta), vi.sweeps.map((s) => s.delta), `γ ${g}`);
    // Settles at every slider stop, well inside the sweep cap.
    assert.ok(vi.settled, `settles at γ ${g}`);
    assert.ok(vi.sweeps.length <= S.MAX_SWEEPS_SHOWN, `at most ${S.MAX_SWEEPS_SHOWN} sweeps at γ ${g}`);
    // The biggest change falls on every sweep, at every stop, ending below the tolerance.
    const d = vi.sweeps.map((s) => s.delta);
    for (let i = 1; i < d.length; i++) assert.ok(d[i] < d[i - 1], `falls at γ ${g}, sweep ${i + 1}`);
    assert.ok(d.at(-1) < 1e-6);
    assert.equal(d[0], 10);
    // Sweep k's values are the k-th entry; sweep 0 is all zeros.
    assert.ok(Object.values(S.valuesAfter(g, 0)).every((x) => x === 0));
    for (let k = 1; k <= vi.sweeps.length; k++) assert.deepEqual(S.valuesAfter(g, k), vi.sweeps[k - 1].V);
  }
  // Every sweep uses the values from before it: sweep 1 from zeros gives each square the
  // best single reward, so only the 4 squares next to a goal turn positive and the other 15 get -0.1.
  const v1 = S.valuesAfter(0.9, 1);
  const pos = open.filter((s) => v1[s] > 0);
  assert.deepEqual(pos.sort(), ['0,3', '1,4', '4,1', '4,3']);
  assert.ok(open.filter((s) => !pos.includes(s)).every((s) => v1[s] === -0.1));
  // At γ 0.9: 9 sweeps, the 9th changes nothing; the deltas start 10, 9, 8.1.
  const d9 = S.solve(0.9).sweeps.map((s) => s.delta);
  assert.equal(d9.length, 9);
  assert.equal(d9.at(-1), 0); // the 9th sweep changes nothing at all
  close(d9[1], 9, 'sweep 2');
  close(d9[2], 8.1, 'sweep 3');
  // "The cyan spreads one square per sweep": after sweep k a square is positive exactly
  // when a goal is at most k moves away (breadth-first distances that never pass an exit).
  const dist = {};
  const queue = [];
  for (const s of open) if (ACTIONS.some((a) => { const o = step(world, s, a); return o.done && o.r > 0; })) { dist[s] = 1; queue.push(s); }
  while (queue.length) {
    const s = queue.shift();
    for (const t of open) {
      if (t in dist) continue;
      if (ACTIONS.some((a) => step(world, t, a).s2 === s)) { dist[t] = dist[s] + 1; queue.push(t); }
    }
  }
  for (let k = 1; k <= 9; k++) {
    const V = S.valuesAfter(0.9, k);
    for (const s of open) assert.equal(V[s] > 0, dist[s] <= k, `sweep ${k}, ${s}`);
  }
  // Some squares change more than once: the start holds 2.60 (the +3 route) after sweep 2,
  // keeps it through sweep 7, and takes 4.26 (the +10 route) in sweep 8, its last change.
  const hist = S.startHistory(0.9);
  close(hist[1].v, 2.6, 'start after sweep 2');
  assert.ok(hist[0].v < 0 && hist[1].v > 0);
  for (let k = 2; k <= 7; k++) close(hist[k - 1].v, 2.6, `start after sweep ${k}`);
  close(hist[7].v, valueIteration(world, 0.9).V[world.start], 'start after sweep 8');
  assert.deepEqual(hist.filter((h) => h.changed).map((h) => h.k), [1, 2, 8]);
  close(S.routeWorth(S.NEAR_ROUTE, 0.9), 2.6, 'the 2.60 is the +3 route');
  const v = S.pageValues();
  assert.equal(v['start-early'], '2.60');
  assert.equal(v['start-early-sweep'], '2');
  assert.equal(v['start-late-sweep'], '8');
  assert.equal(v['sweep1-pos'], '4');
  assert.equal(v['sweep1-rest'], '15');
  assert.equal(v['sweeps-default'], '9');
  assert.equal(v['delta-first'], '10.00');
  assert.equal(v['delta-second'], '9.00');
  assert.equal(v['delta-third'], '8.10');
  assert.equal(v['max-sweeps-slider'], '9');
  // the sweep status line, including the honest "did not settle" wording
  assert.equal(S.sweepStatus({ k: 0, n: 9, settled: true }), 'values start at 0: press Sweep');
  assert.equal(S.sweepStatus({ k: 3, n: 9, settled: true }), 'sweep 3 of 9');
  assert.equal(S.sweepStatus({ k: 9, n: 9, settled: true }), 'settled after 9 sweeps');
  assert.equal(S.sweepStatus({ k: 200, n: 200, settled: false }), 'did not settle in 200 sweeps');
});

test('near/far story at 0.5 and 0.9', () => {
  const low = S.greedyPath(0.5);
  assert.equal(low.end, 'near');
  assert.equal(low.states.at(-1), NEAR);
  assert.deepEqual(low.actions, ['right', 'right']);
  const high = S.greedyPath(0.9);
  assert.equal(high.end, 'far');
  assert.equal(high.states.at(-1), FAR);
  assert.deepEqual(high.actions, ['up', 'up', 'up', 'up', 'right', 'right', 'right', 'right']);
  // the path follows rl.js's greedy policy on the settled values
  const pi = greedyPolicy(world, valueIteration(world, 0.9).V, 0.9);
  let s = world.start;
  for (const a of high.actions) { assert.equal(pi[s], a); s = step(world, s, a).s2; }
  // Worth of each route from the start, as discounted returns.
  close(S.routeWorth(S.NEAR_ROUTE, 0.5), 1.4, 'near at 0.5');
  close(S.routeWorth(S.FAR_ROUTE, 0.5), -0.1 * (1 - 0.5 ** 7) / 0.5 + 0.5 ** 7 * 10, 'far at 0.5');
  close(S.routeWorth(S.NEAR_ROUTE, 0.9), 2.6, 'near at 0.9');
  close(S.routeWorth(S.FAR_ROUTE, 0.9), valueIteration(world, 0.9).V[world.start], 'far at 0.9 is V(start)');
  assert.ok(S.routeWorth(S.NEAR_ROUTE, 0.5) > S.routeWorth(S.FAR_ROUTE, 0.5));
  assert.ok(S.routeWorth(S.FAR_ROUTE, 0.9) > S.routeWorth(S.NEAR_ROUTE, 0.9));
  // The routes the page names really reach those exits.
  assert.deepEqual(S.routeRewards(S.NEAR_ROUTE), [-0.1, 3]);
  assert.deepEqual(S.routeRewards(S.FAR_ROUTE), [...Array(7).fill(-0.1), 10]);
  const v = S.pageValues();
  assert.equal(v['gamma-low'], '0.5');
  assert.equal(v['gamma-default'], '0.9');
  assert.equal(v['near-moves'], '2');
  assert.equal(v['far-moves'], '8');
  assert.equal(v['near-low'], '1.40');
  assert.equal(v['far-low'], '−0.12');
  assert.equal(v['near-high'], '2.60');
  assert.equal(v['far-high'], '4.26');
  assert.equal(v['path-default'], 'up 4 times, then right 4 times');
});

test('switch constants quoted match', () => {
  const found = S.findSwitch();
  assert.equal(found.nearMax, GAMMA_NEAR_MAX);
  assert.equal(found.farMin, GAMMA_FAR_MIN);
  assert.equal(GAMMA_NEAR_MAX, 0.83);
  assert.equal(GAMMA_FAR_MIN, 0.84);
  // every slider stop above 0 and up to 0.83 goes near in 2 moves; from 0.84 far in 8
  for (const g of stops.slice(1)) {
    const p = S.greedyPath(g);
    if (g <= GAMMA_NEAR_MAX) { assert.equal(p.end, 'near', `γ ${g}`); assert.equal(p.actions.length, 2); }
    else { assert.equal(p.end, 'far', `γ ${g}`); assert.equal(p.actions.length, 8); }
  }
  const v = S.pageValues();
  assert.equal(v['switch-near'], '0.83');
  assert.equal(v['switch-far'], '0.84');
  assert.equal(S.GAMMA_MAX, 0.99);
  assert.equal(S.GAMMA_STEP, 0.01);
});

test('γ = 0: moves tie and the path from the start reaches no goal', () => {
  const p = S.greedyPath(0);
  assert.equal(p.end, 'none');
  // it goes up to the top-left corner and stays there (up into the edge)
  assert.equal(p.states.at(-1), '0,0');
  assert.ok(p.actions.every((a) => a === 'up'));
  const V = S.solve(0).V;
  const ties = S.tiedSquares(0);
  assert.equal(ties.length, 15);
  // the 4 squares next to a goal hold that goal's reward; all others -0.1
  for (const s of open) assert.equal(V[s], ties.includes(s) ? -0.1 : ({ '0,3': 10, '1,4': 10, '4,1': 3, '4,3': 3 })[s]);
  // every tied square's arrow is the first in the order up, right, down, left: here all up
  const pi = greedyPolicy(world, V, 0);
  for (const s of ties) assert.equal(pi[s], 'up');
  const v = S.pageValues();
  assert.equal(v['ties-zero'], '15');
  assert.equal(v['open-squares'], '19');
  assert.equal(S.pathWords(p), 'reaches no goal');
  // read-out lines at γ 0 say the arrows tie and show the fixed order
  const lines = S.policyLines(0).join(' ');
  assert.match(lines, /no goal/);
  assert.match(lines, /15 squares tie/);
});

test('ties: the arrow is always the first best move in the fixed order', () => {
  assert.deepEqual(ACTIONS, ['up', 'right', 'down', 'left']);
  for (const g of stops) {
    const V = S.solve(g).V;
    const pi = greedyPolicy(world, V, g);
    const ties = new Set(S.tiedSquares(g));
    for (const s of open) {
      const qs = S.backups(g, s).map((b) => b.q);
      const best = Math.max(...qs);
      const first = ACTIONS[qs.findIndex((q) => Math.abs(q - best) < S.TIE_TOL)];
      assert.equal(pi[s], first, `γ ${g}, ${s}`);
      assert.equal(ties.has(s), qs.filter((q) => Math.abs(q - best) < S.TIE_TOL).length > 1);
    }
  }
  assert.equal(S.tiedSquares(0.9).length, 5);
  assert.equal(S.pageValues()['ties-default'], '5');
});

test('Bellman check holds on every square and the panel sums add up', () => {
  for (const g of [0, 0.5, 0.9, 0.99]) {
    const V = S.solve(g).V;
    for (const s of open) close(Math.max(...S.backups(g, s).map((b) => b.q)), V[s], `Bellman at ${s}, γ ${g}`);
  }
  // the start square at 0.9: up is best
  const b = S.backups(0.9, world.start);
  assert.deepEqual(b.map((x) => x.action), ACTIONS);
  close(b[0].q, b[1].q, 'up and right tie at the start');
  assert.ok(b[0].q > b[2].q);
  assert.equal(b[2].stays, true); // down: into the edge
  assert.equal(b[3].stays, true); // left: into the edge
  const v = S.pageValues();
  assert.equal(v['bellman-start'], '−0.1 + 0.9 × 4.846 = 4.261');
  // Every printed backup line adds up with its own printed (rounded) numbers, on every square at 0.9.
  for (const s of world.states) {
    for (const line of S.backupLines(0.9, s)) {
      const m = line.text.match(/^(\w+) −0\.1 \+ 0\.9 × (−?[\d.]+)$/);
      if (!m) continue;
      const got = Number(line.result.replace('−', '-'));
      const want = -0.1 + 0.9 * Number(m[2].replace('−', '-'));
      close(Math.round(want * 1000) / 1000, got, `${s} ${line.text}`, 1e-9);
    }
  }
  // every panel line fits at phone width (about 24 characters)
  for (const s of world.states) for (const line of S.backupLines(0.9, s)) assert.ok(line.text.length <= 24, line.text);
  for (const g of [0, 0.5, 0.9, 0.99]) for (const l of S.policyLines(g)) assert.ok(l.length <= 24, l);
});

// A small stand-in for the browser document, enough for createStage.
function fakeDocument(spans) {
  const make = (tag) => {
    const n = {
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
    };
    return n;
  };
  return {
    createElement: make,
    createElementNS: (_, tag) => make(tag),
    querySelectorAll: () => spans,
    addEventListener() {},
  };
}
const all = (n, out = []) => { out.push(n); for (const c of n.children) all(c, out); return out; };
const ofClass = (root, cls) => all(root).filter((n) => (n.attrs.class || '').split(' ').includes(cls));

function stageFor() {
  const spans = [];
  const doc = fakeDocument(spans);
  globalThis.document = doc;
  const svg = doc.createElementNS('', 'svg');
  svg.ownerDocument = doc;
  const controls = doc.createElement('div');
  const announced = [];
  const stage = S.createStage(svg, { controls, reduced: true, announce: (t) => announced.push(t) });
  return { stage, svg, controls, announced };
}
const shownValues = (svg) => ofClass(svg, 'gw-value').map((n) => n.textContent);
const expectValues = (V) => {
  const out = [];
  for (let r = 0; r < world.rows; r++) for (let c = 0; c < world.cols; c++) {
    const s = `${r},${c}`;
    if (world.walls.has(s) || world.isTerminal(s)) continue;
    out.push(S.fmt1(V[s]));
  }
  return out;
};

test('direct load of step 4 shows the converged values', () => {
  const { stage, svg } = stageFor();
  assert.equal(stage.count, 6);
  stage.show(3);
  const V = valueIteration(world, 0.9).V;
  assert.deepEqual(shownValues(svg), expectValues(V));
  assert.equal(ofClass(svg, 'gw-arrow').length, 19);
  assert.equal(ofClass(svg, 'gw-path').length, 1);
  // steps 2, 5 and 6 arrive settled too
  stage.show(1);
  assert.deepEqual(shownValues(svg), expectValues(V));
  stage.show(5);
  assert.deepEqual(shownValues(svg), expectValues(V));
  stage.show(4);
  assert.equal(ofClass(svg, 'gw-path').length, 2);
  // step 3 arrives at sweep 0 (all zeros)
  stage.show(2);
  assert.ok(shownValues(svg).every((t) => t === '0.0'));
  // the converged values take well under 10 ms to work out
  const t0 = performance.now();
  for (const g of stops) valueIteration(world, g);
  assert.ok((performance.now() - t0) / stops.length < 10);
});

test('sweeps, run and the slider on step 3', () => {
  const { stage, svg, controls } = stageFor();
  stage.show(2);
  const buttons = all(controls).filter((n) => n.tagName === 'button');
  const byText = (t) => buttons.find((b) => b.textContent === t);
  const slider = all(controls).find((n) => n.tagName === 'input');
  byText('Sweep').fire('click');
  assert.deepEqual(shownValues(svg), expectValues(S.valuesAfter(0.9, 1)));
  byText('Sweep').fire('click');
  assert.deepEqual(shownValues(svg), expectValues(S.valuesAfter(0.9, 2)));
  // reduced motion: Run jumps to the settled values
  byText('Run').fire('click');
  assert.deepEqual(shownValues(svg), expectValues(S.solve(0.9).V));
  // moving γ starts again from zero values
  slider.value = '0.5';
  slider.fire('input');
  assert.ok(shownValues(svg).every((t) => t === '0.0'));
  byText('Run').fire('click');
  assert.deepEqual(shownValues(svg), expectValues(S.solve(0.5).V));
  // a new show resets γ to 0.9
  stage.show(3);
  assert.deepEqual(shownValues(svg), expectValues(S.solve(0.9).V));
  assert.equal(slider.value, '0.9');
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.equal(v['step-cost'], '−0.1');
  assert.equal(v['near-reward'], '+3');
  assert.equal(v['far-reward'], '+10');
  assert.equal(v['hazard-reward'], '−10');
  assert.equal(v['tol'], '0.000001');
  assert.equal(v['bellman-best'], 'Up and right');
  assert.equal(v['gamma-step'], '0.01');
  assert.equal(v['gamma-max'], '0.99');
  assert.equal(v['sweep-cap'], '200');
  // step 5's "multiplied by" option: +10 on move 8 at γ 0.5
  assert.equal(v['far-low-worth'], '0.08');
  close(0.5 ** 7 * 10, 0.078125, 'far +10 at 0.5');
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 30);
  for (const [, key, text] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(text, v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 6);
  assert.match(html, /<title>Rewards now and later · ML Explorer<\/title>/);
  assert.match(html, /<h1>Rewards now and later<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="discounting">/);
  assert.match(html, /Level 7 · Reinforcement learning/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/discounting\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/discounting\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/q-learning\/">Next lesson: Q-learning →<\/a>/);
  assert.match(html, /href="\/ml\/rl-basics\/"/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /With γ <span data-value="gamma-low">0\.5<\/span> the agent takes the <span data-value="near-reward">\+3<\/span>\. Why\?/);
  assert.match(html, /What does one sweep do\?/);
  // further reading, checked against the authors' book contents
  assert.match(html, /Sutton &amp; Barto, <cite>Reinforcement Learning: An Introduction<\/cite> \(2nd ed\., MIT Press, 2018\), free online from the authors: Chapter 3, "Finite Markov Decision Processes", for discounted returns, values and the Bellman equation, and Chapter 4, "Dynamic Programming", whose section 4\.4 is value iteration\./);
  // maths rendered: the discounted return, the Bellman equation, value iteration
  assert.match(html, /data-tex="G = \\sum_\{k=0\}\^\{T-1\} \\gamma\^k r_\{k\+1\} = /);
  assert.match(html, /data-tex="V\^\*\(s\) = \\max_a \\big\[ r\(s,a\) \+ \\gamma V\^\*\(s'\) \\big\]"/);
  assert.match(html, /data-tex="V_\{n\+1\}\(s\) = \\max_a \\big\[ r\(s,a\) \+ \\gamma V_n\(s'\) \\big\]"/);
  assert.match(html, /class="katex"/);
  // γ is glossed in step 1's text; the colour key is in step 2's text
  assert.match(stepText(1), /gamma, the discount/);
  assert.match(stepText(2), /[Cc]yan/);
  assert.match(stepText(2), /violet/);
  // γ = 0 is described honestly in step 4 (ties, tie order, no goal), never as taking the near goal
  assert.match(stepText(4), /tie/);
  assert.match(stepText(4), /no goal/);
  // last step's forward line names the next lesson
  assert.match(stepText(6), /The next lesson, "Q-learning",/);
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
  // γ = 0 never described as taking the near goal
  assert.doesNotMatch(body, /γ\s*(=|of)?\s*0(?![.\d])[^.]*takes the/);
});

test('nothing slow at load: the slider-wide numbers are worked out a few stops per task', () => {
  const ctor = src.slice(src.indexOf('export function createStage'));
  assert.doesNotMatch(ctor, /pageValues\(\)|findSwitch\(\)/);
  assert.match(ctor, /fill\(lightValues\(\)\)/);
  assert.match(ctor, /inSlices\(\(\) => solveStop\(stop\+\+\), \(\) => fill\(scanValues\(\)\)\)/);
  // the light and slider-wide values are all of them, with no key in both
  const light = Object.keys(S.lightValues());
  const scan = Object.keys(S.scanValues());
  assert.deepEqual(scan, ['max-sweeps-slider', 'switch-near', 'switch-far']);
  assert.deepEqual([...light, ...scan].sort(), Object.keys(S.pageValues()).sort());
  // one stop per piece, done after the last of the 100 stops
  let i = 0;
  while (!S.solveStop(i)) i++;
  assert.equal(i, S.gammaStops().length - 1);
});
