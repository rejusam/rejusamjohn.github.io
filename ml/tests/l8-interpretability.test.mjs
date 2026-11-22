import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  FEATURES, STUDENT_RULES, PERM_REPEATS, PERM_SEED, N_TEST, pageData, predict, auc,
  permutationImportance, partialDependence, shapleyExact,
} from '../assets/practice.js';
import { waterfallSteps, signed } from '../assets/practice-view.js';
import * as S from '../interpretability/stage.js';
import * as M from '../assets/maths.js';

const html = readFileSync(new URL('../interpretability/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../interpretability/stage.js', import.meta.url), 'utf8');
const stepText = (n) => {
  const from = html.indexOf(`id="step-${n}"`);
  const to = n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  return html.slice(from, to);
};
const beforeFold = (part) => part.slice(0, part.includes('<details') ? part.indexOf('<details') : undefined);
const spansIn = (part) => [...part.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
const plainText = (part) => part.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
const D = S.lessonData();
const CR = S.copyResult();
const shuffled = (() => { const b = S.makeShuffleBuilder(); while (!b.done()) b.step(1); return b.result(); })();
const V = { ...S.pageValues(), ...S.shuffleValues(shuffled), ...S.copyValues(CR) };

// Weights nudged by 1 ± 1e-12, the sign alternating per weight (both patterns).
const nudge = (m, sign = 1, eps = 1e-12) => ({
  ...m,
  w0: m.w0 * (1 + sign * eps),
  w: m.w.map((v, j) => v * (1 + (j % 2 ? -sign : sign) * eps)),
});

test('importance bars equal permutationImportance', () => {
  // The main story, against practice.js: the quiz is the input the model relies on most.
  const ref = permutationImportance(D.model, D.test, { repeats: PERM_REPEATS, seed: PERM_SEED });
  assert.equal(ref.find((r) => r.feature === 'quiz').mean.toFixed(3), '0.218');
  const imp = S.importanceAt(PERM_SEED);
  for (const r of ref) {
    assert.equal(imp[r.feature].mean, r.mean);
    assert.equal(imp[r.feature].lo, Math.min(...r.drops));
    assert.equal(imp[r.feature].hi, Math.max(...r.drops));
  }
  assert.deepEqual([V['imp-quiz'], V['imp-hours'], V['imp-att'], V['quiz-lo'], V['quiz-hi']], ['0.218', '0.054', '0.022', '0.174', '0.265']);
  assert.equal(V['base-auc'], auc(D.test.map((r) => r.fail), predict(D.model, D.test)).toFixed(3));
  assert.equal(V['base-auc'], '0.828');
  // Bar order: largest first at the page seed, and the quiz stays first at every "Re-shuffle" seed.
  const means = S.BAR_ORDER.map((f) => imp[f].mean);
  assert.deepEqual([...means].sort((a, b) => b - a), means);
  assert.deepEqual(S.PERM_SEEDS, [5, 6, 7, 8, 9]);
  for (const s of S.PERM_SEEDS) {
    const r = S.importanceAt(s);
    assert.deepEqual(shuffled[s], r);
    assert.ok(r.quiz.mean > r.hours.mean && r.hours.mean > r.attendance.mean, `seed ${s}`);
    assert.ok(r.attendance.lo > 0, 'no drop below 0 on step 1');
  }
  assert.equal(V['quiz-first-count'], '5');
  assert.equal(V['reshuffle-count'], '5');
  // "The bars move a little": a different seed gives different numbers.
  assert.notEqual(S.importanceAt(6).quiz.mean, imp.quiz.mean);
  const s1 = beforeFold(stepText(1));
  assert.match(s1, /Look at the bars \(shuffle seed <span data-value="perm-seed">5<\/span>, on arrival\): shuffling the quiz drops it by <span data-value="imp-quiz">0\.218<\/span>, hours by <span data-value="imp-hours">0\.054<\/span>, attendance by <span data-value="imp-att">0\.022<\/span>/);
  assert.match(s1, /the quiz stays first in <span data-value="quiz-first-count">5<\/span> of <span data-value="reshuffle-count">5<\/span> seeds/);
});

test('partial dependence lines equal partialDependence and fall for every input', () => {
  for (const f of FEATURES) {
    const { grid, values } = S.pdLine(f);
    assert.equal(grid.length, S.PD_POINTS);
    assert.equal(grid[0], STUDENT_RULES[f].min);
    assert.equal(grid[grid.length - 1], STUDENT_RULES[f].max);
    assert.deepEqual(values, partialDependence(D.model, D.test, f, grid));
    for (let k = 1; k < values.length; k++) assert.ok(values[k] < values[k - 1], `${f} falls`);
  }
  assert.deepEqual([V['pd-hours-lo'], V['pd-hours-hi'], V['avg-pred']], ['0.60', '0.03', '0.284']);
  const p = predict(D.model, D.test);
  assert.equal(V['avg-pred'], (p.reduce((u, x) => u + x, 0) / p.length).toFixed(3));
  // "Few have hours near 0 or 20": under 10% of test students in the outer tenth at each end.
  for (const f of ['hours']) {
    const { min, max } = STUDENT_RULES[f];
    const span = max - min;
    const low = D.test.filter((r) => r[f] < min + span / 10).length / N_TEST;
    const high = D.test.filter((r) => r[f] > max - span / 10).length / N_TEST;
    assert.ok(low < 0.1 && high < 0.1, `${f}: ${low} ${high}`);
  }
  assert.match(beforeFold(stepText(2)), /Few have hours near 0 or 20, so at the ends the line rests on hours few real students have/);
});

test('student A, as step 3 describes', () => {
  assert.deepEqual(S.STUDENT_ROWS, [1, 2, 3, 4]);
  const a = S.studentShapley(0);
  assert.equal(a.x, D.test[1]);
  assert.deepEqual([V['a-hours'], V['a-att'], V['a-quiz'], V['a-p']], ['4.2', '76.8', '8.8', '0.091']);
  const avg = (f) => D.test.reduce((u, r) => u + r[f], 0) / N_TEST;
  // "Hours and attendance are below average; the quiz score is well above."
  assert.ok(a.x.hours < avg('hours') && a.x.attendance < avg('attendance'));
  assert.ok(a.x.quiz > avg('quiz') + STUDENT_RULES.quiz.spread);
  assert.match(beforeFold(stepText(3)), /Hours and attendance are below average; the quiz score is well above/);
  // About the data: test student 1 is skipped because their hours are almost exactly average
  // and their hours share is tiny (and the only sign that runs against the side of average).
  const r0 = D.test[0];
  assert.ok(Math.abs(r0.hours - avg('hours')) < 0.2);
  const s0 = shapleyExact((row) => predict(D.model, [row])[0], r0, D.test, FEATURES);
  assert.ok(Math.abs(s0.phi.hours) < 0.02 && s0.phi.hours < 0 && r0.hours < avg('hours'));
  assert.equal(V['skipped-row'], '1');
  assert.match(html, /test student <span data-value="skipped-row">1<\/span> is left out because their hours are almost exactly average, so their hours share is tiny and easy to misread/);
});

test('waterfall numbers equal shapleyExact and sum', () => {
  for (let k = 0; k < S.STUDENT_ROWS.length; k++) {
    const s = S.studentShapley(k);
    const ref = shapleyExact((row) => predict(D.model, [row])[0], D.test[S.STUDENT_ROWS[k]], D.test, FEATURES);
    assert.deepEqual(s.phi, ref.phi);
    assert.equal(s.base, ref.base);
    const sum = FEATURES.reduce((u, f) => u + s.phi[f], 0);
    assert.ok(Math.abs(s.base + sum - s.p) < 1e-12, `student ${k}`);
    assert.ok(Math.abs(s.table[7].value - s.p) < 1e-12);
    // The waterfall's last bar ends at the prediction.
    const steps = waterfallSteps(s.base, s.phi, FEATURES);
    assert.ok(Math.abs(steps[2].to - s.p) < 1e-12);
  }
  const a = S.studentShapley(0);
  // Student A: up, up, down; the quiz moves it most (the model relies most on the quiz score).
  assert.ok(a.phi.hours > 0 && a.phi.attendance > 0 && a.phi.quiz < 0);
  assert.ok(Math.abs(a.phi.quiz) > Math.abs(a.phi.hours) + Math.abs(a.phi.attendance));
  assert.ok(a.p < a.base);
  assert.deepEqual([V['a-base'], V['a-phi-hours'], V['a-phi-att'], V['a-phi-quiz'], V['a-p']], ['0.284', '0.087', '0.017', '0.297', '0.091']);
  // Step 5's sentence adds up at the printed rounding, both sides.
  assert.equal(V['a-phi-sum'], '−0.193');
  assert.equal(V['a-gap'], '−0.193');
  assert.equal(((0.087 + 0.017 - 0.297) * 1000 | 0) / 1000, -0.193);
  assert.equal(Math.round((0.091 - 0.284) * 1000) / 1000, -0.193);
  // The waterfall's two-decimal labels for Student A add up too.
  assert.deepEqual(FEATURES.map((f) => signed(a.phi[f])), ['+0.09', '+0.02', '−0.30']);
  assert.equal(Math.round((0.28 + 0.09 + 0.02 - 0.30) * 100) / 100, Number(a.p.toFixed(2)));
  // The fold's table and φ line, for Student A on load.
  a.table.forEach((t, i) => assert.equal(V[`tbl-${i}`], t.value.toFixed(3)));
  assert.deepEqual([V['fold-phi-hours'], V['fold-phi-attendance'], V['fold-phi-quiz']], ['+0.087', '+0.017', '−0.297']);
  assert.match(beforeFold(stepText(4)), /the model relies most on the high quiz score/);
  assert.match(beforeFold(stepText(4)), /raise the predicted chance of failing/);
  assert.match(html, /A near-copy of an input can hide its importance/);
  assert.match(html, /With the copy in step 6 \(one noise seed\), hours fell from/);
});

test('orders table: every row totals the gap, the means are the Shapley values, null input gets 0', () => {
  assert.equal(S.ORDERS.length, 6);
  for (let k = 0; k < S.STUDENT_ROWS.length; k++) {
    const s = S.studentShapley(k);
    const rows = S.orderTable(s);
    for (const r of rows) assert.ok(Math.abs(r.total - (s.p - s.base)) < 1e-12);
    for (const f of FEATURES) {
      const m = rows.reduce((u, r) => u + r.step[f], 0) / rows.length;
      assert.ok(Math.abs(m - s.phi[f]) < 1e-12, `${k} ${f}`);
    }
  }
  // The empty set comes first (before the input) in 2 of 6 orders: weight 1/3.
  const first = S.ORDERS.filter((o) => o[0] === 0).length;
  assert.equal(first / S.ORDERS.length, 1 / 3);
  // "An input that never moves the prediction gets 0": attendance's weight set to 0.
  const m0 = { ...D.model, w: D.model.w.map((v, j) => (FEATURES[j] === 'attendance' ? 0 : v)) };
  const s0 = S.studentShapley(0, m0);
  assert.equal(s0.phi.attendance, 0);
  assert.match(beforeFold(stepText(5)), /every row adds up to the same total/);
  assert.match(beforeFold(stepText(5)), /an input that never moves the prediction gets 0/);
});

test('correlated copy splits importance', () => {
  const alone = S.importanceAt(PERM_SEED).hours.mean;
  assert.equal(CR.alone, alone);
  const pg = CR.page;
  assert.equal(pg.seed, S.COPY_SEED);
  // Each is below hours alone, and so is their sum (whatever the split).
  assert.ok(pg.imp.hours.mean < alone && pg.imp.copy.mean < alone);
  assert.ok(pg.imp.hours.mean + pg.imp.copy.mean < alone);
  assert.deepEqual([V['copy-hours'], V['copy-copy'], V['copy-sum'], V['imp-hours']], ['0.008', '0.001', '0.009', '0.054']);
  // Over every noise seed: both below and their sum below (12 of 12), and hours kept more in 10.
  assert.equal(CR.runs.length, S.COPY_SEED_COUNT);
  assert.equal(CR.allBelow, 12);
  assert.equal(CR.hoursMore, 10);
  assert.deepEqual([V['copy-all-below'], V['copy-seed-count'], V['copy-hours-more']], ['12', '12', '10']);
  // The same holds at every "Re-shuffle" seed too (stated nowhere, checked so the seed is not lucky).
  for (const ps of S.PERM_SEEDS) {
    const a = S.importanceAt(ps).hours.mean;
    for (const r of CR.runs) {
      const imp = S.importanceAt(ps, r.model, r.test);
      assert.ok(imp.hours.mean < a && imp.copy.mean < a && imp.hours.mean + imp.copy.mean < a, `perm ${ps} copy ${r.seed}`);
    }
  }
  // "Near-copy": correlation with hours above 0.98 on the training rows. "Shares its weight":
  // the two weights add up to about hours' weight alone, at every seed.
  const { train } = S.copyRows(S.COPY_SEED);
  const xs = train.map((r) => r.hours), ys = train.map((r) => r.copy);
  const mx = xs.reduce((u, x) => u + x, 0) / xs.length, my = ys.reduce((u, x) => u + x, 0) / ys.length;
  let sxy = 0, sxx = 0, syy = 0;
  xs.forEach((x, i) => { sxy += (x - mx) * (ys[i] - my); sxx += (x - mx) ** 2; syy += (ys[i] - my) ** 2; });
  assert.ok(sxy / Math.sqrt(sxx * syy) > 0.98);
  const wAlone = D.model.w[0];
  for (const r of CR.runs) {
    const w = r.model.w[0] + r.model.w[3];
    assert.ok(Math.abs(w - wAlone) < 0.05, `seed ${r.seed}: ${w}`);
    assert.ok(r.model.w[0] < 0 && r.model.w[3] < 0, 'both weights point the same way');
  }
  assert.deepEqual([V['w-hours-copy'], V['w-copy'], V['w-copy-sum'], V['w-hours-alone']], ['−0.48', '−0.35', '−0.83', '−0.83']);
  // The page's copy run crosses zero, as the fold says.
  assert.ok(pg.imp.hours.lo < 0 && pg.imp.copy.lo < 0);
  const s6 = beforeFold(stepText(6));
  // Step 6 quotes this seed's sum next to the across-seed range, and claims only "below".
  const sums = CR.runs.map((r) => r.imp.hours.mean + r.imp.copy.mean);
  assert.equal(CR.sumMin, Math.min(...sums));
  assert.equal(CR.sumMax, Math.max(...sums));
  assert.deepEqual([V['copy-sum-min'], V['copy-sum-max']], ['0.007', '0.039']);
  assert.ok(CR.sumMax < alone && CR.sumMin > 0);
  assert.ok(pg.imp.hours.mean + pg.imp.copy.mean < [...sums].sort((a, b) => a - b)[2], 'the shown seed is among the smallest sums, so the range must sit beside it');
  assert.match(s6, /Look at the bars \(one noise seed\): shuffling hours drops the test AUC by <span data-value="copy-hours">0\.008<\/span> and the copy by <span data-value="copy-copy">0\.001<\/span>, together <span data-value="copy-sum">0\.009<\/span>, below the <span data-value="imp-hours">0\.054<\/span> of hours alone \(dashed outline\)/);
  assert.match(s6, /Over <span data-value="copy-seed-count">12<\/span> noise seeds the sum ranged from <span data-value="copy-sum-min">0\.007<\/span> to <span data-value="copy-sum-max">0\.039<\/span>, below <span data-value="imp-hours">0\.054<\/span> in <span data-value="copy-all-below">12<\/span> of them/);
  assert.doesNotMatch(html, /far below/);
});

test('step 6 counterfactuals: the copy carries the same information', () => {
  // A pure-noise fourth column instead of the copy: hours keeps about its importance alone.
  const rng = M.mulberry32(S.COPY_SEED);
  const noisy = (rows) => rows.map((r) => ({ ...r, copy: 8 + 3.5 * M.randn(rng) }));
  const tr = noisy(D.train), te = noisy(D.test);
  const m = S.fitCopy(tr);
  const alone = S.importanceAt(PERM_SEED).hours.mean;
  assert.ok(Math.abs(S.importanceAt(PERM_SEED, m, te).hours.mean - alone) < 0.005);
  // Shuffled together, hours and its copy drop the score about as much as hours alone did.
  const both = S.jointDrop(CR.page);
  assert.ok(Math.abs(both - alone) < 0.005, `${both} vs ${alone}`);
  assert.ok(both > 5 * (CR.page.imp.hours.mean + CR.page.imp.copy.mean));
  assert.equal(V['copy-both'], '0.055');
  assert.match(stepText(6), /close to hours alone: the information is still used, just shared/);
});

test('importance numbers browser-stable at shown rounding', () => {
  const keys = (v) => Object.fromEntries(Object.entries(v).filter(([k]) => !['n-train', 'n-test'].includes(k)));
  for (const sign of [1, -1]) {
    const m = nudge(D.model, sign);
    assert.notDeepEqual(predict(m, D.test), predict(D.model, D.test));
    // Importance (rank based), partial dependence, Student A's Shapley values and the fold table.
    assert.deepEqual(keys(S.pageValues(m)), keys(S.pageValues()));
    for (let k = 0; k < S.STUDENT_ROWS.length; k++) assert.deepEqual(S.liveValues(k, m), S.liveValues(k));
    const b = S.makeShuffleBuilder(m);
    while (!b.done()) b.step(1);
    assert.deepEqual(S.shuffleValues(b.result()), S.shuffleValues(shuffled));
    // Step 6: each seed's fitted model nudged; the importances and counts are unchanged.
    const runs = CR.runs.map((r) => {
      const mm = nudge(r.model, sign);
      assert.notDeepEqual(predict(mm, r.test), predict(r.model, r.test));
      return { seed: r.seed, model: mm, test: r.test, imp: S.importanceAt(PERM_SEED, mm, r.test) };
    });
    const alone = S.importanceAt(PERM_SEED, m).hours.mean;
    const vals = S.copyValues(S.summariseCopy(runs, alone));
    const ref = S.copyValues(CR);
    for (const k of ['copy-hours', 'copy-copy', 'copy-sum', 'copy-both', 'copy-all-below', 'copy-hours-more', 'w-hours-copy', 'w-copy', 'w-copy-sum']) assert.equal(vals[k], ref[k], k);
  }
  // A large nudge does move them, so the check can fail.
  assert.notDeepEqual(S.pageValues(nudge(D.model, 1, 0.3)), S.pageValues());
});

test('builders: pieces are small and the results match', () => {
  const b = S.makeCopyBuilder();
  assert.equal(b.total, 2 * S.COPY_SEED_COUNT);
  assert.equal(b.result(), null);
  let worst = 0;
  while (!b.done()) {
    const t0 = performance.now();
    b.step(1);
    worst = Math.max(worst, performance.now() - t0);
  }
  assert.ok(worst < 50, `slowest piece ${worst.toFixed(1)} ms`);
  const r = b.result();
  assert.deepEqual(r.runs.map((x) => x.imp), CR.runs.map((x) => x.imp));
  assert.equal(r.allBelow, CR.allBelow);
  // pageData is the shared one.
  assert.deepEqual(D.model, pageData().model);
  const t1 = performance.now();
  S.pageValues();
  assert.ok(performance.now() - t1 < 50);
});

// A small fake DOM: enough for createStage and el(); a hand-cranked animation frame.
function fakeDom() {
  const make = (tag) => {
    const n = {
      tag, attrs: {}, children: [], style: {}, dataset: {}, handlers: {}, textContent: '', value: '',
      setAttribute(k, val) { n.attrs[k] = String(val); },
      getAttribute(k) { return n.attrs[k]; },
      appendChild(c) { n.children.push(c); return c; },
      append(...cs) { for (const c of cs) if (typeof c !== 'string') n.children.push(c); },
      replaceChildren() { n.children = []; },
      addEventListener(type, f) { n.handlers[type] = f; },
      removeChild(c) { n.children = n.children.filter((x) => x !== c); },
      get firstChild() { return n.children[0] || null; },
    };
    return n;
  };
  const spans = Object.keys(V).map((k) => ({ dataset: { value: k }, textContent: '' }));
  const doc = {
    createElement: (tag) => make(tag),
    createElementNS: (ns, tag) => make(tag),
    querySelectorAll: () => spans,
    addEventListener() {},
  };
  globalThis.document = doc;
  const frames = [];
  globalThis.requestAnimationFrame = (f) => { frames.push(f); return frames.length; };
  globalThis.cancelAnimationFrame = () => {};
  const crank = () => { let k = 0; while (frames.length && k++ < 500) frames.shift()(); };
  const svg = make('svg');
  svg.ownerDocument = doc;
  const controls = make('div');
  return { svg, controls, spans, crank };
}
const walk = (n, out = []) => { out.push(n); for (const c of n.children) walk(c, out); return out; };
const texts = (svg) => walk(svg).filter((n) => n.tag === 'text').map((n) => n.textContent);
const cleanup = () => { delete globalThis.document; delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame; };
const span = (spans, k) => spans.find((s) => s.dataset.value === k).textContent;

test('stage: re-shuffle, menus and step 6 build', () => {
  const { svg, controls, spans, crank } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: true });
  assert.equal(stage.count, 6);
  const [shuffleRow, inputRow, studentRow] = controls.children;
  const shuffleBtn = shuffleRow.children[0];
  const inputSel = inputRow.children[0].children[0];
  const studentSel = studentRow.children[0].children[0];
  // Step 1 on load: nothing heavy in the first task; the bars once the startup frames have run.
  stage.show(0);
  assert.equal(shuffleRow.style.display, '');
  assert.equal(inputRow.style.display, 'none');
  assert.match(svg.attrs['aria-label'], /being worked out/);
  crank();
  for (const f of S.BAR_ORDER) assert.ok(texts(svg).includes(S.f3(S.importanceAt(PERM_SEED)[f].mean)), f);
  assert.match(svg.attrs['aria-label'], /shuffle seed 5: quiz 0\.218/);
  assert.equal(span(spans, 'imp-quiz'), '0.218');
  assert.equal(span(spans, 'quiz-first-count'), '5');
  assert.equal(span(spans, 'copy-hours'), '', 'step 6 not built at load');
  // Each press moves to the next named seed, and wraps.
  for (const s of [6, 7, 8, 9, 5]) {
    shuffleBtn.handlers.click();
    assert.match(svg.attrs['aria-label'], new RegExp(`shuffle seed ${s}: quiz ${S.f3(S.importanceAt(s).quiz.mean)}`));
    assert.match(shuffleRow.children[1].textContent, new RegExp(`shuffle seed ${s} \\(`));
  }
  // Step 2: the input menu.
  stage.show(1);
  assert.equal(inputRow.style.display, '');
  assert.match(svg.attrs['aria-label'], /hours studied\. The average chance of failing goes from 0\.60 at 0 to 0\.03 at 20/);
  inputSel.value = 'quiz';
  inputSel.handlers.change();
  assert.match(svg.attrs['aria-label'], /practice-quiz score\. The average chance of failing goes from 0\.90 at 0 to 0\.02 at 10/);
  // Steps 3–5: the student menu changes the picture and the fold's live values, not Student A's text.
  stage.show(2);
  assert.equal(studentRow.style.display, '');
  assert.match(svg.attrs['aria-label'], /^Student A: hours 4\.2/);
  studentSel.value = '1';
  studentSel.handlers.change();
  assert.match(svg.attrs['aria-label'], /^Student B/);
  assert.equal(span(spans, 'fold-student'), 'Student B');
  assert.equal(span(spans, 'tbl-7'), S.f3(S.studentShapley(1).p));
  assert.equal(span(spans, 'a-p'), '0.091');
  stage.show(3);
  assert.match(svg.attrs['aria-label'], /^Waterfall for Student B/);
  stage.show(4);
  const b = S.studentShapley(1);
  assert.match(svg.attrs['aria-label'], new RegExp(`Every row totals ${S.signed3(b.p - b.base).replace('+', '\\+')}`));
  // Step 6: working first, then the bars once the frames have run.
  stage.show(5);
  assert.equal(studentRow.style.display, 'none');
  assert.match(svg.attrs['aria-label'], /being fitted/);
  crank();
  assert.equal(span(spans, 'copy-hours'), V['copy-hours']);
  assert.match(svg.attrs['aria-label'], /hours 0\.008, hours copy 0\.001.*Hours alone, with no copy, was 0\.054/);
  assert.ok(texts(svg).includes('hours, alone'));
  cleanup();
});

test('show() and a menu change stop the step 6 build; coming back finishes it', () => {
  const ctor = src.slice(src.indexOf('export function createStage'));
  assert.match(src.slice(src.indexOf('show(i) {')), /^show\(i\) \{\s*stopWork\(\);[\s\S]*if \(i === 5\) build\(\);/);
  assert.doesNotMatch(ctor.slice(0, ctor.indexOf('function build()')), /copyResult\(|makeCopyBuilder\(\)/);
  const { svg, controls, spans, crank } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: false });
  const studentSel = controls.children[2].children[0].children[0];
  stage.show(5);
  stage.show(2);
  crank();
  assert.equal(span(spans, 'copy-hours'), '');
  stage.show(5);
  studentSel.value = '2';
  studentSel.handlers.change(); // a menu change mid-run stops the work
  crank();
  assert.equal(span(spans, 'copy-hours'), '');
  stage.show(5);
  crank();
  assert.equal(span(spans, 'copy-hours'), V['copy-hours']);
  cleanup();
});

test('page values are computed and match the page', () => {
  const spans = spansIn(html);
  assert.ok(spans.length >= 80);
  for (const [, key, text] of spans) {
    assert.ok(key in V, `unknown value ${key}`);
    assert.equal(text, V[key], key);
  }
  for (const key of Object.keys(V)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  // Live keys (they follow the menu) appear only in step 4's fold.
  const live = Object.keys(S.liveValues(0));
  const fold4 = stepText(4).slice(stepText(4).indexOf('<details'));
  for (const k of live) {
    const n = (html.match(new RegExp(`data-value="${k}"`, 'g')) || []).length;
    const inFold = (fold4.match(new RegExp(`data-value="${k}"`, 'g')) || []).length;
    assert.equal(n, inFold, k);
  }
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 6);
  assert.match(html, /<title>Explaining a model · ML Explorer<\/title>/);
  assert.match(html, /<h1>Explaining a model<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="interpretability">/);
  assert.match(html, /Level 8 · In practice/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/interpretability\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/interpretability\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/fairness\/">Next lesson: Fairness →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /Does that show studying causes passing\?/);
  assert.match(html, /What do the Shapley values of one student add up to\?/);
  // The positive class is said once, where the AUC is used.
  assert.equal((html.match(/"fails" as the positive class/g) || []).length, 1);
  assert.match(beforeFold(stepText(1)), /href="\/ml\/evaluation\/"/);
  // Quiz answers backed by step text: "no" to causes, and what the values add up to.
  assert.match(beforeFold(stepText(1)), /Note: importance shows what this model relies on, not what makes a student fail\./);
  assert.match(beforeFold(stepText(6)), /Importance and Shapley values show what a model relies on, never what causes failing\./);
  assert.match(beforeFold(stepText(5)), /the Shapley values always add up to the prediction minus the average prediction/);
  assert.match(beforeFold(stepText(6)), /a small importance does not mean an input is ignored/);
  // Picture elements and controls named in step text.
  assert.match(beforeFold(stepText(1)), /Press "Re-shuffle"/);
  assert.match(beforeFold(stepText(1)), /Each thin line spans the smallest to the largest drop/);
  assert.match(beforeFold(stepText(2)), /the "input" menu/);
  assert.match(beforeFold(stepText(2)), /The dashed line is the average prediction/);
  assert.match(beforeFold(stepText(3)), /the "student" menu/);
  assert.match(beforeFold(stepText(4)), /"base" row/);
  assert.match(beforeFold(stepText(4)), /written φ \(phi\)/);
  // Maths rendered; the Shapley weights are stated.
  assert.match(html, /class="katex"/);
  assert.match(stepText(4), /data-tex="\\tfrac13"/);
  assert.match(stepText(4), /data-tex="\\tfrac16"/);
  // Further reading.
  assert.match(html, /Breiman, "Random forests", <em>Machine Learning<\/em> 45\(1\), 5–32, 2001/);
  assert.match(html, /Lundberg &amp; Lee, "A unified approach to interpreting model predictions", 2017/);
  assert.match(html, /Molnar, <em>Interpretable Machine Learning<\/em>/);
  // The forward line is last in step 6's text.
  const s6 = beforeFold(stepText(6));
  assert.ok(s6.indexOf('The next lesson, "Fairness"') > s6.lastIndexOf('Note:'));
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|decides|understands?|feels?|believes?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  // No hosting-service or tool words (built from pieces so this file holds none either).
  const banned = new RegExp(['git' + 'hub', '\\bpages\\b(?!\\.dev)', 'scratch' + 'pad'].join('|'), 'i');
  assert.doesNotMatch(html + src, banned);
  // "Cause" appears only to say what these tools do not show (or in the quiz question).
  const text = plainText(body);
  for (const m of text.matchAll(/\bcaus(e|es|ed|ing)\b/gi)) {
    const around = text.slice(Math.max(0, m.index - 90), m.index);
    assert.match(around, /\b(not|never|no|Does that show|cannot)\b/i, around);
  }
  for (let n = 1; n <= 6; n++) {
    const t = beforeFold(stepText(n)).replace(/<h2>[\s\S]*?<\/h2>/, '').replace(/<[^>]+>/g, ' ');
    const words = (t.match(/\S+/g) || []).filter((w) => /\w/.test(w)).length;
    assert.ok(words <= 110, `step ${n}: ${words} words`);
  }
});
