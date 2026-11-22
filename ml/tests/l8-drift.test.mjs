import test from 'node:test';
import assert from 'node:assert/strict';
import {
  FEATURES, DRIFT_WEEKS, DRIFT_DEFAULT_SPEED, DRIFT_N, DRIFT_SEED, RETRAIN_WINDOW, ALARM_WEEK,
  PSI_ALARM, weeklyBatches, linkOnlyBatches, driftTimeline, driftSteps, fitLogistic, fitLogisticSteps,
} from '../assets/practice.js';

const batchesAt = (speed) => weeklyBatches({ weeks: DRIFT_WEEKS, speed, seed: DRIFT_SEED, n: DRIFT_N });
const B = batchesAt(DRIFT_DEFAULT_SPEED);

test('practice.js: the sliced fit and timeline equal the one-go versions', () => {
  // fitLogisticSteps yields after each chunk of gradient steps and returns the same model.
  for (const rows of [B[0], B.slice(3, 5).flat()]) {
    const g = fitLogisticSteps(rows, { chunk: 25 });
    let s;
    let yields = 0;
    while (!(s = g.next()).done) yields++;
    assert.equal(yields, 500 / 25);
    assert.deepEqual(s.value, fitLogistic(rows));
  }
  // driftSteps yields the rows so far and returns driftTimeline's rows.
  for (const retrainAt of [null, 2, ALARM_WEEK, 11]) {
    const g = driftSteps(B, { retrainAt });
    let s;
    let last = 0;
    let yields = 0;
    while (!(s = g.next()).done) {
      yields++;
      assert.ok(Array.isArray(s.value));
      assert.ok(s.value.length === last || s.value.length === last + 1);
      last = s.value.length;
    }
    assert.ok(yields > DRIFT_WEEKS);
    assert.deepEqual(s.value, driftTimeline(B, { retrainAt }));
  }
  // The weekly rows are the timeline's, as far as they go.
  const g = driftSteps(B);
  let s;
  while (!(s = g.next()).done) {
    if (s.value.length) assert.deepEqual(s.value, driftTimeline(B).slice(0, s.value.length));
  }
});

test("practice.js: link-only weeks keep the students and labels; only failing students' inputs move", () => {
  const L = linkOnlyBatches({ weeks: DRIFT_WEEKS, speed: DRIFT_DEFAULT_SPEED, seed: DRIFT_SEED, n: DRIFT_N });
  assert.deepEqual(L[0], B[0]);
  const still = batchesAt(0);
  for (let w = 0; w < DRIFT_WEEKS; w++) {
    assert.deepEqual(L[w].map((r) => r.fail), B[w].map((r) => r.fail));
    assert.deepEqual(L[w].map((r) => r.fail), still[w].map((r) => r.fail));
  }
  // Passing students are drawn exactly as with no drift; only failing students' inputs move.
  const w = 6;
  for (let i = 0; i < DRIFT_N; i++) {
    if (!L[w][i].fail) for (const f of FEATURES) assert.equal(L[w][i][f], still[w][i][f]);
  }
  assert.ok(L[w].some((r, i) => r.fail && r.quiz !== still[w][i].quiz));
  assert.deepEqual(L, linkOnlyBatches({ weeks: DRIFT_WEEKS, speed: DRIFT_DEFAULT_SPEED, seed: DRIFT_SEED, n: DRIFT_N }));
  void RETRAIN_WINDOW; void PSI_ALARM;
});

// ---- the lesson ----------------------------------------------------------------------
import { readFileSync } from 'node:fs';
import { students } from '../assets/practice.js';
import * as S from '../drift/stage.js';
import * as M from '../assets/maths.js';

const html = readFileSync(new URL('../drift/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../drift/stage.js', import.meta.url), 'utf8');
const stepText = (n) => {
  const from = html.indexOf(`id="step-${n}"`);
  const to = n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  return html.slice(from, to);
};
const beforeFold = (part) => part.slice(0, part.includes('<details') ? part.indexOf('<details') : undefined);
const spansIn = (part) => [...part.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
const plainText = (part) => part.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
const T = S.textTimelines();
const V = S.pageValues();
const PASS = S.passShares(S.SPEED_START);

test('accuracy and PSI series equal practice.js', () => {
  // The main story, against practice.js with one literal value: week 1's accuracy.
  const direct = driftTimeline(B);
  assert.equal(direct[0].accuracy.toFixed(3), '0.780');
  assert.deepEqual(T.base, direct);
  assert.deepEqual(T.retr, driftTimeline(B, { retrainAt: S.K_START }));
  assert.deepEqual(T.still, driftTimeline(batchesAt(0)));
  assert.deepEqual(T.early, driftTimeline(B, { retrainAt: S.K_MIN }));
  assert.deepEqual(T.link, driftTimeline(linkOnlyBatches({ weeks: DRIFT_WEEKS, speed: S.SPEED_START, seed: DRIFT_SEED, n: DRIFT_N })));
  // The job generator is the same work, with the batches drawn first.
  for (const [kind, speed, k] of [['base', 0.12, null], ['retrain', 0.04, 7], ['link', 0.02, null]]) {
    const g = S.jobSteps(kind, speed, k);
    let s;
    while (!(s = g.next()).done);
    assert.deepEqual(s.value, S.timeline(kind, speed, k));
  }
  assert.deepEqual(direct.map((r) => r.accuracy.toFixed(3)), ['0.780', '0.778', '0.777', '0.753', '0.735', '0.731', '0.723', '0.728', '0.695', '0.719', '0.716']);
  // The always-"pass" line is the share who pass each week.
  B.slice(1).forEach((rows, i) => assert.ok(Math.abs(PASS[i] - rows.filter((r) => !r.fail).length / DRIFT_N) < 1e-12));
  // PSI is per input against the training week; the picture shows the largest.
  for (const r of direct) assert.equal(r.psiMax, Math.max(...FEATURES.map((f) => r.psi[f])));
  // Constants.
  assert.equal(S.SPEED_START, DRIFT_DEFAULT_SPEED);
  assert.deepEqual(S.SPEEDS, [0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16]);
  assert.deepEqual(S.KS, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
  assert.equal(S.K_START, ALARM_WEEK);
  assert.equal(S.LAST_WEEK, 11);
  // Speed 0 weeks are the plain students, failing with chance FAIL_SHARE.
  for (const w of [0, 4, 11]) assert.deepEqual(batchesAt(0)[w], students({ n: DRIFT_N, seed: DRIFT_SEED + w, failShare: S.FAIL_SHARE }));
  assert.equal(V['fail-share'], '30%');
  // Every row in every setting the page offers sits inside the accuracy panel.
  for (const sp of S.SPEEDS) {
    for (const p of S.passShares(sp)) assert.ok(p > S.ACC_LO && p < S.ACC_HI);
    for (const k of [null, ...S.KS]) {
      for (const r of S.timeline(k === null ? 'base' : 'retrain', sp, k)) assert.ok(r.accuracy > S.ACC_LO && r.accuracy < S.ACC_HI, `${sp} ${k}`);
    }
  }
});

test('step 1 and step 2 stories', () => {
  assert.deepEqual([V['acc-w1'], V['pass-w1'], V['margin-w1'], V['acc-w1-count']], ['0.780', '0.700', '0.080', '780']);
  // The rounded numbers add up as printed.
  assert.equal((Number(V['acc-w1']) - Number(V['pass-w1'])).toFixed(3), V['margin-w1']);
  assert.equal(V['n-week'], '1,000');
  // Step 2: an aggregate pin (first 3 vs last 3), and the line wobbles (not every week falls).
  assert.deepEqual([V['acc-first'], V['acc-last'], V['edge']], ['0.778', '0.710', '3']);
  assert.ok(S.lastMean(T.base) < S.firstMean(T.base) - 0.05);
  const ups = T.base.filter((r, i) => i > 0 && r.accuracy > T.base[i - 1].accuracy).map((r) => r.week);
  assert.deepEqual(ups, [8, 10]);
  // "By week 11 it is only 0.002 ahead of everyone pass"; week 9 is ahead too (0.695 vs 0.676).
  assert.equal(V['margin-last'], '0.002');
  assert.ok(T.base.every((r, i) => r.accuracy > PASS[i]));
  assert.equal(V['margin-last'], (T.base[10].accuracy - PASS[10]).toFixed(3));
  assert.deepEqual([V['pass-lo'], V['pass-hi']], ['0.676', '0.719']);
  assert.deepEqual([V['d-last'], V['quiz-left']], ['0.88', '0.12']);
  // Speed 0: nothing moves; accuracy range quoted, no alarm.
  assert.deepEqual([V['still-lo'], V['still-hi'], V['still-psi-max']], ['0.780', '0.800', '0.04']);
  assert.equal(S.alarmWeek(T.still), null);
  // Labels never depend on the speed.
  for (let w = 0; w < DRIFT_WEEKS; w++) assert.deepEqual(B[w].map((r) => r.fail), batchesAt(0)[w].map((r) => r.fail));
  const s2 = beforeFold(stepText(2));
  assert.match(s2, /Look at the cyan line \(speed where it starts\): it wobbles, but the last/);
  assert.match(s2, /Accuracy needs the answers \(who failed\), which arrive after the inputs\./);
  assert.match(s2, /Note: at speed 0 accuracy stays between/);
  assert.match(beforeFold(stepText(1)), /Look at week 1 \(drift speed where it starts\)/);
  assert.doesNotMatch(html, /\b(steady|steadily|smooth|smoothly)\b/i);
});

test('alarm week quoted equals ALARM_WEEK at the default speed', () => {
  assert.equal(S.alarmWeek(T.base), ALARM_WEEK);
  assert.equal(V['alarm-week'], String(ALARM_WEEK));
  assert.equal(V['psi-alarm'], String(PSI_ALARM));
  assert.equal(PSI_ALARM, 0.2);
  // The week before is below the line; week 5's three inputs, the quiz's the largest.
  assert.ok(T.base[ALARM_WEEK - 2].psiMax < PSI_ALARM);
  assert.deepEqual([V['alarm-quiz'], V['alarm-attendance'], V['alarm-hours']], ['0.231', '0.171', '0.105']);
  // "From week 3 on, the quiz score's."
  assert.deepEqual(T.base.map(S.topInput), ['attendance', 'attendance', ...Array(9).fill('quiz')]);
  assert.equal(V['top-from'], '3');
  // Speed 0 gives no alarm (and nor does 0.02); faster drift alarms no later.
  const weeks = S.SPEEDS.map((sp) => S.alarmWeek(S.timeline('base', sp)));
  assert.deepEqual(weeks, [null, null, 10, 7, 5, 4, 3, 3, 3]);
  // Link only: PSI stays low while accuracy falls (an aggregate pin).
  assert.ok(T.link.every((r) => r.psiMax < PSI_ALARM / 1.5));
  assert.deepEqual([V['link-psi-max'], V['link-first'], V['link-last']], ['0.10', '0.788', '0.738']);
  assert.ok(S.lastMean(T.link) < S.firstMean(T.link) - 0.04);
  const s3 = beforeFold(stepText(3));
  assert.match(s3, /At the starting speed, PSI first reaches it in week <span data-value="alarm-week">5<\/span>, before that week's answers are in\./);
  assert.match(s3, /a rule of thumb, not a law/);
  assert.match(s3, /The inputs arrive with the students, so they can be checked at once\./);
  assert.match(s3, /Note: PSI sees only inputs\. With the push off and only the link moving, the inputs move a little: PSI stays below the line while accuracy falls/);
  assert.match(s3, /The lower panel shows the largest of the three inputs' PSI/);
});

test('retrain recovers as quoted', () => {
  const gain = S.retrainGain(T.base, T.retr, S.K_START);
  assert.equal(gain.above, gain.weeks);
  assert.equal(gain.weeks, 7);
  assert.deepEqual([V['re-acc-k'], V['no-acc-k'], V['re-gain'], V['re-acc-last'], V['re-alarm']], ['0.780', '0.735', '0.035', '0.733', '8']);
  // Weeks before the retrain are the same as without.
  assert.deepEqual(T.retr.slice(0, S.K_START - 1), T.base.slice(0, S.K_START - 1));
  // PSI drops back after the retrain and crosses again in week 8.
  assert.ok(T.retr[S.K_START - 1].psiMax < PSI_ALARM);
  assert.equal(S.alarmWeek(T.retr, S.K_START), 8);
  // Retrain at week 2: little gain, ahead in only 7 of 10 weeks; printed to 4 places because
  // the mean is exactly 0.0025 (25 students in 10,000), a rounding edge at 3 places.
  // Quoted as a count of students (no rounding edge): 25 right answers over 10,000 students.
  assert.deepEqual([V['early-count'], V['early-total'], V['early-above'], V['early-weeks']], ['25', '10,000', '7', '10']);
  assert.equal(S.retrainCount(T.base, T.early, S.K_MIN), Math.round(S.retrainGain(T.base, T.early, S.K_MIN).mean * 10 * DRIFT_N));
  for (const [, key, text] of spansIn(html)) assert.doesNotMatch(text, /\d\.\d{4}/, key);
  // At the starting speed every later slider week gains in every week from the retrain on.
  for (const k of S.KS.filter((x) => x >= 3)) {
    const g = S.retrainGain(T.base, S.timeline('retrain', S.SPEED_START, k), k);
    assert.equal(g.above, g.weeks, `k ${k}`);
    assert.ok(g.mean > S.retrainGain(T.base, T.early, 2).mean);
  }
  assert.deepEqual([V['k-from'], V['k-to'], V['retrain-n'], V['window']], ['3', '4', '2,000', '2']);
  // Step 5's marks: week 5 fires (old data), the retrain follows, then weeks 8–11 fire.
  const marks = S.checkMarks(T.base, T.retr, S.K_START);
  assert.deepEqual(marks.filter((m) => m.alarm).map((m) => m.week), [5, 8, 9, 10, 11]);
  const s4 = beforeFold(stepText(4));
  assert.match(s4, /Look at the violet dashed lines, sliders where they start/);
  assert.match(s4, /and it stays above it every week to week/);
  assert.match(beforeFold(stepText(5)), /Sliders where they start, week <span data-value="alarm-week">5<\/span> fires and the model is retrained; the checks fire again from week <span data-value="re-alarm">8<\/span>\./);
});

test('the realised input shifts are quoted as measured', () => {
  // The knob pushes every student 0.88 spreads by week 11; the averages move by other amounts.
  const m = S.meanShift(B, S.LAST_WEEK);
  assert.deepEqual([V['shift-hours'], V['shift-attendance'], V['shift-quiz'], V['d-last']], ['0.68', '0.78', '1.13', '0.88']);
  assert.ok(m.quiz > 0.88 + 0.2 && m.hours < 0.88 - 0.15 && m.attendance < 0.88 - 0.05);
  // Large n, per week: the quiz average rises faster than the push, hours slower (not a seed accident).
  const bigN = (speed, kind) => (kind === 'link' ? linkOnlyBatches : weeklyBatches)({ weeks: 3, speed, seed: 7, n: 100000 });
  const big = bigN(S.SPEED_START, 'both');
  const big0 = bigN(0, 'both');
  const perWeek = S.meanShift(big, 2, big0);
  assert.ok(perWeek.quiz / 2 > S.SPEED_START * 1.2, `quiz ${perWeek.quiz}`);
  assert.ok(perWeek.hours / 2 < S.SPEED_START * 0.8, `hours ${perWeek.hours}`);
  // Link only: the inputs as a whole move (quiz up, hours down, attendance not at all), and
  // PSI is higher than with no drift, but stays below the alarm line.
  const l = S.meanShift(S.batchesFor(S.SPEED_START, 'link'), S.LAST_WEEK);
  assert.deepEqual([V['link-quiz-up'], V['link-hours-down']], ['0.28', '0.18']);
  assert.equal(l.attendance, 0);
  const bigL = S.meanShift(bigN(S.SPEED_START, 'link'), 2, big0);
  assert.ok(bigL.quiz > 0.02 && bigL.hours < -0.01, JSON.stringify(bigL));
  assert.ok(Math.max(...T.link.map((r) => r.psiMax)) > 2 * Math.max(...T.still.map((r) => r.psiMax)));
  assert.ok(T.link.every((r) => r.psiMax < PSI_ALARM));
  const s2 = beforeFold(stepText(2));
  assert.match(s2, /every student's inputs are pushed up <span data-value="speed">0\.08<\/span> of a spread a week/);
  assert.doesNotMatch(html, /average rises|averages moved up|averages left where they were/);
  assert.match(beforeFold(stepText(3)), /With the push off and only the link moving, the inputs move a little: PSI stays below the line/);
  assert.match(html, /only failing students' quiz and hours move with the link, so the inputs as a whole move a little/);
  // M1: the quiz-is-largest remark is anchored to the starting speed.
  assert.match(stepText(3), /At the starting speed the largest PSI is the quiz score's from week/);
  assert.doesNotMatch(beforeFold(stepText(3)), /quiz score's from week/);
  // M5: the analogy matches the git-ci lesson (checks started by a push).
  assert.match(beforeFold(stepText(5)), /started by a schedule instead of a push/);
});

// Every value nudged by 1 ± 1e-12, with its own sign.
const uneven = (x, rng) => x * (1 + (rng() < 0.5 ? -1 : 1) * 1e-12);
const nudgedBatches = (batches, seed, eps = 1e-12) => {
  const rng = M.mulberry32(seed);
  return batches.map((rows) => rows.map((r) => {
    const o = { ...r };
    for (const f of FEATURES) o[f] = r[f] * (1 + (rng() < 0.5 ? -1 : 1) * eps);
    return o;
  }));
};
test('quoted numbers are browser-stable', () => {
  void uneven;
  const run = (seed, eps, perturb) => {
    const tl = (b, k) => driftTimeline(b, { retrainAt: k, perturb });
    const b = nudgedBatches(B, seed, eps);
    const L = nudgedBatches(linkOnlyBatches({ weeks: DRIFT_WEEKS, speed: S.SPEED_START, seed: DRIFT_SEED, n: DRIFT_N }), seed + 1, eps);
    const still = nudgedBatches(batchesAt(0), seed + 2, eps);
    return S.pageValues({ base: tl(b, null), retr: tl(b, S.K_START), still: tl(still, null), early: tl(b, S.K_MIN), link: tl(L, null) }, PASS, { drift: b, link: L, still });
  };
  for (const [seed, perturb] of [[1, 1 + 1e-12], [2, 1 - 1e-12]]) {
    const W = run(seed, 1e-12, perturb);
    for (const key of Object.keys(V)) assert.equal(W[key], V[key], key);
  }
  // The check can fail: a large nudge moves quoted numbers.
  const big = run(3, 0.05, 1.3);
  assert.ok(Object.keys(V).some((key) => big[key] !== V[key]));
});

function fakeDom() {
  S.clearCache();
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
  const crank = (max = 5000) => { let k = 0; while (frames.length && k++ < max) frames.shift()(); return k; };
  const svg = make('svg');
  svg.ownerDocument = doc;
  const controls = make('div');
  return { svg, controls, spans, crank, frames };
}
const walk = (n, out = []) => { out.push(n); for (const c of n.children) walk(c, out); return out; };
const texts = (svg) => walk(svg).filter((n) => n.tag === 'text').map((n) => n.textContent);
const cleanup = () => { delete globalThis.document; delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame; };
const span = (spans, k) => spans.find((s) => s.dataset.value === k).textContent;
const controlsOf = (controls) => {
  const [labS, labK, bar] = controls.children;
  return { inS: labS.children[1], outS: labS.children[2], inK: labK.children[1], outK: labK.children[2], labS, labK, resetBtn: bar.children[0] };
};

test('direct load of step 4 shows the retrained line', () => {
  for (const reduced of [false, true]) {
    const { svg, controls, crank, spans } = fakeDom();
    const stage = S.createStage(svg, { controls, reduced });
    stage.show(3);
    crank();
    assert.match(svg.attrs['aria-label'], /Retrained at week 5 on weeks 3 to 4: week 5 0\.780/);
    assert.match(svg.attrs['aria-label'], /Its PSI reaches 0\.2 again in week 8/);
    assert.ok(texts(svg).includes('retrain'));
    assert.ok(texts(svg).some((t) => /violet dashed: retrained/.test(t)));
    assert.equal(span(spans, 're-gain'), V['re-gain']);
    for (const k of Object.keys(V)) assert.equal(span(spans, k), V[k], k);
    cleanup();
  }
});

test('stage: steps, sliders and work in small pieces', () => {
  const { svg, controls, crank, spans } = fakeDom();
  const said = [];
  const stage = S.createStage(svg, { controls, reduced: false, announce: (t) => said.push(t) });
  assert.equal(stage.count, 5);
  const c = controlsOf(controls);
  stage.show(0);
  // Nothing heavy in the first task.
  assert.equal(stage.work().pieces, 0);
  assert.match(svg.attrs['aria-label'], /being worked out/);
  assert.equal(c.labS.style.display, 'none');
  assert.equal(span(spans, 'acc-w1'), '');
  crank();
  assert.match(svg.attrs['aria-label'], /^Week 1 at drift speed 0\.08: the model is right about 0\.780 of the students; saying "pass" for everyone would be right about 0\.700/);
  assert.equal(span(spans, 'acc-w1'), '0.780');
  stage.show(1);
  assert.equal(c.labS.style.display, '');
  assert.equal(c.labK.style.display, 'none');
  assert.match(svg.attrs['aria-label'], /weeks 1 to 11: 0\.780, 0\.778/);
  stage.show(2);
  assert.match(svg.attrs['aria-label'], /first reaches 0\.2 in week 5/);
  assert.ok(texts(svg).includes('first alarm: week 5'));
  stage.show(4);
  assert.equal(c.labK.style.display, '');
  assert.match(svg.attrs['aria-label'], /Weekly checks: week 1 fine.*week 5 alarm, week 6 fine.*week 8 alarm/);
  assert.equal(texts(svg).filter((t) => t === '!').length, 5);
  // Speed 0 on the slider: no alarm, said in the picture.
  c.inS.value = '0';
  c.inS.handlers.input();
  stage.show(2);
  crank();
  assert.match(svg.attrs['aria-label'], /No week reaches the alarm line/);
  assert.ok(texts(svg).some((t) => /no week reaches 0\.2/.test(t)));
  // Sliders snap and clamp.
  c.inS.value = '0.091';
  c.inS.handlers.input();
  assert.equal(c.outS.textContent, '0.10');
  c.inS.value = '5';
  c.inS.handlers.input();
  assert.equal(c.outS.textContent, '0.16');
  c.inK.value = '1';
  c.inK.handlers.input();
  assert.equal(c.outK.textContent, '2');
  c.resetBtn.handlers.click();
  assert.equal(c.outS.textContent, '0.08');
  assert.equal(c.outK.textContent, '5');
  assert.match(said.at(-1), /Drift speed 0\.08, retrain at week 5/);
  // Pieces stay small: none over 50 ms here (the browser's budget is the loop's 8 ms).
  for (const kind of ['base', 'retrain']) {
    const g = S.jobSteps(kind, 0.14, kind === 'retrain' ? 9 : null);
    for (let s; ;) {
      const t0 = performance.now();
      s = g.next();
      assert.ok(performance.now() - t0 < 50, 'piece under 50 ms');
      if (s.done) break;
    }
  }
  cleanup();
});

test('changing a control resets the run', () => {
  const { svg, controls, crank, frames } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: false });
  const c = controlsOf(controls);
  stage.show(3);
  // Move to a speed nobody has worked out yet, run a few frames, then change it mid-work.
  c.inS.value = '0.06';
  c.inS.handlers.input();
  for (let i = 0; i < 3 && frames.length; i++) frames.shift()();
  assert.ok(stage.work().running.some((k) => k.includes('0.06')), 'work part-way for 0.06');
  c.inS.value = '0.1';
  c.inS.handlers.input();
  // The 0.06 work is thrown away, and the picture says it is working on the new speed.
  assert.ok(!stage.work().running.some((k) => k.includes('0.06')));
  assert.match(svg.attrs['aria-label'], /drift speed 0\.10/);
  crank();
  assert.match(svg.attrs['aria-label'], /^Drift speed 0\.10\./);
  assert.deepEqual(stage.work().running, []);
  // Same for the retrain week.
  c.inK.value = '9';
  c.inK.handlers.input();
  if (frames.length) frames.shift()();
  c.inK.value = '7';
  c.inK.handlers.input();
  assert.ok(!stage.work().running.some((k) => k.endsWith(' 9')));
  crank();
  assert.match(svg.attrs['aria-label'], /Retrained at week 7 on weeks 5 to 6/);
  cleanup();
});

test('slider ends render no NaN', () => {
  const bad = /NaN|Infinity|undefined|null/;
  const { svg, controls, crank } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: true });
  const c = controlsOf(controls);
  for (const sp of [0, S.SPEED_MAX]) {
    for (const k of [S.K_MIN, S.LAST_WEEK]) {
      c.inS.value = String(sp);
      c.inS.handlers.input();
      c.inK.value = String(k);
      c.inK.handlers.input();
      for (let i = 0; i < 5; i++) {
        stage.show(i);
        crank();
        for (const t of texts(svg)) assert.doesNotMatch(t, bad, `${sp} ${k} step ${i + 1}: ${t}`);
        assert.doesNotMatch(svg.attrs['aria-label'], bad);
        assert.doesNotMatch(svg.attrs['aria-label'], /being worked out/);
        for (const n of walk(svg)) for (const v of Object.values(n.attrs)) assert.doesNotMatch(v, /NaN|Infinity/);
      }
    }
  }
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
  // The text never follows a slider: the only fill is pageValues() at the starting settings.
  assert.equal((src.match(/fill\(pageValues\(\)\)/g) || []).length, 1);
  assert.equal((src.match(/fill\(/g) || []).length, 1); // fillText's call only
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 5);
  assert.match(html, /<title>When the world changes · ML Explorer<\/title>/);
  assert.match(html, /<h1>When the world changes<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="drift">/);
  assert.match(html, /Level 8 · In practice/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/drift\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/drift\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/ml-project\/">Next lesson: A project, start to finish →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /Why can the input monitor warn before accuracy can be measured\?/);
  assert.match(html, /PSI stays low but accuracy falls\. What could have changed\?/);
  assert.equal((html.match(/"fails" as the positive class/g) || []).length, 1);
  assert.match(beforeFold(stepText(1)), /"fails" as the positive class/);
  assert.match(beforeFold(stepText(1)), /href="\/ml\/logistic-regression\/"/);
  assert.match(beforeFold(stepText(5)), /<a href="\/ml\/git-ci\/">Automatic checks<\/a>/);
  assert.match(beforeFold(stepText(5)), /so it can run by itself every week/);
  // Quiz answers backed by step text.
  assert.match(beforeFold(stepText(3)), /The inputs arrive with the students/);
  assert.match(beforeFold(stepText(2)), /which arrive after the inputs/);
  assert.match(beforeFold(stepText(3)), /PSI sees only inputs/);
  // Anchors: every step quoting start-setting numbers says so.
  assert.match(beforeFold(stepText(1)), /drift speed where it starts/);
  assert.match(beforeFold(stepText(2)), /speed where it starts/);
  assert.match(beforeFold(stepText(3)), /At the starting speed/);
  assert.match(beforeFold(stepText(4)), /sliders where they start/);
  assert.match(beforeFold(stepText(5)), /Sliders where they start/);
  // Controls named as on the page.
  assert.match(beforeFold(stepText(2)), /The "drift speed" slider/);
  assert.match(src, /slider\('drift speed'/);
  assert.match(beforeFold(stepText(4)), /The "retrain at week" slider/);
  assert.match(src, /slider\('retrain at week'/);
  // Labels arrive later: retraining needs them in, a simplification said in the fold.
  assert.match(beforeFold(stepText(4)), /once their answers are in/);
  assert.match(stepText(4), /a simplification/);
  // Maths: the PSI formula, rendered.
  assert.match(html, /class="katex"/);
  assert.match(stepText(3), /data-tex="\\text\{PSI\} = \\sum_\{i=1\}\^\{10\} \(a_i - e_i\)\\,\\ln\\frac\{a_i\}\{e_i\}"/);
  // Further reading.
  assert.match(html, /Quiñonero-Candela, Sugiyama, Schwaighofer &amp; Lawrence \(eds\), <em>Dataset Shift in Machine Learning<\/em>, The MIT Press, 2008/);
  // The forward line is last in step 5's text.
  const s5 = beforeFold(stepText(5));
  assert.ok(s5.lastIndexOf('<p>') === s5.indexOf('<p>The next lesson, "A project, start to finish"'));
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|decides?|understands?|feels?|believes?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  const banned = new RegExp(['git' + 'hub', '\\bpages\\b(?!\\.dev)', '\\bactions\\b', 'scratch' + 'pad', 'cl' + 'aude'].join('|'), 'i');
  assert.doesNotMatch(html + src, banned);
  assert.doesNotMatch(plainText(body), /\bsteady\b|\bsmooth/i);
  for (let n = 1; n <= 5; n++) {
    const t = beforeFold(stepText(n)).replace(/<h2>[\s\S]*?<\/h2>/, '').replace(/<[^>]+>/g, ' ');
    const words = (t.match(/\S+/g) || []).filter((w) => /\w/.test(w)).length;
    assert.ok(words <= 110, `step ${n}: ${words} words`);
  }
});
