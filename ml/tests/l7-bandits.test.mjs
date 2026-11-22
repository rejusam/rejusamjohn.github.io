import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  BANDIT_MEANS, BANDIT_SD, BANDIT_STEPS, BANDIT_SEEDS,
  makeBandit, epsGreedyRun, averageRegret, stuckShare,
} from '../assets/rl.js';
import * as S from '../bandits/stage.js';

const html = readFileSync(new URL('../bandits/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../bandits/stage.js', import.meta.url), 'utf8');
const P = { means: BANDIT_MEANS, sd: BANDIT_SD, steps: BANDIT_STEPS, seeds: BANDIT_SEEDS };
const A = 0, B = 1, C = 2, D = 3;
const stepText = (n) => {
  const from = html.indexOf(`id="step-${n}"`);
  const to = n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  return html.slice(from, to);
};
const spansIn = (part) => [...part.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];

test('greedy run gets stuck on C (seed 11)', () => {
  assert.equal(S.GREEDY_SEED, 11);
  const run = S.runFor(0);
  assert.deepEqual(run, epsGreedyRun({ means: BANDIT_MEANS, sd: BANDIT_SD, eps: 0, steps: 500, seed: 11 }));
  // A three times, B three times, C four times, then D once at pull 11, then C.
  assert.deepEqual(run.choices.slice(0, 12), [A, A, A, B, B, B, C, C, C, C, D, C]);
  // Each switch happens exactly when the machine in use drops below 0, the start value
  // the untried machines still have; the next untried machine in A-to-D order wins.
  for (let t = 1; t <= 10; t++) {
    const prev = run.choices[t - 1];
    const below = run.estimates[t - 1][prev] < 0;
    assert.equal(run.choices[t] !== prev, below, `pull ${t + 1}`);
    if (below) assert.equal(run.choices[t], prev + 1);
  }
  // D's one pull pays -0.51 (the one literal), and D is never pulled again.
  assert.equal(run.rewards[10].toFixed(2), '-0.51');
  assert.equal(run.choices.filter((a) => a === D).length, 1);
  // C's estimate stays above D's -0.51 from pull 11 on.
  for (let t = 10; t < 500; t++) assert.ok(run.estimates[t][C] > run.estimates[t][D], `pull ${t + 1}`);
  assert.deepEqual(run.counts.at(-1), [3, 3, 493, 1]);
  // C is not the best machine; D is.
  assert.equal(BANDIT_MEANS.indexOf(Math.max(...BANDIT_MEANS)), D);
  // Every greedy run starts on A: all estimates start at 0 and a tie goes to the first.
  for (let seed = 1; seed <= 20; seed++) assert.equal(epsGreedyRun({ ...P, eps: 0, seed }).choices[0], A);
});

test('stuck share quoted equals stuckShare', () => {
  const v = S.stuckValues();
  assert.equal(v['stuck-0'], `${Math.round(100 * stuckShare({ ...P, eps: 0 }))}%`);
  assert.equal(v['stuck-0'], '82%');
  assert.equal(v['stuck-01'], `${(100 * stuckShare({ ...P, eps: 0.1 })).toFixed(1)}%`);
  assert.equal(v['stuck-01'], '12.5%');
  // "In most runs": more than half.
  assert.ok(stuckShare({ ...P, eps: 0 }) > 0.5);
  for (const [key, val] of Object.entries(v)) {
    const spans = spansIn(html).filter((m) => m[1] === key);
    assert.ok(spans.length > 0, `page shows ${key}`);
    for (const m of spans) assert.equal(m[2], val, key);
  }
});

test('hand pulls follow the seeded stream', () => {
  assert.equal(S.HAND_SEED, 23);
  const hand = S.makeHand();
  // Machine i draws from makeBandit(means, sd, HAND_SEED + i), its own stream.
  const ref = [0, 1, 2, 3].map((i) => makeBandit(BANDIT_MEANS, BANDIT_SD, 23 + i));
  const order = [A, D, A, D, B, C, C, A, D, B];
  const seen = [[], [], [], []];
  for (const i of order) {
    const r = hand.pull(i);
    assert.equal(r, ref[i].pull(i));
    seen[i].push(r);
    assert.equal(hand.cnt[i], seen[i].length);
    const avg = seen[i].reduce((s, x) => s + x, 0) / seen[i].length;
    assert.ok(Math.abs(hand.est[i] - avg) < 1e-12, 'estimate is the average so far');
    assert.deepEqual(hand.last, { i, r });
  }
  // The k-th pull of a machine pays the same whatever order the buttons are pressed in.
  const other = S.makeHand();
  other.pull(D); other.pull(D);
  assert.equal(other.est[D], (seen[D][0] + seen[D][1]) / 2);
  // Reset clears the estimates and counts and replays the same payouts.
  hand.reset();
  assert.deepEqual(hand.est, [0, 0, 0, 0]);
  assert.deepEqual(hand.cnt, [0, 0, 0, 0]);
  assert.equal(hand.last, null);
  assert.equal(hand.pull(A), seen[A][0]);
  // Step 1's story: A pays 2.18, D 0.75 (A looks better); then A -0.13 and D 1.96,
  // and D's estimate (1.36) ends above A's (1.03).
  const h = S.makeHand();
  const a1 = h.pull(A), d1 = h.pull(D);
  assert.ok(a1 > d1);
  const a2 = h.pull(A), d2 = h.pull(D);
  assert.ok(h.est[D] > h.est[A]);
  const v = S.pageValues();
  assert.equal(v['hand-a1'], S.f2(a1));
  assert.equal(v['hand-d1'], S.f2(d1));
  assert.equal(v['hand-a2'], S.f2(a2));
  assert.equal(v['hand-d2'], S.f2(d2));
  assert.equal(v['hand-qa2'], S.f2(h.est[A]));
  assert.equal(v['hand-qd2'], S.f2(h.est[D]));
  assert.deepEqual([v['hand-a1'], v['hand-d1'], v['hand-a2'], v['hand-d2'], v['hand-qa2'], v['hand-qd2']],
    ['2.18', '0.75', '−0.13', '1.96', '1.03', '1.36']);
  // The maths fold's update, worked with the rounded numbers it prints, rounds to the shown estimate.
  const shown = Number(v['hand-a1']) + (Number(v['hand-a2'].replace('−', '-')) - Number(v['hand-a1'])) / 2;
  assert.ok(Math.abs(shown - Number(v['hand-qa2'])) <= 0.005 + 1e-9);
});

test('changing a slider resets the run', () => {
  const s = S.makeSession();
  assert.equal(s.eps, S.EPS_DEFAULT);
  assert.equal(S.EPS_DEFAULT, 0.1);
  s.finish();
  assert.equal(s.k, 500);
  assert.deepEqual(s.run, S.runFor(0.1));
  s.setEps(0.3);
  assert.equal(s.k, 0, 'back to the start');
  assert.equal(s.eps, 0.3);
  assert.deepEqual(s.run, S.runFor(0.3));
  // Slider values are snapped to the 0.05 grid (no 0.15000000000000002).
  s.setEps(0.15000000000000002);
  assert.equal(s.eps, 0.15);
  s.advance(7);
  assert.equal(s.k, 7);
  s.advance(1000);
  assert.equal(s.k, 500);
  s.reset();
  assert.equal(s.k, 0);
  // The stage stops a running replay before it changes the session.
  const handler = src.slice(src.indexOf("epsInput.addEventListener('input'"));
  assert.match(handler.slice(0, 300), /stopRun\(\);[\s\S]*session\.setEps\(/);
  // Slider range: 0 to 0.5 in steps of 0.05.
  assert.equal(S.EPS_MAX, 0.5);
  assert.equal(S.EPS_STEP, 0.05);
  assert.match(src, /min: 0, max: EPS_MAX, step: EPS_STEP/);
});

test('step 3 story: a little exploring finds D', () => {
  const e = S.runFor(0.1);
  // D's first pull pays the same -0.51 as in the greedy run (its own stream).
  assert.equal(e.rewards[e.choices.indexOf(D)], S.runFor(0).rewards[10]);
  // "Random pulls give D more turns": D's second pull came when D's estimate was not the
  // highest, so it was a random pick, not a greedy one.
  const dPulls = e.choices.map((a, t) => (a === D ? t : -1)).filter((t) => t >= 0);
  const before = e.estimates[dPulls[1] - 1];
  assert.ok(before[D] < Math.max(...before));
  const c = e.counts.at(-1);
  assert.deepEqual(c, [20, 10, 34, 436]);
  const est = e.estimates.at(-1);
  assert.equal(est.indexOf(Math.max(...est)), D);
  // On this seed every epsilon from 0.05 to 0.5 ends with D pulled most, and D's count
  // falls from 443 to 290 as epsilon grows.
  let prev = Infinity;
  for (let k = 1; k <= 10; k++) {
    const counts = S.runFor(k * 0.05).counts.at(-1);
    assert.equal(counts.indexOf(Math.max(...counts)), D, `eps ${k * 0.05}`);
    assert.ok(counts[D] < prev);
    prev = counts[D];
  }
  // Slider ends: 0 gives the greedy run, 0.5 a finite, ordinary run.
  assert.deepEqual(S.runFor(0), epsGreedyRun({ ...P, eps: 0, seed: 11 }));
  assert.ok(S.runFor(0.5).estimates.at(-1).every(Number.isFinite));
  const v = S.pageValues();
  assert.equal(v['e01-d-pulls'], '436');
  assert.equal(v['e01-d-est'], '0.79');
  assert.equal(v['sweep-lo-d'], '443');
  assert.equal(v['sweep-hi-d'], '290');
});

test('regret read-outs equal averageRegret', () => {
  const b = S.makeRegretBuilder();
  assert.equal(b.total, 3 * BANDIT_SEEDS);
  while (!b.done()) b.step(37);
  const curves = b.curves();
  assert.deepEqual(curves.map((c) => c.eps), [0, 0.1, 0.5]);
  for (const c of curves) assert.deepEqual(c.mean, averageRegret({ ...P, eps: c.eps }));
  const v = S.regretValues(curves);
  const at = (eps, t) => averageRegret({ ...P, eps })[t - 1];
  assert.equal(v['regret-0'], at(0, 500).toFixed(1));
  assert.equal(v['regret-01'], at(0.1, 500).toFixed(1));
  assert.equal(v['regret-05'], at(0.5, 500).toFixed(1));
  assert.deepEqual([v['regret-0'], v['regret-01'], v['regret-05']], ['172.9', '63.7', '95.8']);
  // "Greedy's line is highest": at every pull, not only at 500.
  for (let t = 0; t < 500; t++) {
    assert.ok(curves[0].mean[t] >= curves[1].mean[t] && curves[0].mean[t] >= curves[2].mean[t], `pull ${t + 1}`);
  }
  // The story: at pull 500, eps 0 most, eps 0.5 next, eps 0.1 least.
  assert.ok(at(0, 500) > at(0.5, 500) && at(0.5, 500) > at(0.1, 500));
  // Over the last 100 pulls eps 0.5's line rises more than eps 0.1's.
  assert.equal(v['rise-05'], (at(0.5, 500) - at(0.5, 400)).toFixed(1));
  assert.equal(v['rise-01'], (at(0.1, 500) - at(0.1, 400)).toFixed(1));
  assert.deepEqual([v['rise-05'], v['rise-01']], ['16.9', '7.1']);
  // "pulls at random half the time, so its line keeps rising": the random pulls alone
  // add eps x (mean gap over the four machines) per pull on average, and the rise is at least that.
  const best = Math.max(...BANDIT_MEANS);
  const meanGap = BANDIT_MEANS.reduce((s2, m) => s2 + best - m, 0) / BANDIT_MEANS.length;
  assert.ok(at(0.5, 500) - at(0.5, 400) >= 100 * 0.5 * meanGap);
  // Regret never falls: every pull adds a gap of 0 or more.
  for (const c of curves) for (let t = 1; t < 500; t++) assert.ok(c.mean[t] >= c.mean[t - 1]);
  for (const [key, val] of Object.entries(v)) {
    const spans = spansIn(html).filter((m) => m[1] === key);
    assert.ok(spans.length > 0, `page shows ${key}`);
    for (const m of spans) assert.equal(m[2], val, key);
  }
});

test('step 5 story: the estimates against the hidden averages', () => {
  const e = S.runFor(0.1);
  const est = e.estimates.at(-1);
  const cnt = e.counts.at(-1);
  const err = est.map((q, i) => Math.abs(q - BANDIT_MEANS[i]));
  // D, pulled most, is closest; the others are further off.
  for (const i of [A, B, C]) assert.ok(err[D] < err[i]);
  assert.equal(cnt.indexOf(Math.max(...cnt)), D);
  const v = S.pageValues();
  assert.equal(v['mean-a'], '0.2');
  assert.equal(v['mean-b'], '0.5');
  assert.equal(v['mean-c'], '0.35');
  assert.equal(v['mean-d'], '0.8');
  assert.equal(v['few-lo'], String(Math.min(cnt[A], cnt[B], cnt[C])));
  assert.equal(v['few-hi'], String(Math.max(cnt[A], cnt[B], cnt[C])));
});

test('page values are computed and match the page', () => {
  const v = { ...S.pageValues(), ...S.stuckValues(), ...S.regretValues(S.regretCurves()) };
  assert.equal(v['steps'], '500');
  assert.equal(v['seeds'], '200');
  assert.equal(v['greedy-seed'], '11');
  assert.equal(v['hand-seed'], '23');
  assert.equal(v['hand-seed-last'], '26');
  assert.equal(v['greedy-d-reward'], '−0.51');
  assert.equal(v['greedy-d-at'], '11');
  assert.equal(v['greedy-c-pulls'], '493');
  assert.equal(v['eps-default'], '0.1');
  assert.equal(v['sd'], '1');
  assert.equal(v['q-start'], '0');
  assert.equal(v['eps-greedy'], '0');
  assert.equal(v['hand-update'], '2.18 + (−0.13 − 2.18)/2 = 1.03');
  // The curves are the slider's greedy end, its start and its top end.
  assert.deepEqual(S.CURVE_EPS, [0, S.EPS_DEFAULT, S.EPS_MAX]);
  // Estimates start at Q_START, as epsGreedyRun's default init: an unpulled machine stays there.
  assert.equal(S.Q_START, 0);
  assert.deepEqual(S.snapshot(S.runFor(0), 0).est, [0, 0, 0, 0]);
  const stuckOnA = epsGreedyRun({ ...P, eps: 0, seed: 2 });
  assert.deepEqual(stuckOnA.estimates.at(-1).slice(1), [0, 0, 0]);
  const spans = spansIn(html);
  assert.ok(spans.length >= 30);
  for (const [, key, text] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(text, v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  // The hidden averages appear only in step 5, its fold-free text, and About the data.
  for (const n of [1, 2, 3, 4]) assert.doesNotMatch(stepText(n), /data-value="mean-[abcd]"/, `step ${n}`);
});

test('regret curves wait for step 4 and are built in slices', () => {
  const ctor = src.slice(src.indexOf('export function createStage'));
  // Nothing heavy at load: no averageRegret, stuckShare or builder call before show().
  const beforeShow = ctor.slice(0, ctor.indexOf('show(i'));
  assert.doesNotMatch(beforeShow, /regretCurves\(\)|stuckValues\(\)|averageRegret\(|makeStuckBuilder\(\)/);
  assert.match(ctor, /createTrainLoop\(/);
  // The stuck shares are spread over short tasks too (inSlices, one seeded run per piece),
  // and the pieces give exactly stuckShare's numbers.
  assert.match(ctor.slice(ctor.indexOf('show(i')), /makeStuckBuilder\(\)[\s\S]*inSlices\(/);
  assert.doesNotMatch(ctor, /stuckValues\(\)/);
  const sb = S.makeStuckBuilder();
  assert.equal(sb.total, 2 * BANDIT_SEEDS);
  while (!sb.done()) sb.step(1);
  assert.deepEqual(sb.values(), { 'stuck-0': '82%', 'stuck-01': '12.5%' });
  // One builder step is one seeded run of 500 pulls: well under a millisecond.
  const b = S.makeRegretBuilder();
  const t0 = performance.now();
  b.step(50);
  assert.ok(performance.now() - t0 < 50);
  assert.equal(b.count(), 50);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 5);
  assert.match(html, /<title>Explore or exploit · ML Explorer<\/title>/);
  assert.match(html, /<h1>Explore or exploit<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="bandits">/);
  assert.match(html, /Level 7 · Reinforcement learning/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/bandits\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/bandits\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/discounting\/">Next lesson: Rewards now and later →<\/a>/);
  assert.match(html, /href="\/ml\/rl-basics\/"/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /Why does ε = 0 often stay on a worse machine\?/);
  assert.match(html, /What does regret measure\?/);
  // further reading, checked on the authors' page and the contents of their PDF
  assert.match(html, /Sutton &amp; Barto, <cite>Reinforcement Learning: An Introduction<\/cite> \(2nd ed\., MIT Press, 2018\), free online from the authors: Chapter 2, "Multi-armed Bandits"/);
  // maths rendered: the sample-average update and regret
  assert.match(html, /data-tex="Q_\{n\+1\} = Q_n \+ \\frac\{r - Q_n\}\{n\}"/);
  assert.match(html, /data-tex="[^"]*\\mu\^\* - \\mu_\{a_t\}/);
  assert.match(html, /class="katex"/);
  // the end note names both other ways to explore
  const step5 = stepText(5);
  assert.match(step5, /optimistic starting estimates/);
  assert.match(step5, /upper-confidence/);
  // the forward line quotes the next lesson's title, as every Level 7 lesson does
  assert.match(step5, /The next lesson, "Rewards now and later",/);
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|tries|decides|understands?|learns to love|feels?|curious|greedy for)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  assert.doesNotMatch(body, /aligned|honest|safe AI|casino|gambl/i);
});
