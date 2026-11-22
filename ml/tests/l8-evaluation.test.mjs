import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  N_TEST, BOOT_B, BOOT_SEED, pageData, students, predict, auc, bootstrap, rocCurve, prCurve,
} from '../assets/practice.js';
import * as S from '../evaluation/stage.js';

const html = readFileSync(new URL('../evaluation/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../evaluation/stage.js', import.meta.url), 'utf8');
const stepText = (n) => {
  const from = html.indexOf(`id="step-${n}"`);
  const to = n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  return html.slice(from, to);
};
const spansIn = (part) => [...part.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
const num = (s) => Number(String(s).replace('−', '-').replace(/,/g, '').replace('%', ''));
const LAST = S.SHARES.length - 1;

// The bootstrap is worked out once for the whole file.
const D = S.lessonData();
const BOOT = bootstrap(D.y, D.pA, D.pB, { B: BOOT_B, seed: BOOT_SEED });

test('always-passes accuracy equals 1 − failShare and recall 0', () => {
  // The main story, against practice.js: at 2% fails always "passes" scores 98.0% (the literal).
  assert.equal(S.pageValues()['acc-2'], '98.0%');
  for (const s of S.SHARES) {
    const a = S.alwaysPasses(s);
    const b = S.balanceSet(s);
    assert.equal(b.k, Math.round(s * S.BALANCE_N));
    assert.equal(b.y.reduce((u, v) => u + v, 0), b.k, 'the share is exact');
    assert.ok(Math.abs(a.accuracy - (1 - s)) < 1e-12, `share ${s}`);
    assert.equal(a.recall, 0);
    assert.equal(a.tp, 0);
    assert.equal(a.precision, null, 'nobody flagged: precision undefined');
    // The same as flagging nobody with the real scores.
    const r = S.ratesAt(b.y, b.p, Infinity);
    assert.deepEqual([r.tp, r.fp, r.fn, r.tn], [a.tp, a.fp, a.fn, a.tn]);
    assert.equal(r.precision, null);
  }
  // Accuracy climbs at every stop of the slider.
  for (let i = 1; i < S.SHARES.length; i++) assert.ok(S.alwaysPasses(S.SHARES[i]).accuracy > S.alwaysPasses(S.SHARES[i - 1]).accuracy);
  // The balance pools come from students() with the stated seeds, scored by model B.
  const fails = students({ n: S.BALANCE_N / 2, seed: S.BALANCE_SEED, failShare: 1 });
  const passes = students({ n: S.BALANCE_N, seed: S.BALANCE_SEED + 1, failShare: 0 });
  assert.ok(fails.every((r) => r.fail === 1) && passes.every((r) => r.fail === 0));
  assert.deepEqual(D.poolFails, predict(pageData().model, fails));
  // Step 1's note: at 2% the trained model has lower accuracy but catches 20 of 40; from 10%
  // down (and only there) always "passes" has the higher accuracy.
  const v = S.pageValues();
  const b2 = S.balanceSet(S.SHARES[LAST]);
  const m2 = S.ratesAt(b2.y, b2.p, S.T_START);
  assert.ok(m2.accuracy < S.alwaysPasses(S.SHARES[LAST]).accuracy);
  assert.equal(v['model-acc-2'], '92.7%');
  assert.equal(v['model-caught-2'], '20');
  assert.equal(v['k-2'], '40');
  assert.equal(v['cross-share'], '10%');
  // The note names the threshold its numbers hold at (the crossover moves with t).
  assert.equal(S.T_START, 0.5);
  const note = stepText(1).slice(stepText(1).indexOf('Note:'));
  assert.match(note, /at least <span data-value="t-start">0\.5<\/span>, scores <span data-value="model-acc-2">/);
  assert.match(note, /At that threshold, always "passes" has the higher accuracy from <span data-value="cross-share">/);
  for (const s of S.SHARES) {
    const b = S.balanceSet(s);
    const better = S.alwaysPasses(s).accuracy > S.ratesAt(b.y, b.p, S.T_START).accuracy;
    assert.equal(better, s <= 0.1, `share ${s}`);
  }
});

test('step 2 and 3 stories: one threshold, then lowering it', () => {
  const v = S.pageValues();
  assert.equal(D.y.length, N_TEST);
  const r = S.ratesAt(D.y, D.pB, 0.5);
  assert.deepEqual([r.tp, r.fn, r.fp, r.tn], [62, 65, 26, 247]);
  assert.equal(v['rec-50'], (62 / 127).toFixed(2));
  assert.equal(v['prec-50'], (62 / 88).toFixed(2));
  assert.equal(v['fpr-50'], (26 / 273).toFixed(2));
  // The maths fold's rounded sums.
  assert.equal(v['flag-50'], String(r.tp + r.fp));
  // Lowering t: recall rises or stays put, and on this test set precision never rises.
  for (let k = 18; k >= 1; k--) {
    const hi = S.ratesAt(D.y, D.pB, (k + 1) * 0.05), lo = S.ratesAt(D.y, D.pB, k * 0.05);
    assert.ok(lo.tpr >= hi.tpr, `recall at ${k * 0.05}`);
    assert.ok(lo.precision <= hi.precision + 1e-12, `precision at ${k * 0.05}`);
  }
  // Step 3: from 0.5 down to 0.3 the dot moves up and right.
  const low = S.ratesAt(D.y, D.pB, S.T_LOW);
  assert.ok(low.tpr > r.tpr && low.fpr > r.fpr);
  assert.deepEqual([v['rec-low'], v['fpr-low']], ['0.71', '0.22']);
  // The ROC curve runs from (0, 0) to (1, 1) and the dot for t lies on it.
  const roc = rocCurve(D.y, D.pB);
  assert.deepEqual([roc[0].fpr, roc[0].tpr], [0, 0]);
  assert.deepEqual([roc.at(-1).fpr, roc.at(-1).tpr], [1, 1]);
  const t0 = roc.find((p) => p.t !== null && p.t >= 0.5 && roc[roc.indexOf(p) + 1].t < 0.5);
  assert.deepEqual([t0.fpr, t0.tpr], [r.fpr, r.tpr]);
});

test('auc quoted equals auc()', () => {
  const v = S.pageValues();
  const a = auc(D.y, D.pB);
  assert.equal(v['auc-b'], a.toFixed(3));
  assert.equal(v['auc-b'], '0.828');
  const pc = S.pairCounts(D.y, D.pB);
  assert.equal(pc.pairs, 127 * 273);
  assert.equal(v['pairs'], '34,671');
  assert.equal(v['wins'], '28,711');
  assert.ok(Math.abs(pc.wins - 28711) < 1e-6);
  // "Model B's scores here have none" (ties); model A's do have ties, so the text names B.
  assert.match(stepText(4), /model B's scores here have none/);
  assert.ok(new Set(D.pA).size < D.pA.length);
  assert.equal(new Set(D.pB).size, D.pB.length);
  // Brute force: the share of (fail, pass) pairs where the fail scores higher.
  let w = 0;
  D.y.forEach((yi, i) => { if (yi) D.y.forEach((yj, j) => { if (!yj) w += D.pB[i] > D.pB[j] ? 1 : D.pB[i] === D.pB[j] ? 0.5 : 0; }); });
  assert.equal(w, 28711);
  // The shaded area (trapezium rule under the ROC points) is the same number.
  const roc = rocCurve(D.y, D.pB);
  let area = 0;
  for (let i = 1; i < roc.length; i++) area += (roc[i].fpr - roc[i - 1].fpr) * (roc[i].tpr + roc[i - 1].tpr) / 2;
  assert.ok(Math.abs(area - a) < 1e-12);
  // AUC 0.5 for random scores, on average.
  assert.equal(S.pairCounts([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]).auc, 0.5);
});

test('pr moves more than roc as fails get rare', () => {
  const v = S.pageValues();
  const at = (s) => {
    const b = S.balanceSet(s);
    return { auc: auc(b.y, b.p), r: S.ratesAt(b.y, b.p, S.T_START), pr: prCurve(b.y, b.p) };
  };
  const lo = at(S.SHARES[0]), hi = at(S.SHARES[LAST]);
  assert.deepEqual([v['auc-bal-50'], v['auc-bal-2']], ['0.814', '0.824']);
  assert.deepEqual([v['prec-bal-50'], v['prec-bal-2']], ['0.86', '0.14']);
  assert.deepEqual([v['tpr-bal-50'], v['tpr-bal-2'], v['fpr-bal-50'], v['fpr-bal-2']], ['0.42', '0.50', '0.07', '0.06']);
  // ROC barely moves: AUC changes by under 0.02. PR drops: precision at t falls by over 0.5.
  assert.ok(Math.abs(hi.auc - lo.auc) < 0.02);
  assert.ok(lo.r.precision - hi.r.precision > 0.5);
  // The dot hardly moves on the ROC plot.
  assert.ok(Math.abs(hi.r.fpr - lo.r.fpr) < 0.02);
  // "The PR curve drops": at every recall level reached, the best precision is lower at 2%.
  const best = (pr, rec) => Math.max(...pr.filter((p) => p.recall >= rec && p.precision !== null).map((p) => p.precision));
  for (const rec of [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) assert.ok(best(hi.pr, rec) < best(lo.pr, rec), `recall ${rec}`);
  // At every share, the AUC stays within 0.03 of the 50% one.
  for (const s of S.SHARES) assert.ok(Math.abs(at(s).auc - lo.auc) < 0.03, `share ${s}`);
  assert.equal(v['passes-2'], '1,960');
});

test('bootstrap interval quoted equals bootstrap()', () => {
  const b = S.makeBootBuilder();
  assert.equal(b.total, BOOT_B);
  while (!b.done()) b.step(37);
  const res = b.result();
  assert.deepEqual(res.diffs, BOOT.diffs);
  assert.equal(res.lo, BOOT.lo);
  assert.equal(res.hi, BOOT.hi);
  assert.equal(res.skipped, BOOT.skipped);
  const v = S.bootValues(res);
  assert.deepEqual([v['boot-lo'], v['boot-hi'], v['boot-ahead'], v['boot-skipped']], ['−0.024', '0.046', '77%', '0']);
  // Direction: diffs are AUC_B − AUC_A; the observed difference is positive.
  const pv = S.pageValues();
  assert.equal(pv['auc-a'], auc(D.y, D.pA).toFixed(3));
  assert.equal(pv['auc-diff'], (auc(D.y, D.pB) - auc(D.y, D.pA)).toFixed(3));
  assert.equal(pv['auc-diff'], '0.013');
  // "It includes 0, so this test set cannot show that B is really better."
  assert.ok(BOOT.lo < 0 && BOOT.hi > 0);
  // Model A uses fewer inputs than model B.
  assert.deepEqual(S.A_FEATURES, ['quiz']);
  assert.equal(D.modelA.features.length, 1);
  assert.equal(D.model.features.length, 3);
  // Every diff lands inside the histogram's range.
  assert.ok(BOOT.diffs.every((d) => d >= S.HIST_LO && d < S.HIST_HI));
  assert.equal(S.histogram(BOOT.diffs).reduce((u, c) => u + c, 0), BOOT.diffs.length);
  for (const [key, val] of Object.entries(v)) {
    const spans = spansIn(html).filter((m) => m[1] === key);
    assert.ok(spans.length > 0, `page shows ${key}`);
    for (const m of spans) assert.equal(m[2], val, key);
  }
});

test('resamples with one class are skipped and counted', () => {
  // A tiny test set where some resamples hold one class only.
  const data = { y: [1, 0, 0], pA: [0.2, 0.5, 0.1], pB: [0.9, 0.3, 0.2] };
  const b = S.makeBootBuilder(data, { B: 200, seed: 3 });
  b.step(200);
  const res = b.result();
  const ref = bootstrap(data.y, data.pA, data.pB, { B: 200, seed: 3 });
  assert.ok(res.skipped > 0);
  assert.equal(res.skipped, ref.skipped);
  assert.equal(res.diffs.length + res.skipped, 200);
  assert.ok(res.diffs.every(Number.isFinite));
  assert.deepEqual(res.diffs, ref.diffs);
});

test('slider ends render no NaN', () => {
  const finiteOrNull = (x) => x === null || Number.isFinite(x);
  const tSteps = [];
  for (let k = 1; k <= 19; k++) tSteps.push(S.tidyT(k * 0.05));
  assert.deepEqual([tSteps[0], tSteps.at(-1)], [S.T_MIN, S.T_MAX]);
  for (const s of S.SHARES) {
    const b = S.balanceSet(s);
    for (const t of tSteps) {
      const r = S.ratesAt(b.y, b.p, t);
      for (const key of ['tpr', 'fpr', 'precision', 'accuracy']) assert.ok(finiteOrNull(r[key]), `${s} ${t} ${key}`);
      // Printed values never show NaN or Infinity: an undefined rate prints as a dash.
      for (const key of ['tpr', 'fpr', 'precision']) assert.doesNotMatch(S.rate(r[key]), /NaN|Infinity/);
    }
    for (const [x, y] of [...rocCurve(b.y, b.p)].map((p) => [p.fpr, p.tpr])) assert.ok(Number.isFinite(x) && Number.isFinite(y));
    const a = auc(b.y, b.p);
    assert.ok(Number.isFinite(a));
  }
  for (const t of tSteps) {
    const r = S.ratesAt(D.y, D.pB, t);
    for (const key of ['tpr', 'fpr', 'precision']) assert.doesNotMatch(S.rate(r[key]), /NaN|Infinity/);
  }
  assert.equal(S.rate(null), '—');
  // Nobody flagged: the stage says why next to the dash.
  assert.match(src, /\(nobody flagged\)/);
  // Slider snapping: no 0.15000000000000002, and clamped to the range.
  assert.equal(S.tidyT(0.15000000000000002), 0.15);
  assert.equal(S.tidyT(2), S.T_MAX);
  assert.equal(S.tidyT(0), S.T_MIN);
  assert.equal(S.T_START, 0.5);
  assert.equal(S.SHARES[S.SHARE_START], 0.5);
  assert.deepEqual([S.SHARES[0], S.SHARES[LAST]], [0.5, 0.02]);
});

test('direct load of step 6 shows the histogram', () => {
  const ctor = src.slice(src.indexOf('export function createStage'));
  // Nothing heavy before show(): the bootstrap is built on the first show of step 6, in
  // frames through createTrainLoop, and the replay arrives finished.
  const beforeShow = ctor.slice(0, ctor.indexOf('show(i)'));
  assert.doesNotMatch(beforeShow.replace(/function buildBoot[\s\S]*?\n  }\n/, ''), /bootstrap\(|builder\.step\(\d/);
  assert.match(ctor, /createTrainLoop\(/);
  const show = ctor.slice(ctor.indexOf('show(i)'));
  assert.match(show, /if \(i === 5\) \{[\s\S]*buildBoot\(\)/);
  assert.match(ctor, /onStop:[\s\S]*boot = builder\.result\(\);\s*replay\.finish\(\);/);
  // The replay starts at the end, so the finished histogram shows on arrival.
  const r = S.makeReplay();
  assert.equal(r.k, BOOT_B);
  // One builder step is one resample of 400 rows: a few dozen per 8 ms frame.
  const b = S.makeBootBuilder();
  const t0 = performance.now();
  b.step(20);
  assert.ok(performance.now() - t0 < 50);
  // The histogram drawn part-way counts only the resamples shown.
  assert.equal(S.histogram(BOOT.diffs, 10).reduce((u, c) => u + c, 0), 10);
  // The page's text values (no bootstrap) are cheap enough for load.
  const t1 = performance.now();
  S.pageValues();
  assert.ok(performance.now() - t1 < 200);
});

test('grid counts read the same in the picture, its label and the text', () => {
  // The grid prints 1,960 at 2% fails; the picture's label says the same, with a comma.
  assert.match(src, /missed \$\{big\(a\.fn\)\}, false alarms 0, cleared \$\{big\(a\.tn\)\}/);
  assert.equal(S.big(S.alwaysPasses(0.02).tn), '1,960');
});

test('changing a control resets the run', () => {
  const r = S.makeReplay();
  r.reset();
  assert.equal(r.k, 0);
  r.advance(S.PER_TICK);
  assert.equal(r.k, S.PER_TICK);
  r.advance(1e6);
  assert.equal(r.k, BOOT_B);
  // Every control handler stops a running replay before it redraws, and show() stops it too.
  for (const name of ["shareInput.addEventListener('input'", "tInput.addEventListener('input'", "resetBtn.addEventListener('click'"]) {
    const h = src.slice(src.indexOf(name));
    assert.match(h.slice(0, 200), /stopRun\(\);/, name);
  }
  assert.match(src.slice(src.indexOf('show(i)')), /^show\(i\) \{\s*stopRun\(\);\s*if \(loop\) loop\.pause\(\);/);
  assert.match(src.slice(src.indexOf("resetBtn.addEventListener('click'")).slice(0, 200), /replay\.reset\(\)/);
  // Reduced motion: Run jumps to the end.
  assert.match(src, /if \(j === null \|\| reduced\) replay\.finish\(\);/);
  // Run waits for the finished bootstrap, and says why.
  assert.match(src, /runBtn\.disabled = !boot;/);
  assert.match(src, /aria-describedby', 'evaluation-why'/);
});

test('quoted numbers survive tiny float changes', () => {
  // Scores come through exp: nudge every fitted weight by 1 ± 1e-12, unevenly, and check that
  // no quoted number moves.
  const tweak = (m) => ({ ...m, w0: m.w0 * (1 + 1e-12), w: m.w.map((x, j) => x * (1 + (j % 2 ? -1 : 1) * (j + 1) * 1e-12)) });
  const d2 = S.lessonData(tweak);
  assert.notDeepEqual(d2.pB, D.pB);
  assert.deepEqual(S.pageValues(d2), S.pageValues());
  const b2 = bootstrap(d2.y, d2.pA, d2.pB, { B: BOOT_B, seed: BOOT_SEED });
  assert.deepEqual(S.bootValues(b2), S.bootValues(BOOT));
});

test('page values are computed and match the page', () => {
  const v = { ...S.pageValues(), ...S.bootValues(BOOT) };
  assert.equal(v['bal-n'], '2,000');
  assert.equal(v['n-test'], '400');
  assert.equal(v['fails-test'], '127');
  assert.equal(v['boot-b'], '1,000');
  assert.equal(v['boot-seed'], '21');
  assert.equal(v['bal-seed'], '30');
  // Training: each student fails with chance 0.3 (students()' default); the sample's share is quoted.
  assert.deepEqual(D.train, students({ n: 600, seed: 8 }));
  assert.deepEqual(students({ n: 600, seed: 8 }), students({ n: 600, seed: 8, failShare: S.TRAIN_FAIL_CHANCE }));
  assert.equal(v['train-fail'], `${(100 * D.train.filter((r) => r.fail).length / 600).toFixed(1)}%`);
  assert.equal(v['train-fail'], '27.3%');
  // Step 5 says why its AUC differs from step 4's.
  assert.match(stepText(5), /not step 4's <span data-value="n-test">400<\/span>, so the AUC differs a little/);
  assert.notEqual(v['auc-bal-50'], v['auc-b']);
  const spans = spansIn(html);
  assert.ok(spans.length >= 60);
  for (const [, key, text] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(text, v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 6);
  assert.match(html, /<title>Choosing a metric · ML Explorer<\/title>/);
  assert.match(html, /<h1>Choosing a metric<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="evaluation">/);
  assert.match(html, /Level 8 · In practice/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/evaluation\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/evaluation\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/calibration\/">Next lesson: Do the probabilities mean what they say\? →<\/a>/);
  assert.match(stepText(2), /href="\/ml\/logistic-regression\/"/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /With 2% fails, why is 98% accuracy not good news here\?/);
  assert.match(html, /What does an AUC of 0\.5 mean\?/);
  // The positive class is said once, where accuracy is defined.
  assert.equal((html.match(/the positive class is "fails"/gi) || []).length, 1);
  assert.match(stepText(1), /the positive class is "fails"/i);
  // The plain cell names are tied once to TP, FN, FP and TN in step text.
  assert.match(stepText(2), /"caught" counts true positives \(TP\), "missed" false negatives \(FN\), "false alarm" false positives \(FP\) and "cleared" true negatives \(TN\)/);
  // Every series and the threshold dot are named in step text.
  assert.match(stepText(3), /cyan line/);
  assert.match(stepText(3), /dotted diagonal/);
  assert.match(stepText(3), /ringed dot/);
  assert.match(stepText(5), /Solid cyan lines[\s\S]*dashed violet lines/);
  assert.match(stepText(5), /ringed dot/);
  assert.match(stepText(6), /dashed lines mark the middle 95%/);
  // Model A's inputs are said in About the data too.
  assert.match(html, /model A is the same on the practice-quiz score alone/);
  // Further reading, checked against the Crossref record and the publisher's page.
  assert.match(html, /Fawcett, "An introduction to ROC analysis", <cite>Pattern Recognition Letters<\/cite> 27\(8\), 861–874 \(2006\)/);
  assert.match(html, /Efron &amp; Tibshirani, <cite>An Introduction to the Bootstrap<\/cite> \(Chapman &amp; Hall\)/);
  // Maths rendered.
  assert.match(html, /data-tex="\\text\{TPR\} = \\frac\{TP\}\{TP \+ FN\}/);
  assert.match(html, /data-tex="\\text\{FPR\} = \\frac\{FP\}\{FP \+ TN\}"/);
  assert.match(html, /data-tex="\\text\{AUC\} = \\Pr\(s\^\+ &gt; s\^-\)/);
  assert.match(html, /class="katex"/);
  // The forward line names the next lesson, after the last Note.
  const s6 = stepText(6);
  assert.ok(s6.indexOf('The next lesson, "Do the probabilities mean what they say?"') > s6.indexOf('Press "Run" to watch it build up.'));
  assert.doesNotMatch(s6.slice(0, s6.indexOf('<details')), /Note:/);
  // The picture spells the difference out in words.
  assert.match(src, /AUC of B − AUC of A/);
  assert.doesNotMatch(src.slice(src.indexOf('export function createStage')), /`AUC_B|'AUC_B/);
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|decides|understands?|feels?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  // Step text stays near the approved length.
  for (let n = 1; n <= 6; n++) {
    const part = stepText(n);
    const text = part.slice(0, part.includes('<details') ? part.indexOf('<details') : undefined)
      .replace(/<h2>[\s\S]*?<\/h2>/, '').replace(/<[^>]+>/g, ' ');
    const words = (text.match(/\S+/g) || []).filter((w) => /\w/.test(w)).length;
    assert.ok(words <= 115, `step ${n}: ${words} words`);
  }
});
