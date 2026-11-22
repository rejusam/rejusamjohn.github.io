import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  N_TEST, pageData, students, predict, auc, brier, scaleProbs, fitTemperature, reliabilityBins,
} from '../assets/practice.js';
import * as S from '../calibration/stage.js';

const html = readFileSync(new URL('../calibration/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../calibration/stage.js', import.meta.url), 'utf8');
const stepText = (n) => {
  const from = html.indexOf(`id="step-${n}"`);
  const to = n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  return html.slice(from, to);
};
const beforeFold = (part) => part.slice(0, part.includes('<details') ? part.indexOf('<details') : undefined);
const spansIn = (part) => [...part.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
const D = S.lessonData();

test('over-confident story', () => {
  // The main story, against practice.js: the top band says more than happens (the literal).
  const { model, test: rows } = pageData();
  const y = rows.map((r) => r.fail);
  const pOver = scaleProbs(predict(model, rows), 1 / S.STRETCH);
  const bins = reliabilityBins(y, pOver, 10);
  const top = bins[9];
  assert.ok(top.meanP > top.observed, 'top band: mean p above the share who failed');
  assert.equal(S.pageValues()['top-p'], '96%');
  assert.equal(S.pageValues()['top-obs'], '90%');
  assert.deepEqual(D.pOver, pOver);
  assert.equal(S.STRETCH, 2);
  assert.equal(S.BINS, 10);
  // Step 1's example band, 80% to 90%: says 85%, 12 of 18 failed.
  const v = S.pageValues();
  const ex = bins[S.EXAMPLE_BIN];
  assert.deepEqual([v['ex-lo'], v['ex-hi'], v['ex-n'], v['ex-p'], v['ex-fails'], v['ex-obs']], ['80%', '90%', '18', '85%', '12', '67%']);
  assert.equal(Math.round(ex.observed * ex.n), 12);
  assert.ok(ex.meanP - ex.observed > 0.15);
  // "Dots from 60% up sit below the diagonal; dots under 20% sit above it."
  const live = S.liveBins(bins);
  const high = live.filter((b) => b.meanP >= S.HIGH_FROM);
  const low = live.filter((b) => b.meanP < S.LOW_UNDER);
  assert.ok(high.length >= 3 && low.length >= 2);
  for (const b of high) assert.ok(b.observed < b.meanP, `band ${b.lo}`);
  for (const b of low) assert.ok(b.observed > b.meanP, `band ${b.lo}`);
  assert.equal(live.length, 10, 'no empty band at T = 1');
  // Note: the order is unchanged, so the AUC is the trained model's.
  assert.equal(auc(y, pOver), auc(y, predict(model, rows)));
  assert.equal(v['auc'], '0.828');
  assert.match(stepText(1), /a rule of this page/);
  assert.match(html, /The over-confident model is a rule of this page: the trained model with every log-odds multiplied by <span data-value="stretch">2<\/span>/);
});

test('auc identical at every T', () => {
  const base = auc(D.y, D.pOver).toFixed(3);
  assert.equal(S.T_STOPS.length, 76);
  assert.deepEqual([S.T_STOPS[0], S.T_STOPS.at(-1)], [S.T_MIN, S.T_MAX]);
  for (const T of [...S.T_STOPS, D.tFit]) {
    const s = S.stateAt(T);
    assert.equal(s.auc.toFixed(3), base, `T = ${T}`);
    assert.equal(new Set(s.p).size, N_TEST, `no ties at T = ${T}`);
  }
  // Stretching and temperature keep the students' order exactly.
  const order = (p) => p.map((v, i) => i).sort((a, b) => p[a] - p[b]).join(',');
  const ref = order(D.pTrained);
  for (const T of [S.T_MIN, 1, S.T_MAX]) assert.equal(order(S.atT(T)), ref);
});

test('fitted T and test Brier quoted equal practice.js', () => {
  const { model } = pageData();
  const val = students({ n: S.VAL_N, seed: S.VAL_SEED });
  const yVal = val.map((r) => r.fail);
  const pValOver = scaleProbs(predict(model, val), 1 / S.STRETCH);
  const T = fitTemperature(yVal, pValOver);
  assert.equal(T, D.tFit);
  const v = S.pageValues();
  assert.equal(v['t-fit'], T.toFixed(2));
  assert.equal(v['t-fit'], '2.31');
  const pFit = scaleProbs(D.pOver, T);
  assert.equal(v['brier-fit'], brier(D.y, pFit).toFixed(3));
  assert.equal(v['brier-fit'], '0.152');
  assert.equal(v['brier-over'], brier(D.y, D.pOver).toFixed(3));
  assert.equal(v['brier-over'], '0.170');
  assert.equal(v['brier-trained'], '0.153');
  // The fitted T lies strictly inside the search range, not at an edge.
  for (const t of [D.tFit, D.tTrained]) {
    assert.ok(t > S.T_MIN + 1e-3 && t < S.T_MAX - 1e-3, `T ${t} inside the range`);
  }
  // T is a little above the stretch because the trained model was already slightly too sure.
  assert.ok(Math.abs(D.tFit - S.STRETCH * D.tTrained) < 1e-5);
  assert.ok(D.tTrained > 1);
  assert.equal(v['t-trained'], '1.16');
  // Validation students are fresh: not the test or training rows.
  assert.equal(D.val.length, S.VAL_N);
  assert.notDeepEqual(D.val.slice(0, 5), D.test.slice(0, 5));
  assert.equal(v['val-fails'], String(yVal.reduce((u, x) => u + x, 0)));
  assert.equal(v['val-fails'], '114');
  // The fit improves the test Brier score, and the text says which set each number is from.
  assert.ok(brier(D.y, pFit) < brier(D.y, D.pOver));
  assert.match(beforeFold(stepText(5)), /On the test students, not used to fit, Brier falls/);
  assert.match(beforeFold(stepText(5)), /lowest log-loss \(from <a href="\/ml\/logistic-regression\/">Logistic regression<\/a>\) on <span data-value="val-n">400<\/span> validation students/);
  // Step 5's text says why the fit is not 2 (step 4 said 2 undoes the stretch exactly).
  assert.match(beforeFold(stepText(5)), /On arrival, T is the fit: <span data-value="t-fit">2\.31<\/span>, above <span data-value="stretch">2<\/span> because the trained model was itself slightly too sure \(alone, it gets <span data-value="t-trained">1\.16<\/span>\)/);
  // Log-loss and Brier disagree a little: the best slider stop for test Brier is not the fit.
  assert.notEqual(v['t-best'], v['t-fit']);
});

test('step 3 and 4 stories: Brier, and Brier as T moves', () => {
  const v = S.pageValues();
  assert.deepEqual([v['ex-term-hi'], v['ex-term-lo']], ['0.01', '0.81']);
  // Same AUC, higher Brier: the gap comes from the probabilities.
  assert.equal(auc(D.y, D.pOver), auc(D.y, D.pTrained));
  assert.ok(brier(D.y, D.pOver) > brier(D.y, D.pTrained));
  // At T = 2 the stretch is undone exactly: the trained model again.
  const p2 = S.atT(S.T_EXAMPLE);
  assert.equal(S.T_EXAMPLE, S.STRETCH);
  assert.ok(p2.every((x, i) => Math.abs(x - D.pTrained[i]) < 1e-12));
  assert.equal(v['brier-t-example'], v['brier-trained']);
  // Brier falls from T_MIN to the best stop, then rises to T_MAX.
  const b = S.T_STOPS.map((T) => brier(D.y, S.atT(T)));
  const k = b.indexOf(Math.min(...b));
  assert.equal(v['t-best'], S.T_STOPS[k].toFixed(2));
  assert.equal(v['t-best'], '2.45');
  for (let i = 1; i <= k; i++) assert.ok(b[i] < b[i - 1], `falls at ${S.T_STOPS[i]}`);
  for (let i = k + 1; i < b.length; i++) assert.ok(b[i] > b[i - 1], `rises at ${S.T_STOPS[i]}`);
  assert.ok(S.T_STOPS.indexOf(1) < S.T_STOPS.indexOf(2) && S.T_STOPS.indexOf(2) < k);
  assert.deepEqual([v['brier-t-max'], v['brier-t-min']], ['0.159', '0.206']);
  // T above 1 pulls probabilities towards 50%; below 1 pushes them apart.
  const spread = (p) => p.reduce((u, x) => u + Math.abs(x - 0.5), 0);
  assert.ok(spread(S.atT(2)) < spread(D.pOver) && spread(D.pOver) < spread(S.atT(0.5)));
});

test('step 5 story: the low bands near the diagonal, the top bands small', () => {
  const fit = S.stateAt(D.tFit);
  const v = S.pageValues();
  const lowN = fit.bins.slice(0, S.LOW_BANDS).reduce((u, b) => u + b.n, 0);
  assert.equal(v['low-bands-n'], String(lowN));
  assert.equal(v['low-bands-n'], '337');
  assert.ok(lowN > N_TEST / 2, 'the low bands hold most students');
  const gap = S.lowBandsGap(fit.bins);
  assert.ok(gap < Number(v['low-bands-gap']));
  assert.equal(v['low-bands-gap'], '0.07');
  // Those same bands were further off before the fit, taken together.
  const before = S.lowBandsGap(S.stateAt(1).bins);
  assert.ok(before > gap);
  // "The 4 bands above hold only 63 and sit further off."
  const rest = fit.bins.slice(S.LOW_BANDS);
  assert.equal(v['high-bands'], String(rest.length));
  assert.equal(v['high-bands-n'], String(N_TEST - lowN));
  assert.equal(v['high-bands-n'], '63');
  for (const b of rest) assert.ok(b.n > 0 && Math.abs(b.meanP - b.observed) > Number(v['low-bands-gap']), `band ${b.lo}`);
  // "Chance moves them a lot, both ways": of the top bands, 3 sit above the diagonal and 1 below.
  assert.equal(rest.filter((b) => b.observed > b.meanP).length, 3);
  assert.equal(rest.filter((b) => b.observed < b.meanP).length, 1);
  assert.match(beforeFold(stepText(5)), /so chance moves them a lot, both ways/);
});

test('step 4: the dots move towards the diagonal overall', () => {
  const v = S.pageValues();
  const g1 = S.weightedGap(S.stateAt(1).bins), g2 = S.weightedGap(S.stateAt(S.T_EXAMPLE).bins);
  assert.ok(g2 < g1 / 2);
  assert.deepEqual([v['gap-t1'], v['gap-t2']], ['0.12', '0.05']);
  const maxGap = (bins) => Math.max(...S.liveBins(bins).map((b) => Math.abs(b.meanP - b.observed)));
  assert.ok(maxGap(S.stateAt(S.T_EXAMPLE).bins) < maxGap(S.stateAt(1).bins));
  // Not band by band: the 60–70% band moves away, so the text says "overall".
  const b1 = S.stateAt(1).bins[6], b2 = S.stateAt(S.T_EXAMPLE).bins[6];
  assert.ok(Math.abs(b2.meanP - b2.observed) > Math.abs(b1.meanP - b1.observed));
  assert.match(beforeFold(stepText(4)), /moves towards the diagonal overall/);
  // Band by band, half the dots move away: count them at the page's T.
  const moved = S.movedAway(S.stateAt(1).bins, S.stateAt(S.T_EXAMPLE).bins);
  assert.deepEqual(moved, { of: 10, away: 5 });
  assert.deepEqual([v['away-n'], v['away-of']], ['5', '10']);
  assert.match(stepText(4), /though <span data-value="away-n">5<\/span> of the <span data-value="away-of">10<\/span> single dots move away\./);
  // The earlier lesson's symbol is named where it is linked.
  assert.match(stepText(4), /Predicting the next token<\/a> \(written <span class="tex" data-tex="\\tau">/);
});

test('Brier parts: reliability − resolution + uncertainty over the bands', () => {
  const v = S.pageValues();
  const over = S.brierParts(D.y, D.pOver);
  const fit = S.brierParts(D.y, S.atT(D.tFit));
  // The exact Brier is the binned sum plus the within-band term.
  for (const [parts, p] of [[over, D.pOver], [fit, S.atT(D.tFit)], [S.brierParts(D.y, S.atT(S.T_MIN)), S.atT(S.T_MIN)]]) {
    assert.ok(Math.abs(parts.sum + parts.within - brier(D.y, p)) < 1e-12);
  }
  assert.deepEqual(
    [v['rel-over'], v['res-over'], v['unc'], v['o-bar'], v['parts-sum-over'], v['brier-over-4'], v['parts-gap-over'], v['rel-fit'], v['res-fit']],
    ['0.0190', '0.0621', '0.2167', '0.3175', '0.1736', '0.1705', '0.003', '0.0030', '0.0699'],
  );
  // The printed parts add up as printed.
  const n4 = (k) => Number(v[k]);
  assert.ok(Math.abs(n4('rel-over') - n4('res-over') + n4('unc') - n4('parts-sum-over')) < 1e-9);
  assert.equal(Math.abs(over.sum - brier(D.y, D.pOver)).toFixed(3), v['parts-gap-over']);
  assert.equal(v['unc'], (127 / 400 * (1 - 127 / 400)).toFixed(4));
  // Reliability falls at the fit; binned resolution moves too, though the order does not.
  assert.ok(fit.rel < over.rel / 4);
  assert.notEqual(v['res-fit'], v['res-over']);
  assert.equal(auc(D.y, S.atT(D.tFit)), auc(D.y, D.pOver));
  const fold = stepText(3).slice(stepText(3).indexOf('<details'));
  assert.match(fold, /All three parts depend on the bands/);
  assert.doesNotMatch(html, /ranking only|only the ranking/i);
});

test('slider ends render no NaN', () => {
  for (const T of S.T_STOPS) {
    const s = S.stateAt(T);
    assert.ok(Number.isFinite(s.brier) && Number.isFinite(s.auc), `T ${T}`);
    assert.ok(s.p.every((x) => Number.isFinite(x) && x >= 0 && x <= 1));
    for (const b of S.liveBins(s.bins)) assert.ok(Number.isFinite(b.meanP) && Number.isFinite(b.observed));
    for (const b of s.bins) assert.ok(b.n > 0 || (b.meanP === null && b.observed === null));
  }
  // At the top of the slider a band can be empty; it is not drawn.
  assert.ok(S.stateAt(S.T_MAX).bins.some((b) => b.n === 0));
  assert.equal(S.tidyT(0.30000000000000004), 0.3);
  assert.equal(S.tidyT(9), S.T_MAX);
  assert.equal(S.tidyT(0), S.T_MIN);
  // The fit's slide reaches the fitted T exactly and stays in range.
  for (let i = 0; i < S.FIT_TICKS; i++) {
    const t = S.fitPath(S.T_MIN, D.tFit, i);
    assert.ok(t >= S.T_MIN && t <= D.tFit);
  }
  assert.equal(S.fitPath(S.T_MAX, D.tFit, S.FIT_TICKS - 1), D.tFit);
});

// A small fake DOM: enough for createStage, el() and reliabilityPlot.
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
  const doc = {
    createElement: (tag) => make(tag),
    createElementNS: (ns, tag) => make(tag),
    querySelectorAll: () => [],
    addEventListener() {},
  };
  globalThis.document = doc;
  const svg = make('svg');
  svg.ownerDocument = doc;
  const controls = make('div');
  return { svg, controls };
}
const walk = (n, out = []) => { out.push(n); for (const c of n.children) walk(c, out); return out; };
const binsDrawn = (svg) => walk(svg).filter((n) => n.attrs.class === 'pv-bin');

test('direct load of step 5 shows the fitted curve', () => {
  const { svg, controls } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: true });
  assert.equal(stage.count, 5);
  stage.show(4);
  const fit = S.liveBins(S.stateAt(D.tFit).bins);
  assert.deepEqual(binsDrawn(svg).map((c) => Number(c.attrs['data-n'])), fit.map((b) => b.n));
  assert.match(svg.attrs['aria-label'], /fitted on 400 validation students/);
  assert.match(svg.attrs['aria-label'], new RegExp(`T = ${D.tFit.toFixed(2)}`));
  const [tLabel, fitBar, status] = controls.children;
  const tInput = tLabel.children.find((c) => c.tag === 'input');
  const fitBtn = fitBar.children[0];
  assert.equal(status.textContent, 'fitted on 400 validation students');
  // Moving the slider leaves the fit; "Fit on validation" (reduced motion: no slide) comes back.
  tInput.value = '1';
  tInput.handlers.input();
  assert.match(status.textContent, /moved by hand/);
  assert.deepEqual(binsDrawn(svg).map((c) => Number(c.attrs['data-n'])), S.liveBins(S.stateAt(1).bins).map((b) => b.n));
  fitBtn.handlers.click();
  assert.equal(status.textContent, 'fitted on 400 validation students');
  // Step 4 always arrives at T = 1, whatever happened in step 5.
  stage.show(3);
  assert.match(svg.attrs['aria-label'], /at T = 1\.00/);
  assert.equal(tLabel.style.display, '');
  assert.equal(fitBar.style.display, 'none');
  // Steps 1–3 show the model as built and no slider.
  for (const i of [0, 1, 2]) {
    stage.show(i);
    assert.equal(tLabel.style.display, 'none');
    assert.equal(binsDrawn(svg).length, 10);
  }
  delete globalThis.document;
});

test('a slider move during the fit stops it', () => {
  const { svg, controls } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: false });
  stage.show(4);
  const [tLabel, fitBar, status] = controls.children;
  const tInput = tLabel.children.find((c) => c.tag === 'input');
  tInput.value = '0.5';
  tInput.handlers.input();
  fitBar.children[0].handlers.click(); // first frame drawn, the rest waits on a timer
  assert.equal(status.textContent, 'fitting…');
  tInput.value = '3';
  tInput.handlers.input(); // stops the run and redraws from the slider's value
  assert.match(status.textContent, /moved by hand/);
  assert.match(svg.attrs['aria-label'], /at T = 3\.00/);
  // show() stops a run too.
  fitBar.children[0].handlers.click();
  stage.show(3);
  assert.match(svg.attrs['aria-label'], /at T = 1\.00/);
  // Every handler stops a running fit before it redraws.
  assert.match(src.slice(src.indexOf("tInput.addEventListener('input'")).slice(0, 120), /stopRun\(\);/);
  assert.match(src.slice(src.indexOf('show(i) {')), /^show\(i\) \{\s*stopRun\(\);/);
  assert.match(src.slice(src.indexOf('function fit()')), /^function fit\(\) \{\s*stopRun\(\);/);
  delete globalThis.document;
});

test('quoted numbers survive tiny float changes', () => {
  // The probabilities come through exp: nudge each by 1 ± 1e-12, unevenly, and check that no
  // quoted number (fitted T, Brier scores, bands, AUC) moves.
  const tweak = (p) => p.map((x, i) => x * (1 + ((i % 3) - 1) * (1 + (i % 7)) * 1e-12));
  const d2 = S.lessonData(tweak);
  assert.notDeepEqual(d2.pTrained, D.pTrained);
  assert.notDeepEqual(d2.pOver, D.pOver);
  assert.deepEqual(S.pageValues(d2), S.pageValues());
  // including the band-by-band count of dots that move away (step 4)
  assert.deepEqual([S.pageValues(d2)['away-n'], S.pageValues(d2)['away-of']], ['5', '10']);
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.equal(v['n-test'], '400');
  assert.equal(v['test-fails'], '127');
  assert.equal(v['val-seed'], '12');
  assert.equal(v['train-fail'], '27.3%');
  assert.deepEqual(D.train, students({ n: 600, seed: 8, failShare: S.TRAIN_FAIL_CHANCE }));
  const spans = spansIn(html);
  assert.ok(spans.length >= 80);
  for (const [, key, text] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(text, v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  // Load cost: the page's values are cheap enough to work out at load.
  const t0 = performance.now();
  S.pageValues();
  assert.ok(performance.now() - t0 < 200);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 5);
  assert.match(html, /<title>Do the probabilities mean what they say\? · ML Explorer<\/title>/);
  assert.match(html, /<h1>Do the probabilities mean what they say\?<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="calibration">/);
  assert.match(html, /Level 8 · In practice/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/calibration\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/calibration\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/data-leakage\/">Next lesson: Leakage and honest scores →<\/a>/);
  assert.match(beforeFold(stepText(2)), /href="\/ml\/naive-bayes\/"/);
  assert.match(beforeFold(stepText(5)), /href="\/ml\/train-test\/"/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /Temperature scaling changes which students are ranked highest: true or false\?/);
  assert.match(html, /Why fit T on validation data rather than test\?/);
  // The positive class is said once, where the Brier score is defined.
  assert.equal((html.match(/the positive class is "fails"/gi) || []).length, 1);
  assert.match(stepText(3), /the positive class is "fails"/i);
  // Every picture element is named in step text: diagonal, dots and their size, the lines.
  assert.match(beforeFold(stepText(1)), /dotted diagonal/);
  assert.match(beforeFold(stepText(2)), /Bigger dots hold more students; an empty band has no dot/);
  assert.match(beforeFold(stepText(2)), /A cyan line joins the dots/);
  assert.match(beforeFold(stepText(2)), /shaded band/);
  assert.match(beforeFold(stepText(4)), /dashed violet line is the model as built/);
  assert.match(beforeFold(stepText(4)), /solid cyan line/);
  assert.match(beforeFold(stepText(5)), /On arrival, T is the fit/);
  // Quiz answers are backed by step text.
  assert.match(beforeFold(stepText(4)), /AUC stays <span data-value="auc">0\.828<\/span> at every T: dividing by the same T keeps the students' order/);
  assert.match(beforeFold(stepText(5)), /Fitted on test students, T would be chosen by them, and their score would flatter/);
  // Further reading, checked against the arXiv page.
  // Symbols glossed in step text; ln in text and fold.
  assert.match(beforeFold(stepText(1)), /The log-odds of a probability p, ln\(p ÷ \(1 − p\)\)/);
  assert.match(beforeFold(stepText(3)), /where p is the model's probability of failing/);
  assert.match(html, /many modern neural networks are over-confident/);
  assert.match(html, /Guo, Pleiss, Sun &amp; Weinberger, "On calibration of modern neural networks", ICML 2017 \(<a href="https:\/\/arxiv\.org\/abs\/1706\.04599">arXiv 1706\.04599<\/a>\)/);
  // Maths rendered.
  assert.match(html, /data-tex="\\text\{Brier\} = \\frac\{1\}\{n\} \\sum_\{i=1\}\^\{n\} \(p_i - y_i\)\^2"/);
  assert.match(html, /data-tex="p_T = \\sigma\\!\\left\(\\frac\{\\operatorname\{logit\}\(p\)\}\{T\}\\right\)"/);
  assert.match(html, /σ here is the sigmoid, not a standard deviation/);
  assert.match(html, /class="katex"/);
  // The forward line is last in step 5's text.
  const s5 = beforeFold(stepText(5));
  assert.ok(s5.indexOf('The next lesson, "Leakage and honest scores"') > s5.lastIndexOf('flatter ('));
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|decides|understands?|feels?|believes?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  for (let n = 1; n <= 5; n++) {
    const text = beforeFold(stepText(n)).replace(/<h2>[\s\S]*?<\/h2>/, '').replace(/<[^>]+>/g, ' ');
    const words = (text.match(/\S+/g) || []).filter((w) => /\w/.test(w)).length;
    assert.ok(words <= 115, `step ${n}: ${words} words`);
  }
});
