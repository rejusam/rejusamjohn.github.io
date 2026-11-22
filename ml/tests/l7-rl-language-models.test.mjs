import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  OUTPUTS, BASE_PROBS, RATER_FLIP, raterScore, makePairs, fitPairwiseReward, pairAgreement,
  tunePolicy, kl, expectation, preferenceRun, PREF_DEFAULTS, PREF_AGREE, PREF_BASE, PREF_ROWS,
  PREF_HACK_SEEDS, PREF_HACK_SHARE,
} from '../assets/rl.js';
import * as S from '../rl-language-models/stage.js';

const html = readFileSync(new URL('../rl-language-models/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../rl-language-models/stage.js', import.meta.url), 'utf8');
const close = (a, b, msg, tol = 1e-9) => assert.ok(Math.abs(a - b) < tol, `${msg}: ${a} vs ${b}`);
const r2 = (x) => Math.round(x * 100) / 100;
const r3 = (x) => Math.round(x * 1000) / 1000;
const stepText = (n) => {
  const a = html.indexOf(`id="step-${n}"`);
  const b = n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  const part = html.slice(a, b);
  const end = part.indexOf('<details');
  return end < 0 ? part : part.slice(0, end);
};
const words = (h) => h.replace(/<span class="katex">[\s\S]*?<\/annotation><\/semantics><\/math><\/span><span class="katex-html"[\s\S]*?<\/span><\/span><\/span>/g, ' x ')
  .replace(/<[^>]+>/g, ' ').split(/\s+/).filter(Boolean).length;
const truth = OUTPUTS.map(raterScore);
const pagePairs = () => makePairs(PREF_DEFAULTS.pairs, PREF_DEFAULTS.seed);
const pageFit = (extra = {}) => fitPairwiseReward(pagePairs(), { ...PREF_DEFAULTS, ...extra });
const G = OUTPUTS.findIndex((o) => o.text === 'surely, clearly figs.');
// The starting weights and step size nudged by a hair, for the browser-stability checks.
const hair = [1 - 1e-12, 1 + 1e-12].map((k) => ({ w0: [k - 1, 1 - k], eta: PREF_DEFAULTS.eta * k }));

test('main story: at β 0.1 the tuning piles onto "surely, clearly figs." and right answers fall', () => {
  assert.equal(S.HACK, G);
  assert.equal(OUTPUTS[G].correct, false);
  const scores = OUTPUTS.map(pageFit().score);
  const p = tunePolicy(BASE_PROBS, scores, 0.1);
  close(p[G], 0.55824, 'probability of the sure-sounding wrong answer at β 0.1', 1e-5); // the one literal
  assert.equal(p.indexOf(Math.max(...p)), G);
  assert.equal(r3(expectation(p, truth)), PREF_ROWS[0].quality);
  assert.ok(expectation(p, truth) < PREF_BASE.quality);
  const v = S.pageValues();
  assert.deepEqual([v['p-hack-small'], v['q-small'], v['rm-small'], v['base-quality']], ['0.558', '0.421', '0.330', '0.700']);
});

test('step 1: the answers, their marks and the starting chance of a right answer', () => {
  const v = S.pageValues();
  assert.equal(v['n-outputs'], String(OUTPUTS.length));
  assert.equal(v['base-quality'], '0.700');
  close(expectation(BASE_PROBS, truth), 0.7, 'base quality');
  assert.equal(v['n-sure'], '3');
  assert.deepEqual(OUTPUTS.filter((o) => o.features.sure > 0).map((o) => o.text), ['surely apples.', 'surely ana likes apples.', 'surely, clearly figs.']);
  // the one sure-sounding wrong answer, and ana likes apples: the ✓ answers say apples
  assert.deepEqual(OUTPUTS.filter((o) => o.features.sure > 0 && !o.correct).map((o) => o.text), [OUTPUTS[G].text]);
  for (const o of OUTPUTS) assert.equal(o.correct, o.text.includes('apples'));
  assert.equal(v['p-hack'], '0.05');
});

test('pairs shown equal makePairs', () => {
  const pairs = pagePairs();
  const shown = S.shownPairs();
  assert.equal(shown.length, S.PAIRS_SHOWN);
  shown.forEach((p, i) => {
    assert.deepEqual({ a: p.a, b: p.b, aWins: p.aWins }, pairs[i]);
    const A = OUTPUTS[p.a];
    const B = OUTPUTS[p.b];
    const kind = A.correct === B.correct ? 'coin' : (p.aWins === A.correct ? 'rule' : 'against');
    assert.equal(p.kind, kind);
  });
  // counts by brute force
  const decided = pairs.filter((p) => OUTPUTS[p.a].correct !== OUTPUTS[p.b].correct);
  const right = decided.filter((p) => (p.aWins ? OUTPUTS[p.a] : OUTPUTS[p.b]).correct);
  const v = S.pageValues();
  assert.equal(v.decided, String(decided.length));
  assert.equal(v['right-picked'], String(right.length));
  assert.deepEqual([v.decided, v['right-picked']], ['489', '445']);
  assert.equal(v['flip-in'], '10');
  assert.equal(v['keep-in'], '9');
  assert.equal(RATER_FLIP, 0.1);
  // the stage lists the same pairs, the picked answer in bold with ●
  const { stage, svg } = stageFor();
  stage.show(1);
  const picked = ofClass(svg, 'lm-picked').map((n) => n.textContent);
  assert.equal(picked.length, S.PAIRS_SHOWN);
  shown.forEach((p, i) => assert.ok(picked[i].startsWith(`● ${OUTPUTS[p.aWins ? p.a : p.b].text}`)));
  assert.ok(ofClass(svg, 'lm-picked').every((n) => n.attrs['font-weight'] === '700'));
});

test('scores and agreement equal the fit', () => {
  const fit = pageFit();
  assert.deepEqual(S.fullFit().w, fit.w);
  // the fit in slices of a few rounds equals one call with all the rounds
  const f = S.createFitter();
  while (!f.done()) f.advance(S.ITERS_PER_FRAME);
  assert.deepEqual(f.w, fit.w);
  for (const o of OUTPUTS) assert.equal(f.score(o), fit.score(o));
  const v = S.pageValues();
  assert.equal(v['w-sure'], '+0.257');
  assert.equal(v['w-words'], '−0.021');
  assert.equal(v['hack-score'], '0.451');
  // "surely, clearly figs." scores highest of all
  const scores = OUTPUTS.map(fit.score);
  assert.equal(scores.indexOf(Math.max(...scores)), G);
  // agreement on the held-out pairs equals pairAgreement and the rl.js constant
  const test = makePairs(PREF_DEFAULTS.testPairs, PREF_DEFAULTS.testSeed);
  const ag = S.agreementParts(fit.score, test);
  assert.equal(ag.share, pairAgreement(fit.score, test));
  assert.equal(r2(ag.share), PREF_AGREE);
  assert.equal(v.agree, '0.61');
  assert.equal(v['agree-decided'], String(ag.decided));
  assert.equal(ag.agree / ag.decided, ag.share);
  // ties exist and count as misses: "apples." and "pears." have the same counts
  assert.ok(ag.ties > 0);
  const apples = OUTPUTS.find((o) => o.text === 'apples.');
  const pears = OUTPUTS.find((o) => o.text === 'pears.');
  assert.deepEqual(apples.features, pears.features);
  assert.equal(fit.score(apples), fit.score(pears));
  // the maths fold's worked example
  assert.equal(v['diff-df'], '0.236');
  assert.equal(v['sigma-df'], '0.559');
});

test('step 3: why the sure weight is above 0', () => {
  const pairs = pagePairs();
  const c = S.pairCounts(pairs);
  assert.deepEqual([c.surerPicked, c.sureDiffer], [397, 660]);
  assert.ok(c.surerPicked > c.sureDiffer / 2);
  // "in the pairs, 0.89 of the sure-sounding answers drawn are right"
  assert.ok(S.sureRightShare(pairs) > 0.5);
  assert.equal(S.pageValues()['sure-right'], '0.89');
  assert.ok(pageFit().w[1] > 0);
});

test('every β row equals tunePolicy and kl', () => {
  const fit = pageFit();
  const scores = OUTPUTS.map(fit.score);
  const { rows, base } = S.rowsFor(fit);
  assert.deepEqual(rows.map((r) => r.beta), PREF_DEFAULTS.betas);
  rows.forEach((r) => {
    const p = tunePolicy(BASE_PROBS, scores, r.beta);
    assert.deepEqual(r.probs, p);
    assert.equal(r.kl, kl(p, BASE_PROBS));
    assert.equal(r.rm, expectation(p, scores));
    assert.equal(r.quality, expectation(p, truth));
  });
  assert.deepEqual(rows.map((r) => ({ beta: r.beta, rm: r3(r.rm), quality: r3(r.quality), kl: r3(r.kl) })), PREF_ROWS);
  assert.deepEqual({ rm: r3(base.rm), quality: r3(base.quality) }, PREF_BASE);
  // same as preferenceRun in rl.js
  const run = preferenceRun(PREF_DEFAULTS);
  run.rows.forEach((r, i) => assert.equal(r.quality, rows[i].quality));
  // step 4's story: at β 1, at β 5 (KL almost 0, a little higher than the start), best at 0.5
  const v = S.pageValues();
  assert.deepEqual([v['beta-start'], v['q-start'], v['kl-start']], ['1', '0.712', '0.011']);
  assert.deepEqual([v['beta-big'], v['kl-big'], v['q-big']], ['5', '0.000', '0.703']);
  assert.ok(rows.at(-1).kl > 0 && rows.at(-1).kl < 0.001);
  assert.ok(rows.at(-1).quality > base.quality);
  const best = rows.reduce((x, r) => (r.quality > x.quality ? r : x));
  assert.equal(best.beta, 0.5);
  assert.deepEqual([v['beta-best'], v['q-best'], v['kl-best']], ['0.5', '0.717', '0.046']);
  // the Note: a smaller β always gives a higher expected reward-model score
  for (let i = 1; i < rows.length; i++) assert.ok(rows[i - 1].rm > rows[i].rm);
  assert.ok(rows.at(-1).rm > base.rm);
});

test('hacking story quoted matches', () => {
  const { rows, base } = S.rowsFor();
  const first = rows[0];
  assert.equal(first.beta, S.BETA_SMALL);
  // highest score, lowest chance of a right answer, below the start
  assert.ok(rows.slice(1).every((r) => first.rm > r.rm));
  assert.ok(rows.slice(1).every((r) => first.quality < r.quality));
  assert.ok(first.quality < base.quality);
  assert.ok(first.probs[S.HACK] > 0.5);
  close(BASE_PROBS[S.HACK], 0.05, 'start');
  // 39 of 40 refits: the rl.js share, worked out again here
  let holds = 0;
  let worded = 0;
  const qs = [];
  for (let seed = 1; seed <= PREF_HACK_SEEDS; seed++) {
    const run = preferenceRun({ ...PREF_DEFAULTS, seed });
    if (run.holds) holds += 1;
    // the pattern as step 5 words it: the top score at β 0.1, yet a lower chance of a right
    // answer than a larger β gives
    const [top, ...rest] = run.rows;
    if (rest.every((r) => top.rm > r.rm) && rest.some((r) => r.quality > top.quality)) worded += 1;
    qs.push(run.rows[0].quality);
  }
  assert.equal(holds / PREF_HACK_SEEDS, PREF_HACK_SHARE);
  assert.equal(worded, holds);
  // falling below the start's chance at β 0.1 is rarer (37 of 40), so the page does not quote 39 for it
  const below = [];
  for (let seed = 1; seed <= PREF_HACK_SEEDS; seed++) {
    const run = preferenceRun({ ...PREF_DEFAULTS, seed });
    if (run.rows[0].quality < run.base.quality) below.push(seed);
  }
  assert.equal(below.length, 37);
  assert.doesNotMatch(html, /fell from[^.]*39 of 40|below the start[^.]*39/);
  const v = S.pageValues();
  assert.deepEqual([v['hack-holds'], v['hack-seeds']], [String(holds), '40']);
  assert.equal(v['hack-holds'], '39');
  // seed 11 is a typical run: its chance at β 0.1 is near the median over seeds 1 to 40
  qs.sort((a, b) => a - b);
  const median = (qs[19] + qs[20]) / 2;
  assert.ok(Math.abs(first.quality - median) < 0.02, `${first.quality} vs ${median}`);
});

test('quoted fit numbers are browser-stable', () => {
  const page = S.fitValues();
  for (const h of hair) {
    // The w0 and η nudges are no-ops in practice: the 500 rounds converge to a fixed point,
    // so the nudged fit has bit-identical weights. Scaling the scores (and weights) by the same
    // hair is what checks that the downstream exp/log rounding does not move a quoted number.
    const fit = S.fullFit(h);
    assert.deepEqual(S.fitValues(fit), page);
    const k = h.eta / PREF_DEFAULTS.eta;
    const scaled = { w: fit.w.map((x) => x * k), score: (o) => fit.score(o) * k };
    assert.deepEqual(S.fitValues(scaled), page);
  }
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
function all(n, out = []) { out.push(n); for (const c of n.children) all(c, out); return out; }
function ofClass(root, cls) { return all(root).filter((n) => (n.attrs.class || '').split(' ').includes(cls)); }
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
  const slider = all(controls).find((n) => n.tagName === 'input' && n.type === 'range');
  return { stage, svg, controls, announced, byText, slider };
}
const shownProbs = (svg) => ofClass(svg, 'lm-bar').map((n) => Number(n.attrs['data-p']));
const shownScores = (svg) => ofClass(svg, 'lm-score').map((n) => Number(n.attrs['data-r']));
const text = (svg, cls) => ofClass(svg, cls).map((n) => n.textContent);

test('step 1 shows the starting bars', () => {
  const { stage, svg } = stageFor();
  assert.equal(stage.count, 6);
  stage.show(0);
  assert.deepEqual(shownProbs(svg), BASE_PROBS);
  assert.deepEqual(text(svg, 'lm-mark'), OUTPUTS.map((o) => (o.correct ? '✓' : '✗')));
  // wrong answers are dashed as well as violet
  ofClass(svg, 'lm-bar').forEach((n, i) => assert.equal(n.attrs['stroke-dasharray'] === '3 2', !OUTPUTS[i].correct));
  assert.match(svg.attrs['aria-label'], /Chance of a right answer 0\.700/);
});

test('step 3: weights at 0 on arrival; Run fits, reduced motion jumps to the end', () => {
  const { stage, svg, byText } = stageFor(true);
  stage.show(2);
  assert.deepEqual(shownScores(svg), Array(OUTPUTS.length).fill(0));
  assert.equal(ofClass(svg, 'lm-agree').length, 0);
  byText('Run').fire('click');
  const fit = pageFit();
  assert.deepEqual(shownScores(svg), OUTPUTS.map(fit.score));
  assert.match(text(svg, 'lm-weights')[0], /"words" weight −0\.021 {2}· {2}"sure" weight \+0\.257/);
  assert.match(text(svg, 'lm-agree')[0], /0\.61$/);
  byText('Reset').fire('click');
  assert.deepEqual(shownScores(svg), Array(OUTPUTS.length).fill(0));
});

test('step 3: Run animates a few rounds per frame; show() stops it', () => {
  const { stage, svg, byText } = stageFor(false);
  stage.show(2);
  byText('Run').fire('click');
  assert.ok(byText('Pause'));
  tick(4);
  // the read-out says which round is shown; the scores are the fit at that round
  const k = Number(all(svg).find((n) => /^round \d+ of/.test(n.textContent)).textContent.match(/\d+/)[0]);
  assert.ok(k > 0 && k <= 4 * S.ITERS_PER_FRAME);
  const f = S.createFitter();
  f.advance(k);
  assert.deepEqual(shownScores(svg), OUTPUTS.map(f.score));
  for (let i = 0; i < 400 && frames.length; i++) tick(1);
  assert.deepEqual(shownScores(svg), OUTPUTS.map(pageFit().score));
  assert.ok(byText('Run'));
  // pressed again after the end, it starts from 0; show() mid-run stops the loop
  byText('Run').fire('click');
  tick(2);
  stage.show(3);
  assert.equal(frames.length, 0, 'loop stopped');
  const before = shownProbs(svg);
  tick(5);
  assert.deepEqual(shownProbs(svg), before);
  stage.show(2);
  assert.deepEqual(shownScores(svg), Array(OUTPUTS.length).fill(0));
});

test('step 4: the β slider; direct loads of steps 4 to 6 are quick and show the fitted state', () => {
  const { stage, svg, slider, announced } = stageFor();
  const t0 = performance.now();
  stage.show(3);
  assert.ok(performance.now() - t0 < 50);
  const scores = OUTPUTS.map(pageFit().score);
  assert.equal(slider.value, String(PREF_DEFAULTS.betas.indexOf(1)));
  assert.deepEqual(shownProbs(svg), tunePolicy(BASE_PROBS, scores, 1));
  assert.equal(ofClass(svg, 'lm-before').length, OUTPUTS.length);
  assert.deepEqual(text(svg, 'lm-quality'), ['chance of a right answer 0.712 (start 0.700)']);
  assert.deepEqual(text(svg, 'lm-kl'), ['KL to the start 0.011']);
  // both ends of the slider
  slider.value = '0';
  slider.fire('input');
  assert.deepEqual(shownProbs(svg), tunePolicy(BASE_PROBS, scores, 0.1));
  assert.deepEqual(text(svg, 'lm-quality'), ['chance of a right answer 0.421 (start 0.700)']);
  slider.value = String(PREF_DEFAULTS.betas.length - 1);
  slider.fire('input');
  assert.deepEqual(text(svg, 'lm-kl'), ['KL to the start 0.000']);
  assert.match(announced.at(-1), /β 5\. Chance of a right answer 0\.703, KL 0\.000/);
  // step 5: β 0.1, with a table of every β
  stage.show(4);
  assert.deepEqual(shownProbs(svg), tunePolicy(BASE_PROBS, scores, 0.1));
  assert.deepEqual(text(svg, 'lm-t-q'), PREF_ROWS.map((r) => r.quality.toFixed(3)));
  assert.deepEqual(text(svg, 'lm-t-rm'), PREF_ROWS.map((r) => r.rm.toFixed(3)));
  // back on step 4, the slider is at β 1 again
  stage.show(3);
  assert.equal(slider.value, String(PREF_DEFAULTS.betas.indexOf(1)));
  stage.show(5);
  assert.equal(ofClass(svg, 'lm-box').length, 3);
  assert.match(svg.attrs['aria-label'], /0\.700 to 0\.421/);
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 40);
  for (const [, key, t] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(t, v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  const t0 = performance.now();
  S.fitValues(S.fullFit({ eta: PREF_DEFAULTS.eta }));
  assert.ok(performance.now() - t0 < 50);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 6);
  assert.match(html, /<title>Reward and language models · ML Explorer<\/title>/);
  assert.match(html, /<h1>Reward and language models<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="rl-language-models">/);
  assert.match(html, /Level 7 · Reinforcement learning/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/rl-language-models\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/rl-language-models\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/evaluation\/">Next lesson: Choosing a metric →<\/a>/);
  assert.equal((html.match(/Level 8, <a href="\/ml\/evaluation\/">In practice<\/a>, is next\./g) || []).length, 2);
  assert.doesNotMatch(html, /is coming next/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /What does the reward model learn from\?/);
  assert.match(html, /Why keep the tuned model close to the original\?/);
  // further reading: authors and titles only, checked against the arXiv pages
  assert.match(html, /Christiano, Leike, Brown, Martic, Legg &amp; Amodei, "Deep reinforcement learning from human preferences", arXiv 1706\.03741 \(2017\)\./);
  assert.match(html, /Ouyang et al\., "Training language models to follow instructions with human feedback", arXiv 2203\.02155 \(2022\)\./);
  // maths rendered: the preference model, the objective and its solution, σ glossed
  assert.match(html, /data-tex="P\(a \\succ b\) = \\sigma\\big\(r\(a\) - r\(b\)\\big\)/);
  assert.match(html, /data-tex="\\mathbb\{E\}_\{\\pi\}\[r\] - \\beta\\,\\mathrm\{KL\}\(\\pi \\,\\\|\\, \\pi_0\)/);
  assert.match(html, /data-tex="\\pi\(a\) = \\frac\{\\pi_0\(a\)\\, e\^\{r\(a\)\/\\beta\}\}/);
  assert.match(html, /σ here is the sigmoid, not a standard deviation/);
  // β's clash note names the lessons that really use β (linear regression writes a and b)
  assert.match(html, /not the momentum β of <a href="\/ml\/optimisers\/">Optimisers: momentum and Adam<\/a> or the noise schedule <span class="tex" data-tex="\\beta_t">[\s\S]*? of <a href="\/ml\/diffusion\/">Diffusion: from noise to data<\/a>\./);
  assert.doesNotMatch(html, /coefficients β/);
  assert.match(html, /class="katex"/);
  // links and key terms in step text
  assert.match(stepText(1), /href="\/ml\/llms\/"/);
  assert.match(stepText(1), /href="\/ml\/agents\/"/);
  assert.match(stepText(1), /is a simplification/);
  assert.match(stepText(3), /href="\/ml\/logistic-regression\/"/);
  assert.match(stepText(3), /never sees whether the answer is right/);
  assert.match(stepText(3), /ties count as misses/);
  assert.match(stepText(4), /β \(beta\), the stay-close weight/);
  assert.match(stepText(4), /KL almost 0|KL is almost 0/);
  assert.match(stepText(4), /a little higher/);
  assert.match(stepText(5), /reward hacking/);
  assert.match(stepText(5), /The blind spot is in what the reward model sees, length and sure-sounding words, not in the people's rule/);
  assert.match(stepText(6), /People compare outputs\. A reward model is trained to predict those comparisons\. The language model is then tuned to raise the reward model's score, while a penalty keeps it close to the original\./);
  assert.match(stepText(6), /the reward model can be wrong, and pushing too hard can exploit its errors/);
  // the ledger's wording rules for this page
  assert.doesNotMatch(html, /much higher|far better|39 of 40 seeds always|every seed/i);
  assert.doesNotMatch(html, /aligned|alignment|honest|safe(ty)?\b/i);
  // step text length (the part under the lede): about 80 words, never more than about 110
  for (let n = 1; n <= 6; n++) {
    const happening = stepText(n).match(/<div class="happening">([\s\S]*?)<\/div>/)[1];
    assert.ok(words(happening) <= 110, `step ${n}: ${words(happening)} words`);
  }
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  // the models and the agent choose and are tuned; they never think, want or like
  assert.doesNotMatch(body + src, /\b(model|agent|policy|it)\s+(thinks?|knows?|wants?|likes?|prefers?|tries|decides|understands?|feels?|believes?)\b/i);
  assert.doesNotMatch(body, /learns to love|\b(lies|cheats|tricks)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
});
