import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  N_TRAIN, N_TEST, LEAK_SEED, LEAK_SEED_COUNT, LEAK_NOISE_COLS, LEAK_K, LEAK_SELECT_N, LEAK_TERMS,
  LEAK_RESIT, LEAK_OFFSETS, LEAK_STABLE_TERMS, leakageScenarios, leakageRuns, leakTerms, auc, splitRows, fitLogistic, predict, FEATURES,
} from '../assets/practice.js';
import { mulberry32 } from '../assets/maths.js';
import * as S from '../data-leakage/stage.js';

const html = readFileSync(new URL('../data-leakage/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../data-leakage/stage.js', import.meta.url), 'utf8');
const stepText = (n) => {
  const from = html.indexOf(`id="step-${n}"`);
  const to = n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  return html.slice(from, to);
};
const beforeFold = (part) => part.slice(0, part.includes('<details') ? part.indexOf('<details') : undefined);
const spansIn = (part) => [...part.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
const R = S.lessonResult();
const V = { ...S.pageValues(), ...S.leakValues(R) };

test('three leaky/honest pairs quoted equal leakageScenarios', () => {
  // The main story, against practice.js: choosing on all rows flatters pure noise (the literal).
  const sc = leakageScenarios({ seed: LEAK_SEED });
  assert.equal(sc.select.leaky.toFixed(3), '0.826');
  assert.deepEqual(R.scen, sc);
  assert.deepEqual(R.runs, leakageRuns({ seed: LEAK_SEED }));
  const keys = { select: ['sel-leaky', 'sel-honest'], answer: ['ans-leaky', 'ans-honest'], time: ['time-leaky', 'time-honest'] };
  for (const k of S.SCENARIOS) {
    assert.equal(V[keys[k][0]], sc[k].leaky.toFixed(3), k);
    assert.equal(V[keys[k][1]], sc[k].honest.toFixed(3), k);
    // "In the picture, each dashed violet bar (mistake) is taller than its solid cyan bar."
    assert.ok(sc[k].leaky > sc[k].honest, k);
  }
  assert.deepEqual(
    [V['sel-leaky'], V['sel-honest'], V['ans-leaky'], V['ans-honest'], V['time-leaky'], V['time-honest']],
    ['0.826', '0.484', '0.948', '0.789', '0.823', '0.752'],
  );
  // Select and answer score the same test rows both ways; time does not (step 4's Note).
  assert.deepEqual(R.runs.select.leaky.y, R.runs.select.honest.y);
  assert.deepEqual(R.runs.answer.leaky.y, R.runs.answer.honest.y);
  assert.equal(R.runs.answer.leaky.y.length, N_TEST);
  assert.notDeepEqual(R.runs.time.leaky.y, R.runs.time.honest.y);
  assert.match(beforeFold(stepText(3)), /The same <span data-value="n-test">400<\/span> test students give/);
  assert.match(beforeFold(stepText(4)), /Note: the two scores use different test rows/);
});

test('honest select score near 0.5 as the prose says', () => {
  // Ruling R8: "this run" for the page seed, "on average about 0.5" with the 12-seed mean.
  assert.equal(R.honestBySeed.length, LEAK_SEED_COUNT);
  S.SEEDS.forEach((seed, i) => {
    const sc = leakageScenarios({ seed });
    assert.equal(R.honestBySeed[i], sc.select.honest, `seed ${seed}`);
  });
  assert.equal(R.honestBySeed[LEAK_SEED - 1], R.scen.select.honest);
  const m = R.honestBySeed.reduce((u, x) => u + x, 0) / LEAK_SEED_COUNT;
  assert.ok(Math.abs(m - 0.5) < 0.01);
  assert.equal(V['sel-mean'], '0.496');
  assert.equal(V['sel-honest'], '0.484');
  assert.ok(Math.abs(R.scen.select.honest - 0.5) < 0.05);
  // The spread over seeds, quoted in the fold, is wide: one run is not the average.
  assert.deepEqual([V['sel-min'], V['sel-max']], ['0.383', '0.625']);
  const s2 = beforeFold(stepText(2));
  assert.match(s2, /This run scores <span data-value="sel-honest">0\.484<\/span>\. Over <span data-value="seed-count">12<\/span> seeds the fixed score is on average about 0\.5 \(<span data-value="sel-mean">0\.496<\/span>\)/);
  assert.match(stepText(2), /ranged from <span data-value="sel-min">0\.383<\/span> to <span data-value="sel-max">0\.625<\/span>/);
  // No other "about 0.5" without "on average".
  for (const m2 of html.matchAll(/about 0\.5/g)) {
    assert.match(html.slice(m2.index - 12, m2.index), /on average $/);
  }
  // The selection counts.
  assert.deepEqual([V['noise-cols'], V['keep-k'], V['sel-n'], V['sel-half']], [String(LEAK_NOISE_COLS), String(LEAK_K), String(LEAK_SELECT_N), String(LEAK_SELECT_N / 2)]);
  assert.equal(V['sel-test-fails'], '26');
});

test('time scenario: what changes, and how the random split spreads the test rows', () => {
  // practice.js draws term t (0-based) with link LEAK_TERM_DRIFT · max(0, t − LEAK_STABLE_TERMS + 1).
  assert.deepEqual([1, 2, 3, 4, 5].map(S.quizGapLeft), [1, 1, 1, 0.5, 0]);
  assert.equal(S.FIRST_LATE, 4);
  assert.equal(S.QUIZ_GONE, 5);
  assert.equal(V['quiz-left-late'], '50%');
  // The term-label split chooses the same positions as practice.js's split of the students:
  // splitRows depends only on the number of rows and the seed.
  const counts = S.termTestCounts();
  assert.deepEqual(counts, [85, 82, 78, 85, 70]);
  assert.equal(counts.reduce((u, c) => u + c, 0), N_TEST);
  assert.ok(counts.every((c) => c > 0), 'test rows from every term');
  const n = N_TRAIN + N_TEST;
  const a = splitRows(Array.from({ length: n }, (_, i) => i), N_TEST / n, LEAK_SEED + S.OFFSETS.split);
  const b = splitRows(Array.from({ length: n }, (_, i) => ({ id: i })), N_TEST / n, LEAK_SEED + S.OFFSETS.split);
  assert.deepEqual(a.test, b.test.map((r) => r.id));
  const practiceSrc = readFileSync(new URL('../assets/practice.js', import.meta.url), 'utf8');
  assert.match(practiceSrc, /splitRows\(all, nTest \/ all\.length, seed \+ LEAK_OFFSETS\.split\)/);
  assert.equal(S.OFFSETS.split, 400);
  // The page states the very offsets practice.js uses, from one place.
  assert.equal(S.OFFSETS, LEAK_OFFSETS);
  assert.deepEqual(LEAK_OFFSETS, { select: 100, answerTrain: 200, answerTest: 201, termFirst: 300, split: 400 });
  assert.equal(S.TERM_N, 200);
  assert.equal(LEAK_TERMS, 5);
  assert.match(stepText(4), /tells less about who fails from term <span data-value="first-late">4<\/span>, and nothing by term <span data-value="quiz-gone">5<\/span>; hours studied tells more\./);
});

// Step 4's story, pinned (review 7): the fixed score is lower because the pattern moved.
const fitScore = (trainRows, testRows) => auc(testRows.map((r) => r.fail), predict(fitLogistic(trainRows, { features: FEATURES }), testRows));
const earlyLate = (terms) => {
  const all = terms.flat();
  return { train: all.slice(0, all.length - N_TEST), test: all.slice(all.length - N_TEST) };
};

test('step 4 counterfactual: with no change, earlier-to-later scores like the random split', () => {
  // The same students with drift switched off: the earlier-to-later score climbs back, so
  // the drop to time-honest comes from the change, not from splitting by time as such.
  const { train, test: rows } = earlyLate(leakTerms({ seed: LEAK_SEED, drift: 0 }));
  const noChange = fitScore(train, rows);
  assert.equal(noChange.toFixed(3), '0.828');
  assert.ok(noChange > R.scen.time.honest + 0.05);
  assert.ok(Math.abs(noChange - R.scen.time.leaky) < 0.03);
  // The honest split with drift reproduces the page's number.
  const withChange = earlyLate(leakTerms({ seed: LEAK_SEED }));
  assert.equal(fitScore(withChange.train, withChange.test), R.scen.time.honest);
  assert.match(beforeFold(stepText(4)), /The model meets the change for the first time/);
});

test('step 4: the later terms are no harder in themselves', () => {
  // Page size, seed 4: trained and tested within terms 4–5, the score is at least that within
  // terms 1–3.
  const terms = leakTerms({ seed: LEAK_SEED });
  // Within a segment, a random half/half split (so the training and test rows share one mix of terms).
  const within = (rows) => { const sp = splitRows(rows, 0.5, LEAK_SEED); return fitScore(sp.train, sp.test); };
  const early = within(terms.slice(0, LEAK_STABLE_TERMS).flat());
  const late = within(terms.slice(LEAK_STABLE_TERMS).flat());
  assert.ok(late >= early, `late ${late} early ${early}`);
  // Large samples, one term at each drift level: the score within a term barely moves.
  const big = leakTerms({ seed: LEAK_SEED, n: 20000 });
  const levels = [0, LEAK_STABLE_TERMS, LEAK_TERMS - 1].map((t) => within(big[t]));
  assert.ok(Math.max(...levels) - Math.min(...levels) < 0.01, levels.join(' '));
  assert.match(stepText(4), /The later terms are no harder in themselves; the pattern has moved/);
});

test('step 4: the random-split model has already seen some later terms', () => {
  // On the same later-term test rows, the random-split model beats the earlier-terms model.
  const terms = leakTerms({ seed: LEAK_SEED });
  const all = terms.flat();
  const n = all.length;
  const idx = splitRows(Array.from({ length: n }, (_, i) => i), N_TEST / n, LEAK_SEED + S.OFFSETS.split);
  const lateStart = LEAK_STABLE_TERMS * S.TERM_N;
  const lateTest = idx.test.filter((i) => i >= lateStart).map((i) => all[i]);
  const randModel = fitLogistic(idx.train.map((i) => all[i]), { features: FEATURES });
  const earlyModel = fitLogistic(all.slice(0, lateStart), { features: FEATURES });
  const y = lateTest.map((r) => r.fail);
  const aRand = auc(y, predict(randModel, lateTest));
  const aEarly = auc(y, predict(earlyModel, lateTest));
  assert.ok(aRand > aEarly + 0.03, `${aRand} vs ${aEarly}`);
  assert.ok(idx.train.some((i) => i >= lateStart), 'training holds later-term rows');
  assert.match(beforeFold(stepText(4)), /so the model has already seen some later terms/);
});

test('builder: pieces are small and the result matches', () => {
  const b = S.makeLeakBuilder();
  assert.equal(b.total, 7 + 2 * (LEAK_SEED_COUNT - 1));
  assert.equal(b.result(), null);
  let worst = 0;
  while (!b.done()) {
    const t0 = performance.now();
    b.step(1);
    worst = Math.max(worst, performance.now() - t0);
  }
  assert.equal(b.count(), b.total);
  assert.ok(worst < 50, `slowest piece ${worst.toFixed(1)} ms`);
  assert.deepEqual(b.result(), R);
  // The values with no model are cheap enough for load.
  const t1 = performance.now();
  S.pageValues();
  assert.ok(performance.now() - t1 < 50);
});

test('leakage scores are browser-stable', () => {
  // AUC is a rank statistic: nudge each score by its own random sign (1 ± 1e-12), check the
  // nudge reaches the scores and no quoted number moves.
  const rng = mulberry32(7);
  const nudge = (p) => p.map((x) => x * (1 + (rng() < 0.5 ? -1 : 1) * 1e-12));
  const runs = {};
  for (const k of S.SCENARIOS) {
    runs[k] = {};
    for (const side of ['leaky', 'honest']) {
      const p = nudge(R.runs[k][side].p);
      assert.notDeepEqual(p, R.runs[k][side].p);
      runs[k][side] = { y: R.runs[k][side].y, p };
    }
  }
  const honest = S.SEEDS.map((seed) => {
    const sel = leakageRuns({ seed }).select.honest;
    const p = nudge(sel.p);
    assert.notDeepEqual(p, sel.p);
    return auc(sel.y, p);
  });
  assert.deepEqual(S.leakValues(S.scoresFrom(runs, honest)), S.leakValues(R));
  // The same nudge at 0.5 does move them, so the check can fail.
  const big = (p) => p.map((x, i) => x * (1 + (i % 2 ? -1 : 1) * 0.5 * ((i * 7919) % 13) / 13));
  const moved = {};
  for (const k of S.SCENARIOS) moved[k] = { leaky: { y: R.runs[k].leaky.y, p: big(R.runs[k].leaky.p) }, honest: { y: R.runs[k].honest.y, p: big(R.runs[k].honest.p) } };
  assert.notDeepEqual(S.leakValues(S.scoresFrom(moved, R.honestBySeed)), S.leakValues(R));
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

test('switch per scenario shows its pair', () => {
  const { svg, controls, spans, crank } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: true });
  assert.equal(stage.count, 5);
  // Nothing heavy at load: step 1 draws the diagram, no scores yet.
  stage.show(0);
  const group = controls.children[0];
  assert.equal(group.style.display, 'none');
  assert.match(svg.attrs['aria-label'], /kept apart/);
  assert.equal(spans.find((s) => s.dataset.value === 'sel-leaky').textContent, '');
  // A direct load of step 2: "working out" first, then the pair once the frames have run.
  stage.show(1);
  assert.match(svg.attrs['aria-label'], /being worked out/);
  crank();
  assert.equal(spans.find((s) => s.dataset.value === 'sel-leaky').textContent, V['sel-leaky']);
  const [leakyBtn, fixedBtn] = group.children;
  const keys = [['sel-leaky', 'sel-honest'], ['ans-leaky', 'ans-honest'], ['time-leaky', 'time-honest']];
  for (const i of [1, 2, 3]) {
    stage.show(i);
    assert.equal(group.style.display, '');
    // Arrives showing the mistake, both bars drawn with their values.
    assert.equal(leakyBtn.attrs['aria-pressed'], 'true');
    assert.equal(fixedBtn.attrs['aria-pressed'], 'false');
    assert.match(svg.attrs['aria-label'], /^With the mistake/);
    const [kl, kh] = keys[i - 1];
    assert.ok(texts(svg).includes(V[kl]) && texts(svg).includes(V[kh]), `step ${i + 1} pair`);
    assert.match(svg.attrs['aria-label'], new RegExp(`with the mistake ${V[kl]}, fixed ${V[kh]}`));
    fixedBtn.handlers.click();
    assert.equal(fixedBtn.attrs['aria-pressed'], 'true');
    assert.match(svg.attrs['aria-label'], /^Fixed/);
    leakyBtn.handlers.click();
    assert.match(svg.attrs['aria-label'], /^With the mistake/);
    fixedBtn.handlers.click();
  }
  // The time picture's split: random by term on arrival, earlier/later when fixed.
  stage.show(3);
  assert.match(svg.attrs['aria-label'], /85, 82, 78, 85, 70 of 200/);
  fixedBtn.handlers.click();
  assert.match(svg.attrs['aria-label'], /terms 1 to 3 train, terms 4 and 5 test/);
  // Step 5: all three pairs, no switch; a stray click does nothing.
  stage.show(4);
  assert.equal(group.style.display, 'none');
  const before = svg.attrs['aria-label'];
  fixedBtn.handlers.click();
  assert.equal(svg.attrs['aria-label'], before);
  stage.show(0);
  leakyBtn.handlers.click();
  assert.match(svg.attrs['aria-label'], /kept apart/);
  stage.show(4);
  for (const [kl, kh] of keys) assert.ok(texts(svg).includes(V[kl]) && texts(svg).includes(V[kh]));
  cleanup();
});

test('build starts on first show of a scores step, and show() pauses it', () => {
  const ctor = src.slice(src.indexOf('export function createStage'));
  const beforeShow = ctor.slice(0, ctor.indexOf('show(i)'));
  assert.doesNotMatch(beforeShow.replace(/function build\(\)[\s\S]*?\n  }\n/, ''), /lessonResult\(|builder\.step\(\d|leakageRuns\(/);
  assert.match(ctor, /createTrainLoop\(/);
  assert.match(src.slice(src.indexOf('show(i) {')), /^show\(i\) \{\s*if \(loop\) loop\.pause\(\);[\s\S]*if \(i >= 1\) build\(\);/);
  // Leaving mid-build and coming back finishes it.
  const { svg, controls, spans, crank } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: false });
  stage.show(4);
  stage.show(0);
  crank();
  assert.equal(spans.find((s) => s.dataset.value === 'time-honest').textContent, '');
  stage.show(4);
  crank();
  assert.equal(spans.find((s) => s.dataset.value === 'time-honest').textContent, V['time-honest']);
  assert.match(svg.attrs['aria-label'], /Random split 0\.823, earlier to later 0\.752/);
  cleanup();
});

test('page values are computed and match the page', () => {
  assert.equal(V['n-test'], String(N_TEST));
  assert.equal(V['n-train'], String(N_TRAIN));
  assert.deepEqual([V['resit-fail'], V['resit-pass']], [`${100 * LEAK_RESIT.fail}%`, `${100 * LEAK_RESIT.pass}%`]);
  assert.deepEqual([V['seed-sel'], V['seed-ans-train'], V['seed-ans-test'], V['seed-term-first'], V['seed-term-last'], V['seed-split']], ['104', '204', '205', '304', '308', '404']);
  assert.deepEqual([V['seed-sel-first'], V['seed-sel-last']], ['101', '112']);
  const spans = spansIn(html);
  assert.ok(spans.length >= 70);
  for (const [, key, text] of spans) {
    assert.ok(key in V, `unknown value ${key}`);
    assert.equal(text, V[key], key);
  }
  for (const key of Object.keys(V)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 5);
  assert.match(html, /<title>Leakage and honest scores · ML Explorer<\/title>/);
  assert.match(html, /<h1>Leakage and honest scores<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="data-leakage">/);
  assert.match(html, /Level 8 · In practice/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/data-leakage\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/data-leakage\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/interpretability\/">Next lesson: Explaining a model →<\/a>/);
  assert.match(beforeFold(stepText(1)), /href="\/ml\/train-test\/"/);
  assert.match(beforeFold(stepText(1)), /href="\/ml\/evaluation\/"/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /Picking features on all rows before the split, why is the score too high\?/);
  assert.match(html, /Why test on later terms when data come in time order\?/);
  // The positive class is said once, where the AUC is recalled.
  assert.equal((html.match(/the positive class is "fails"/gi) || []).length, 1);
  assert.match(beforeFold(stepText(1)), /the positive class is "fails"/);
  // "Features" (the quiz's word) is glossed where the columns are chosen.
  assert.match(stepText(2), /columns \(features\)/);
  // The leaked column is named plainly and why it leaks is said in step text.
  assert.match(beforeFold(stepText(3)), /"resit booked"/);
  assert.match(beforeFold(stepText(3)), /It is recorded after the result, and it carries much of the answer/);
  // Picture elements and controls named in step text.
  assert.match(beforeFold(stepText(1)), /Look at the picture/);
  assert.match(beforeFold(stepText(2)), /Press "Fixed"/);
  assert.match(beforeFold(stepText(3)), /Press "Fixed"/);
  assert.match(beforeFold(stepText(4)), /Press "Fixed"/);
  assert.match(beforeFold(stepText(4)), /terms \(dashed violet\), so the model/);
  assert.match(beforeFold(stepText(5)), /The picture shows all three pairs: each dashed violet bar \(mistake\) is taller than its solid cyan bar \(fixed\)/);
  // Quiz answers and misconceptions backed by step text.
  assert.match(beforeFold(stepText(2)), /so the <span data-value="sel-half">100<\/span> test rows help choose\. Noise columns that match those test students' results by chance get kept/);
  assert.match(beforeFold(stepText(4)), /The model meets the change for the first time, as it would in use/);
  assert.match(beforeFold(stepText(4)), /takes its <span data-value="n-test">400<\/span> test rows from all <span data-value="terms">5<\/span> terms/);
  assert.match(beforeFold(stepText(5)), /None is a bug: each runs without an error/);
  // Further reading: checked against the Crossref DOI record.
  assert.match(html, /Kaufman, Rosset, Perlich &amp; Stitelman, "Leakage in data mining: formulation, detection, and avoidance", <em>ACM Transactions on Knowledge Discovery from Data<\/em> 6\(4\), 2012/);
  // Maths rendered.
  assert.match(html, /class="katex"/);
  assert.equal((html.match(/class="tex"/g) || []).length, 9);
  // The forward line is last in step 5's text.
  const s5 = beforeFold(stepText(5));
  assert.ok(s5.indexOf('The next lesson, "Explaining a model"') > s5.lastIndexOf('taller'));
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|decides|understands?|feels?|believes?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  for (let n = 1; n <= 5; n++) {
    const text = beforeFold(stepText(n)).replace(/<h2>[\s\S]*?<\/h2>/, '').replace(/<[^>]+>/g, ' ');
    const words = (text.match(/\S+/g) || []).filter((w) => /\w/.test(w)).length;
    assert.ok(words <= 110, `step ${n}: ${words} words`);
  }
});
