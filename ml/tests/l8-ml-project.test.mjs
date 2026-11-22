import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  FEATURES, PSI_ALARM, pageData, predict, splitRows, fitLogistic, bootstrap, bootstrapCI, bootstrapCISteps,
} from '../assets/practice.js';
import {
  PROJECT_SETTINGS, PROJECT_SEEDS, LATER_SHIFT, THRESHOLD, projectRun, projectRunSteps, projectData,
  projectReport, formatOutput, kitFiles, EXPECTED_OUTPUT, WALKTHROUGH,
} from '../assets/practice-kit.js';

const drive = (g) => { let s; let yields = 0; while (!(s = g.next()).done) yields++; return { value: s.value, yields }; };

test('practice.js: the sliced bootstrap equals bootstrapCI and keeps bootstrap unchanged', () => {
  const { test: rows, model } = pageData();
  const y = rows.map((r) => r.fail);
  const p = predict(model, rows);
  const pa = p.map((v, i) => v * 0.5 + (i % 7) / 14);
  // Outputs before the loop became a generator (saved from the base commit's code).
  const ci = bootstrapCI(y, p, { B: 300, seed: 21 });
  assert.equal(ci.lo, 0.7851503829209114);
  assert.equal(ci.stats.length, 300);
  assert.equal(bootstrap(y, pa, p, { B: 300, seed: 22 }).lo, 0.07266533611161242);
  assert.deepEqual(bootstrapCI([1, 0], [0.3, 0.2], { B: 20, seed: 3 }), { stats: Array(10).fill(1), lo: 1, hi: 1, skipped: 10 });
  // The generator yields after every chunk of resamples but the last, and returns the same result.
  for (const [B, chunk] of [[300, 50], [301, 50], [1000, 40], [7, 50]]) {
    const { value, yields } = drive(bootstrapCISteps(y, p, { B, seed: 21, chunk }));
    assert.equal(yields, Math.ceil(B / chunk) - 1, `${B} ${chunk}`);
    assert.deepEqual(value, bootstrapCI(y, p, { B, seed: 21 }));
  }
  assert.deepEqual(drive(bootstrapCISteps([1, 0], [0.3, 0.2], { B: 20, seed: 3 })).value, bootstrapCI([1, 0], [0.3, 0.2], { B: 20, seed: 3 }));
});

test('practice-kit.js: the sliced run equals projectRun', () => {
  const { value, yields } = drive(projectRunSteps());
  assert.ok(yields > 20);
  assert.deepEqual(value.run, projectRun());
  // It also hands back the rows and the fitted model it scored, for the page's extra counts.
  const { rows } = projectData();
  const { train, test: held } = splitRows(rows, PROJECT_SETTINGS.nTest / rows.length, PROJECT_SEEDS.split);
  assert.deepEqual(value.train, train);
  assert.deepEqual(value.test, held);
  assert.deepEqual(value.model, fitLogistic(train, { eta: PROJECT_SETTINGS.eta, steps: PROJECT_SETTINGS.steps }));
  // Other settings too (the kit's own small settings).
  const small = { ...PROJECT_SETTINGS, steps: 50, B: 200, repeats: 3 };
  assert.deepEqual(drive(projectRunSteps(small)).value.run, projectRun(small));
  // projectReport with a given interval is projectReport without one.
  const ci = bootstrapCI(held.map((r) => r.fail), predict(value.model, held), { B: PROJECT_SETTINGS.B, seed: PROJECT_SEEDS.boot });
  assert.deepEqual(projectReport({ ...value, later: value.later }, PROJECT_SETTINGS, ci), projectRun());
});

// ---- the lesson ----------------------------------------------------------------------
import * as S from '../ml-project/stage.js';
import { students, auc, reliabilityBins } from '../assets/practice.js';

const html = readFileSync(new URL('../ml-project/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../ml-project/stage.js', import.meta.url), 'utf8');
const stepText = (n) => {
  const from = html.indexOf(`id="step-${n}"`);
  const to = n < 7 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  return html.slice(from, to);
};
const beforeFold = (part) => part.slice(0, part.includes('<details') ? part.indexOf('<details') : undefined);
const spansIn = (part) => [...part.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
const plainText = (part) => part.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
const RUN = projectRun();
const R = S.lessonRun();
const V = S.pageValues();

test('every number shown equals projectRun', () => {
  // The main story, against practice-kit.js with one literal value: the test AUC.
  assert.equal(RUN.auc.toFixed(3), '0.832');
  assert.deepEqual(R.run, RUN);
  assert.equal(V['auc'], RUN.auc.toFixed(3));
  assert.equal(V['acc'], RUN.acc.toFixed(3));
  assert.equal(V['base-acc'], RUN.baselineAcc.toFixed(3));
  assert.deepEqual([V['ci-lo'], V['ci-hi']], RUN.ci.map((v) => v.toFixed(3)));
  assert.deepEqual([V['n-train'], V['n-test'], V['n-later'], V['n-rows']], ['600', '400', '400', '1,000']);
  for (const f of FEATURES) {
    assert.equal(V[`psi-${f}`], RUN.psi[f].toFixed(3));
    assert.equal(V[`imp-${f}`], RUN.importance.find((o) => o.feature === f).mean.toFixed(3));
  }
  assert.equal(V['boot-b'], '1,000');
  assert.equal(V['repeats'], String(PROJECT_SETTINGS.repeats));
  assert.equal(V['threshold'], THRESHOLD.toFixed(2));
  // The grid's counts use the run's own model and test rows, and agree with its printed lines.
  const c = S.confusion(R.model, R.test);
  assert.equal(c.tp + c.fn + c.fp + c.tn, RUN.rows.test);
  assert.equal((c.tp + c.tn) / RUN.rows.test, RUN.acc);
  assert.equal(c.tp + c.fn, Math.round(RUN.rows.test * (1 - RUN.baselineAcc)));
  assert.equal(RUN.baseline, 'pass');
  assert.deepEqual([V['tp'], V['fn'], V['fp'], V['test-fails']], ['60', '61', '24', '121']);
  // The calibration numbers come from the run's table.
  const cal = S.calibrationStory(RUN.calibration);
  assert.deepEqual(RUN.calibration, reliabilityBins(R.test.map((r) => r.fail), predict(R.model, R.test), 10));
  assert.deepEqual([V['cal-gap'], V['cal-top-gap'], V['cal-top-bin'], V['cal-top-n'], V['cal-one']], ['0.040', '0.107', '0.6–0.7', '20', '0.05']);
  assert.equal(cal.rows.length, 10);
  // Seeds and settings quoted in About the data.
  assert.deepEqual([V['seed-data'], V['seed-later'], V['seed-split'], V['seed-boot'], V['seed-perm']], ['12', '13', '14', '15', '16']);
  assert.equal(V['shift'], String(LATER_SHIFT));
  const { rows } = projectData();
  const raw = students({ n: 1000, seed: PROJECT_SEEDS.data });
  assert.deepEqual(raw, students({ n: 1000, seed: PROJECT_SEEDS.data, failShare: S.FAIL_CHANCE }));
  assert.equal(rows.length, raw.length);
});

test('the stories the steps tell', () => {
  // Step 2–3: the model beats the baseline; the interval holds the AUC.
  assert.ok(RUN.acc > RUN.baselineAcc);
  assert.ok(RUN.ci[0] < RUN.auc && RUN.auc < RUN.ci[1]);
  // Step 3: "a lower threshold trades more false alarms for fewer misses" (checked at 0.3 and 0.4).
  const at = S.confusion(R.model, R.test);
  for (const t of [0.4, 0.3]) {
    const lower = S.confusion(R.model, R.test, t);
    assert.ok(lower.fn < at.fn && lower.fp > at.fp, String(t));
  }
  // Step 3's fold: THRESHOLD changes accuracy, not the AUC (the AUC uses the chances only).
  assert.equal(auc(R.test.map((r) => r.fail), predict(R.model, R.test)), RUN.auc);
  // Step 4: the largest gap sits in a small bin; one student is 1/n of its share.
  const cal = S.calibrationStory(RUN.calibration);
  assert.equal(cal.top.n, Math.min(...cal.rows.filter((b) => Math.abs(b.gap) >= 0.1).map((b) => b.n)));
  assert.ok(cal.rows.every((b) => b === cal.top || Math.abs(b.gap) < Math.abs(cal.top.gap)));
  assert.ok(cal.top.n <= 20);
  // Step 4: the gaps go both ways (no steady pattern for a temperature to fix).
  assert.deepEqual([V['cal-up'], V['cal-down']], ['5', '5']);
  assert.equal(cal.rows.filter((r) => r.gap > 0).length + cal.rows.filter((r) => r.gap < 0).length, cal.rows.length);
  const ups = cal.rows.map((r) => r.gap > 0);
  assert.ok(ups.some((u, i) => i > 0 && u !== ups[i - 1] && i < ups.length - 1), 'signs alternate inside the table, not one run each');
  assert.deepEqual(ups, [true, true, false, true, true, false, true, false, false, false]);
  // Step 5: quiz most, then hours, attendance least.
  assert.deepEqual(S.importanceOrder(RUN).map((o) => o.feature), ['quiz', 'hours', 'attendance']);
  assert.deepEqual([V['imp-top'], V['imp-low']], ['quiz', 'attendance']);
  // Step 6: all three inputs reach the alarm line (the kit's tests show the same draw without the move raises none).
  assert.ok(FEATURES.every((f) => RUN.psi[f] >= PSI_ALARM));
  assert.equal(RUN.alarm, true);
  assert.equal(V['psi-max'], '0.403');
  // later.csv has inputs only.
  assert.equal(kitFiles()['later.csv'].split('\n')[0], FEATURES.join(','));
});

test('quoted numbers are browser-stable', () => {
  // Nudge the fitted weights (non-uniformly, both ways) and recompute every quoted value.
  const nudge = (m, sgn) => ({ ...m, w0: m.w0 * (1 + sgn * 1e-12), w: m.w.map((w, j) => w * (1 + sgn * (j + 1) * 1e-12)) });
  for (const sgn of [1, -1]) {
    const model = nudge(R.model, sgn);
    const run = projectReport({ train: R.train, test: R.test, later: R.later, model });
    const W = S.pageValues({ ...R, run, model });
    for (const key of Object.keys(V)) assert.equal(W[key], V[key], key);
  }
  // PSI values (logarithms) are well away from a rounding edge and from the alarm line.
  for (const f of FEATURES) {
    const v = RUN.psi[f];
    assert.ok(Math.abs(v * 1000 - Math.round(v * 1000) - 0.5 * Math.sign(v * 1000 - Math.round(v * 1000))) > 1e-6);
    assert.ok(Math.abs(v - PSI_ALARM) > 1e-6);
  }
  // The check can fail: a large nudge moves quoted numbers.
  const model = { ...R.model, w: R.model.w.map((w, j) => w * (1 + 0.2 * (j + 1))) };
  const W = S.pageValues({ ...R, run: projectReport({ train: R.train, test: R.test, later: R.later, model }), model });
  assert.ok(Object.keys(V).some((key) => W[key] !== V[key]));
});

test('kit shown equals kitFiles', () => {
  const KIT = kitFiles();
  assert.deepEqual(S.kitBlocks().map((b) => b.path), Object.keys(KIT));
  for (const b of S.kitBlocks()) assert.equal(b.text, KIT[b.path], b.path);
  // The stage shows the picked file's text in the code block, byte for byte.
  const { svg, controls, host } = fakeDom();
  const stage = S.createStage(svg, { controls });
  stage.show(S.KIT_STEP);
  const k = kitParts(host());
  assert.equal(k.tabs.length, 5);
  k.tabs.forEach((t, i) => {
    t.handlers.click();
    const path = Object.keys(KIT)[i];
    assert.equal(k.pre.textContent, KIT[path], path);
    assert.equal(k.name.textContent, path);
    assert.equal(t.attrs['aria-pressed'], 'true');
    assert.equal(k.copy.attrs['aria-label'], `Copy ${path}`);
  });
  assert.match(src, /pre\.textContent = b\.text/);
  cleanup();
});

test('expected output shown equals EXPECTED_OUTPUT, next to the walkthrough', () => {
  assert.equal(S.expectedOutput(), EXPECTED_OUTPUT());
  assert.doesNotMatch(src, /EXPECTED_OUTPUT\(/);
  assert.equal(EXPECTED_OUTPUT(), formatOutput(RUN));
  // Every number steps 2 to 6 quote appears in the printed output.
  for (const key of ['base-acc', 'acc', 'auc', 'ci-lo', 'ci-hi', 'psi-hours', 'psi-attendance', 'psi-quiz', 'imp-hours', 'imp-attendance', 'imp-quiz']) {
    assert.ok(EXPECTED_OUTPUT().includes(V[key]), key);
  }
  const { svg, controls, host, crank } = fakeDom();
  const stage = S.createStage(svg, { controls });
  stage.show(S.KIT_STEP);
  const h = host();
  const k = kitParts(h);
  // Shown once the run's pieces are done (EXPECTED_OUTPUT itself is one long task).
  assert.equal(k.out.textContent, 'working out the project…');
  crank();
  assert.equal(k.out.textContent, EXPECTED_OUTPUT());
  // Order: files, expected output, then the walkthrough right after it.
  const heads = h.children.filter((n) => n.tag === 'h3').map((n) => n.textContent);
  assert.deepEqual(heads, ['The kit: five files', 'Expected output', 'Walkthrough']);
  assert.equal(h.children.indexOf(k.out) + 2, h.children.indexOf(k.ol));
  // The walkthrough: every step, numbered, with its commands and note; lesson paths become links.
  assert.equal(k.ol.tag, 'ol');
  assert.equal(k.ol.children.length, WALKTHROUGH.length);
  WALKTHROUGH.forEach((s, i) => {
    const li = k.ol.children[i];
    assert.equal(li.children[0].textContent, s.title);
    if (s.commands.length) assert.equal(li.children[1].textContent, s.commands.join('\n'));
    const p = li.children.at(-1);
    assert.equal(p.children.map((n) => n.textContent).join(''), s.note);
  });
  const links = walk(k.ol).filter((n) => n.tag === 'a');
  assert.deepEqual(links.map((a) => a.href), ['/ml/git-save-points/']);
  assert.match(WALKTHROUGH[3].note, /expected output on this page/);
  assert.equal(S.KIT_STEP, 6);
  assert.equal(WALKTHROUGH.length, 7);
  // The step's pictures are swapped: the SVG is hidden on the kit step and back on the others.
  assert.equal(svg.style.display, 'none');
  assert.equal(h.style.display, '');
  stage.show(0);
  assert.equal(svg.style.display, '');
  assert.equal(h.style.display, 'none');
  cleanup();
});

test('copy buttons use the clipboard API with a visible fallback', async () => {
  assert.equal(S.COPY_LABEL, 'Copy');
  assert.equal(S.COPIED_LABEL, 'Copied');
  assert.equal(S.SELECTED_LABEL, 'Selected: press Ctrl+C (⌘C on Mac)');
  const KIT = kitFiles();
  const run = async (clipboard) => {
    const seen = { selected: 0, label: S.COPY_LABEL };
    const out = await S.copyCode(KIT['project.py'], { clipboard, select: () => { seen.selected += 1; }, setLabel: (t) => { seen.label = t; } });
    return { out, ...seen };
  };
  let written = null;
  const ok = await run({ writeText: async (t) => { written = t; } });
  assert.deepEqual([ok.out, ok.selected, ok.label, written], ['copied', 0, S.COPIED_LABEL, KIT['project.py']]);
  for (const clip of [undefined, {}, { writeText: () => Promise.reject(new Error('denied')) }, { writeText: () => { throw new Error('boom'); } }]) {
    const r = await run(clip);
    assert.deepEqual([r.out, r.selected, r.label], ['selected', 1, S.SELECTED_LABEL]);
  }
  // In the stage: with a clipboard the file's text is written; without one it is selected.
  for (const withClip of [true, false]) {
    const said = [];
    const { svg, controls, host, doc } = fakeDom();
    let wrote = null;
    doc.defaultView = { navigator: withClip ? { clipboard: { writeText: async (t) => { wrote = t; } } } : {} };
    const stage = S.createStage(svg, { controls, announce: (t) => said.push(t) });
    stage.show(S.KIT_STEP);
    const k = kitParts(host());
    k.tabs[2].handlers.click();
    await k.copy.handlers.click();
    if (withClip) {
      assert.equal(wrote, KIT['project.py']);
      assert.equal(k.copy.textContent, S.COPIED_LABEL);
      assert.equal(said.at(-1), 'project.py copied.');
    } else {
      assert.equal(doc.selected, k.pre);
      assert.equal(k.copy.textContent, S.SELECTED_LABEL);
      assert.match(said.at(-1), /project\.py is selected/);
    }
    cleanup();
  }
  assert.match(src, /copyBtn\.addEventListener\('click'/);
});

function fakeDom() {
  S.clearRun();
  const make = (tag) => {
    const n = {
      tag, attrs: {}, children: [], style: {}, dataset: {}, handlers: {}, textContent: '', value: '',
      setAttribute(k, val) { n.attrs[k] = String(val); },
      getAttribute(k) { return n.attrs[k]; },
      appendChild(c) { n.children.push(c); return c; },
      append(...cs) { for (const c of cs) n.children.push(typeof c === 'string' ? { tag: '#text', textContent: c, children: [] } : c); },
      replaceChildren() { n.children = []; },
      addEventListener(type, f) { n.handlers[type] = f; },
      after(c) { n.next = c; },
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
    createRange: () => ({ selectNodeContents(node) { this.node = node; } }),
    getSelection: () => ({ removeAllRanges() {}, addRange(r) { doc.selected = r.node; } }),
  };
  globalThis.document = doc;
  const frames = [];
  globalThis.requestAnimationFrame = (f) => { frames.push(f); return frames.length; };
  globalThis.cancelAnimationFrame = () => {};
  const crank = (max = 5000) => { let k = 0; while (frames.length && k++ < max) frames.shift()(); return k; };
  const svg = make('svg');
  svg.ownerDocument = doc;
  const controls = make('div');
  return { svg, controls, spans, crank, frames, doc, host: () => svg.next };
}
const walk = (n, out = []) => { out.push(n); for (const c of n.children || []) walk(c, out); return out; };
const texts = (svg) => walk(svg).filter((n) => n.tag === 'text').map((n) => n.textContent);
const cleanup = () => { delete globalThis.document; delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame; };
const span = (spans, k) => spans.find((s) => s.dataset.value === k).textContent;
const kitParts = (h) => {
  const [, tabs, head, pre, , out, , ol] = h.children;
  return { tabs: tabs.children, name: head.children[0], copy: head.children[1], pre, out, ol };
};

test('direct loads show what each step describes, with nothing heavy in the first task', () => {
  for (const reduced of [false, true]) {
    for (let i = 0; i < S.STEP_COUNT; i++) {
      const { svg, controls, crank, spans } = fakeDom();
      const stage = S.createStage(svg, { controls, reduced });
      assert.equal(stage.count, 7);
      const t0 = performance.now();
      stage.show(i);
      assert.ok(performance.now() - t0 < 50);
      assert.equal(stage.work().done, false);
      if (i >= 1 && i <= 5) assert.match(svg.attrs['aria-label'], /being worked out/);
      crank();
      assert.equal(stage.work().done, true);
      for (const k of Object.keys(V)) assert.equal(span(spans, k), V[k], k);
      const aria = svg.attrs['aria-label'];
      const t = texts(svg);
      if (i === 0) {
        assert.match(aria, /^students\.csv: 1,000 rows/);
        assert.ok(t.includes('… 995 more rows'));
        assert.ok(t.includes('missed') && t.includes('false alarm'));
      }
      if (i === 1) {
        assert.match(aria, /600 to train the model, 400 held back for testing.*always "pass", is right on 0\.698/);
        assert.ok(t.includes('train: 600 rows') && t.includes('test: 400 rows'));
      }
      if (i === 2) {
        assert.match(aria, /caught 60, missed 61, false alarms 24, cleared 255\. Accuracy 0\.787 against the baseline's 0\.698\. AUC 0\.832, 95% interval 0\.790 to 0\.872/);
        assert.ok(t.includes('caught') && t.includes('60') && t.includes('0.832'));
      }
      if (i === 3) {
        assert.match(aria, /0\.6–0\.7: 20 rows, predicted 0\.643, observed 0\.750/);
        assert.match(aria, /largest gap is in the 0\.6–0\.7 bin/);
        assert.ok(t.includes('+0.107'));
      }
      if (i === 4) {
        assert.match(aria, /quiz 0\.208, hours 0\.081, attendance 0\.028/);
      }
      if (i === 5) {
        assert.match(aria, /hours 0\.403, attendance 0\.296, quiz 0\.262\. At or above the alarm line of 0\.2: hours, attendance, quiz/);
        assert.ok(t.includes('0.403 !') && t.includes('alarm line 0.2'));
      }
      if (i === 6) assert.equal(svg.style.display, 'none');
      for (const n of walk(svg)) for (const v of Object.values(n.attrs || {})) assert.doesNotMatch(v, /NaN|Infinity|undefined/);
      for (const x of t) assert.doesNotMatch(x, /NaN|Infinity|undefined|null/);
      cleanup();
    }
  }
});

test('the run works in small pieces', () => {
  const g = S.runSteps();
  let pieces = 0;
  for (let s; ;) {
    const t0 = performance.now();
    s = g.next();
    pieces++;
    assert.ok(performance.now() - t0 < 50, 'piece under 50 ms');
    if (s.done) break;
  }
  assert.ok(pieces > 30);
  // The loop stops by itself when done, and showing another step draws from the finished run.
  const { svg, controls, crank, frames } = fakeDom();
  const stage = S.createStage(svg, { controls });
  stage.show(2);
  crank();
  assert.equal(frames.length, 0);
  const before = stage.work().pieces;
  stage.show(4);
  assert.equal(stage.work().pieces, before);
  assert.match(svg.attrs['aria-label'], /^Permutation importance/);
  cleanup();
});

test('page values are computed and match the page', () => {
  const spans = spansIn(html);
  assert.ok(spans.length >= 50);
  for (const [, key, text] of spans) {
    assert.ok(key in V, `unknown value ${key}`);
    assert.equal(text, V[key], key);
  }
  for (const key of Object.keys(V)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
});

test('each decision links its lesson', () => {
  const lessons = {
    '/ml/train-test/': 'Train, validate, test', '/ml/data-leakage/': 'Leakage and honest scores',
    '/ml/logistic-regression/': 'Logistic regression', '/ml/evaluation/': 'Choosing a metric',
    '/ml/calibration/': 'Do the probabilities mean what they say?', '/ml/interpretability/': 'Explaining a model',
    '/ml/drift/': 'When the world changes',
  };
  for (let n = 2; n <= 6; n++) {
    for (const href of S.DECISION_LINKS[n - 1]) {
      assert.ok(beforeFold(stepText(n)).includes(`<a href="${href}">${lessons[href]}</a>`), `step ${n} links ${href}`);
      const page = readFileSync(new URL(`../..${href}index.html`, import.meta.url), 'utf8');
      assert.ok(page.includes(`<h1>${lessons[href]}</h1>`), href);
    }
  }
  assert.equal(Object.keys(lessons).length, S.DECISION_LINKS.flat().filter(Boolean).length);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 7);
  assert.match(html, /<title>A project, start to finish · ML Explorer<\/title>/);
  assert.match(html, /<h1>A project, start to finish<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="ml-project">/);
  assert.match(html, /Level 8 · In practice/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/ml-project\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/ml-project\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/">Back to the path →<\/a>/);
  assert.match(html, /That is the end of the path\./);
  assert.match(html, /<a href="\/ml\/git-save-points\/">Toolkit<\/a>/);
  assert.match(html, /<a href="\/ml\/notation\/">notation page<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /<legend>Which step must come before choosing the model\?<\/legend>/);
  assert.match(html, /<legend>The later batch raises the alarm\. What next\?<\/legend>/);
  assert.equal((html.match(/"fails" as the positive class/g) || []).length, 1);
  assert.match(beforeFold(stepText(1)), /"fails" as the positive class/);
  // R10: the grid's plain names tied once to TP/FN/FP/TN.
  assert.equal((html.match(/caught is a true positive \(TP\), missed a false negative \(FN\), false alarm a false positive \(FP\) and cleared a true negative \(TN\)/g) || []).length, 1);
  // Quiz answers backed by step text.
  assert.match(beforeFold(stepText(2)), /held back and never used for fitting/);
  assert.match(beforeFold(stepText(2)), /nothing from the test rows leaks in/);
  assert.match(beforeFold(stepText(4)), /the model's predicted chances/);
  assert.match(beforeFold(stepText(5)), /scores the model again/);
  assert.match(beforeFold(stepText(6)), /who fails is not known yet/);
  assert.match(beforeFold(stepText(6)), /The alarm says the inputs moved, not why/);
  assert.match(beforeFold(stepText(6)), /look at what moved, check accuracy once these students' answers \(who failed\) are in, and consider retraining on recent students/);
  assert.match(beforeFold(stepText(4)), /The gaps go both ways/);
  assert.match(html, /answers are in \(step 6\)\.<\/p>/);
  assert.match(beforeFold(stepText(6)), /may not hold now/);
  assert.match(beforeFold(stepText(5)), /describes the model, not the students/);
  // Step 7: the kit, the expected output beside the walkthrough, the harmless cache folder.
  assert.match(beforeFold(stepText(7)), /expected output shown above the walkthrough, with the same scores and tables as steps 2 to 6/);
  assert.match(beforeFold(stepText(7)), /__pycache__/);
  assert.match(beforeFold(stepText(7)), /press "Copy"/);
  // Further reading: the design's list only.
  assert.match(html, /James, Witten, Hastie &amp; Tibshirani, <cite>An Introduction to Statistical Learning<\/cite> \(2nd ed\.\)/);
  assert.equal((html.match(/<ol class="reading">[\s\S]*?<\/ol>/)[0].match(/<li>/g) || []).length, 1);
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|decides?|understands?|feels?|believes?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  const banned = new RegExp(['git' + 'hub', '\\bpages\\b(?!\\.dev)', '\\bactions\\b', 'scratch' + 'pad', 'cl' + 'aude', 'anth' + 'ropic', 'open' + 'ai'].join('|'), 'i');
  assert.doesNotMatch(html + src, banned);
  assert.doesNotMatch(plainText(body), /\bcauses?\b/i);
  for (let n = 1; n <= 7; n++) {
    const t = beforeFold(stepText(n)).replace(/<h2>[\s\S]*?<\/h2>/, '').replace(/<[^>]+>/g, ' ');
    const words = (t.match(/\S+/g) || []).filter((w) => /\w/.test(w)).length;
    assert.ok(words <= 110, `step ${n}: ${words} words`);
  }
});
