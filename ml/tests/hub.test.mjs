// Tests for the two hub pages: the landing page /ml/ and the notation page.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync, readdirSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { PATH, TOOLKIT, TOTAL_LIVE, lessonHref, firstNotDone, startLink, nextLesson, toolkitDoneCount } from '../assets/path.js';
import { mean, variance, sd, olsFit, mse, mae } from '../assets/maths.js';
import { sigmoid, logLoss, gini, accuracy, confusion } from '../assets/classify.js';
import { inertia, pca2 } from '../assets/unsupervised.js';
import { mlpForward, ACT, bceLogit, optInit, optStep } from '../assets/nn.js';
import { convOutSize, conv2d, cnnInit, cnnParamCount } from '../assets/conv.js';
import { rnnForward } from '../assets/rnn.js';
import { ALPHABET } from '../assets/world.js';
import { softmax } from '../assets/text.js';
import { scaledDot, layerNorm } from '../assets/attn.js';
import { ddpmSchedule } from '../assets/gen.js';

const ML = fileURLToPath(new URL('..', import.meta.url));
const read = (p) => readFileSync(ML + p, 'utf8');
const landing = () => read('index.html');
const notation = () => read('notation/index.html');

const decode = (s) => s.replace(/&quot;/g, '"').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const stripTags = (s) => decode(s.replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ').trim();
const LIVE = PATH.flatMap((l) => l.lessons);

// The path block on the landing page, up to its closing marker.
function pathBlock(html) {
  const m = /<ol class="hub-path"[\s\S]*?<!-- \/hub-path -->/.exec(html);
  assert.ok(m, 'landing page has ol.hub-path closed by <!-- /hub-path -->');
  return m[0];
}

// Splits the path block into one chunk per level, keyed by data-level.
function levelChunks(block) {
  const parts = block.split(/(?=<li class="hub-level[^"]*" data-level=")/).slice(1);
  return parts.map((chunk) => ({ level: /data-level="([^"]+)"/.exec(chunk)[1], chunk }));
}

test('firstNotDone walks the path in order', () => {
  const none = new Set();
  assert.equal(firstNotDone((s) => none.has(s)).slug, LIVE[0].slug);
  const two = new Set([LIVE[0].slug, LIVE[1].slug]);
  assert.equal(firstNotDone((s) => two.has(s)).slug, LIVE[2].slug);
  const gap = new Set([LIVE[0].slug, LIVE[2].slug]);
  assert.equal(firstNotDone((s) => gap.has(s)).slug, LIVE[1].slug);
  const all = new Set(LIVE.map((l) => l.slug));
  assert.equal(firstNotDone((s) => all.has(s)), null);
});

test('landing path lists every live lesson, in order, matching path.js', () => {
  const block = pathBlock(landing());
  const links = [...block.matchAll(/<a\b([^>]*)>([\s\S]*?)<\/a>/g)].map((m) => ({
    href: /href="([^"]*)"/.exec(m[1])?.[1],
    slug: /data-slug="([^"]*)"/.exec(m[1])?.[1],
    title: stripTags(/<span class="hub-title">([\s\S]*?)<\/span>/.exec(m[2])?.[1] ?? ''),
  }));
  assert.equal(links.length, TOTAL_LIVE);
  assert.deepEqual(
    links,
    LIVE.map((l) => ({ href: lessonHref(l.slug), slug: l.slug, title: l.title })),
  );
});

test('landing path shows every level by name', () => {
  const chunks = levelChunks(pathBlock(landing()));
  assert.deepEqual(chunks.map((c) => c.level), PATH.map((l) => l.level));
  chunks.forEach(({ chunk }, i) => {
    const level = PATH[i];
    assert.ok(stripTags(chunk).includes(level.name), `${level.level} shows its name`);
  });
});

test('startLink picks the one start button from progress', () => {
  const first = LIVE[0];
  assert.deepEqual(startLink(() => false), { label: `Start at L0: ${first.title}`, href: lessonHref(first.slug) });
  const gap = new Set([LIVE[0].slug, LIVE[2].slug]);
  assert.deepEqual(startLink((s) => gap.has(s)), { label: `Continue: ${LIVE[1].title}`, href: lessonHref(LIVE[1].slug) });
  assert.deepEqual(startLink(() => true), { label: `Start again at L0: ${first.title}`, href: lessonHref(first.slug) });
  // Slugs not on the path never count.
  assert.deepEqual(startLink((s) => s === 'retired-lesson'), startLink(() => false));
});

test('landing static start button matches startLink with no progress', () => {
  const m = /<a class="hub-start[^"]*" href="([^"]+)">([\s\S]*?)<\/a>/.exec(landing());
  assert.deepEqual({ label: stripTags(m[2]), href: m[1] }, startLink(() => false));
  assert.equal((landing().match(/class="hub-start/g) || []).length, 1, 'one start button');
});

test('landing start link goes to the first lesson', () => {
  const m = /<a class="hub-start[^"]*" href="([^"]+)">([\s\S]*?)<\/a>/.exec(landing());
  assert.ok(m, 'a.hub-start exists');
  assert.equal(m[1], lessonHref(LIVE[0].slug));
  assert.ok(stripTags(m[2]).includes('L0'));
});

test('landing JSON-LD describes the course and every live lesson', () => {
  const scripts = [...landing().matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)];
  const inline = scripts.filter((s) => !/\bsrc=/.test(s[1]));
  assert.equal(inline.length, 1, 'one inline script only');
  assert.match(inline[0][1], /type="application\/ld\+json"/);
  const ld = JSON.parse(inline[0][2]);
  assert.equal(ld['@context'], 'https://schema.org');
  assert.equal(ld['@type'], 'Course');
  assert.equal(ld.name, 'ML Explorer');
  assert.equal(ld.inLanguage, 'en-NZ');
  assert.equal(ld.isAccessibleForFree, true);
  for (const k of ['provider', 'author']) {
    assert.equal(ld[k]['@type'], 'Person');
    assert.equal(ld[k].name, 'Reju Sam John');
  }
  assert.deepEqual(
    ld.hasPart.slice(0, LIVE.length).map((p) => [p['@type'], p.name, p.url]),
    LIVE.map((l) => ['LearningResource', l.title, `https://reju.nz/ml/${l.slug}/`]),
  );
});

// The Toolkit side track: brand words are allowed only on its own lesson pages.
const BRAND = /github|actions|pages|\bgh\b|python/i;
const TK = TOOLKIT.lessons;

// The Toolkit band on the landing page, up to its closing marker.
function toolkitBand(html) {
  const m = /<section class="hub-toolkit"[\s\S]*?<\/section><!-- \/hub-toolkit -->/.exec(html);
  assert.ok(m, 'landing page has section.hub-toolkit closed by <!-- /hub-toolkit -->');
  return m[0];
}

test('landing shows the Toolkit band with seven lessons by nav title and its own count', () => {
  const html = landing();
  assert.ok(html.indexOf('<!-- /hub-path -->') < html.indexOf('<section class="hub-toolkit"'), 'band comes after the path');
  const band = toolkitBand(html);
  assert.equal(stripTags(/<h2 id="toolkit-title">([\s\S]*?)<\/h2>/.exec(band)[1]), TOOLKIT.name);
  const links = [...band.matchAll(/<a\b([^>]*)>([\s\S]*?)<\/a>/g)].map((m) => ({
    href: /href="([^"]*)"/.exec(m[1])?.[1],
    slug: /data-tk-slug="([^"]*)"/.exec(m[1])?.[1],
    n: stripTags(/<span class="hub-tk-n">([\s\S]*?)<\/span>/.exec(m[2])?.[1] ?? ''),
    title: stripTags(/<span class="hub-tk-title">([\s\S]*?)<\/span>/.exec(m[2])?.[1] ?? ''),
  }));
  assert.deepEqual(
    links,
    TK.map((l, i) => ({ href: lessonHref(l.slug), slug: l.slug, n: `${TOOLKIT.track}${i + 1}`, title: l.navTitle })),
  );
  // Its own count, separate from the main path's x / 55.
  const count = /<p class="hub-tk-count" data-tk-count>([\s\S]*?)<\/p>/.exec(band);
  assert.ok(count, 'band has its own count');
  assert.equal(stripTags(count[1]), `0 / ${TK.length}`);
  assert.doesNotMatch(stripTags(band), BRAND, 'band is brand-free');
  assert.doesNotMatch(band, /class="hub-lesson"|data-slug=/, 'band links are not path lessons');
});

test('toolkitDoneCount counts only Toolkit lessons, and ml.js wires the band count', () => {
  assert.equal(toolkitDoneCount(() => false), 0);
  assert.equal(toolkitDoneCount(() => true), TK.length);
  assert.equal(toolkitDoneCount((s) => s === TK[1].slug || s === LIVE[0].slug), 1);
  const js = read('assets/ml.js');
  assert.match(js, /toolkitDoneCount\(/);
  assert.match(js, /\[data-tk-count\]/);
});

test('JSON-LD lists the seven Toolkit lessons', () => {
  const inline = [...landing().matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)].filter((s) => !/\bsrc=/.test(s[1]));
  const ld = JSON.parse(inline[0][2]);
  assert.equal(ld.hasPart.length, LIVE.length + TK.length);
  const tk = ld.hasPart.slice(LIVE.length);
  assert.deepEqual(
    tk.map((p) => [p['@type'], p.name, p.url]),
    TK.map((l) => ['LearningResource', l.navTitle, `https://reju.nz/ml/${l.slug}/`]),
  );
  for (const t of [ld.name, ld.description, ...ld.hasPart.map((p) => p.name)]) assert.doesNotMatch(t, BRAND, 'JSON-LD is brand-free');
});

test('L0 complete card links Toolkit: Git', () => {
  const html = read('what-is-a-model/index.html');
  const card = /<section class="complete"[\s\S]*?<\/section>/.exec(html)[0];
  const m = /<a href="\/ml\/git-save-points\/">([^<]*)<\/a>/.exec(card);
  assert.ok(m, 'complete card links the first Toolkit lesson');
  assert.equal(decode(m[1]), 'Toolkit: Git — save and share your work, any time →');
  assert.equal(TK[0].slug, 'git-save-points');
  assert.ok(card.indexOf(m[0]) > card.indexOf('class="next-lesson"'), 'after the next-lesson link');
  assert.doesNotMatch(stripTags(card), BRAND, 'card is brand-free');
});

test('every Toolkit page h1 equals its title', () => {
  for (const l of TK) {
    const html = read(`${l.slug}/index.html`);
    assert.equal(stripTags(/<h1>([\s\S]*?)<\/h1>/.exec(html)[1]), l.title, l.slug);
  }
});

test('sitemap has seven Toolkit URLs', () => {
  const xml = readFileSync(`${fileURLToPath(new URL('../../', import.meta.url))}sitemap.xml`, 'utf8');
  const found = [...xml.matchAll(/<url><loc>https:\/\/reju\.nz\/ml\/(git-[a-z-]+)\/<\/loc><lastmod>\d{4}-\d{2}-\d{2}<\/lastmod><\/url>/g)].map((m) => m[1]);
  assert.deepEqual(found, TK.map((l) => l.slug));
});

for (const [name, get, canon] of [
  ['landing', landing, 'https://reju.nz/ml/'],
  ['notation', notation, 'https://reju.nz/ml/notation/'],
]) {
  test(`${name} page has the shell: meta, scripts, beacon, no coffee line`, () => {
    const html = get();
    assert.match(html, /<html lang="en-NZ">/);
    assert.match(html, /<title>[^<]+<\/title>/);
    assert.match(html, /<meta name="description" content="[^"]{50,}">/);
    assert.ok(html.includes(`<link rel="canonical" href="${canon}">`));
    assert.ok(html.includes(`<meta property="og:url" content="${canon}">`));
    assert.ok(html.includes('<meta property="og:image" content="https://reju.nz/ml/og.png">'));
    assert.ok(html.includes(`<script type="module" src="https://static.cloudflareinsights.com/beacon.min.js" data-cf-beacon='{"token": "e46c62f910fe4def882feaed064efced"}'></script>`));
    const flag = html.indexOf('<script src="/ml/assets/js-flag.js"></script>');
    const ml = html.indexOf('<script type="module" src="/ml/assets/ml.js"></script>');
    assert.ok(flag > 0 && ml > flag, 'js-flag.js loads before ml.js');
    assert.ok(html.includes('<link rel="stylesheet" href="/ml/assets/ml.css">'));
    assert.ok(!/class="coffee-line"/.test(html), 'no coffee line on hub pages');
    assert.ok(!/\son[a-z]+=/i.test(html), 'no inline event handlers');
    assert.ok(!/<main class="lesson"/.test(html), 'hub pages have no lesson main');
  });
}

test('notation page links only to lessons that exist', () => {
  const html = notation();
  const hrefs = [...html.matchAll(/<a\b[^>]*href="(\/ml\/[^"#]*)(#[^"]*)?"/g)].map((m) => m[1]);
  const allowed = new Set(['/ml/', '/ml/notation/', ...LIVE.map((l) => lessonHref(l.slug))]);
  assert.ok(hrefs.length > 20);
  for (const h of hrefs) assert.ok(allowed.has(h), `unknown link ${h}`);
  for (const l of LIVE) assert.ok(existsSync(`${ML}${l.slug}/index.html`));
});

test('notation page: Lesson 35 EM start and Lesson 33 permutation matrix', () => {
  const html = notation();
  assert.match(html, /for a mixture component\), though its EM start uses the <span class="tex" data-tex="n - 1">/);
  assert.match(html, /sample covariance, as the lesson says; and <a href="\/ml\/diffusion\/">Lesson 36<\/a> scales/);
  assert.doesNotMatch(html, /for a mixture component\), and <a href="\/ml\/diffusion\/">/);
  assert.match(html, /bold capital <span class="tex" data-tex="\\boldsymbol\{\\Pi\}">/);
  assert.match(html, /is a permutation matrix, a shuffle of the positions; it has nothing to do with <span class="tex" data-tex="\\pi_k">/);
});

test('notation page covers the symbols the lessons use', () => {
  const tex = new Set([...notation().matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1])));
  const has = (t) => [...tex].some((s) => s.includes(t));
  for (const t of [
    'x', 'y', '\\hat{y}', 'x_i', '\\mathbf{x}_i', 'x_{ij}', 'n', 'e_i = y_i - \\hat{y}_i', '\\varepsilon',
    '\\mathbf{X}', '\\bar{x}', '\\bar{y}', '\\mathbf{y}', '\\mathbb{R}^2', '\\tilde{y}', '\\bar{f}(x_0)', 'df/dx', '\\lim', '\\boldsymbol{\\delta}', '\\cdot', 'I', 'w_j', 'x_1, \\dots, x_d', '\\mu', '\\sigma', 's^2', 'z', 'x_{(k)}', '\\mathbb{E}', '\\operatorname{Var}',
    '\\hat{a}', '\\hat{b}', '\\boldsymbol{\\theta}', '\\theta_j', 'w', '\\tilde{x}', 'a_z', 'w_z',
    '\\eta', 'w^*', '\\gamma_{\\max}', '\\kappa', '\\lambda', 'J(\\boldsymbol{\\theta})', 'H',
    '\\mathrm{MSE}', '\\mathrm{MAE}', '\\mathrm{RMSE}', '\\mathrm{SSE}', '\\mathrm{SST}', 'R^2', 'r',
    'S_{xy}', '\\mathrm{CV}_k', '|T|', "f'(x)", '\\partial', '\\nabla', '\\sum', '\\lVert', '\\arg\\min', '^{\\top}',
  ]) assert.ok(has(t), `notation page shows ${t}`);
  assert.match(notation(), /<h2[^>]*>Sample versus population variance<\/h2>/);
});

// The worked examples all use three points: (1, 1), (2, 3), (3, 2).
test('notation worked examples match the computed values', () => {
  const xs = [1, 2, 3], ys = [1, 3, 2];
  const f2 = (v) => {
    const s = v.toFixed(2).replace(/\.?0+$/, '');
    return s;
  };
  const fit = olsFit(xs, ys);
  assert.ok(fit.ok);
  const yhat = xs.map((x) => fit.intercept + fit.slope * x);
  const e = ys.map((y, i) => y - yhat[i]);
  const sse = e.reduce((s, v) => s + v * v, 0);
  const sst = ys.reduce((s, y) => s + (y - mean(ys)) ** 2, 0);
  const sigma = sd(xs, { sample: false });
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-12, `${a} vs ${b}`);
  close(fit.intercept, 1);
  close(fit.slope, 0.5);
  close(1 - sse / sst, fit.r2);

  const expected = [
    `\\bar{x} = (1 + 2 + 3)/3 = ${f2(mean(xs))}`,
    `\\sigma^2 = 2/3 \\approx ${f2(variance(xs, { sample: false }))}`,
    `\\sigma \\approx ${f2(sigma)}`,
    `s^2 = 2/2 = ${f2(variance(xs, { sample: true }))}`,
    `s = ${f2(sd(xs, { sample: true }))}`,
    `z = (3 - 2)/0.82 \\approx ${f2((3 - mean(xs)) / sigma)}`,
    `\\hat{a} = ${f2(fit.intercept)},\\ \\hat{b} = ${f2(fit.slope)}`,
    `\\hat{y}_2 = 1 + 0.5 \\times 2 = ${f2(yhat[1])}`,
    `e_2 = 3 - 2 = ${f2(e[1])}`,
    `\\mathrm{MSE} = (0.25 + 1 + 0.25)/3 = ${f2(mse(ys, yhat))}`,
    `\\mathrm{MAE} = (0.5 + 1 + 0.5)/3 \\approx ${f2(mae(ys, yhat))}`,
    `\\mathrm{RMSE} = \\sqrt{0.5} \\approx ${f2(Math.sqrt(mse(ys, yhat)))}`,
    `\\mathrm{SSE} = 0.25 + 1 + 0.25 = ${f2(sse)}`,
    `\\mathrm{SST} = 1 + 1 + 0 = ${f2(sst)}`,
    `R^2 = 1 - 1.5/2 = ${f2(1 - sse / sst)}`,
    `a_z = ${f2(mean(ys))},\\ w_z = 0.5 \\times 0.82 \\approx ${f2(fit.slope * sigma)}`,
  ];
  const tex = [...notation().matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  for (const t of expected) assert.ok(tex.includes(t), `notation page shows ${t}`);
  // The variance box quotes both versions in words.
  const box = stripTags(/<section class="callout"[\s\S]*?<\/section>/.exec(notation())[0]);
  assert.ok(box.includes(`the population variance is about ${f2(variance(xs, { sample: false }))} and the sample variance is ${f2(variance(xs))}`));
});

const ROOT = fileURLToPath(new URL('../../', import.meta.url));

test('TOTAL_LIVE is 55', () => {
  assert.equal(TOTAL_LIVE, PATH.flatMap((l) => l.lessons).length);
  assert.equal(TOTAL_LIVE, 55);
});

test('L3 is live: not marked soon, nine lessons, each with a page whose h1 is its title', () => {
  const l3 = PATH.find((l) => l.level === 'L3');
  assert.ok(!l3.soon);
  assert.equal(l3.topics, undefined);
  assert.deepEqual(l3.lessons.map((l) => l.slug), [
    'k-nearest-neighbours', 'logistic-regression', 'naive-bayes', 'support-vector-machines',
    'decision-trees', 'random-forests', 'gradient-boosting', 'k-means', 'pca',
  ]);
  for (const l of l3.lessons) {
    const html = read(`${l.slug}/index.html`);
    assert.equal(stripTags(/<h1>([\s\S]*?)<\/h1>/.exec(html)[1]), l.title, l.slug);
  }
});

test('L4 is live: not marked soon, nine lessons, each with a page whose h1 is its title', () => {
  const l4 = PATH.find((l) => l.level === 'L4');
  assert.ok(!l4.soon);
  assert.equal(l4.topics, undefined);
  assert.deepEqual(l4.lessons.map((l) => l.slug), [
    'neurons', 'hidden-layers', 'backpropagation', 'training-networks', 'optimisers',
    'deep-networks', 'convolutions', 'cnns', 'rnns',
  ]);
  for (const l of l4.lessons) {
    const html = read(`${l.slug}/index.html`);
    assert.equal(stripTags(/<h1>([\s\S]*?)<\/h1>/.exec(html)[1]), l.title, l.slug);
  }
});

test('L5 is live: not marked soon, eight lessons, each with a page whose h1 is its title', () => {
  const l5 = PATH.find((l) => l.level === 'L5');
  assert.ok(!l5.soon);
  assert.equal(l5.topics, undefined);
  assert.equal(l5.name, 'Modern AI');
  assert.deepEqual(l5.lessons.map((l) => l.slug), [
    'tokens', 'embeddings', 'language-models', 'attention',
    'transformers', 'llms', 'generative-models', 'diffusion',
  ]);
  for (const l of l5.lessons) {
    const html = read(`${l.slug}/index.html`);
    assert.equal(stripTags(/<h1>([\s\S]*?)<\/h1>/.exec(html)[1]), l.title, l.slug);
  }
});

test('L6 is live: not marked soon, six lessons, each with a page whose h1 is its title', () => {
  const l6 = PATH.find((l) => l.level === 'L6');
  assert.ok(!l6.soon);
  assert.equal(l6.topics, undefined);
  assert.equal(l6.name, 'Agents');
  assert.deepEqual(l6.lessons.map((l) => l.slug), [
    'agents', 'agent-tools', 'agent-loop', 'agent-memory', 'agent-mistakes', 'build-an-agent',
  ]);
  for (const l of l6.lessons) {
    const html = read(`${l.slug}/index.html`);
    assert.equal(stripTags(/<h1>([\s\S]*?)<\/h1>/.exec(html)[1]), l.title, l.slug);
  }
});

test('L7 is live: not marked soon, six lessons, each with a page whose h1 is its title', () => {
  const l7 = PATH.find((l) => l.level === 'L7');
  assert.ok(!l7.soon);
  assert.equal(l7.topics, undefined);
  assert.equal(l7.name, 'Reinforcement learning');
  assert.deepEqual(l7.lessons.map((l) => l.slug), [
    'rl-basics', 'bandits', 'discounting', 'q-learning', 'policy-gradient', 'rl-language-models',
  ]);
  for (const l of l7.lessons) {
    const html = read(`${l.slug}/index.html`);
    assert.equal(stripTags(/<h1>([\s\S]*?)<\/h1>/.exec(html)[1]), l.title, l.slug);
  }
});

test('L8 is live: not marked soon, seven lessons, each with a page whose h1 is its title', () => {
  const l8 = PATH.find((l) => l.level === 'L8');
  assert.ok(!l8.soon);
  assert.equal(l8.topics, undefined);
  assert.equal(l8.name, 'In practice');
  assert.deepEqual(l8.lessons.map((l) => l.slug), [
    'evaluation', 'calibration', 'data-leakage', 'interpretability', 'fairness', 'drift', 'ml-project',
  ]);
  assert.deepEqual(l8.lessons.map((l) => l.title), [
    'Choosing a metric', 'Do the probabilities mean what they say?', 'Leakage and honest scores',
    'Explaining a model', 'Fairness', 'When the world changes', 'A project, start to finish',
  ]);
  for (const l of l8.lessons) {
    const html = read(`${l.slug}/index.html`);
    assert.equal(stripTags(/<h1>([\s\S]*?)<\/h1>/.exec(html)[1]), l.title, l.slug);
  }
  assert.equal(PATH[PATH.length - 1], l8);
});

test('no level is marked soon', () => {
  assert.deepEqual(PATH.filter((l) => l.soon), []);
});

test('landing intro says every level is ready', () => {
  const sub = stripTags(/<p class="hub-sub">([\s\S]*?)<\/p>/.exec(landing())[1]);
  assert.equal(sub, 'Each lesson builds on the ones before it. All levels, L0 to L8, are ready. Your progress is kept in this browser only.');
});

test('landing has no Coming next card and renders with no soon level', () => {
  const html = landing();
  assert.ok(!html.includes('Coming next'));
  assert.ok(!html.includes('is-soon'));
  assert.ok(!html.includes('hub-soon'));
  const chunks = levelChunks(pathBlock(html));
  assert.equal(chunks.length, PATH.length);
  const l8 = chunks.find((c) => c.level === 'L8').chunk;
  assert.ok(stripTags(l8).includes('In practice'));
  assert.equal((l8.match(/class="hub-lesson"/g) || []).length, 7);
});

test('landing promise sentence ends with learning from reward and judging a model', () => {
  const p = stripTags(/<p class="promise">([\s\S]*?)<\/p>/.exec(landing())[1]);
  assert.ok(p.endsWith('then neural networks, AI agents and learning from reward, and finally how to judge a model and look after it once it is in use.'), p);
});

test('JSON-LD lists 55 path lessons', () => {
  const inline = [...landing().matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)].filter((s) => !/\bsrc=/.test(s[1]));
  const ld = JSON.parse(inline[0][2]);
  assert.equal(LIVE.length, 55);
  assert.equal(ld.hasPart.length, 55 + TK.length);
});

test("build-an-agent's next link points to /ml/rl-basics/", () => {
  const html = read('build-an-agent/index.html');
  assert.ok(html.includes('<a class="next-lesson" href="/ml/rl-basics/">Next lesson: Learning from reward →</a>'));
  assert.ok(html.includes('<p>That is the end of Level 6. Level 7, Reinforcement learning, is next.</p>'));
  assert.ok(!html.includes('Back to the path'));
  assert.ok(!html.includes('In practice'));
});

test("diffusion's next link points to /ml/agents/", () => {
  const html = read('diffusion/index.html');
  assert.ok(html.includes('<a class="next-lesson" href="/ml/agents/">Next lesson: What is an agent? →</a>'));
  assert.ok(html.includes('<p>That is the end of Level 5. Level 6, Agents, is next.</p>'));
  assert.ok(!html.includes('Back to the path'));
});

test('notation page notes the Level 6 clashes for p, k and B', () => {
  const html = notation();
  const sec = /<section class="sym-group" id="clashes"[\s\S]*?<\/section>/.exec(html)[0];
  const items = [...sec.matchAll(/<li>([\s\S]*?)<\/li>/g)].map((m) => m[1]);
  const tex = (item) => [...item.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  const loop = items.find((it) => tex(it).includes('p') && tex(it).includes('k') && it.includes('href="/ml/agent-loop/"'));
  assert.ok(loop && stripTags(loop).includes('one step'), 'p and k in the agent loop');
  const mem = items.find((it) => tex(it).includes('B') && it.includes('href="/ml/agent-memory/"'));
  assert.ok(mem && stripTags(mem).includes('context'), 'B is the context budget');
});

test('landing numbers the lessons in order and quotes each page\'s promise and time', () => {
  const block = pathBlock(landing());
  const items = [...block.matchAll(/<li class="hub-lesson">([\s\S]*?)<\/li>/g)].map((m) => m[1]);
  assert.equal(items.length, TOTAL_LIVE);
  items.forEach((item, i) => {
    const slug = /data-slug="([^"]+)"/.exec(item)[1];
    const page = read(`${slug}/index.html`);
    const mins = /<p class="meta">About (\d+) minutes/.exec(page)[1];
    assert.equal(stripTags(/<p class="hub-n">([\s\S]*?)<\/p>/.exec(item)[1]), `Lesson ${i + 1} · About ${mins} min`);
    assert.equal(
      stripTags(/<p class="hub-promise">([\s\S]*?)<\/p>/.exec(item)[1]),
      stripTags(/<p class="promise">([\s\S]*?)<\/p>/.exec(page)[1]),
      slug,
    );
  });
});

test("overfitting's next link points to /ml/k-nearest-neighbours/", () => {
  const html = read('overfitting/index.html');
  assert.ok(html.includes('<a class="next-lesson" href="/ml/k-nearest-neighbours/">Next lesson: k-nearest neighbours →</a>'));
  assert.ok(!html.includes('Back to the path'));
});

test("rnns' next link points to /ml/tokens/", () => {
  const html = read('rnns/index.html');
  assert.ok(html.includes('<a class="next-lesson" href="/ml/tokens/">Next lesson: Tokens: text as numbers →</a>'));
  assert.ok(!html.includes('Back to the path'));
  assert.ok(html.includes('<p>That is the end of Level 4. Level 5 starts with how text becomes numbers.</p>'));
  assert.ok(!html.includes('is coming next'));
  assert.ok(html.includes('<a href="/ml/attention/">attention</a>'), 'the attention paragraph links the attention lesson');
});

test("pca's next link points to /ml/neurons/", () => {
  const html = read('pca/index.html');
  assert.ok(html.includes('<a class="next-lesson" href="/ml/neurons/">Next lesson: The artificial neuron →</a>'));
  assert.ok(!html.includes('Back to the path'));
});

test('every lesson\'s next link follows the path and lands on a page that exists', () => {
  for (const l of LIVE) {
    const html = read(`${l.slug}/index.html`);
    const found = [...html.matchAll(/<a class="next-lesson" href="([^"]+)">([^<]*)<\/a>/g)];
    const links = found.map((m) => m[1]);
    assert.equal(links.length, 1, l.slug);
    const next = nextLesson(l.slug);
    assert.equal(links[0], next ? lessonHref(next.slug) : '/ml/', l.slug);
    assert.equal(found[0][2], next ? `Next lesson: ${next.title} →` : 'Back to the path →', l.slug);
    assert.ok(existsSync(`${ROOT}${links[0].slice(1)}index.html`), links[0]);
  }
});

test('sitemap lists every lesson URL in PATH', () => {
  const xml = readFileSync(`${ROOT}sitemap.xml`, 'utf8');
  for (const l of LIVE) {
    assert.ok(
      new RegExp(`<url><loc>https://reju\\.nz/ml/${l.slug}/</loc><lastmod>\\d{4}-\\d{2}-\\d{2}</lastmod></url>`).test(xml),
      `sitemap has ${l.slug}`,
    );
  }
});

test('home page card names levels 0 to 8', () => {
  const html = readFileSync(`${ROOT}index.html`, 'utf8');
  assert.ok(html.includes('<div class="project-label">Interactive guide · Levels 0–8 live</div>'));
  assert.ok(!html.includes('Levels 0–7 live'));
  assert.ok(html.includes('classic models such as decision trees, random forests, k-means and PCA, then neural networks, attention and transformers, AI agents and reinforcement learning, and finally judging and looking after a model in practice. Every number'));
});

test('sitemap has the seven Level 8 URLs dated 2026-11-23', () => {
  const xml = readFileSync(`${ROOT}sitemap.xml`, 'utf8');
  for (const l of PATH.find((x) => x.level === 'L8').lessons) {
    assert.ok(xml.includes(`<url><loc>https://reju.nz/ml/${l.slug}/</loc><lastmod>2026-11-23</lastmod></url>`), l.slug);
  }
});

test('rl-language-models links to /ml/evaluation/ and points to Level 8 as a link', () => {
  const html = read('rl-language-models/index.html');
  assert.ok(html.includes('<a class="next-lesson" href="/ml/evaluation/">Next lesson: Choosing a metric →</a>'));
  assert.ok(!html.includes('is coming next'));
  assert.ok(!html.includes('Back to the path'));
  const lines = html.match(/<p>This is the last lesson of Level 7\. Level 8, <a href="\/ml\/evaluation\/">In practice<\/a>, is next\.<\/p>/g) || [];
  assert.equal(lines.length, 2);
});

test('sitemap has the six Level 7 URLs dated 2026-11-22', () => {
  const xml = readFileSync(`${ROOT}sitemap.xml`, 'utf8');
  for (const l of PATH.find((x) => x.level === 'L7').lessons) {
    assert.ok(xml.includes(`<url><loc>https://reju.nz/ml/${l.slug}/</loc><lastmod>2026-11-22</lastmod></url>`), l.slug);
  }
});

// Every HTML page under ml/, vendor files aside.
function pages(dir = ML) {
  const out = [];
  for (const name of readdirSync(dir)) {
    if (name === 'vendor' || name === 'node_modules') continue;
    const p = `${dir}${name}`;
    if (statSync(p).isDirectory()) out.push(...pages(`${p}/`));
    else if (name.endsWith('.html')) out.push(p);
  }
  return out;
}

test('ISLR is cited with its four authors', () => {
  const all = pages();
  assert.ok(all.length > TOTAL_LIVE);
  let cites = 0;
  for (const p of all) {
    const html = readFileSync(p, 'utf8');
    assert.ok(!/Taylor/.test(html), `${p} names Taylor`);
    assert.ok(!/Hastie, Hastie/.test(html), p);
    for (const m of html.matchAll(/([^>]*)<cite>An Introduction to Statistical Learning<\/cite>/g)) {
      cites++;
      assert.match(m[1], /James, Witten, Hastie &amp; Tibshirani, $/, p);
    }
  }
  assert.ok(cites > 0);
});

test('notation page lists the Level 3 symbols', () => {
  const html = notation();
  const tex = new Set([...html.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1])));
  const has = (t) => [...tex].some((s) => s.includes(t));
  for (const t of [
    'y \\in \\{0, 1\\}', 'y_i = \\pm 1', '\\hat{p}', '\\sigma(z) = \\frac{1}{1 + e^{-z}}', '\\mathbf{w}\\cdot\\mathbf{x} + b',
    'N_k(\\mathbf{x})', '\\hat{k}', 'K', 'C', '\\alpha_i', '\\xi_i', 'K(\\mathbf{x}_i, \\mathbf{x}_j)',
    'G = 1 - \\sum_k p_k^2', 'G_{\\text{split}}', 'B', '\\hat{f}_b', 'S_b', '\\rho', 'M', 'F_m', 'h_m', 'r_{mi}',
    'c(i)', '\\boldsymbol{\\mu}_k', 'S', '\\gamma_1 \\ge \\gamma_2', '\\mathbf{v}', 'e_k', '\\operatorname{tr}',
    '\\mathbf{1}[\\cdot]', '\\propto', '\\prod', '\\ln', 'P(c \\mid \\mathbf{x})', 'p(x_j \\mid c)', '\\in', '\\notin', '\\arg\\max',
  ]) assert.ok(has(t), `notation page shows ${t}`);
  for (const id of ['label', 'phat', 'sigmoid', 'wb', 'K', 'C', 'gini', 'B', 'Fm', 'rmi', 'S', 'accuracy', 'inertia', 'indicator', 'clashes']) {
    assert.ok(html.includes(`id="${id}"`), `notation page has #${id}`);
  }
  for (const l of PATH.find((x) => x.level === 'L3').lessons) {
    assert.ok(html.includes(`href="${lessonHref(l.slug)}"`), `notation page links ${l.slug}`);
  }
});

test('notation page lists the Level 3 clashes', () => {
  const sec = /<section class="sym-group" id="clashes"[\s\S]*?<\/section>/.exec(notation());
  assert.ok(sec, 'a clash section exists');
  const items = [...sec[0].matchAll(/<li>([\s\S]*?)<\/li>/g)].map((m) => m[1]);
  const tex = (item) => [...item.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  const find = (...ts) => items.some((it) => ts.every((t) => tex(it).some((s) => s.includes(t))));
  assert.ok(find('\\sigma(z)', '\\sigma'), 'sigma: sigmoid vs SD');
  assert.ok(find('\\mathbf{w}\\cdot\\mathbf{x} + b', 'a + b\\,x'), 'b: intercept vs slope');
  assert.ok(find('K', 'k'), 'k vs K');
  assert.ok(find('S', '\\Sigma'), 'S vs Sigma');
  assert.ok(find('r_{mi}', 'r'), 'r vs r_mi');
  assert.ok(find('M'), 'M');
  assert.ok(find('d'), 'd');
  assert.ok(find('y_i = \\pm 1'), 'SVM labels');
});

// The Level 3 worked examples use the same three points (1, 1), (2, 3), (3, 2).
test('notation Level 3 worked examples match the computed values', () => {
  const f2 = (v) => v.toFixed(2).replace(/\.?0+$/, '');
  const X = [[1, 1], [2, 3], [3, 2]];
  const ys = [1, 3, 2];
  const { S, gammas, vecs } = pca2(X);
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-12, `${a} vs ${b}`);
  close(S[0][0], 1); close(S[1][1], 1); close(S[0][1], 0.5);
  close(gammas[0], 1.5); close(gammas[1], 0.5);
  close(vecs[0][0], Math.SQRT1_2); close(vecs[0][1], Math.SQRT1_2);
  const cm = confusion([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1]);
  const expected = [
    `\\sigma(0) = ${f2(sigmoid(0))}`,
    `\\sigma(2) \\approx ${f2(sigmoid(2))}`,
    `\\sigma(-2) \\approx ${f2(sigmoid(-2))}`,
    `\\hat{p} = \\sigma(-3 + 1 \\times 5) = \\sigma(2) \\approx ${f2(sigmoid(-3 + 5))}`,
    `-\\ln ${f2(sigmoid(2))} \\approx ${f2(logLoss([1], [sigmoid(2)]))}`,
    `G = 1 - (3/4)^2 - (1/4)^2 = ${gini([3, 1])}`,
    `\\text{accuracy} = 45/50 = ${accuracy([...Array(45).fill(1), ...Array(5).fill(0)], Array(50).fill(1))}`,
    `\\text{precision} = 8/(8 + 2) = ${f2(cm.tp / (cm.tp + cm.fp))}`,
    `\\text{recall} = 8/(8 + 4) \\approx ${f2(cm.tp / (cm.tp + cm.fn))}`,
    `\\text{inertia} = 2 + 1 + 1 = ${inertia(X, [[2, 2]], [0, 0, 0])}`,
    `(1 - 1/3)^3 = 8/27 \\approx ${f2((2 / 3) ** 3)}`,
    `r_{1i} = y_i - F_0(x_i) = ${ys.map((y) => y - mean(ys)).join(',\\ ')}`,
    `S = \\begin{pmatrix} ${f2(S[0][0])} & ${f2(S[0][1])} \\\\ ${f2(S[1][0])} & ${f2(S[1][1])} \\end{pmatrix}`,
    `\\gamma_1 = ${f2(gammas[0])},\\ \\gamma_2 = ${f2(gammas[1])}`,
    `e_1 = ${f2(gammas[0])}/(${f2(gammas[0])} + ${f2(gammas[1])}) = ${f2(gammas[0] / (gammas[0] + gammas[1]))}`,
  ];
  const tex = [...notation().matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  for (const t of expected) assert.ok(tex.includes(t), `notation page shows ${t}`);
});

test('notation page lists the Level 4 symbols', () => {
  const html = notation();
  const tex = new Set([...html.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1])));
  const has = (t) => [...tex].some((s) => s.includes(t));
  for (const t of [
    '\\ell = 1, \\dots, L', '\\mathbf{W}^{(\\ell)}', '\\mathbf{b}^{(\\ell)}',
    '\\mathbf{z}^{(\\ell)} = \\mathbf{W}^{(\\ell)}\\mathbf{a}^{(\\ell-1)} + \\mathbf{b}^{(\\ell)}', '\\mathbf{a}^{(\\ell)} = g\\big(\\mathbf{z}^{(\\ell)}\\big)',
    '\\mathbf{a}^{(0)} = \\mathbf{x}', '\\operatorname{ReLU}(z) = \\max(0, z)', '\\tanh', '\\mathcal{L}',
    '\\boldsymbol{\\delta}^{(\\ell)} = \\partial\\mathcal{L}/\\partial\\mathbf{z}^{(\\ell)}', '\\beta', '\\beta_1', '\\beta_2', '\\epsilon',
    'n_B', 'E', '\\left\\lfloor \\frac{n + 2p - f}{s} \\right\\rfloor + 1', 'X \\star \\mathbf{W}', '\\odot',
    'x_t', '\\mathbf{h}_t', '\\mathbf{W}_h', 'b_{\\text{out}}', '\\mathbf{W}_k', 'J(\\boldsymbol{\\theta}) = \\mathcal{L}(\\boldsymbol{\\theta}) + \\frac{\\lambda}{2}',
  ]) assert.ok(has(t), `notation page shows ${t}`);
  for (const id of ['layers', 'Wl', 'zl', 'act', 'delta', 'momentum', 'adam', 'batch', 'conv', 'cnn', 'rnn', 'calL', 'hadamard', 'star']) {
    assert.ok(html.includes(`id="${id}"`), `notation page has #${id}`);
  }
  const conv = stripTags(/<div class="sym" id="conv">[\s\S]*?<\/div>/.exec(html)[0]);
  for (const w of ['stride', 'padding', 'cross-correlation']) assert.ok(conv.includes(w), `conv entry says ${w}`);
  const loss = stripTags(/<div class="sym" id="calL">[\s\S]*?<\/div>/.exec(html)[0]);
  assert.ok(loss.includes('Binary cross-entropy is the log-loss'), 'BCE is the L3 log-loss');
  for (const l of PATH.find((x) => x.level === 'L4').lessons) {
    assert.ok(html.includes(`href="${lessonHref(l.slug)}"`), `notation page links ${l.slug}`);
  }
});

test('notation page lists the Level 4 clashes', () => {
  const sec = /<section class="sym-group" id="clashes"[\s\S]*?<\/section>/.exec(notation());
  const items = [...sec[0].matchAll(/<li>([\s\S]*?)<\/li>/g)].map((m) => m[1]);
  const tex = (item) => [...item.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  const find = (...ts) => items.some((it) => ts.every((t) => tex(it).some((s) => s === t)));
  assert.ok(find('\\mathbf{b}^{(\\ell)}', 'b'), 'b: bias vector vs b');
  assert.ok(find('\\lambda'), 'lambda: weight decay and ridge');
  assert.ok(find('B', 'n_B'), 'B vs n_B');
  assert.ok(find('T', 'X^{\\top}'), 'T vs transpose');
  assert.ok(find('\\mathbf{W}', 'w'), 'bold W vs w');
  assert.ok(find('p', '\\hat{p}'), 'padding p vs p-hat');
  assert.ok(find('\\epsilon', '\\varepsilon'), 'Adam epsilon vs noise');
  assert.ok(find('L', '\\mathcal{L}'), 'L layers vs loss');
  const sigma = items.find((it) => tex(it).includes('\\sigma(z)'));
  assert.ok(stripTags(sigma).includes('Level 4'), 'sigma clash mentions Level 4');
});

// The Level 4 worked examples: Lesson 22's hand-set network, and small cases computed here.
test('notation Level 4 worked examples match the computed values', () => {
  const f2 = (v) => v.toFixed(2).replace(/\.?0+$/, '');
  const p3 = (v) => v.toPrecision(3);
  const net = { sizes: [2, 2, 1], hidden: 'sigmoid', W: [[[0.5, -0.4], [-0.3, 0.8]], [[0.7, -0.6]]], b: [[0.1, -0.2], [0.2]] };
  const fw = mlpForward(net, [1, -0.5]);
  const phat = sigmoid(fw.out[0]);
  const rnn = rnnForward({ nh: 1, Wx: [1], Wh: [[0.5]], bh: [0], Wy: [1], by: 0 }, [1, 0]);
  const adam = optStep('adam', { eta: 0.1 }, optInit('adam', 1), [0], [5]);
  assert.ok(Math.abs(adam.state.m[0] - 0.1 * 5) < 1e-12);
  const adamSmall = optStep('adam', { eta: 0.1 }, optInit('adam', 1), [0], [0.001]);
  const mom = 1 / (1 - 0.9);
  const edge = conv2d([[0, 0, 1], [0, 0, 1], [0, 0, 1]], [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]);
  assert.deepEqual(edge, [[3]]);
  const expected = [
    `\\mathbf{z}^{(1)} = \\mathbf{W}^{(1)}\\mathbf{x} + \\mathbf{b}^{(1)} = (${p3(fw.zs[0][0])},\\ ${p3(fw.zs[0][1])})`,
    `\\mathbf{a}^{(1)} = \\sigma\\big(\\mathbf{z}^{(1)}\\big) = (${p3(fw.as[1][0])},\\ ${p3(fw.as[1][1])})`,
    `\\delta^{(2)} = \\hat{p} - y = ${p3(phat)} - 1 = ${p3(phat - 1)}`,
    `8(2 + 1) = ${8 * (2 + 1)}`,
    `\\operatorname{ReLU}(-2) = ${ACT.relu.f(-2)},\\ \\operatorname{ReLU}(3) = ${ACT.relu.f(3)},\\ \\tanh 1 \\approx ${f2(Math.tanh(1))}`,
    `\\mathcal{L} = -\\ln(1 - ${f2(sigmoid(2))}) \\approx ${f2(bceLogit(0, 2))}`,
    `n/n_B = 160/16 = ${160 / 16}`,
    `\\mathbf{g}/(1 - \\beta) = ${f2(mom)}\\,\\mathbf{g}`,
    `\\mathbf{m} = (1 - \\beta_1)\\,\\mathbf{g} = ${f2(adam.state.m[0] / 5)}\\,\\mathbf{g}`,
    `1 - \\eta\\lambda = 1 - 0.1 \\times 0.01 = ${1 - 0.1 * 0.01}`,
    `\\lfloor (12 + 0 - 3)/1 \\rfloor + 1 = ${convOutSize(12, 3, 1, 0)}`,
    `\\lfloor (12 + 0 - 3)/2 \\rfloor + 1 = ${convOutSize(12, 3, 2, 0)}`,
    `\\lfloor (12 + 2 - 3)/1 \\rfloor + 1 = ${convOutSize(12, 3, 1, 1)}`,
    `(X \\star \\mathbf{W})[0, 0] = 1 + 1 + 1 = ${edge[0][0]}`,
    `2 \\times 9 + 2 + 18 + 1 = ${cnnParamCount(cnnInit({ seed: 1 }))}`,
    `\\mathbf{h}_1 = \\tanh 1 \\approx ${f2(rnn.hs[1][0])}`,
    `\\mathbf{h}_2 = \\tanh(0.5 \\times ${f2(rnn.hs[1][0])}) \\approx ${f2(rnn.hs[2][0])}`,
    `(1, 2) \\odot (3, 4) = (${1 * 3}, ${2 * 4})`,
    `\\lfloor 4.5 \\rfloor = ${Math.floor(4.5)}`,
  ];
  const tex = [...notation().matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  for (const t of expected) assert.ok(tex.includes(t), `notation page shows ${t}`);
  // The Adam entry says the first step is about eta whatever the gradient's size.
  assert.ok(Math.abs(adam.params[0] + 0.1) < 1e-6 && Math.abs(adamSmall.params[0] + 0.1) < 1e-5);
  const adamEntry = stripTags(/<div class="sym" id="adam">[\s\S]*?<\/div>/.exec(notation())[0]);
  assert.ok(adamEntry.includes('moves each weight by about η'), adamEntry);
});

test('notation page lists the Level 5 symbols', () => {
  const html = notation();
  const tex = new Set([...html.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1])));
  const has = (t) => [...tex].some((s) => s.includes(t));
  for (const t of [
    '\\mathcal{V}', '|\\mathcal{V}|', '\\mathbf{e}_i', '\\mathbf{E}', '\\mathbf{P}', '\\mathbf{x}_t = \\mathbf{E}_{i_t} + \\mathbf{P}_t',
    '\\mathbf{Q}', '\\mathbf{K}', '\\mathbf{V}', '\\mathbf{A}', 'd_k',
    '\\operatorname{Attention}(\\mathbf{Q}, \\mathbf{K}, \\mathbf{V}) = \\operatorname{softmax}\\!\\Big(\\frac{\\mathbf{Q}\\mathbf{K}^{\\top}}{\\sqrt{d_k}}\\Big)\\mathbf{V}',
    'h = 1, \\dots, H', '\\mathbf{W}^{O}',
    '\\operatorname{softmax}(\\mathbf{z})_i = \\frac{\\exp(z_i)}{\\sum_j \\exp(z_j)}', '\\tau', '\\operatorname{softmax}(\\mathbf{z}/\\tau)',
    '\\operatorname{LN}(\\mathbf{x}) = \\boldsymbol{\\gamma} \\odot \\frac{\\mathbf{x} - \\mu}{\\sqrt{s^2 + \\varepsilon}} + \\boldsymbol{\\beta}',
    '\\log_2', '\\pi_k', '\\boldsymbol{\\mu}_k', '\\boldsymbol{\\Sigma}_k', 'r_{ik}', '\\mathcal{N}', 'L(\\theta)', '\\ell(\\theta)',
    '\\beta_t', '\\alpha_t = 1 - \\beta_t', '\\bar\\alpha_t = \\alpha_1 \\alpha_2 \\cdots \\alpha_t', '\\boldsymbol{\\varepsilon}',
    '\\hat{\\boldsymbol{\\varepsilon}}_\\theta(\\mathbf{x}_t, t)', '\\mathbb{E}', '\\cos\\theta',
  ]) assert.ok(has(t), `notation page shows ${t}`);
  for (const id of ['vocab', 'embed', 'softmax', 'attn', 'heads', 'layernorm', 'mixture', 'normal', 'likelihood', 'bits', 'diffusion', 'epshat', 'cos']) {
    assert.ok(html.includes(`id="${id}"`), `notation page has #${id}`);
  }
  const entry = (id) => stripTags(new RegExp(`<div class="sym" id="${id}">[\\s\\S]*?</div>`).exec(html)[0]);
  assert.ok(entry('layernorm').includes('population variance'), 'LN says population variance');
  assert.ok(entry('mixture').includes('not 3.14'), 'pi_k is not the constant');
  assert.ok(entry('bits').includes('base 2'), 'bits are base 2');
  for (const l of PATH.find((x) => x.level === 'L5').lessons) {
    assert.ok(html.includes(`href="${lessonHref(l.slug)}"`), `notation page links ${l.slug}`);
  }
});

test('notation page lists the Level 5 clashes', () => {
  const sec = /<section class="sym-group" id="clashes"[\s\S]*?<\/section>/.exec(notation());
  const items = [...sec[0].matchAll(/<li>([\s\S]*?)<\/li>/g)].map((m) => m[1]);
  const tex = (item) => [...item.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  const find = (...ts) => items.find((it) => ts.every((t) => tex(it).some((s) => s === t)));
  assert.ok(find('\\mathbf{V}', '\\mathcal{V}'), 'V (values) vs curly V (vocabulary)');
  const T = find('T', 'X^{\\top}');
  assert.ok(T && stripTags(T).includes('noising steps'), 'T: sequence length and diffusion steps');
  assert.ok(find('\\beta', '\\boldsymbol{\\beta}', '\\beta_t'), 'beta: momentum, LN shift, schedule');
  assert.ok(find('\\gamma', '\\boldsymbol{\\gamma}'), 'gamma: eigenvalues vs LN scale');
  assert.ok(find('\\pi_k', '\\pi'), 'pi_k vs the constant');
  assert.ok(find('\\tau', 'T'), 'tau: temperature, because T is taken');
  assert.ok(find('\\mathbf{E}', '\\mathbb{E}', 'E'), 'E: embeddings, expectation, epochs');
  const H = items.find((it) => tex(it).includes('H') && ['Hessian', 'bits', 'heads'].every((w) => stripTags(it).includes(w)));
  assert.ok(H, 'H: Hessian, bits, heads');
  assert.ok(find('\\boldsymbol{\\varepsilon}', '\\varepsilon'), 'bold epsilon noise vs tiny constants');
  const S = find('S', '\\Sigma');
  assert.ok(S && tex(S).includes('\\boldsymbol{\\Sigma}_k'), 'S vs Sigma mentions the mixture covariances');
  const d = find('d');
  assert.ok(d && tex(d).includes('d_k') && stripTags(d).includes('embedding'), 'd: embedding width and key width');
  const sigma = items.find((it) => tex(it).includes('\\sigma(z)'));
  assert.ok(tex(sigma).includes('\\sigma_t'), 'sigma clash mentions the diffusion sigma_t');
});

// The Level 5 worked examples, computed with the lessons' own helpers.
test('notation Level 5 worked examples match the computed values', () => {
  const f2 = (v) => v.toFixed(2).replace(/\.?0+$/, '');
  const pair = (v) => `(${f2(v[0])},\\ ${f2(v[1])})`;
  assert.equal(ALPHABET.length, 28);
  assert.equal(ALPHABET[2], 'a');
  const sm1 = softmax([0, Math.log(3)]);
  const sm2 = softmax([0, Math.log(3)], 2);
  const s1 = scaledDot([1, 0], [2, 0]);
  const s2 = scaledDot([1, 0], [0, 2]);
  const a = softmax([s1, s2]);
  const o = [a[0] * 2 + a[1] * -2, a[0] * 2 + a[1] * 2];
  const ln = layerNorm([1, 2, 3], [1, 1, 1], [0, 0, 0], 0);
  assert.ok(Math.abs(ln.mu - 2) < 1e-12 && Math.abs(1 / ln.inv ** 2 - 2 / 3) < 1e-12);
  const phi = (x, m, v) => Math.exp(-((x - m) ** 2) / (2 * v)) / Math.sqrt(2 * Math.PI * v);
  const r1 = (0.5 * phi(0.5, 0, 1)) / (0.5 * phi(0.5, 0, 1) + 0.5 * phi(0.5, 2, 1));
  assert.ok(Math.abs(r1 - 1 / (1 + Math.exp(-1))) < 1e-12, 'r equals sigma(1)');
  const sched = ddpmSchedule(2, { beta1: 0.1, betaT: 0.1 });
  const expected = [
    `|\\mathcal{V}| = ${ALPHABET.length}`,
    `\\mathbf{e}_2 = (0, 0, 1, 0, \\dots, 0)`,
    `27 \\times 2 = ${27 * 2}`,
    `\\operatorname{softmax}(0, \\ln 3) = ${pair(sm1)}`,
    `\\operatorname{softmax}\\big((0, \\ln 3)/2\\big) \\approx ${pair(sm2)}`,
    `s_1 = \\mathbf{q}\\cdot\\mathbf{k}_1/\\sqrt{2} \\approx ${f2(s1)},\\ s_2 = ${f2(s2)}`,
    `(a_1, a_2) = \\operatorname{softmax}(${f2(s1)}, ${f2(s2)}) \\approx ${pair(a)}`,
    `\\mathbf{o} = a_1 \\mathbf{v}_1 + a_2 \\mathbf{v}_2 \\approx ${pair(o)}`,
    `d_k = d/H = 32/2 = ${32 / 2}`,
    `\\operatorname{LN}(\\mathbf{x}) \\approx (${f2(ln.y[0])},\\ ${f2(ln.y[1])},\\ ${f2(ln.y[2])})`,
    `\\log_2 28 \\approx ${f2(Math.log2(28))}`,
    `\\mathcal{N}(0 \\mid 0, 1) = 1/\\sqrt{2\\pi} \\approx ${f2(phi(0, 0, 1))}`,
    `r_{i1} = \\sigma(1) \\approx ${f2(r1)}`,
    `L(\\theta) = 0.5 \\times 0.2 = ${0.5 * 0.2}`,
    `\\ell(\\theta) = \\ln 0.1 \\approx ${f2(Math.log(0.1))}`,
    `\\bar\\alpha_2 = 0.9 \\times 0.9 = ${f2(sched.abar[2])}`,
    `\\sqrt{\\bar\\alpha_2} = ${f2(Math.sqrt(sched.abar[2]))}`,
    `\\cos\\theta = \\frac{1}{1 \\times \\sqrt{2}} \\approx ${f2(1 / Math.SQRT2)}`,
    `\\mathbb{E}\\,\\lVert \\boldsymbol{\\varepsilon} \\rVert^2 = 1 + 1 = ${1 + 1}`,
  ];
  const tex = [...notation().matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  for (const t of expected) assert.ok(tex.includes(t), `notation page shows ${t}`);
});

test('notation page lists the Level 7 symbols', () => {
  const html = notation();
  const tex = new Set([...html.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1])));
  const has = (t) => [...tex].some((s) => s.includes(t));
  for (const t of [
    "s'", 'r_t', 'G = \\sum_{k=0}^{T-1} \\gamma^k r_{k+1}', '\\gamma', '\\pi(a \\mid s)', 'V(s)', 'V^*(s) = \\max_a',
    'Q(s,a)', 'Q_{n+1} = Q_n + \\frac{r - Q_n}{n}', '\\varepsilon', 'R_T = \\sum_{t=1}^{T}', '\\mu^*',
    '\\mathbb{E}_{\\pi}[r] - \\beta\\,\\mathrm{KL}(\\pi \\,\\|\\, \\pi_0)', '\\pi_0',
  ]) assert.ok(has(t), `notation page shows ${t}`);
  for (const id of ['rl', 'state', 'reward', 'return', 'discount', 'policy', 'value', 'qvalue', 'explore', 'regret', 'stayclose']) {
    assert.ok(html.includes(`id="${id}"`), `notation page has #${id}`);
  }
  assert.ok(html.includes('<li><a href="#rl">Reinforcement learning</a></li>'), 'contents list the section');
  const entry = (id) => stripTags(new RegExp(`<div class="sym" id="${id}">[\\s\\S]*?</div>`).exec(html)[0]);
  assert.ok(entry('discount').includes('between 0 and 1'), 'gamma is between 0 and 1');
  assert.ok(entry('explore').includes('at random'), 'epsilon is the chance of a random move');
  assert.ok(entry('eta').includes('usually write α'), 'eta entry notes the books write alpha');
  assert.ok(html.includes(`href="${lessonHref('q-learning')}"`) && /id="eta">[\s\S]*?href="\/ml\/q-learning\/"[\s\S]*?<\/div>/.test(html), 'eta links Q-learning');
  assert.ok(entry('stayclose').includes('stay-close weight'), 'beta is the stay-close weight');
  for (const l of PATH.find((x) => x.level === 'L7').lessons) {
    assert.ok(html.includes(`href="${lessonHref(l.slug)}"`), `notation page links ${l.slug}`);
  }
});

test('notation page lists the Level 7 clashes', () => {
  const sec = /<section class="sym-group" id="clashes"[\s\S]*?<\/section>/.exec(notation());
  const items = [...sec[0].matchAll(/<li>([\s\S]*?)<\/li>/g)].map((m) => m[1]);
  const tex = (item) => [...item.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  const find = (href, ...ts) => items.find((it) => it.includes(`href="${href}"`) && ts.every((t) => tex(it).includes(t)));
  const r = find('/ml/rl-basics/', 'r', 'r_t');
  assert.ok(r && stripTags(r).includes('reward') && stripTags(r).includes('correlation'), 'r: reward vs correlation');
  const G = find('/ml/rl-basics/', 'G');
  assert.ok(G && stripTags(G).includes('Gini'), 'G: return vs Gini');
  const pi = find('/ml/discounting/', '\\pi', '\\pi_k');
  assert.ok(pi && stripTags(pi).includes('policy') && stripTags(pi).includes('mixture'), 'pi: policy vs mixture weight');
  const eps = find('/ml/bandits/', '\\varepsilon');
  assert.ok(eps && stripTags(eps).includes('exploration') && eps.includes('href="/ml/diffusion/"'), 'epsilon: exploration vs diffusion noise');
  const beta = find('/ml/rl-language-models/', '\\beta', '\\beta_t');
  assert.ok(beta && stripTags(beta).includes('stay-close') && stripTags(beta).includes('momentum'), 'beta: stay-close vs momentum');
  const gamma = find('/ml/discounting/', '\\gamma', '\\boldsymbol{\\gamma}');
  assert.ok(gamma && stripTags(gamma).includes('discount') && stripTags(gamma).includes('eigenvalue'), 'gamma: discount vs eigenvalue');
  const Q = find('/ml/q-learning/', 'Q(s,a)', '\\mathbf{Q}');
  assert.ok(Q && stripTags(Q).includes('queries'), 'Q: action value vs queries');
  const V = find('/ml/discounting/', 'V(s)', '\\mathbf{V}');
  assert.ok(V, 'V: value of a square vs attention values');
  const sigma = items.find((it) => tex(it).includes('\\sigma(z)') && tex(it).includes('\\sigma_t'));
  assert.ok(sigma && sigma.includes('href="/ml/rl-language-models/"'), 'sigma clash mentions the sigmoid in Lesson 48');
});

// The Level 7 worked examples, computed here.
test('notation Level 7 worked examples match the computed values', () => {
  const f2 = (v) => String(Math.round(v * 100) / 100);
  const g = 0.9;
  const G = -1 + g * -1 + g ** 2 * 10;
  const V = -1 + g * 10;
  const target = -1 + g * 10;
  const q = 2 + 0.5 * (target - 2);
  const kl = 0.9 * Math.log(0.9 / 0.5) + 0.1 * Math.log(0.1 / 0.5);
  const expected = [
    `G = r_1 + r_2 + r_3 = -1 - 1 + 10 = ${-1 - 1 + 10}`,
    `G = -1 + 0.9 \\times (-1) + 0.9^2 \\times 10 = ${f2(G)}`,
    `0.9^2 \\times 10 = ${f2(g ** 2 * 10)}`,
    `V(s) = -1 + 0.9 \\times 10 = ${f2(V)}`,
    `Q(s,a) \\leftarrow 2 + 0.5 \\times (-1 + 0.9 \\times 10 - 2) = ${f2(q)}`,
    `R_5 = 5 \\times (1 - 0.6) = ${f2(5 * (1 - 0.6))}`,
    `\\mathrm{KL} = 0.9 \\ln\\frac{0.9}{0.5} + 0.1 \\ln\\frac{0.1}{0.5} \\approx ${f2(kl)}`,
  ];
  const tex = [...notation().matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  for (const t of expected) assert.ok(tex.includes(t), `notation page shows ${t}`);
});

test('notation page lists the Level 8 symbols', () => {
  const html = notation();
  const tex = new Set([...html.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1])));
  const has = (t) => [...tex].some((x) => x.includes(t));
  for (const t of [
    '\\text{TPR} = \\frac{TP}{TP + FN}', '\\text{FPR} = \\frac{FP}{FP + TN}', '\\text{AUC}',
    'p_T = \\sigma\\!\\left(\\frac{\\operatorname{logit}(p)}{T}\\right)', '\\varphi_i',
    '\\text{PSI}',
  ]) assert.ok(has(t), `notation page shows ${t}`);
  assert.ok(tex.has('B'), 'notation page has a lone B');
  assert.ok(tex.has('B = 1000'), 'B = 1000 resamples');
  for (const id of ['practice', 'tpr', 'fpr', 'auc', 'temperature', 'shapley', 'psi', 'resamples']) {
    assert.ok(html.includes(`id="${id}"`), `notation page has #${id}`);
  }
  assert.ok(html.includes('<li><a href="#practice">In practice</a></li>'), 'contents list the section');
  const entry = (id) => stripTags(new RegExp(`<div class="sym" id="${id}">[\\s\\S]*?</div>`).exec(html)[0]);
  const where = (id, slug) => assert.ok(new RegExp(`<div class="sym" id="${id}">[\\s\\S]*?<p class="sym-where">[^<]*<a href="/ml/${slug}/">[\\s\\S]*?</div>`).test(html), `${id} first appears in ${slug}`);
  where('tpr', 'evaluation'); where('fpr', 'evaluation'); where('auc', 'evaluation'); where('resamples', 'evaluation');
  where('temperature', 'calibration'); where('shapley', 'interpretability'); where('psi', 'drift');
  // AUC is used again in every later lesson that quotes one, the capstone included.
  for (const slug of ['calibration', 'data-leakage', 'interpretability', 'ml-project']) {
    assert.ok(/<div class="sym" id="auc">[\s\S]*?<\/div>/.exec(html)[0].includes(`<a href="/ml/${slug}/">`), `AUC lists ${slug}`);
  }
  assert.ok(entry('tpr').includes('fails'), 'TPR is stated for the fails class');
  assert.ok(entry('temperature').includes('divides'), 'T divides the score');
  assert.ok(entry('shapley').includes('relies on'), 'Shapley says what the model relies on');
  assert.ok(entry('psi').includes('population stability index'), 'PSI is spelled out');
  for (const l of PATH.find((x) => x.level === 'L8').lessons) {
    assert.ok(html.includes(`href="${lessonHref(l.slug)}"`), `notation page links ${l.slug}`);
  }
});

test('notation page lists the Level 8 clashes', () => {
  const sec = /<section class="sym-group" id="clashes"[\s\S]*?<\/section>/.exec(notation());
  const items = [...sec[0].matchAll(/<li>([\s\S]*?)<\/li>/g)].map((m) => m[1]);
  const tex = (item) => [...item.matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  const find = (href, ...ts) => items.find((it) => it.includes(`href="${href}"`) && ts.every((t) => tex(it).includes(t)));
  const T = find('/ml/calibration/', 'T', '\\tau');
  assert.ok(T && stripTags(T).includes('temperature') && stripTags(T).includes('next-token') && T.includes('href="/ml/language-models/"'), 'T: temperature vs tau');
  assert.ok(stripTags(T).includes('sequence') && stripTags(T).includes('episode'), 'T: vs length and episode end');
  // tau is Lessons 31 and 34; T is a sequence length in Lessons 32 to 34 (checked against the pages).
  for (const slug of ['language-models', 'llms']) {
    const h = read(`${slug}/index.html`);
    assert.ok([...h.matchAll(/data-tex="([^"]*)"/g)].some((m) => decode(m[1]).includes('\\tau')), `${slug} uses tau`);
  }
  assert.ok(![...read('language-models/index.html').matchAll(/data-tex="([^"]*)"/g)].some((m) => /\bT\b/.test(decode(m[1]))), 'Lesson 31 has no T');
  for (const slug of ['attention', 'transformers', 'llms']) {
    assert.ok([...read(`${slug}/index.html`).matchAll(/data-tex="([^"]*)"/g)].some((m) => /\bT\b/.test(decode(m[1]))), `${slug} uses T`);
    assert.ok(T.includes(`href="/ml/${slug}/"`) || slug === 'transformers', slug);
  }
  assert.ok(T.includes('href="/ml/attention/"') && T.includes('href="/ml/llms/"'), 'T item names Lessons 32 to 34');
  const B = find('/ml/evaluation/', 'B');
  assert.ok(B && stripTags(B).includes('resamples') && stripTags(B).includes('trees'), 'B: resamples vs trees');
  const phi = find('/ml/interpretability/', '\\varphi_i', '\\varphi');
  assert.ok(phi && stripTags(phi).includes('Shapley') && stripTags(phi).includes('tilt') && phi.includes('href="/ml/support-vector-machines/"'), 'varphi: Shapley vs tilt');
});

test('notation Level 8 worked examples match the computed values', () => {
  const sigma = (z) => 1 / (1 + Math.exp(-z));
  const f2 = (v) => String(Math.round(v * 100) / 100);
  const p09 = sigma(Math.log(9) / 2);
  const psi = 0.2 * Math.log(0.7 / 0.5) + -0.2 * Math.log(0.3 / 0.5);
  const expected = [
    `\\text{TPR} = \\frac{TP}{TP + FN} = \\frac{8}{8 + 2} = ${8 / 10}`,
    `\\text{FPR} = \\frac{FP}{FP + TN} = \\frac{6}{6 + 54} = ${6 / 60}`,
    `p_T = \\sigma\\!\\left(\\frac{\\operatorname{logit}(p)}{T}\\right) = \\sigma\\!\\left(\\frac{\\ln 9}{2}\\right) = \\sigma(\\ln 3) = ${f2(p09)}`,
    `0.12 + 0.05 + 0.03 = 0.50 - 0.30`,
    `\\text{PSI} = 0.2\\,\\ln\\frac{0.7}{0.5} + (-0.2)\\,\\ln\\frac{0.3}{0.5} \\approx ${f2(psi)}`,
  ];
  assert.ok(Math.abs(0.12 + 0.05 + 0.03 - (0.5 - 0.3)) < 1e-12);
  const tex = [...notation().matchAll(/data-tex="([^"]*)"/g)].map((m) => decode(m[1]));
  for (const t of expected) assert.ok(tex.includes(t), `notation page shows ${t}`);
});

test('the served site names reju.nz as its only address', () => {
  const served = [];
  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (entry.name.startsWith('.') || ['node_modules', 'vendor', 'tests'].includes(entry.name)) continue;
      const p = `${dir}${entry.name}`;
      if (entry.isDirectory()) walk(`${p}/`);
      else if (/\.(html|js|mjs|css|xml|txt)$/.test(entry.name)) served.push(p);
    }
  };
  walk(ROOT);
  assert.ok(served.length > 70, `only ${served.length} files found`);
  // ml.js names the earlier address once: it links to the page that hands saved progress over.
  const old = served.filter((p) => readFileSync(p, 'utf8').includes('rejusamjohn.pages.dev') && !p.endsWith('/ml/assets/ml.js'));
  assert.deepEqual(old, []);

  const robots = readFileSync(`${ROOT}robots.txt`, 'utf8');
  assert.ok(robots.includes('Sitemap: https://reju.nz/sitemap.xml'));
  const locs = [...readFileSync(`${ROOT}sitemap.xml`, 'utf8').matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]);
  assert.ok(locs.length > 60, `only ${locs.length} sitemap entries`);
  for (const loc of locs) {
    const path = loc.replace('https://reju.nz/', '');
    assert.ok(loc.startsWith('https://reju.nz/'), loc);
    const html = readFileSync(`${ROOT}${path}index.html`, 'utf8');
    assert.ok(html.includes(`<link rel="canonical" href="${loc}">`), `${loc} is its own canonical`);
  }
});
