import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createProgress, readMoved } from '../assets/progress.js';
import { PATH, TOOLKIT, TOTAL_LIVE, mainDoneCount, toolkitDoneCount } from '../assets/path.js';

// Cleaned quiz objects have a null prototype; copy to a plain object for strict comparison.
const plain = (l) => ({ ...l, quiz: { ...l.quiz } });

function memoryStorage() {
  const m = new Map();
  return {
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => { m.set(k, String(v)); },
    dump: () => m,
  };
}

test('progress store survives throwing storage', () => {
  const bad = {
    getItem() { throw new Error('denied'); },
    setItem() { throw new Error('denied'); },
  };
  const p = createProgress(bad);
  assert.doesNotThrow(() => p.set('x', { step: 2 }));
  assert.deepEqual(plain(p.get('x')), { step: 0, done: false, quiz: {} });
  assert.equal(p.doneCount(), 0);
});

test('progress store survives missing storage', () => {
  const p = createProgress(undefined);
  assert.doesNotThrow(() => p.set('x', { done: true }));
  assert.deepEqual(plain(p.get('x')), { step: 0, done: false, quiz: {} });
});

test('progress store resets on invalid JSON', () => {
  const s = { getItem: () => '{oops', setItem() {} };
  assert.equal(createProgress(s).doneCount(), 0);
});

test('progress store ignores a wrong version or shape', () => {
  const s = { getItem: () => JSON.stringify({ v: 2, lessons: { slopes: { done: true } } }), setItem() {} };
  assert.equal(createProgress(s).doneCount(), 0);
  const t = { getItem: () => JSON.stringify({ v: 1, lessons: { a: { step: 'x', done: 'yes', quiz: 3 } } }), setItem() {} };
  assert.deepEqual(plain(createProgress(t).get('a')), { step: 0, done: false, quiz: {} });
});

test('progress round-trips', () => {
  const s = memoryStorage();
  const p = createProgress(s);
  p.set('slopes', { done: true });
  assert.equal(p.doneCount(), 1);
  p.set('overfitting', { step: 3, quiz: { q1: 'left' } });
  p.set('overfitting', { quiz: { q2: 'right' } });
  const again = createProgress(s);
  assert.deepEqual(plain(again.get('slopes')), { step: 0, done: true, quiz: {} });
  assert.deepEqual(plain(again.get('overfitting')), { step: 3, done: false, quiz: { q1: 'left', q2: 'right' } });
  assert.equal(again.doneCount(), 1);
  const raw = JSON.parse(s.dump().get('rsj-ml:v1'));
  assert.equal(raw.v, 1);
  assert.ok(raw.lessons.slopes.done);
});

test('doneCount ignores lessons no longer on the path', () => {
  const s = memoryStorage();
  const p = createProgress(s);
  p.set('an-old-lesson', { done: true });
  p.set('what-is-a-model', { done: true });
  assert.equal(p.doneCount(), 1);
  assert.equal(p.get('an-old-lesson').done, true);
});

test('a stored quiz with __proto__ and unknown keys does not pollute', () => {
  const raw = '{"v":1,"lessons":{"slopes":{"step":1,"done":false,"quiz":{"__proto__":"x","polluted":"y","q1":"left"}}}}';
  const t = { getItem: () => raw, setItem() {} };
  const got = createProgress(t).get('slopes');
  assert.strictEqual(Object.getPrototypeOf(got.quiz), null);
  assert.equal({}.polluted, undefined);
  assert.equal(Object.prototype.polluted, undefined);
  const known = new Set(['q1', 'q2']);
  const accepted = Object.keys(got.quiz).filter((id) => known.has(id));
  assert.deepEqual(accepted, ['q1']);
});

test('saved progress survives the renumbering', () => {
  // Progress saved while the path ran L0 to L6: keyed by slug, so opening
  // L7 and L8 changes no stored entry and no done count.
  const before = { L0: ['what-is-a-model'], L2: ['gradient-descent', 'overfitting'], L5: ['attention'], L6: ['build-an-agent'] };
  const doneMain = Object.values(before).flat();
  const doneTk = ['git-save-points', 'git-deploy'];
  const raw = JSON.stringify({ v: 1, lessons: Object.fromEntries([...doneMain, ...doneTk].map((slug) => [slug, { step: 3, done: true, quiz: {} }])) });
  const s = memoryStorage();
  s.setItem('rsj-ml:v1', raw);
  const p = createProgress(s);
  const isDone = (slug) => p.get(slug).done;
  // The old path, rebuilt: L0 to L6 with the same lessons as now.
  const oldMain = PATH.filter((l) => ['L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6'].includes(l.level)).flatMap((l) => l.lessons);
  assert.equal(oldMain.length, 42);
  for (const [lv, slugs] of Object.entries(before)) {
    const level = PATH.find((l) => l.level === lv);
    for (const slug of slugs) assert.ok(level.lessons.some((l) => l.slug === slug), `${slug} still in ${lv}`);
  }
  assert.equal(oldMain.filter((l) => isDone(l.slug)).length, doneMain.length);
  assert.equal(mainDoneCount(isDone), doneMain.length);
  assert.equal(toolkitDoneCount(isDone), doneTk.length);
  assert.equal(p.doneCount(), doneMain.length + doneTk.length);
  assert.equal(TOTAL_LIVE, 55);
  assert.equal(TOOLKIT.lessons.length, 7);
  assert.equal(PATH.find((l) => l.level === 'L8').name, 'In practice');
  assert.equal(PATH.find((l) => l.level === 'L8').lessons.length, 7);
  assert.equal(s.dump().get('rsj-ml:v1'), raw, 'reading changes nothing stored');
});

// --- Bringing progress over from the site's earlier address ---

const fragment = (data) => `#progress=${encodeURIComponent(typeof data === 'string' ? data : JSON.stringify(data))}`;

test('merge brings finished lessons, steps and answers over', () => {
  const p = createProgress(memoryStorage());
  const n = p.merge(readMoved(fragment({ v: 1, lessons: { slopes: { step: 2, done: true, quiz: { q1: 'b' } }, overfitting: { step: 3 } } })));
  assert.equal(n, 2);
  assert.deepEqual(plain(p.get('slopes')), { step: 2, done: true, quiz: { q1: 'b' } });
  assert.deepEqual(plain(p.get('overfitting')), { step: 3, done: false, quiz: {} });
});

test('merge never undoes progress already made here', () => {
  const p = createProgress(memoryStorage());
  p.set('slopes', { step: 5, done: true, quiz: { q1: 'here' } });
  p.merge({ v: 1, lessons: { slopes: { step: 1, done: false, quiz: { q1: 'old', q2: 'old' } } } });
  assert.deepEqual(plain(p.get('slopes')), { step: 5, done: true, quiz: { q1: 'here', q2: 'old' } });
});

test('merge takes only known lessons and short plain values', () => {
  const s = memoryStorage();
  const p = createProgress(s);
  const n = p.merge(readMoved(fragment('{"v":1,"lessons":{"__proto__":{"done":true},"not-a-lesson":{"done":true},"slopes":{"step":1e9,"done":"yes","quiz":{"q1":"<img src=x>","q2":"ok"}}}}')));
  assert.equal(n, 1);
  assert.deepEqual(Object.keys(JSON.parse(s.dump().get('rsj-ml:v1')).lessons), ['slopes']);
  assert.deepEqual(plain(p.get('slopes')), { step: 0, done: false, quiz: { q2: 'ok' } });
});

test('a fragment that is missing, empty or broken brings nothing', () => {
  assert.equal(readMoved('#path'), null);
  assert.equal(readMoved(''), null);
  const p = createProgress(memoryStorage());
  for (const bad of ['#progress=', '#progress=%E0%A4%A', '#progress=%7Boops', '#progress=null', '#progress=%5B%5D', fragment({ v: 2, lessons: { slopes: { done: true } } }), `#progress=${'a'.repeat(200001)}`]) {
    assert.equal(p.merge(readMoved(bad)), 0, bad.slice(0, 30));
  }
});

test('the hand-over page reads the same key and sends it to the new address only', () => {
  const dir = new URL('../move/', import.meta.url);
  const js = readFileSync(new URL('move.js', dir), 'utf8');
  const html = readFileSync(new URL('index.html', dir), 'utf8');
  const gone = [];
  const saved = JSON.stringify({ v: 1, lessons: { slopes: { step: 1, done: true } } });
  new Function('localStorage', 'location', js)({ getItem: (k) => (k === 'rsj-ml:v1' ? saved : null) }, { replace: (u) => gone.push(u) });
  assert.equal(gone.length, 1);
  const url = new URL(gone[0]);
  assert.equal(url.origin + url.pathname + url.search, 'https://reju.nz/ml/');
  assert.equal(createProgress(memoryStorage()).merge(readMoved(url.hash)), 1);
  // Everything else on the earlier address redirects, so the page may load nothing but move.js.
  assert.deepEqual([...html.matchAll(/(?:src|href)="([^"]+)"/g)].map((m) => m[1]), ['move.js', 'https://reju.nz/ml/']);
  assert.match(html, /<meta name="robots" content="noindex">/);
});

test('the offer to bring progress over lasts until it has been done once', () => {
  const s = memoryStorage();
  const p = createProgress(s);
  assert.equal(p.moved(), false);
  p.set('slopes', { step: 0 }); // opening a lesson here must not end the offer
  assert.equal(p.moved(), false);
  p.markMoved();
  assert.equal(createProgress(s).moved(), true);
  assert.equal(p.any, undefined);
  const bad = { getItem() { throw new Error('denied'); }, setItem() { throw new Error('denied'); } };
  assert.doesNotThrow(() => createProgress(bad).markMoved());
  assert.equal(createProgress(bad).moved(), false);
});
