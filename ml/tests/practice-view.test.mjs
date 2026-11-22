import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {withCommas, signed, waterfallSteps, binRadius, CONFUSION_LABELS, toXY, confusionGrid, curvePlot, reliabilityPlot, waterfall} from '../assets/practice-view.js';

// A minimal stand-in for the DOM: enough for el() and the views, no dependencies.
function fakeDocument() {
  const make = (tag) => ({
    tag, attrs: {}, children: [], textContent: '',
    setAttribute(k, v) { this.attrs[k] = v; },
    appendChild(c) { this.children.push(c); return c; },
    removeChild(c) { this.children.splice(this.children.indexOf(c), 1); },
    get firstChild() { return this.children[0] || null; },
  });
  globalThis.document = {createElementNS: (ns, tag) => make(tag)};
  return make('g');
}
const texts = (n) => [n.textContent, ...n.children.flatMap(texts)].filter(Boolean);
const count = (n, tag) => (n.tag === tag ? 1 : 0) + n.children.reduce((s, c) => s + count(c, tag), 0);

test('waterfall ends at base plus the sum of phi', () => {
  const phi = {hours: 0.21, attendance: -0.07, quiz: 0.13};
  const features = ['hours', 'attendance', 'quiz'];
  const steps = waterfallSteps(0.4, phi, features);
  assert.equal(steps.length, 3);
  assert.equal(steps[0].from, 0.4);
  for (let i = 1; i < steps.length; i++) assert.equal(steps[i].from, steps[i - 1].to);
  const sum = features.reduce((s, f) => s + phi[f], 0);
  assert.ok(Math.abs(steps[2].to - (0.4 + sum)) < 1e-12);
  assert.deepEqual(steps.map((s) => s.feature), features);
  assert.deepEqual(waterfallSteps(0.5, {}, []), []);
  // features default to the keys of phi
  assert.equal(waterfallSteps(0, {a: 1, b: 2}).length, 2);
});

test('bin radius grows with n and is 0 for empty bins', () => {
  assert.equal(binRadius(0, 50), 0);
  assert.equal(binRadius(null, 50), 0);
  assert.equal(binRadius(5, 0), 0);
  let last = 0;
  for (const n of [1, 4, 10, 25, 50]) {
    const r = binRadius(n, 50);
    assert.ok(r > last);
    last = r;
  }
  assert.ok(binRadius(50, 50) <= 12);
  assert.ok(binRadius(1, 50) >= 2);
});

test('toXY skips null points', () => {
  const pts = [{recall: 0, precision: null}, {recall: 0.5, precision: 0.8}, {recall: 1, precision: 0.4}];
  assert.deepEqual(toXY(pts, 'recall', 'precision'), [[0.5, 0.8], [1, 0.4]]);
});

test('confusion labels name fails and passes', () => {
  assert.deepEqual(CONFUSION_LABELS.rows, ['fails', 'passes']);
  assert.deepEqual(CONFUSION_LABELS.cols, ['flagged', 'not flagged']);
  const g = fakeDocument();
  const v = confusionGrid(g, {x: 10, y: 10, cell: 80});
  v.update({tp: 12, fp: 3, tn: 40, fn: 5});
  const t = texts(g);
  for (const s of ['fails', 'passes', 'flagged', 'not flagged', '12', '3', '40', '5']) assert.ok(t.includes(s), s);
  // each count sits in its own cell
  const cellOf = (n, name) => n.children.flatMap(function walk(c) { return [c, ...c.children.flatMap(walk)]; }).find((c) => c.attrs['data-cell'] === name);
  const countIn = (name) => cellOf(g, name).children.find((c) => c.attrs.class === 'pv-count').textContent;
  assert.deepEqual(['true positive', 'false negative', 'false positive', 'true negative'].map(countIn), ['12', '5', '3', '40']);
  const n = g.children[0].children.length;
  v.update({tp: 1, fp: 2, tn: 3, fn: 4});
  assert.equal(g.children[0].children.length, n); // redraw, not append
  assert.ok(texts(g).includes('4'));
  v.clear();
  assert.equal(texts(g).length, 0);
});

test('grid counts carry a comma every three digits, as the text does', () => {
  assert.deepEqual([0, 12, 999, 1960, 2362, 4000, 1234567].map(withCommas), ['0', '12', '999', '1,960', '2,362', '4,000', '1,234,567']);
  const g = fakeDocument();
  confusionGrid(g, {x: 0, y: 58, cell: 82}).update({tp: 0, fn: 40, fp: 0, tn: 1960});
  const cellOf = (name) => g.children.flatMap(function walk(c) { return [c, ...c.children.flatMap(walk)]; }).find((c) => c.attrs['data-cell'] === name);
  assert.equal(cellOf('true negative').children.find((c) => c.attrs.class === 'pv-count').textContent, '1,960');
  assert.equal(cellOf('false negative').children.find((c) => c.attrs.class === 'pv-count').textContent, '40');
});

test('views redraw on repeated update and skip empty bins', () => {
  const g = fakeDocument();
  const box = {x: 40, y: 10, w: 300, h: 220};
  const cp = curvePlot(g, box, {xLabel: 'FPR', yLabel: 'TPR', diagonal: true});
  const data = {series: [{points: [[0, 0], [0.2, 0.6], [1, 1]]}, {points: [[0, 0], [0.3, 0.5], [1, 1]], dashed: true}], dot: {x: 0.2, y: 0.6}};
  cp.update(data);
  const once = count(g, 'path') + count(g, 'circle');
  cp.update(data);
  assert.equal(count(g, 'path') + count(g, 'circle'), once);
  assert.equal(count(g, 'circle'), 1);

  const g2 = fakeDocument();
  const rp = reliabilityPlot(g2, box);
  rp.update({bins: [{lo: 0, hi: 0.5, n: 0, meanP: null, observed: null}, {lo: 0.5, hi: 1, n: 10, meanP: 0.7, observed: 0.6}]});
  assert.equal(count(g2, 'circle'), 1);
  rp.update({bins: []});
  assert.equal(count(g2, 'circle'), 0);
  assert.ok(texts(g2).some((s) => /perfectly calibrated/.test(s)));

  const g3 = fakeDocument();
  const wf = waterfall(g3, box);
  wf.update({base: 0.4, phi: {hours: 0.2, quiz: -0.1}, features: ['hours', 'quiz']});
  const t = texts(g3);
  assert.ok(t.includes('+0.20') && t.includes('−0.10'));
  const rects = count(g3, 'rect') + count(g3, 'polygon');
  wf.update({base: 0.4, phi: {hours: 0.2, quiz: -0.1}, features: ['hours', 'quiz']});
  assert.equal(count(g3, 'rect') + count(g3, 'polygon'), rects);
  wf.clear();
  assert.equal(texts(g3).length, 0);
});

test('a step that rounds to zero prints without a sign and points the same way as it reads', () => {
  assert.equal(signed(-0.004), '0.00');
  assert.equal(signed(0.004), '0.00');
  assert.equal(signed(-0.1), '−0.10');
  assert.equal(signed(0.2), '+0.20');
  const g = fakeDocument();
  const wf = waterfall(g, {x: 0, y: 0, w: 400, h: 200});
  wf.update({base: 0.3, phi: {a: -0.004, b: 0.3}, features: ['a', 'b']});
  assert.ok(texts(g).includes('0.00'));
  assert.ok(!texts(g).includes('+0.00') && !texts(g).includes('−0.00'));
  const all = (n) => [n, ...n.children.flatMap(all)];
  const steps = all(g).filter((n) => /pv-step/.test(n.attrs.class || ''));
  assert.match(steps[0].attrs.class, /pv-up/); // rounds to zero: not drawn as a fall
});

test('a second series is always dashed and labels are printed', () => {
  const g = fakeDocument();
  const cp = curvePlot(g, {x: 40, y: 10, w: 300, h: 220}, {});
  cp.update({series: [{points: [[0, 0], [1, 1]], label: 'one'}, {points: [[0, 1], [1, 0]], dashed: false, label: 'two'}]});
  const all = (n) => [n, ...n.children.flatMap(all)];
  const lines = all(g).filter((n) => /pv-line/.test(n.attrs.class || ''));
  assert.ok(!/pv-dashed/.test(lines[0].attrs.class));
  assert.match(lines[1].attrs.class, /pv-dashed/);
  assert.ok(texts(g).includes('one') && texts(g).includes('two'));
  // bins with undefined fields are skipped, not drawn at NaN
  const g2 = fakeDocument();
  reliabilityPlot(g2, {x: 0, y: 0, w: 100, h: 100}).update({bins: [{n: 4}, {n: 5, meanP: 0.5, observed: 0.4}]});
  assert.equal(count(g2, 'circle'), 1);
});

test('source has no innerHTML', () => {
  const src = readFileSync(new URL('../assets/practice-view.js', import.meta.url), 'utf8');
  assert.ok(!/innerHTML/.test(src));
  assert.ok(/textContent|text:/.test(src));
});
