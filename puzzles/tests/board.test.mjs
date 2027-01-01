import test from 'node:test';
import assert from 'node:assert/strict';
import { COUNT, isEdge, piecePaths, priceList } from '../assets/jigsaw.js';
import * as B from '../assets/board.js';

const id = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
const make = (over = {}) => B.createBoard({
  id: id(1), seed: 42, title: 'A trip', picture: 'lake', payFrequency: 'fortnightly', perPay: 200,
  edge: 800, middle: 3000, goalCost: 3000, startDate: '2027-01-06', now: 1000, ...over,
});
const put = (b, amount, n, now = 2000) => B.addEntry(b, { id: id(n), kind: 'in', amount, on: '2027-01-06', now });

test('prices add up exactly and stay within reach', () => {
  for (const [edge, middle] of [[800, 3000], [30, 40], [0, 70], [0, 5201], [6500, 6500], [30, 999]]) {
    for (let seed = 0; seed < 50; seed++) {
      const p = priceList({ edge, middle, seed });
      assert.equal(p.length, COUNT);
      assert.ok(p.every((v) => Number.isInteger(v) && v >= 1));
      assert.equal(p.reduce((a, b) => a + b, 0), edge + middle);
      if (edge && middle) assert.equal(p.filter((_, s) => isEdge(s)).reduce((a, b) => a + b, 0), edge);
      const average = (edge + middle) / COUNT;
      if (!edge) assert.ok(Math.max(...p) <= average * 1.7 + 2);
    }
  }
});

test('every piece has a closed outline, and the same seed gives the same cut', () => {
  const a = piecePaths(7);
  assert.equal(a.length, COUNT);
  assert.ok(a.every((d) => d.startsWith('M') && d.endsWith('Z') && !d.includes('NaN')));
  assert.deepEqual(a, piecePaths(7));
});

test('neighbours share the same seam', () => {
  const points = (d) => new Set(d.match(/-?[\d.]+ -?[\d.]+/g));
  const paths = piecePaths(3);
  for (const [a, b] of [[11, 12], [11, 21], [55, 56], [55, 65]]) {
    const shared = [...points(paths[a])].filter((p) => points(paths[b]).has(p));
    assert.ok(shared.length >= 12, `${a}-${b}: ${shared.length}`);
  }
});

test('a piece goes in only when the jar can pay for it', () => {
  let b = make();
  const slot = B.tray(b)[0];
  assert.equal(B.place(b, slot, 1), b);
  b = put(b, b.prices[slot], 10);
  b = B.place(b, slot, 3000);
  assert.ok(b.pieces[slot].placed);
  assert.equal(B.jar(b), 0);
  assert.equal(B.place(b, slot, 3001), b);
});

test('the edge comes first, then the middle opens', () => {
  let b = put(make(), 800, 10);
  const inner = 11;
  assert.equal(B.place(b, inner, 1), b);
  let guard = 0;
  while (!B.edgesDone(b) && guard++ < 100) b = B.place(b, B.tray(b)[0], 3000 + guard);
  assert.ok(B.edgesDone(b));
  assert.equal(B.jar(b), 0);
  assert.ok(B.loose(b).every((s) => !isEdge(s)));
});

test('a whole board can always be finished with exactly its total', () => {
  for (const over of [{}, { edge: 0, middle: 5200 }, { edge: 30, middle: 40 }]) {
    let b = make(over);
    b = put(b, B.total(b), 10);
    for (let i = 0; i < COUNT; i++) b = B.place(b, B.tray(b, i)[0], 3000 + i);
    assert.ok(B.isDone(b));
    assert.equal(B.jar(b), 0);
    assert.deepEqual(B.tray(b), []);
  }
});

test('the tray always holds the cheapest piece and never repeats one', () => {
  const b = make();
  const cheapest = Math.min(...B.loose(b).map((s) => b.prices[s]));
  for (let turn = 0; turn < 20; turn++) {
    const t = B.tray(b, turn);
    assert.equal(new Set(t).size, t.length);
    assert.equal(b.prices[t[0]], cheapest);
  }
});

test('a bill comes out of the jar first, then lifts edge pieces', () => {
  let b = put(make(), 800, 10);
  for (let i = 0; i < 30; i++) b = B.place(b, B.tray(b)[0], 3000 + i);
  b = put(b, 50, 11);
  b = B.addEntry(b, { id: id(12), kind: 'bill', amount: 40, on: '2027-02-01', now: 5000 });
  assert.deepEqual(B.settle(b, 5001).lifted, []);
  b = B.addEntry(b, { id: id(13), kind: 'bill', amount: 150, on: '2027-02-02', now: 5002 });
  const { board, lifted } = B.settle(b, 5003);
  assert.ok(lifted.length > 0 && lifted.every(isEdge));
  assert.ok(B.jar(board) >= 0);
  assert.equal(B.saved(board), 850 - 190);
});

test('a bill larger than everything saved empties the board and no more', () => {
  let b = put(make(), 100, 10);
  b = B.addEntry(b, { id: id(12), kind: 'bill', amount: 500, on: '2027-02-01', now: 5000 });
  const r = B.settle(b, 5001);
  assert.equal(B.placedCount(r.board), 0);
});

test('two devices merge to the same board, whichever goes first', () => {
  const start = put(make(), 800, 10);
  const phone = put(B.place(start, B.tray(start)[0], 4000), 30, 11, 4001);
  const laptop = B.removeEntry(B.place(start, B.tray(start)[1], 4100), id(10), 4200);
  assert.deepEqual(B.merge(phone, laptop), B.merge(laptop, phone));
  const m = B.merge(phone, laptop);
  assert.ok(m.entries[id(10)].removed && m.entries[id(11)]);
  assert.ok(B.jar(B.settle(m, 5000).board) >= 0 || B.placedCount(B.settle(m, 5000).board) === 0);
});

test('a removed entry stays removed and stops counting', () => {
  let b = put(make(), 100, 10, 9000);
  b = B.removeEntry(b, id(10), 1); // a slow clock must not lose the change
  assert.equal(B.saved(b), 0);
  assert.ok(b.entries[id(10)].at > 9000);
  assert.deepEqual(B.history(b), []);
});

test('stored boards are rebuilt or refused', () => {
  const b = put(make(), 100, 10);
  assert.deepEqual(B.readBoard(JSON.parse(JSON.stringify(b))), b);
  for (const bad of [null, 1, {}, { ...b, prices: [1] }, { ...b, title: 'x'.repeat(41) }, { ...b, picture: '../x' }, { ...b, id: '__proto__' }]) {
    assert.equal(B.readBoard(bad), null);
  }
  const odd = { ...b, extra: 1, entries: { ...b.entries, nope: { kind: 'in' }, [id(3)]: { kind: 'in', amount: -5, on: '2027-01-01', at: 1, removed: false } } };
  assert.deepEqual(B.readBoard(odd), b);
});
