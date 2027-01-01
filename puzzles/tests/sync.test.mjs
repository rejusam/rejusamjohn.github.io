import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../assets/board.js';
import { paydayCalendar, rule } from '../assets/calendar.js';
import { parseState } from '../assets/store.js';
import { afterSync, exchange } from '../assets/sync.js';

const id = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
const make = (n) => B.createBoard({
  id: id(n), seed: n, title: `Board ${n}`, picture: 'lake', payFrequency: 'weekly', perPay: 50,
  edge: 300, middle: 700, goalCost: 700, startDate: '2027-01-06', now: n,
});
const state = (over) => ({ form: {}, boards: [], active: null, signedIn: true, synced: [], dirty: [], deleted: [], ...over });

test('a new device receives the boards on the account', () => {
  const next = afterSync(state(), [], [make(1), make(2)]);
  assert.deepEqual(next.boards.map((b) => b.id), [id(1), id(2)]);
  assert.equal(next.active, id(2));
});

test('a board deleted elsewhere goes, a new local one stays', () => {
  const next = afterSync(state({ boards: [make(1), make(2)], synced: [id(1)], active: id(1) }), [make(2)], [make(2)]);
  assert.deepEqual(next.boards.map((b) => b.id), [id(2)]);
  assert.equal(next.active, id(2));
});

test('a change made during the exchange stays marked for the next one', () => {
  const sent = make(1);
  const now = B.addEntry(sent, { id: id(9), kind: 'in', amount: 5, on: '2027-01-06', now: 50 });
  const next = afterSync(state({ boards: [now], dirty: [id(1)], synced: [id(1)] }), [sent], [sent]);
  assert.deepEqual(next.dirty, [id(1)]);
  assert.ok(next.boards[0].entries[id(9)]);
  const quiet = afterSync(state({ boards: [sent], dirty: [id(1)], synced: [id(1)] }), [sent], [sent]);
  assert.deepEqual(quiet.dirty, []);
});

test('a board deleted here during the exchange does not come back', () => {
  const next = afterSync(state({ deleted: [id(1)] }), [], [make(1)]);
  assert.deepEqual(next.boards, []);
});

test('damaged storage gives a blank start', () => {
  for (const text of [null, '', '{', '5', 'null', '{"boards":5,"form":[1]}']) {
    const s = parseState(text);
    assert.deepEqual(s.boards, []);
    assert.equal(s.signedIn, false);
  }
  const s = parseState(JSON.stringify({ boards: [make(1), { id: 'x' }], active: id(1), form: { income: '75,000', 'a b': 'x', big: 'x'.repeat(99) } }));
  assert.equal(s.boards.length, 1);
  assert.equal(s.active, id(1));
  assert.deepEqual(s.form, { income: '75,000' });
});

test('payday calendar', () => {
  assert.equal(rule('fortnightly', 6), 'FREQ=WEEKLY;INTERVAL=2');
  assert.equal(rule('monthly', 15), 'FREQ=MONTHLY;BYMONTHDAY=15');
  assert.equal(rule('monthly', 31), 'FREQ=MONTHLY;BYMONTHDAY=28,29,30,31;BYSETPOS=-1');
  const text = paydayCalendar({ id: id(1), frequency: 'weekly', startDate: '2027-01-31', first: '2027-01-31', count: 12, now: 0 });
  assert.ok(text.includes('DTSTART;VALUE=DATE:20270131\r\nDTEND;VALUE=DATE:20270201\r\nRRULE:FREQ=WEEKLY;COUNT=12\r\n'));
  assert.ok(text.includes('DTSTAMP:19700101T000000Z'));
  assert.ok(!text.includes('$'));
});

test("the account's copy stands when this device has nothing new, even with a fast clock", () => {
  const entry = { id: id(9), kind: 'in', amount: 50, on: '2027-01-06' };
  const mine = B.addEntry(make(1), { ...entry, now: 9_000_000 });
  const account = B.removeEntry(B.addEntry(make(1), { ...entry, now: 1000 }), id(9), 2000);
  const next = afterSync(state({ boards: [mine], synced: [id(1)] }), [], [account]);
  assert.equal(B.saved(next.boards[0]), 0);
});

test('a board already deleted on another device is dropped, not sent again', () => {
  const both = [make(1), make(2)];
  const next = afterSync(state({ boards: both, dirty: [id(1)] }), both, [both[1]], [id(1)]);
  assert.deepEqual(next.boards.map((b) => b.id), [id(2)]);
  assert.deepEqual(next.dirty, []);
});

test('a board deleted while an earlier delete is being sent stays queued', async () => {
  let current = state({ deleted: [id(1)], boards: [], synced: [] });
  const sent = [];
  globalThis.fetch = async (url, init) => {
    sent.push(`${init.method} ${url}`);
    if (init.method === 'DELETE') {
      current = { ...current, deleted: [...current.deleted, id(2)] };
      return new Response(null, { status: 204 });
    }
    return Response.json({ boards: [make(2)], removed: [] });
  };
  const next = await exchange(() => current);
  assert.deepEqual(next.deleted, [id(2)]);
  assert.deepEqual(next.boards, []);
  assert.equal(sent.length, 2);
});

test('board names are one plain line', () => {
  assert.equal(B.cleanTitle(' Trip\tto\nKerala '), 'Trip to Kerala');
  assert.ok(B.cleanTitle('a'.repeat(39) + '🧩').isWellFormed());
});
