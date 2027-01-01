import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import * as B from '../assets/board.js';
import { dailyCalendar } from '../assets/calendar.js';
import { addDays, addPays } from '../assets/money.js';
import { PICTURE_NAMES } from '../assets/view.js';
import { DAYS, MONTHLY, layout, payRuns, pictureOf, pictures, yearPlan, yearPrices, yearTotal } from '../assets/year.js';

const STARTS = ['2027-01-01', '2027-01-15', '2027-01-31', '2027-02-28', '2027-06-30', '2027-12-31', '2028-02-29', '2028-01-30'];
const FREQUENCIES = ['weekly', 'fortnightly', 'fourweekly', 'monthly'];
const id = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
const make = (over = {}) => B.createBoard({ kind: 'year', id: id(1), seed: 99, title: 'Trip', payFrequency: 'fortnightly', perPay: 275, goalCost: 0, startDate: '2027-01-15', now: 1, ...over });
const fund = (board, amount) => B.addEntry(board, { id: id(50 + Object.keys(board.entries).length), kind: 'in', amount, on: '2027-01-15', now: 5 });

test('twelve different pictures cover 365 days with no gap, from any start', () => {
  for (const start of STARTS) {
    const list = pictures(start);
    assert.equal(list.length, 12);
    assert.equal(new Set(list.map((p) => p.name)).size, 12, start);
    let day = 0;
    for (const p of list) {
      assert.equal(p.first, day, start);
      assert.ok(p.count >= 27 && p.count <= 31, `${start} ${p.count}`);
      assert.equal(addDays(start, p.first), p.from);
      day += p.count;
    }
    assert.equal(day, DAYS);
    assert.equal(pictureOf(list, 0).k, 0);
    assert.equal(pictureOf(list, DAYS - 1).k, 11);
  }
});

test('every picture has its files and a name', () => {
  for (const name of MONTHLY) {
    assert.ok(PICTURE_NAMES[name]);
    for (const dir of ['', 'small/']) assert.ok(existsSync(new URL(`../pictures/${dir}${name}.webp`, import.meta.url)), dir + name);
  }
});

test('each day has one place in its picture, and the rest are given', () => {
  for (const p of pictures('2027-01-15')) {
    const days = layout(4_294_967_295, p);
    assert.equal(days.length, 35);
    assert.deepEqual(days.filter((d) => d !== null).sort((a, b) => a - b), Array.from({ length: p.count }, (_, i) => p.first + i));
  }
});

test('the days between two paydays cost exactly one payment', () => {
  for (const start of STARTS) for (const frequency of FREQUENCIES) for (const perPay of [31, 32, 100, 275, 1380, 9995]) {
    const prices = yearPrices({ perPay, startDate: start, payFrequency: frequency, seed: 7 });
    assert.equal(prices.length, DAYS);
    assert.ok(prices.every((p) => Number.isInteger(p) && p >= 1));
    const runs = payRuns(start, frequency);
    for (const run of runs.filter((r) => r.days === r.length)) assert.equal(prices.slice(run.first, run.first + run.days).reduce((a, b) => a + b, 0), perPay);
    assert.equal(prices.reduce((a, b) => a + b, 0), yearTotal(runs, perPay));
    assert.equal(addPays(start, frequency, 1), addDays(start, runs[0].length));
  }
});

test('days stay close in price and do not climb', () => {
  const prices = yearPrices({ perPay: 1380, startDate: '2027-01-01', payFrequency: 'fortnightly', seed: 3 });
  assert.ok(Math.max(...prices) < 1.7 * Math.min(...prices.slice(0, 364)));
  const half = (from, to) => prices.slice(from, to).reduce((a, b) => a + b, 0);
  assert.equal(half(0, 182), half(182, 364));
});

test('a year stops at what is wanted, and never asks more than the plan', () => {
  const base = { status: 'ready', perPay: 1380, gap: 800, goalCost: 4500 };
  for (const payFrequency of FREQUENCIES) for (const startDate of STARTS) {
    const plan = yearPlan(base, { startDate, payFrequency });
    assert.ok(plan.total >= 5300 && plan.total < 5300 + 60, `${payFrequency} ${startDate} ${plan.total}`);
    assert.ok(plan.perPay <= 1380);
  }
  const full = yearPlan({ ...base, goalCost: 0 }, { startDate: '2027-01-01', payFrequency: 'fortnightly' });
  assert.equal(full.perPay, 1380);
  assert.equal(yearPlan({ ...base, perPay: 13 }, { startDate: '2027-01-01', payFrequency: 'fortnightly' }).status, 'tight');
  assert.equal(yearPlan({ status: 'short' }, {}).status, 'short');
});

test('a piece goes in on its day or later, never before, and only when the jar can pay', () => {
  let board = make();
  assert.equal(B.daysCome(board, '2027-01-14'), 0);
  assert.equal(B.place(board, 0, 10, '2027-01-15'), board);
  board = fund(board, 275);
  assert.equal(B.place(board, 1, 10, '2027-01-15'), board);
  board = B.place(board, 0, 10, '2027-01-15');
  assert.ok(board.pieces[0].placed);
  assert.deepEqual(B.waiting(board, '2027-01-18'), [1, 2, 3]);
  board = B.place(board, 3, 11, '2027-01-18');
  assert.deepEqual(B.waiting(board, '2027-01-18'), [1, 2]);
  assert.equal(B.daysCome(board, '2029-01-01'), DAYS);
});

test('one payment a payday finishes the whole year', () => {
  let board = make({ perPay: 204 });
  for (let day = 0; day < DAYS; day++) {
    const today = addDays(board.startDate, day);
    if (day % 14 === 0) board = fund(board, 204);
    board = B.place(board, day, 10 + day, today);
    assert.ok(board.pieces[day].placed, `day ${day}`);
  }
  assert.ok(B.isDone(board));
});

test('a bill takes the latest days first', () => {
  let board = fund(make(), 275);
  for (let day = 0; day < 14; day++) board = B.place(board, day, 10, '2027-01-28');
  board = B.addEntry(board, { id: id(900), kind: 'bill', amount: 50, on: '2027-01-28', now: 20 });
  const { board: after, lifted } = B.settle(board, 30);
  assert.deepEqual(lifted, Array.from({ length: lifted.length }, (_, i) => 13 - i));
  assert.ok(B.jar(after) >= 0);
});

test('year boards are stored and read back; a mixed-up one is refused', () => {
  const board = fund(make(), 275);
  assert.deepEqual(B.readBoard(JSON.parse(JSON.stringify(board))), board);
  assert.equal(B.readBoard({ ...board, kind: 'payday' }), null);
  assert.equal(B.readBoard({ ...board, kind: 'week' }), null);
  assert.equal(B.readBoard({ ...board, prices: board.prices.slice(1) }), null);
});

test('daily reminder', () => {
  const text = dailyCalendar({ id: id(1), first: '2027-01-16', count: 364, now: 0 });
  assert.match(text, /DTSTART;VALUE=DATE:20270116\r\nDTEND;VALUE=DATE:20270117\r\nRRULE:FREQ=DAILY;COUNT=364\r\n/);
  assert.doesNotMatch(text, /\$/);
});
