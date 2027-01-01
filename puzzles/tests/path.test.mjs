import test from 'node:test';
import assert from 'node:assert/strict';
import { PAYS } from '../assets/money.js';
import { makePath, readAmount, spot } from '../assets/path.js';

const make = (over = {}) => makePath({ amount: 200, frequency: 'fortnightly', startDate: '2027-01-08', restMonths: [12], ...over });

test('one square for each payday, all the same amount, and the sums agree', () => {
  for (const frequency of Object.keys(PAYS)) for (const startDate of ['2027-01-01', '2027-01-31', '2028-02-29', '2027-12-25']) for (const restMonths of [[], [12], [1, 4, 12], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]) {
    const p = make({ frequency, startDate, restMonths });
    assert.equal(p.squares.length, PAYS[frequency]);
    assert.equal(p.saving + p.rests, PAYS[frequency]);
    assert.ok(p.rests <= restMonths.length);
    assert.equal(p.squares.reduce((a, s) => a + s.amount, 0), p.total);
    assert.equal(p.squares.at(-1).soFar, p.total);
    assert.ok(p.squares.every((s) => s.amount === (s.rest ? 0 : 200)));
    const spare = p.grid[0] * p.grid[1] - p.squares.length - 2;
    assert.ok(spare === 0 || spare === 1, `${frequency} ${spare}`);
  }
});

test('the last payday of a chosen month rests', () => {
  assert.deepEqual(make().squares.filter((s) => s.rest).map((s) => s.on), ['2027-12-24']);
  assert.equal(make().total, 5000);
});

test('quarter marks fall on saving squares only', () => {
  const marked = make().squares.filter((s) => s.mark);
  assert.deepEqual(marked.map((s) => s.mark), ['A quarter', 'Halfway', 'Three quarters']);
  assert.ok(marked.every((s) => !s.rest));
});

test('a blank amount leaves the sums out', () => {
  const p = make({ amount: null });
  assert.equal(p.total, null);
  assert.ok(p.squares.every((s) => s.soFar === null));
});

test('amounts', () => {
  assert.equal(readAmount(' $1,380 '), 1380);
  assert.equal(readAmount('200.00'), 200);
  assert.equal(readAmount('  '), null);
  for (const bad of ['0', '-5', '12.50', 'abc', '100001', '1e3', '9999999']) assert.ok(Number.isNaN(readAmount(bad)), bad);
});

test('each tile is next to the one before it', () => {
  for (const cols of [5, 7, 9]) for (let i = 1; i < cols * 3; i++) {
    const [a, b] = [spot(i - 1, cols), spot(i, cols)];
    assert.equal(Math.abs(a.row - b.row) + Math.abs(a.col - b.col), 1);
  }
});
