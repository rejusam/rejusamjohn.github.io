import test from 'node:test';
import assert from 'node:assert/strict';
import { PAYS, POSTER_TOTAL, addPays, incomeTax, makePlan, nextPay, takeHome, taxYear } from '../assets/money.js';
import { createBoard, readBoard } from '../assets/board.js';

const DATE = '2027-01-01';

// Rows copied from Inland Revenue's April 2026 tables: IR340 (weekly, fortnightly) and IR341 (four-weekly, monthly).
// The tables round each pay period, so a whole-year figure may differ by a few cents.
// [pay frequency, earnings, PAYE on code M, student loan, KiwiSaver 3.5 %]
const OFFICIAL = [
  ['weekly', 600, 94.5, 16.32, 21.0],
  ['weekly', 1000, 171.5, 64.32, 35.0],
  ['weekly', 1442, 308.22, 117.36, 50.47],
  ['weekly', 2000, 500.33, 184.32, 70.0],
  ['weekly', 3000, 847.83, 304.32, 105.0],
  ['fortnightly', 1000, 150.5, 8.64, 35.0],
  ['fortnightly', 2000, 343.0, 128.64, 70.0],
  ['fortnightly', 2884, 616.44, 234.72, 100.94],
  ['fourweekly', 5000, 989.04, 377.28, 175.0],
  ['fourweekly', 6500, 1480.08, 557.28, 227.5],
  ['monthly', 2500, 390.21, 58.72, 87.5],
  ['monthly', 5000, 939.2, 358.72, 175.0],
  ['monthly', 6250, 1336.05, 508.72, 218.75],
];

test('take-home pay agrees with the official PAYE tables', () => {
  for (const [frequency, earnings, paye, loan, saver] of OFFICIAL) {
    const pays = PAYS[frequency];
    const r = takeHome({ gross: earnings * pays, kiwisaver: 3.5, studentLoan: true, date: DATE });
    const label = `${frequency} ${earnings}`;
    assert.ok(Math.abs((r.tax + r.levy) / pays - paye) < 0.05, `${label} PAYE ${(r.tax + r.levy) / pays} vs ${paye}`);
    assert.ok(Math.abs(r.studentLoan / pays - loan) < 0.02, `${label} loan`);
    assert.ok(Math.abs(r.kiwisaver / pays - saver) < 0.011, `${label} KiwiSaver`);
  }
});

test('the levy stops at its cap and follows the tax year', () => {
  assert.equal(takeHome({ gross: 400000, date: DATE }).levy.toFixed(2), '2741.22');
  assert.equal(takeHome({ gross: 400000, date: '2027-04-01' }).levy.toFixed(2), '2932.47');
  assert.equal(taxYear('2027-03-31').label, '2026–27');
  assert.equal(taxYear('2027-04-01').label, '2027–28');
  assert.equal(incomeTax(0), 0);
});

test('the poster asks for more than a $75,000 or $80,000 salary takes home', () => {
  assert.equal(POSTER_TOTAL, 66795);
  for (const gross of [75000, 80000]) assert.ok(takeHome({ gross, kiwisaver: 3.5, date: DATE }).net < POSTER_TOTAL);
});

const base = {
  income: 75000, incomePeriod: 'year', beforeTax: true, kiwisaver: 3.5, studentLoan: false, otherIncome: 0,
  payFrequency: 'fortnightly', date: DATE, pace: 'steady',
  costs: { housing: 1800, food: 700, utilities: 350, transport: 300, family: 200, fun: 300 },
  emergencyNow: 200, emergencyTarget: 1000, surpriseOften: 'quarterly', surpriseSize: 300,
  goalCost: 3000,
};

test('a plan never asks for more than the chosen share of the room', () => {
  for (const pace of ['gentle', 'steady', 'stretch']) {
    for (const payFrequency of Object.keys(PAYS)) {
      const p = makePlan({ ...base, pace, payFrequency });
      assert.equal(p.status, 'ready');
      assert.ok(p.perPay <= p.each.room * { gentle: 0.4, steady: 0.6, stretch: 0.8 }[pace]);
      assert.equal(p.edge + p.middle, p.total);
      assert.ok(p.total <= p.perPay * p.pays);
      assert.ok(p.payCount <= p.pays);
      assert.ok(p.edge <= p.gap && p.middle <= p.goalCost);
    }
  }
});

test('a board stops at what is wanted, or at a year of saving', () => {
  const small = makePlan(base);
  assert.equal(small.total, 800 + 3000);
  assert.equal(small.edge, 800);
  const big = makePlan({ ...base, goalCost: 40000, emergencyTarget: 20000 });
  assert.equal(big.total, big.perPay * 26);
  assert.equal(big.edge, Math.round(big.total / 2));
  const open = makePlan({ ...base, goalCost: 0, emergencyTarget: 0 });
  assert.equal(open.edge, 0);
  assert.equal(open.total, open.perPay * 26);
});

test('no board when bills are more than pay, or there is almost no room', () => {
  assert.equal(makePlan({ ...base, income: 40000 }).status, 'short');
  const p = makePlan({ ...base, beforeTax: false, income: 3955, incomePeriod: 'month', surpriseOften: 'yearly', surpriseSize: 3600 });
  assert.equal(p.status, 'tight');
});

test('pay after tax is used as it is', () => {
  const p = makePlan({ ...base, beforeTax: false, income: 2000, incomePeriod: 'fortnight', otherIncome: 100 });
  assert.equal(p.net, 2000 * 26 + 1200);
});

test('pay dates', () => {
  assert.equal(addPays('2027-01-31', 'monthly', 1), '2027-02-28');
  assert.equal(addPays('2027-01-31', 'monthly', 2), '2027-03-31');
  assert.equal(addPays('2027-03-30', 'fortnightly', 1), '2027-04-13');
  assert.equal(addPays('2027-12-30', 'weekly', 1), '2028-01-06');
  assert.equal(nextPay('2027-01-06', 'weekly', '2027-01-14'), '2027-01-20');
  assert.equal(nextPay('2027-01-06', 'weekly', '2027-01-13'), '2027-01-13');
});

test('every plan makes a board that survives being stored', () => {
  const sizes = [0, 1, 29, 39, 40, 41, 250, 1000, 20000];
  for (const income of [20100, 20200, 20260, 21000, 30000, 75000, 400000]) {
    for (const emergencyTarget of sizes) for (const goalCost of sizes) {
      const plan = makePlan({
        income, incomePeriod: 'year', beforeTax: false, kiwisaver: 0.035, studentLoan: false, payFrequency: 'weekly', otherIncome: 0,
        costs: { housing: 20000 / 12 }, emergencyNow: 0, emergencyTarget, surpriseOften: 'never', surpriseSize: 0, goalCost, pace: 'steady', date: '2027-01-01',
      });
      if (plan.status !== 'ready') continue;
      const board = createBoard({
        id: '00000000-0000-4000-8000-000000000001', seed: 7, title: 'x', picture: 'lake', payFrequency: 'weekly', perPay: plan.perPay,
        edge: plan.edge, middle: plan.middle, goalCost, startDate: '2027-01-01', now: 1,
      });
      assert.ok(readBoard(board), JSON.stringify({ income, emergencyTarget, goalCost, edge: plan.edge, middle: plan.middle }));
      assert.ok(plan.total <= Math.max(70, plan.perPay * plan.pays));
    }
  }
});
