// Pay and savings arithmetic for New Zealand. Pure functions, whole-year figures in dollars.
// Sources: Inland Revenue, "Tax rates for individuals" (from 1 April 2025), "ACC earners' levy rates",
// and the 2026-27 payroll calculations specification. Checked against the IR340 and IR341 tables in tests.

export const PAYS = { weekly: 52, fortnightly: 26, fourweekly: 13, monthly: 12 };
export const PAY_WORD = { weekly: 'week', fortnightly: 'fortnight', fourweekly: 'four weeks', monthly: 'month' };
export const PERIODS = { year: 1, month: 12, fourweeks: 13, fortnight: 26, week: 52 };
export const KIWISAVER_RATES = [0, 3, 3.5, 4, 6, 8, 10];
export const PACES = { gentle: 0.4, steady: 0.6, stretch: 0.8 };
export const SURPRISES = { never: 0, yearly: 1, halfyearly: 2, quarterly: 4, monthly: 12 };
export const COSTS = ['housing', 'food', 'utilities', 'transport', 'family', 'fun'];
export const PIECES = 70;
export const POSTER_TOTAL = (365 * 366) / 2;

const BRACKETS = [
  [15600, 0.105],
  [53500, 0.175],
  [78100, 0.3],
  [180000, 0.33],
  [Infinity, 0.39],
];

const STUDENT_LOAN = { rate: 0.12, threshold: 24128 };

// The levy changes each April. A date after the last row uses the last row.
const LEVY = [
  { from: '2026-04-01', label: '2026–27', rate: 0.0175, cap: 156641 },
  { from: '2027-04-01', label: '2027–28', rate: 0.0183, cap: 160244 },
];

export function taxYear(isoDate) {
  return LEVY.findLast((y) => isoDate >= y.from) ?? LEVY[0];
}

export function incomeTax(gross) {
  let tax = 0;
  let floor = 0;
  for (const [ceiling, rate] of BRACKETS) {
    if (gross <= floor) break;
    tax += (Math.min(gross, ceiling) - floor) * rate;
    floor = ceiling;
  }
  return tax;
}

export function takeHome({ gross, kiwisaver = 0, studentLoan = false, date }) {
  const year = taxYear(date);
  const tax = incomeTax(gross);
  const levy = Math.min(gross, year.cap) * year.rate;
  const saver = (gross * kiwisaver) / 100;
  const loan = studentLoan ? Math.max(0, gross - STUDENT_LOAN.threshold) * STUDENT_LOAN.rate : 0;
  return { gross, tax, levy, kiwisaver: saver, studentLoan: loan, net: gross - tax - levy - saver - loan, year: year.label };
}

// Round down, so the plan never asks for more than the room it found.
export function tidy(amount) {
  const step = amount >= 50 ? 5 : 1;
  return Math.max(0, Math.floor(amount / step) * step);
}

const n = (v) => (Number.isFinite(v) && v > 0 ? v : 0);

export function makePlan(input) {
  const pays = PAYS[input.payFrequency];
  const yearly = n(input.income) * PERIODS[input.incomePeriod];
  const pay = input.beforeTax
    ? takeHome({ gross: yearly, kiwisaver: input.kiwisaver, studentLoan: input.studentLoan, date: input.date })
    : { gross: null, net: yearly, year: taxYear(input.date).label };
  const net = pay.net + n(input.otherIncome) * 12;
  const monthlyCosts = COSTS.reduce((sum, key) => sum + n(input.costs[key]), 0);
  const surprises = SURPRISES[input.surpriseOften] * n(input.surpriseSize);
  const room = net - monthlyCosts * 12 - surprises;

  const perPay = tidy((room / pays) * PACES[input.pace]);
  const gap = Math.max(0, Math.round(n(input.emergencyTarget) - n(input.emergencyNow)));
  const goalCost = Math.round(n(input.goalCost));
  const capacity = perPay * pays;

  const plan = {
    pay, pays, net, monthlyCosts, surprises, room, perPay, gap, goalCost,
    each: { net: net / pays, costs: (monthlyCosts * 12) / pays, surprises: surprises / pays, room: room / pays },
    posterShare: net > 0 ? POSTER_TOTAL / net : null,
  };
  if (room <= 0) return { ...plan, status: 'short' };
  if (capacity < PIECES) return { ...plan, status: 'tight' };

  // Without a goal cost the board is a full year of saving.
  const wanted = goalCost ? gap + goalCost : Infinity;
  const total = Math.max(PIECES, Math.min(wanted, capacity));
  let edge = Math.min(gap, Math.max(Math.round(total / 2), goalCost ? total - goalCost : 0));
  let middle = total - edge;
  if (edge > 0 && middle > 0) {
    // Every piece costs at least $1: 30 pieces in the edge, 40 in the middle.
    edge = Math.max(30, edge);
    middle = Math.max(40, middle);
    const over = Math.max(0, edge + middle - capacity);
    const trim = Math.min(over, middle - 40);
    middle -= trim;
    edge -= over - trim;
  }
  return { ...plan, status: 'ready', total: edge + middle, edge, middle, payCount: Math.ceil((edge + middle) / perPay) };
}

// Calendar dates as YYYY-MM-DD, handled in UTC so daylight saving cannot shift a day.
export function addPays(isoDate, frequency, count) {
  const [y, m, d] = isoDate.split('-').map(Number);
  if (frequency === 'monthly') {
    const first = new Date(Date.UTC(y, m - 1 + count, 1));
    const last = new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth() + 1, 0)).getUTCDate();
    first.setUTCDate(Math.min(d, last));
    return first.toISOString().slice(0, 10);
  }
  const days = { weekly: 7, fortnightly: 14, fourweekly: 28 }[frequency];
  return new Date(Date.UTC(y, m - 1, d + days * count)).toISOString().slice(0, 10);
}

export const addDays = (isoDate, days) => new Date(Date.parse(`${isoDate}T00:00:00Z`) + days * 86_400_000).toISOString().slice(0, 10);
export const dayAfter = (isoDate) => addDays(isoDate, 1);

export function nextPay(startDate, frequency, today) {
  for (let i = 0; i < 1000; i++) {
    const day = addPays(startDate, frequency, i);
    if (day >= today) return day;
  }
  return today;
}
