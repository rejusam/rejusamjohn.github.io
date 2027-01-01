// Year of Pictures: 365 pieces, one for each day, over twelve pictures of up to 31 days.
// A piece is numbered by its day, from 0. Each picture is a 7 by 5 jigsaw; the places its days do not fill are given.

import { rng, shuffled } from './jigsaw.js';
import { addPays } from './money.js';

export const DAYS = 365;
export const WEEKS = { cols: 7, rows: 5 };
const PLACES = WEEKS.cols * WEEKS.rows;
// One picture for each month of the year, January first.
export const MONTHLY = ['bach', 'vineyard', 'lighthouse', 'poplars', 'market', 'stars', 'hut', 'harbour', 'lambs', 'balloons', 'garden', 'lake'];

export const daysBetween = (from, to) => Math.round((Date.parse(`${to}T00:00:00Z`) - Date.parse(`${from}T00:00:00Z`)) / 86_400_000);

// Twelve runs of days, each starting on the same day of the month as the board did.
export function pictures(startDate) {
  return Array.from({ length: 12 }, (_, k) => {
    const from = addPays(startDate, 'monthly', k);
    const first = daysBetween(startDate, from);
    const end = k === 11 ? DAYS : daysBetween(startDate, addPays(startDate, 'monthly', k + 1));
    return { k, from, first, count: end - first, name: MONTHLY[Number(from.slice(5, 7)) - 1] };
  });
}

export const pictureOf = (list, day) => list.findLast((p) => day >= p.first);

// Which place each day of a picture goes in. `days[place]` is a day, or null for a given piece.
export function layout(seed, picture) {
  const order = shuffled(Array.from({ length: PLACES }, (_, i) => i), rng(seed ^ Math.imul(picture.k + 1, 0x9e3779b1)));
  const days = new Array(PLACES).fill(null);
  order.slice(0, picture.count).forEach((place, i) => { days[place] = picture.first + i; });
  return days;
}

// The paydays of the year, with how many of its days each one has to cover.
export function payRuns(startDate, frequency) {
  const runs = [];
  for (let i = 0, first = 0; first < DAYS; i++) {
    const next = daysBetween(startDate, addPays(startDate, frequency, i + 1));
    runs.push({ first, days: Math.min(next, DAYS) - first, length: next - first });
    first = next;
  }
  return runs;
}

const runTotal = (run, perPay) => Math.round((perPay * run.days) / run.length);
export const yearTotal = (runs, perPay) => runs.reduce((sum, run) => sum + runTotal(run, perPay), 0);

// Days differ a little, never by much, and do not climb as the year goes on.
const SIZES = [0.8, 0.9, 1, 1.1, 1.2];

// The days between two paydays add up to exactly one payment.
export function yearPrices({ perPay, startDate, payFrequency, seed }) {
  const random = rng(seed);
  return payRuns(startDate, payFrequency).flatMap((run) => {
    const weights = shuffled(Array.from({ length: run.days }, (_, i) => SIZES[i % SIZES.length]), random);
    const spare = runTotal(run, perPay) - run.days; // every day is at least $1
    const sum = weights.reduce((a, b) => a + b, 0);
    let seen = 0;
    return weights.map((w) => {
      const before = Math.round((spare * seen) / sum);
      seen += w;
      return 1 + Math.round((spare * seen) / sum) - before;
    });
  });
}

// Turns a plan for a 70-piece board into one for a year.
export function yearPlan(plan, { startDate, payFrequency }) {
  if (plan.status === 'short') return plan;
  const runs = payRuns(startDate, payFrequency);
  const least = Math.max(...runs.map((r) => r.length)); // a dollar a day
  if (plan.perPay < least) return { ...plan, status: 'tight' };
  const wanted = plan.goalCost ? plan.gap + plan.goalCost : Infinity;
  let perPay = plan.perPay;
  if (yearTotal(runs, perPay) > wanted) {
    perPay = Math.max(least, Math.floor(wanted / runs.length) - 1);
    while (perPay < plan.perPay && yearTotal(runs, perPay) < wanted) perPay += 1;
  }
  return { ...plan, status: 'ready', perPay, total: yearTotal(runs, perPay), payCount: runs.length };
}
