// Payday path: a printed trail with one square for each payday of a year. Every saving square costs the same.

import { PAYS, addPays } from './money.js';

// Start, the paydays and the finish fill these grids. Monthly leaves one place over, so its finish is two wide.
const GRIDS = { weekly: [9, 6], fortnightly: [7, 4], fourweekly: [5, 3], monthly: [5, 3] };
export const MAX_PAY = 100_000;

// Whole dollars from what was typed: null for a blank, NaN for anything that is not a sensible amount.
export function readAmount(text) {
  const plain = text.replace(/[\s$,]/g, '');
  if (!plain) return null;
  const amount = /^\d{1,6}(\.0{1,2})?$/.test(plain) ? Number(plain) : NaN;
  return amount >= 1 && amount <= MAX_PAY ? amount : NaN;
}

// `restMonths` holds month numbers, 1 to 12. The last payday in each of them is a rest square.
export function makePath({ amount, frequency, startDate, restMonths = [] }) {
  const dates = Array.from({ length: PAYS[frequency] }, (_, i) => addPays(startDate, frequency, i));
  const last = new Map();
  dates.forEach((on, i) => {
    const month = Number(on.slice(5, 7));
    // A weekly year can come back to the month it began in. That counts as the same month, so the later one rests.
    if (restMonths.includes(month)) last.set(month, i);
  });
  const resting = new Set(last.values());
  const saving = dates.length - resting.size;
  const marks = new Map([[Math.round(saving / 4), 'A quarter'], [Math.round(saving / 2), 'Halfway'], [Math.round((saving * 3) / 4), 'Three quarters']]);
  let count = 0;
  const squares = dates.map((on, i) => {
    if (resting.has(i)) return { on, rest: true, amount: 0, soFar: amount === null ? null : count * amount, mark: null };
    count += 1;
    return { on, rest: false, amount, soFar: amount === null ? null : count * amount, mark: saving >= 8 ? marks.get(count) ?? null : null };
  });
  return { squares, saving, rests: resting.size, total: amount === null ? null : saving * amount, grid: GRIDS[frequency] };
}

// Where tile `i` sits: left to right, then right to left on the next row, so each tile touches the one before.
export function spot(i, cols) {
  const row = Math.floor(i / cols);
  const along = i % cols;
  return { row, col: row % 2 ? cols - 1 - along : along };
}
