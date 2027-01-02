// The balloon colouring sheet: one amount for each colour, worked out from about how much a day someone wants to save.

import { initNav } from './nav.js';
import { load } from './store.js';
import { payRuns } from './year.js';

// Letter, and dollars above or below the daily amount. Any 7 days in a row from day 1 even out to 7 times that amount.
export const STEPS = { A: 1, B: -2, C: 0, D: 0, E: 1, F: 0, G: -1, H: 2, J: -2, K: 1 };
export const LEAST = 3; // so that the cheapest colour is $1
export const MOST = 500;

export function readDaily(text) {
  const m = /^\$?\s*(\d{1,3})(?:\.0{1,2})?$/.exec(text.trim());
  const daily = m ? Number(m[1]) : 0;
  return daily >= LEAST && daily <= MOST ? daily : null;
}

// About how much a day a board comes to, kept inside what the sheet can do.
export function dailyOf(board) {
  const run = payRuns(board.startDate, board.payFrequency)[0];
  return Math.min(MOST, Math.max(LEAST, Math.round(board.perPay / run.length)));
}

function begin() {
  const $ = (id) => document.getElementById(id);
  const dollars = new Intl.NumberFormat('en-NZ', { style: 'currency', currency: 'NZD', maximumFractionDigits: 0 });
  const input = $('daily-amount');
  const show = () => {
    const daily = readDaily(input.value);
    $('daily-error').hidden = daily !== null;
    $('daily-error').textContent = daily === null ? `Use a whole number of dollars from ${LEAST} to ${MOST}.` : '';
    input.setAttribute('aria-invalid', String(daily === null));
    if (daily === null) return false;
    for (const cell of document.querySelectorAll('[data-colour]')) cell.textContent = dollars.format(daily + STEPS[cell.dataset.colour]);
    for (const cell of document.querySelectorAll('[data-days]')) cell.textContent = dollars.format(daily * Number(cell.dataset.days));
    return true;
  };
  const { boards, active } = load();
  const board = boards.find((b) => b.id === active);
  if (board) {
    input.value = String(dailyOf(board));
    $('from-board').hidden = false;
  }
  input.addEventListener('input', show);
  $('balloon-form').addEventListener('submit', (e) => {
    e.preventDefault();
    if (show()) window.print();
    else input.focus();
  });
  show();
}

if (globalThis.document) {
  initNav();
  begin();
}
