import { PAYS, nextPay } from './money.js';
import { initNav } from './nav.js';
import { makePath, readAmount, spot } from './path.js';
import { load } from './store.js';
import { el } from './view.js';

initNav();

const $ = (id) => document.getElementById(id);
const form = $('sheet-form');
const dollars = new Intl.NumberFormat('en-NZ', { style: 'currency', currency: 'NZD', currencyDisplay: 'narrowSymbol', maximumFractionDigits: 0 });
const format = (options) => {
  const f = new Intl.DateTimeFormat('en-NZ', { ...options, timeZone: 'UTC' });
  return (iso) => f.format(new Date(`${iso}T00:00:00Z`));
};
const shortDay = format({ day: 'numeric', month: 'short' });
const longDay = format({ day: 'numeric', month: 'long', year: 'numeric' });
const today = () => new Date().toLocaleDateString('en-CA');

const WIDTH = 1365;
const HEIGHT = 760;
const PAD = 12;

// The trail as line art, ready for coloured pencils.
function drawPath(path) {
  const [cols, rows] = path.grid;
  const w = (WIDTH - PAD * 2) / cols;
  const h = (HEIGHT - PAD * 2) / rows;
  const gap = Math.min(w, h) * 0.13;
  const size = Math.min(w, h);
  const middle = (i) => {
    const { row, col } = spot(i, cols);
    return { x: PAD + (col + 0.5) * w, y: PAD + (row + 0.5) * h };
  };
  const svg = el('svg:svg', { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, class: 'path-art', role: 'img', 'aria-label': `A trail of ${path.squares.length} squares from start to finish` });
  const count = path.squares.length + 2;
  const points = Array.from({ length: count }, (_, i) => middle(i));
  svg.append(el('svg:polyline', { points: points.map((p) => `${p.x},${p.y}`).join(' '), class: 'path-line', 'stroke-width': size * 0.24 }));

  const text = (x, y, share, words, cls = '') => el('svg:text', { x, y, 'font-size': size * share, class: cls }, words);
  const tile = (i, cls, span = 1) => {
    const { x, y } = points[i];
    // A double finish spreads in the direction the trail is going.
    const left = x - w / 2 + gap / 2 - (span > 1 && spot(i, cols).row % 2 ? w : 0);
    return el('svg:rect', { x: left, y: y - h / 2 + gap / 2, width: w * span - gap, height: h - gap, rx: size * 0.1, class: cls });
  };

  svg.append(tile(0, 'step-end'), text(points[0].x, points[0].y + size * 0.07, 0.2, 'Start', 'is-strong'));
  path.squares.forEach((s, k) => {
    const { x, y } = points[k + 1];
    const g = el('svg:g', {}, tile(k + 1, s.rest ? 'step-rest' : s.mark ? 'step-mark' : 'step-save'), text(x, y - size * 0.24, 0.13, shortDay(s.on)));
    if (s.rest) g.append(text(x, y + size * 0.06, 0.2, 'Rest', 'is-strong'), text(x, y + size * 0.27, 0.115, 'Save nothing'));
    else if (s.amount === null) g.append(text(x - size * 0.24, y + size * 0.07, 0.2, '$', 'is-strong'), el('svg:path', { d: `M${x - size * 0.15} ${y + size * 0.08}h${size * 0.42}`, class: 'write-on' }));
    else g.append(text(x, y + size * 0.05, s.amount > 9999 ? 0.19 : 0.23, dollars.format(s.amount), 'is-strong'), text(x, y + size * 0.21, 0.11, `${dollars.format(s.soFar)} so far`));
    if (s.mark) g.append(text(x, y + size * 0.36, 0.11, s.mark, 'is-strong'));
    svg.append(g);
  });

  const end = count - 1;
  const spare = cols * rows - count;
  const turn = spot(end, cols).row % 2 ? -1 : 1;
  const x = points[end].x + (spare ? (turn * w) / 2 : 0);
  const { y } = points[end];
  svg.append(tile(end, 'step-end', 1 + spare), text(x, y + size * (path.total === null ? 0.07 : -0.08), 0.2, 'Finish', 'is-strong'));
  if (path.total !== null) svg.append(text(x, y + size * 0.16, 0.17, dollars.format(path.total), 'is-strong'));
  return svg;
}

function render() {
  const typed = form.elements;
  const amount = readAmount(typed.amount.value);
  const wrong = Number.isNaN(amount);
  $('amount-error').hidden = !wrong;
  $('amount-error').textContent = wrong ? 'Type whole dollars from 1 to 100,000, or leave it blank.' : '';
  typed.amount.setAttribute('aria-invalid', String(wrong));
  $('print').disabled = wrong;
  if (wrong) return;
  const startDate = typed.startDate.value || today();
  const restMonths = [...form.querySelectorAll('[name="rest[]"]:checked')].map((x) => Number(x.value));
  const path = makePath({ amount, frequency: typed.frequency.value, startDate, restMonths });
  const title = typed.title.value.trim() || 'Payday path';
  const last = longDay(path.squares.at(-1).on);
  const rests = path.rests ? ` and ${path.rests} to rest` : '';
  $('summary').textContent = path.total === null
    ? `${path.saving} paydays to save${rests}, ending on ${last}. Write in your own amounts.`
    : `${path.saving} paydays to save${rests}. It comes to ${dollars.format(path.total)} by ${last}.`;
  const art = drawPath(path);
  $('preview').replaceChildren(art);
  $('sheet').replaceChildren(
    el('h1', {}, title),
    el('p', {}, 'On payday, move the money to your savings, then colour in the square. If you miss one, leave it white and colour it later. reju.nz/puzzles'),
    art.cloneNode(true),
  );
}

// Start from the board in this browser, if there is one. Nothing typed here is kept.
const state = load();
const board = state.boards.find((b) => b.id === state.active) ?? state.boards.at(-1);
form.elements.startDate.value = today();
if (board) {
  form.elements.amount.value = String(board.perPay);
  form.elements.frequency.value = board.payFrequency in PAYS ? board.payFrequency : 'fortnightly';
  form.elements.startDate.value = nextPay(board.startDate, board.payFrequency, today());
  form.elements.title.value = board.title;
  $('from-board').hidden = false;
}

form.addEventListener('input', render);
form.addEventListener('submit', (e) => {
  e.preventDefault();
  render();
  if ($('print').disabled) form.elements.amount.focus();
  else window.print();
});
render();
