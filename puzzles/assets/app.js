// The Edges First page: the plan form, the board, and everything around it.

import * as B from './board.js';
import { dailyCalendar, paydayCalendar } from './calendar.js';
import { BOARD, COUNT, flatSides, isEdge, piecePaths } from './jigsaw.js';
import { COSTS, PAY_WORD, addDays, addPays, dayAfter, makePlan, nextPay } from './money.js';
import * as Letters from './letters.js';
import { initNav } from './nav.js';
import * as Store from './store.js';
import * as Sync from './sync.js';
import { PICTURE_NAMES, drawBoard, drawPiece, drawSheet, drawYearSheet, el, smallUrl } from './view.js';
import { DAYS, WEEKS, layout, pictureOf, pictures, yearPlan } from './year.js';

initNav();

const $ = (id) => document.getElementById(id);
const dollars = new Intl.NumberFormat('en-NZ', { style: 'currency', currency: 'NZD', maximumFractionDigits: 0 });
const money = (v) => dollars.format(Math.round(v) || 0);
const longDay = new Intl.DateTimeFormat('en-NZ', { weekday: 'short', day: 'numeric', month: 'long', timeZone: 'UTC' });
const monthYear = new Intl.DateTimeFormat('en-NZ', { month: 'long', year: 'numeric', timeZone: 'UTC' });
const showDay = (iso) => longDay.format(new Date(`${iso}T00:00:00Z`));
const showMonth = (iso) => monthYear.format(new Date(`${iso}T00:00:00Z`));
const shortDay = new Intl.DateTimeFormat('en-NZ', { weekday: 'short', day: 'numeric', timeZone: 'UTC' });
const monthName = new Intl.DateTimeFormat('en-NZ', { month: 'long', timeZone: 'UTC' });
const dayMonth = new Intl.DateTimeFormat('en-NZ', { day: 'numeric', month: 'long', timeZone: 'UTC' });
const at = (iso) => new Date(`${iso}T00:00:00Z`);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

function today() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

let state = Store.load();
const current = () => state.boards.find((b) => b.id === state.active) ?? null;

function say(text) {
  $('status').textContent = '';
  requestAnimationFrame(() => { $('status').textContent = text; });
}

let lettersKept = true;
function keep() {
  $('storage-warning').hidden = Store.save(state) && lettersKept;
}

function change(board) {
  state = {
    ...state,
    boards: state.boards.map((b) => (b.id === board.id ? board : b)),
    dirty: [...new Set([...state.dirty, board.id])],
  };
  keep();
  queueSync();
}

/* ---------- The plan ---------- */

const form = $('plan-form');

// Accepts 75000, 75,000, $75,000 and 75k. Null for anything else.
function readMoney(text) {
  const m = /^\$?\s*(\d[\d,\s]*(?:\.\d{1,2})?|\.\d{1,2})\s*(k)?$/i.exec(text.trim());
  if (!m) return null;
  const value = Number(m[1].replace(/[,\s]/g, '')) * (m[2] ? 1000 : 1);
  return Number.isFinite(value) && value <= 10_000_000 ? value : null;
}

const value = (name) => form.elements[name].value;
const amount = (name) => readMoney(value(name)) ?? 0;

const isYear = () => value('mode') !== 'payday';
const wantsWords = () => value('mode') === 'words';

function readPlan() {
  const plan = makePlan({
    income: amount('income'),
    incomePeriod: value('incomePeriod'),
    beforeTax: value('basis') === 'before',
    kiwisaver: Number(value('kiwisaver')),
    studentLoan: form.elements.studentLoan.checked,
    otherIncome: amount('otherIncome'),
    payFrequency: value('payFrequency'),
    date: today(),
    costs: Object.fromEntries(COSTS.map((key) => [key, amount(key)])),
    emergencyNow: amount('emergencyNow'),
    emergencyTarget: amount('emergencyTarget'),
    surpriseOften: value('surpriseOften'),
    surpriseSize: amount('surpriseSize'),
    goalCost: amount('goalCost'),
    pace: value('pace'),
  });
  return isYear() ? yearPlan(plan, { startDate: startDate(), payFrequency: value('payFrequency') }) : plan;
}

function row(label, figure, cls) {
  return el('div', { class: `split-row ${cls}` }, el('dt', {}, label), el('dd', {}, figure));
}

const TITLE = document.title;
function nameIt(words) {
  document.title = words ? 'Year of Words: a savings crossword · Reju Sam John' : TITLE;
  $('plan-title').textContent = words ? 'Year of Words' : 'Edges First';
}

function showResult() {
  const before = value('basis') === 'before';
  $('before-tax').hidden = !before;
  $('after-tax-note').hidden = before;
  $('surprise-size').hidden = value('surpriseOften') === 'never';
  $('picture-choice').hidden = isYear();
  $('s-safe').textContent = isYear() ? 'Emergency cash' : 'The edge: emergency cash';
  $('s-goal').textContent = isYear() ? 'What you want' : 'The middle: what you want';
  nameIt(wantsWords());
  $('cut').textContent = isYear() ? 'Start my year' : 'Cut my puzzle';

  const costs = COSTS.reduce((sum, key) => sum + amount(key), 0);
  $('cost-total').textContent = money(costs);
  $('three-months').hidden = costs === 0;
  $('three-months').textContent = `3 months of costs, ${money(costs * 3)}`;

  const box = $('result');
  if (!amount('income')) {
    box.replaceChildren(el('p', { class: 'quiet' }, 'Fill in your pay to see what fits. Nothing you type here leaves this browser.'));
    return null;
  }
  const plan = readPlan();
  const word = PAY_WORD[value('payFrequency')];
  const out = [el('h3', {}, `Each ${word}`)];

  const puzzle = plan.status === 'ready' ? plan.perPay : 0;
  const parts = [
    ['Costs', plan.each.costs, 'is-costs'],
    ['Set aside for surprise bills', plan.each.surprises, 'is-surprise'],
    ['Into the puzzle', puzzle, 'is-puzzle'],
    ['Left over', Math.max(0, plan.each.room - puzzle), 'is-left'],
  ];
  const bar = el('div', { class: 'split-bar', 'aria-hidden': 'true' });
  for (const [, v, cls] of parts) {
    if (v <= 0) continue;
    const part = el('span', { class: cls });
    part.style.flexGrow = String(v);
    bar.append(part);
  }
  out.push(bar, el('dl', { class: 'split' },
    row('Take-home pay', money(plan.each.net), 'is-net'),
    ...parts.filter(([, v]) => v > 0).map(([label, v, cls]) => row(label, money(v), cls))));

  if (plan.status === 'short') {
    out.push(
      el('p', { class: 'verdict' }, plan.room === 0
        ? 'Costs and surprise bills use all of this pay, so there is no room for a puzzle right now.'
        : `Costs and surprise bills come to ${money(-plan.each.room)} more than this pay. There is no board for that, and a savings game is not the fix.`),
      el('p', {}, 'MoneyTalks is a free New Zealand helpline that connects people with financial mentors. Call ', el('a', { href: 'tel:0800345123' }, '0800 345 123'), ' or see ', el('a', { href: 'https://www.moneytalks.co.nz/' }, 'moneytalks.co.nz'), '.'),
    );
  } else if (plan.status === 'tight') {
    out.push(el('p', { class: 'verdict' }, 'There is almost nothing spare at this pace, so a board would only squeeze you. Try another pace, or look again at the costs.'));
  } else if (isYear()) {
    out.push(...yearResult(plan));
  } else {
    const title = value('goalName').trim() || 'your goal';
    const last = addPays(startDate(), value('payFrequency'), plan.payCount - 1);
    const text = [`A board of ${money(plan.total)}, finished around ${showMonth(last)}.`];
    if (plan.edge && plan.middle) text.push(`Edge: ${money(plan.edge)} of emergency cash. Middle: ${money(plan.middle)} for ${title}.`);
    else if (plan.edge) text.push('All of it is emergency cash.');
    else text.push(`All of it is for ${title}.`);
    const rest = plan.goalCost ? plan.gap + plan.goalCost - plan.total : plan.gap - plan.edge;
    if (rest > 0) text.push(`A board covers a year at most, so ${money(rest)} is left for the next one.`);
    out.push(el('p', { class: 'verdict' }, text[0]), el('p', {}, text.slice(1).join(' ')));
  }
  if (plan.posterShare > 0.5) {
    out.push(el('p', { class: 'quiet' }, `The printed 365-day challenge asks for $66,795 in a year. That is ${Math.round(plan.posterShare * 100)}% of this take-home pay.`));
  }
  if (plan.pay.gross != null) {
    out.push(el('details', { class: 'working' }, el('summary', {}, 'How take-home pay is worked out'),
      el('dl', { class: 'split' },
        row('Pay before tax, a year', money(plan.pay.gross), ''),
        row('Income tax', `−${money(plan.pay.tax)}`, ''),
        row('ACC earners’ levy', `−${money(plan.pay.levy)}`, ''),
        ...(plan.pay.kiwisaver ? [row('KiwiSaver', `−${money(plan.pay.kiwisaver)}`, '')] : []),
        ...(plan.pay.studentLoan ? [row('Student loan', `−${money(plan.pay.studentLoan)}`, '')] : []),
        row('In your bank, a year', money(plan.pay.net), 'is-net')),
      el('p', { class: 'quiet' }, `Inland Revenue rates for ${plan.pay.year}, one job on tax code M. Tax credits are not counted.`)));
  }
  const open = box.querySelector('.working')?.open;
  box.replaceChildren(...out);
  if (open) box.querySelector('.working').open = true;
  return plan;
}

function yearResult(plan) {
  const from = startDate();
  const title = value('goalName').trim() || 'your goal';
  const wanted = plan.goalCost ? plan.gap + plan.goalCost : 0;
  const text = [`Each pay covers the days until the next one. The first ${wantsWords() ? 'word' : 'piece'} is on ${showDay(from)} and the last on ${showDay(addDays(from, DAYS - 1))} ${addDays(from, DAYS - 1).slice(0, 4)}.`];
  if (plan.gap > 0 && plan.gap < plan.total) text.push(`The first ${money(plan.gap)} is your emergency cash. The rest is for ${title}.`);
  else if (plan.gap > 0) text.push('All of it is emergency cash.');
  else text.push(`All of it is for ${title}.`);
  const rest = (wanted || plan.gap) - plan.total;
  if (rest > 0) text.push(`That leaves ${money(rest)} for another year.`);
  return [el('p', { class: 'verdict' }, `${money(plan.total)} in a year, about ${money(plan.total / DAYS)} a day.`), el('p', {}, text.join(' '))];
}

const startDate = () => (/^\d{4}-\d{2}-\d{2}$/.test(value('startDate')) ? value('startDate') : today());

const MONEY_FIELDS = ['income', 'otherIncome', ...COSTS, 'emergencyNow', 'emergencyTarget', 'surpriseSize', 'goalCost'];

function fieldError(name, message) {
  const input = form.elements[name];
  const note = $(`${name}-error`);
  input.toggleAttribute('aria-invalid', Boolean(message));
  if (message) input.setAttribute('aria-invalid', 'true');
  note.textContent = message;
  note.hidden = !message;
}

function checkField(name) {
  const text = value(name).trim();
  const bad = text !== '' && readMoney(text) === null;
  fieldError(name, bad ? 'Use a plain amount, such as 450 or 1,200.' : '');
  return !bad;
}

function rememberForm() {
  const saved = {};
  for (const field of form.elements) {
    if (!field.name || (field.type === 'radio' && !field.checked)) continue;
    saved[field.name] = field.type === 'checkbox' ? String(field.checked) : field.value;
  }
  state = { ...state, form: saved };
  keep();
}

function fillForm() {
  form.reset();
  for (const [name, saved] of Object.entries(state.form)) {
    const field = form.elements[name];
    if (!field) continue;
    if (field.type === 'checkbox') field.checked = saved === 'true';
    else if (field instanceof RadioNodeList) { if ([...field].some((r) => r.value === saved)) field.value = saved; }
    else if (field.tagName !== 'SELECT' || [...field.options].some((o) => o.value === saved)) field.value = saved;
  }
  if (!value('startDate') || value('startDate') < today()) form.elements.startDate.value = today();
  for (const name of MONEY_FIELDS) fieldError(name, '');
}

form.addEventListener('input', () => {
  rememberForm();
  showResult();
});
form.addEventListener('focusout', (e) => {
  if (MONEY_FIELDS.includes(e.target.name)) checkField(e.target.name);
});
for (const button of form.querySelectorAll('[data-target]')) {
  button.addEventListener('click', () => {
    const costs = COSTS.reduce((sum, key) => sum + amount(key), 0);
    form.elements.emergencyTarget.value = String(button.dataset.target === 'months' ? Math.round(costs * 3) : 1000);
    checkField('emergencyTarget');
    rememberForm();
    showResult();
  });
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  const bad = MONEY_FIELDS.filter((name) => !checkField(name));
  if (!bad.includes('income') && !amount('income')) {
    fieldError('income', 'Fill in your pay first.');
    bad.unshift('income');
  }
  if (bad.length) {
    form.elements[bad[0]].focus();
    return;
  }
  const plan = showResult();
  if (plan.status !== 'ready') {
    $('result').focus();
    return;
  }
  if (state.boards.length >= 12) {
    say('You have 12 boards. Delete an old one first.');
    $('plan-error').textContent = 'You have 12 boards. Delete an old one first.';
    return;
  }
  const board = B.createBoard({
    kind: isYear() ? 'year' : 'payday',
    id: crypto.randomUUID(),
    seed: crypto.getRandomValues(new Uint32Array(1))[0],
    title: B.cleanTitle(value('goalName')) || 'Savings',
    picture: wantsWords() ? 'words' : value('picture'),
    payFrequency: value('payFrequency'),
    perPay: plan.perPay,
    edge: plan.edge,
    middle: plan.middle,
    goalCost: plan.goalCost,
    startDate: startDate(),
    now: Date.now(),
  });
  state = { ...state, boards: [...state.boards, board], active: board.id };
  keep();
  queueSync();
  planning = false;
  view = null;
  render();
  $('board-title').focus();
});

/* ---------- The board ---------- */

let planning = false;
let held = null; // the loose piece in hand
let view = null; // which picture of a year is shown; null picks the one that needs you
let scene = null; // what is on screen: a shape, a picture, and which piece goes in which place
let turn = 0; // which set of loose pieces is on the table
let art = null;
let artFor = null;
let paths = [];
let slots = [];
let shapeFor = null;

function setScene(board) {
  if (board.kind !== 'year') {
    scene = { key: board.id, shape: BOARD, seed: board.seed, name: board.picture, pieceAt: (place) => place, placeOf: (piece) => piece };
    return;
  }
  const list = pictures(board.startDate);
  view ??= pictureOf(list, B.waiting(board, today())[0] ?? Math.max(0, B.daysCome(board, today()) - 1)).k;
  const picture = list[view];
  const days = layout(board.seed, picture);
  scene = { key: `${board.id}:${view}`, shape: WEEKS, seed: board.seed + view, name: picture.name, list, picture, pieceAt: (place) => days[place], placeOf: (day) => days.indexOf(day) };
}

const unit = (board) => (B.isWords(board) ? 'word' : 'piece');
const isIn = (board, place) => scene.pieceAt(place) === null || board.pieces[scene.pieceAt(place)].placed;
const rowOf = (place) => Math.floor(place / scene.shape.cols);
const colOf = (place) => place % scene.shape.cols;
const inPicture = (day, p) => day >= p.first && day < p.first + p.count;
const waitingHere = (board) => B.waiting(board, today()).filter((day) => inPicture(day, scene.picture));
const dateOf = (board, day) => addDays(board.startDate, day);
const dayLabel = (board, day) => (dateOf(board, day) === today() ? 'Today' : shortDay.format(at(dateOf(board, day))));

// The pieces to choose from, six at a time.
function onTable(board) {
  if (B.isWords(board)) return waitingHere(board);
  if (board.kind !== 'year') return B.tray(board, turn);
  const list = waitingHere(board);
  const page = turn % Math.max(1, Math.ceil(list.length / 6));
  return list.slice(page * 6, page * 6 + 6);
}

function buildSlots() {
  if (shapeFor === scene.shape) return;
  shapeFor = scene.shape;
  const { cols: COLS, rows: ROWS } = scene.shape;
  slots = [];
  const grid = $('slots');
  grid.replaceChildren();
  grid.setAttribute('aria-label', `The board, ${ROWS} rows of ${COLS}`);
  $('board').style.setProperty('--cols', COLS);
  $('board').style.setProperty('--rows', ROWS);
  for (let r = 0; r < ROWS; r++) {
    const line = el('div', { role: 'row' });
    for (let c = 0; c < COLS; c++) {
      const slot = r * COLS + c;
      const button = el('button', { type: 'button', class: 'slot', tabindex: slot === 0 ? '0' : '-1', 'data-slot': String(slot) });
      button.addEventListener('click', () => tryHere(slot));
      slots.push(button);
      line.append(el('div', { role: 'gridcell' }, button));
    }
    grid.append(line);
  }
}

$('slots').addEventListener('keydown', (e) => {
    const from = slots.indexOf(document.activeElement);
    if (from < 0) return;
    const step = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[e.key];
    if (e.key === 'Escape' && held !== null) return hold(null, { focus: true });
    if (!step) return;
    e.preventDefault();
    const { cols, rows } = scene.shape;
    const r = Math.min(rows - 1, Math.max(0, rowOf(from) + step[0]));
    const c = Math.min(cols - 1, Math.max(0, colOf(from) + step[1]));
    focusSlot(r * cols + c);
});

function focusSlot(slot) {
  for (const s of slots) s.tabIndex = -1;
  slots[slot].tabIndex = 0;
  slots[slot].focus();
}

const where = (slot) => `row ${rowOf(slot) + 1}, column ${colOf(slot) + 1}`;

function note(text, { toJar = false } = {}) {
  if (current() && B.isWords(current())) {
    $('words-note').textContent = text;
    return;
  }
  $('hint').textContent = text;
  $('to-jar').hidden = !toJar;
}

// What the jar is short of for a piece, or 0 when it can pay.
const shortOf = (board, slot) => Math.max(0, board.prices[slot] - B.jar(board));

function tooDear(slot) {
  const board = current();
  note(`This piece costs ${money(board.prices[slot])} and the jar has ${money(B.jar(board))}. Put in ${money(shortOf(board, slot))} more${onTable(board).some((s) => shortOf(board, s) === 0) ? ', or pick a cheaper piece' : ''}.`, { toJar: true });
}

function hold(slot, { focus = false } = {}) {
  const was = held;
  held = slot;
  renderTray();
  renderSlots();
  if (slot !== null) {
    note('Now find where it goes on the board.');
    $('board').scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  }
  else if (focus && was !== null) $('tray').querySelector(`[data-piece="${was}"]`)?.focus();
}

function tryHere(slot) {
  const board = current();
  if (!board) return;
  if (held === null) {
    note(isIn(board, slot) ? 'That piece is in. Pick a loose piece to add another.' : 'Pick a loose piece first.');
    return;
  }
  if (scene.pieceAt(slot) === held) return putIn(held);
  if (isIn(board, slot)) {
    note('There is a piece there already.');
    return;
  }
  const flat = flatSides(scene.placeOf(held), scene.shape);
  note(flat.length && flat.join() !== flatSides(slot, scene.shape).join()
    ? `Not there. This piece is flat on the ${flat.join(' and ')}.`
    : 'Not there. Look at the colours around the gap.');
  slots[slot].classList.remove('is-wrong');
  void slots[slot].offsetWidth;
  slots[slot].classList.add('is-wrong');
}

function putIn(slot) {
  const before = current();
  if (shortOf(before, slot) > 0) {
    held = null;
    renderTray();
    renderSlots();
    tooDear(slot);
    return;
  }
  const after = B.place(before, slot, Date.now(), today());
  if (after === before) return;
  const hadFocus = document.activeElement;
  held = null;
  change(after);
  render({ animate: true });
  const left = B.jar(after);
  let message;
  if (B.isDone(after)) message = `That was the last piece. ${money(B.total(after))} saved for ${after.title}.`;
  else if (after.edgeFirst && !B.edgesDone(before) && B.edgesDone(after)) message = 'The edge is done: your emergency cash is in place. The middle is open.';
  else if (after.kind === 'year' && pictureDone(after, scene.picture)) message = `${titleOf(scene.picture)} is finished.`;
  else if (left === 0) message = 'Exact fit: the jar is empty.';
  else message = `In. ${money(left)} left in the jar.`;
  note(message);
  if (hadFocus && !hadFocus.isConnected) ($('tray').querySelector('button:not([aria-disabled])') ?? $('pay-amount')).focus();
}

function renderSlots() {
  const board = current();
  $('board').classList.toggle('is-holding', held !== null);
  slots.forEach((button, slot) => {
    const filled = isIn(board, slot);
    button.setAttribute('aria-label', `${where(slot)}, ${filled ? 'piece in' : 'empty'}`);
    button.classList.toggle('is-open', !filled);
  });
}

function renderTray() {
  const board = current();
  const inJar = B.jar(board);
  if (held !== null && shortOf(board, held) > 0) held = null;
  const pieces = onTable(board);
  if (held !== null && !pieces.includes(held)) held = null;
  const list = $('tray');
  list.replaceChildren(...pieces.map((slot) => {
    const short = shortOf(board, slot);
    const button = el('button', {
      type: 'button', class: 'loose', 'data-piece': String(slot), 'aria-pressed': String(held === slot), 'aria-disabled': short > 0 ? 'true' : null,
      'aria-label': `${board.kind === 'year' ? `${dayLabel(board, slot)},` : isEdge(slot) ? 'Edge piece,' : 'Middle piece,'} ${money(board.prices[slot])}${short > 0 ? `, needs ${money(short)} more` : ''}`,
    }, ...(board.kind === 'year' ? [el('span', { class: 'day' }, dayLabel(board, slot))] : []),
    drawPiece({ path: paths[scene.placeOf(slot)], slot: scene.placeOf(slot), name: scene.name, shape: scene.shape }), el('span', { class: 'price' }, money(board.prices[slot])));
    button.addEventListener('click', () => {
      if (short > 0) {
        if (held !== null) hold(null);
        tooDear(slot);
        return;
      }
      hold(held === slot ? null : slot);
      list.querySelector(`[data-piece="${slot}"]`)?.focus();
    });
    button.addEventListener('pointerdown', (e) => {
      if (short === 0) startDrag(e, slot, button);
      else if (e.pointerType === 'mouse') tooDear(slot);
    });
    return el('li', {}, button);
  }));
  $('place-it').hidden = held === null;
  $('more-pieces').hidden = (board.kind === 'year' ? waitingHere(board) : B.loose(board)).length <= 6;
  $('next-picture').hidden = true;
  if (board.kind === 'year') {
    yearTable(board, pieces);
    return;
  }
  $('table-title').textContent = 'Loose pieces';
  const affordable = pieces.some((slot) => board.prices[slot] <= inJar);
  $('tray-help').textContent = B.isDone(board) ? '' : affordable
    ? 'Pick a piece the jar can pay for, then find its place.'
    : inJar > 0 ? 'The jar cannot pay for a piece yet. It keeps until next payday.' : 'The jar is empty. Put some of your pay in to buy a piece.';
}

const titleOf = (picture) => monthName.format(at(picture.from));
const pictureDone = (board, p) => board.pieces.slice(p.first, p.first + p.count).every((x) => x.placed);

function yearTable(board, pieces) {
  const all = B.waiting(board, today());
  const elsewhere = all.filter((day) => !inPicture(day, scene.picture));
  const only = pieces.length === 1 && dateOf(board, pieces[0]) === today();
  $('table-title').textContent = only ? 'Today’s piece' : 'Pieces to put in';
  let help;
  if (B.daysCome(board, today()) === 0) help = `The first piece comes on ${showDay(board.startDate)}.`;
  else if (pieces.length) {
    help = pieces.some((day) => shortOf(board, day) === 0) ? (only ? 'Find its place in the picture.' : 'You can put these in now, in any order.')
      : B.jar(board) > 0 ? 'The jar cannot pay for a piece yet.' : 'The jar is empty. Put some of your pay in first.';
  } else if (elsewhere.length) {
    const next = pictureOf(scene.list, elsewhere[0]);
    help = `Nothing is waiting in this picture. ${titleOf(next)} has ${plural(elsewhere.filter((day) => inPicture(day, next)).length, 'piece')} to put in.`;
    $('next-picture').hidden = false;
    $('next-picture').textContent = `Go to ${titleOf(next)}`;
    $('next-picture').dataset.to = String(next.k);
  } else help = B.daysCome(board, today()) === DAYS ? '' : 'You are up to date. The next piece comes tomorrow.';
  $('tray-help').textContent = help;
}

function showPicture(k) {
  view = k;
  turn = 0;
  held = null;
  render();
  if (!B.isWords(current())) note('');
  $('picture-title').focus({ preventScroll: true });
  $(B.isWords(current()) ? 'crossword' : 'board').scrollIntoView({ block: 'nearest' });
}

// Twelve pictures: finished ones in colour, started ones in grey, later ones still a surprise.
function renderWall(board) {
  const year = board.kind === 'year';
  $('wall').hidden = !year;
  $('picture-title').hidden = !year;
  if (!year) return;
  const p = scene.picture;
  const words = B.isWords(board);
  $('picture-title').textContent = words ? `${titleOf(p)}${wordsPage ? `: ${wordsPage.titleOfMonth(p)}` : ''}` : `${titleOf(p)}: ${PICTURE_NAMES[p.name]}`;
  $('wall-title').textContent = words ? 'Your twelve crosswords' : 'Your twelve pictures';
  $('wall-list').replaceChildren(...scene.list.map((q) => {
    const open = q.first < B.daysCome(board, today()) || q.k === 0;
    const count = board.pieces.slice(q.first, q.first + q.count).filter((x) => x.placed).length;
    const done = count === q.count;
    const late = B.waiting(board, today()).filter((day) => inPicture(day, q)).length;
    const text = done ? (words && wordsPage?.allSolved(board, q) ? 'Finished, all solved' : 'Finished') : open ? `${count} of ${q.count}${late ? `, ${late} waiting` : ''}` : `From ${dayMonth.format(at(q.from))}`;
    const button = el('button', { type: 'button', class: `tile${done ? ' is-done' : ''}`, disabled: !open, 'aria-current': q.k === p.k ? 'true' : null },
      el('span', { class: 'tile-art' }, ...(open ? [el('img', { src: smallUrl(q.name), width: 360, height: 252, alt: '', loading: 'lazy' })] : [])),
      el('span', { class: 'tile-name' }, titleOf(q)), el('span', { class: 'quiet' }, text));
    button.addEventListener('click', () => showPicture(q.k));
    return el('li', {}, button);
  }));
}

// A piece can be dragged with a mouse or a finger, as well as picked and then placed.
function startDrag(e, slot, button) {
  if (e.button !== 0 || !e.isPrimary) return;
  const lift = e.pointerType === 'mouse' ? 0 : 56; // holds the piece above the finger, where it can be seen
  const from = [e.clientX, e.clientY];
  let ghost = null;
  const size = slots[0].getBoundingClientRect().width * 1.52;
  const moveTo = (x, y) => { ghost.style.transform = `translate(${x - size / 2}px, ${y - lift - size / 2}px)`; };
  const home = scene.placeOf(slot);
  const under = (x, y) => {
    // Near enough to the right gap counts, because gaps are small on a phone.
    const box = slots[home].getBoundingClientRect();
    if (Math.hypot(x - box.left - box.width / 2, y - lift - box.top - box.height / 2) < box.width * 0.75) return home;
    const target = document.elementsFromPoint(x, y - lift).find((n) => n.dataset?.slot);
    return target ? Number(target.dataset.slot) : null;
  };
  const mark = (x, y) => {
    const target = x === undefined ? null : document.elementsFromPoint(x, y - lift).find((n) => n.dataset?.slot);
    for (const s of slots) s.classList.toggle('is-over', s === target);
  };
  const onMove = (m) => {
    if (!ghost) {
      if (Math.hypot(m.clientX - from[0], m.clientY - from[1]) < 6) return;
      ghost = button.querySelector('svg').cloneNode(true);
      ghost.classList.add('drag-ghost');
      ghost.style.width = `${size}px`;
      document.body.append(ghost);
      document.documentElement.classList.add('is-dragging');
      held = slot;
      $('board').classList.add('is-holding');
    }
    moveTo(m.clientX, m.clientY);
    mark(m.clientX, m.clientY);
  };
  const stop = () => {
    removeEventListener('pointermove', onMove);
    removeEventListener('pointerup', onUp);
    removeEventListener('pointercancel', onCancel);
    ghost?.remove();
    mark();
    document.documentElement.classList.remove('is-dragging');
  };
  const onCancel = () => {
    stop();
    if (ghost) hold(null);
  };
  const onUp = (u) => {
    const moved = ghost !== null;
    stop();
    if (!moved) return;
    const target = under(u.clientX, u.clientY);
    if (target === null) hold(slot);
    else tryHere(target);
    if (held === slot) renderTray();
  };
  addEventListener('pointermove', onMove);
  addEventListener('pointerup', onUp);
  addEventListener('pointercancel', onCancel);
}

// Today's payday counts as done once something has gone in the jar today.
function nextPayday(board) {
  const day = today();
  const paid = B.history(board).some((e) => e.kind === 'in' && e.on === day);
  return nextPay(board.startDate, board.payFrequency, paid ? dayAfter(day) : day);
}

function yearStage(board) {
  const come = B.daysCome(board, today());
  const late = B.waiting(board, today()).filter((day) => dateOf(board, day) < today()).length;
  return `${come ? `Day ${come} of ${DAYS}` : `Starts ${showDay(board.startDate)}`}, ${B.isWords(board) ? `${plural(B.placedCount(board), 'day')} paid for` : `${plural(B.placedCount(board), 'piece')} in`}${late ? `, ${late} to catch up` : ''}`;
}

function renderNumbers(board) {
  const total = B.total(board);
  const saved = B.saved(board);
  const inJar = B.jar(board);
  const done = B.isDone(board);
  $('board-title').textContent = board.title;
  $('board-stage').textContent = done ? 'Finished' : board.kind === 'year' ? yearStage(board)
    : !board.edgeFirst ? `${B.placedCount(board)} of ${COUNT} pieces in`
      : B.edgesDone(board) ? `Edge done. Middle: ${board.pieces.filter((p, s) => p.placed && !isEdge(s)).length} of 40 pieces in`
        : `Edge first: ${board.pieces.filter((p, s) => p.placed && isEdge(s)).length} of 30 pieces in`;
  $('saved').textContent = money(saved);
  $('total').textContent = money(total);
  $('jar').textContent = money(inJar);
  const bar = $('progress');
  bar.max = total;
  bar.value = Math.max(0, Math.min(total, saved));

  const left = total - saved;
  const next = nextPayday(board);
  const pays = Math.max(0, Math.ceil(left / board.perPay));
  $('pace').textContent = done ? '' : left <= 0
    ? `The jar holds enough for every ${unit(board)} that is left.`
    : board.kind === 'year' ? `Next payday: ${showDay(next)}. ${money(board.perPay)} covers each day until the payday after.`
    : `Next payday: ${showDay(next)}. At ${money(board.perPay)} a ${PAY_WORD[board.payFrequency] === 'four weeks' ? 'pay' : PAY_WORD[board.payFrequency]}, the last piece goes in around ${showMonth(addPays(next, board.payFrequency, pays - 1))}.`;
  $('pay-form').hidden = done;
  $('calendar').hidden = done || left <= 0;
  $('open-bill').hidden = saved <= 0;
  $('finished').hidden = !done;
  $('table').hidden = done || B.isWords(board);
  $('print').textContent = B.isWords(board) ? 'Print this month' : 'Print it to colour in';
  $('daily').hidden = board.kind !== 'year' || done || B.daysCome(board, today()) >= DAYS;
  if (done) $('finished-text').textContent = board.kind === 'year' ? `${money(saved)} saved, and all twelve ${B.isWords(board) ? 'crosswords are open' : 'pictures are finished'}.` : `${money(saved)} saved. The picture is “${PICTURE_NAMES[board.picture]}”.`;

  const list = B.history(board);
  $('history').hidden = list.length === 0;
  $('history-list').replaceChildren(...list.map((entry) => {
    const undo = el('button', { type: 'button', class: 'text-button', 'aria-label': `Remove ${entry.kind === 'in' ? 'payment' : 'bill'} of ${money(entry.amount)}, ${showDay(entry.on)}` }, 'Remove');
    undo.addEventListener('click', () => removeEntry(entry));
    return el('li', {}, el('span', {}, showDay(entry.on)), el('span', {}, entry.kind === 'in' ? 'In the jar' : 'Bill'),
      el('span', { class: 'figure' }, `${entry.kind === 'in' ? '+' : '−'}${money(entry.amount)}`), undo);
  }));
}

function renderShelf() {
  const others = state.boards.filter((b) => planning || b.id !== state.active);
  $('shelf').hidden = others.length === 0;
  $('shelf-list').replaceChildren(...others.map((b) => {
    const open = el('button', { type: 'button', class: 'shelf-open' }, el('span', { class: 'shelf-title' }, b.title),
      el('span', { class: 'quiet' }, B.isDone(b) ? `Finished, ${money(B.total(b))}` : `${money(B.saved(b))} of ${money(B.total(b))}`));
    open.addEventListener('click', () => {
      state = { ...state, active: b.id };
      planning = false;
      turn = 0;
      held = null;
      view = null;
      keep();
      render();
      $('board-title').focus();
    });
    return el('li', {}, open);
  }));
}

function render({ animate = false } = {}) {
  const board = current();
  const playing = Boolean(board) && !planning;
  $('plan').hidden = playing;
  $('play').hidden = !playing;
  $('back-to-board').hidden = !board;
  renderShelf();
  renderAccount();
  if (!playing) {
    showResult();
    return;
  }
  setScene(board);
  nameIt(B.isWords(board));
  $('play').classList.toggle('is-words', B.isWords(board));
  $('play').classList.toggle('is-jigsaw', !B.isWords(board));
  if (B.isWords(board)) {
    renderWords(board);
    return;
  }
  buildSlots();
  if (artFor !== scene.key) {
    const sameBoard = artFor?.startsWith(board.id);
    paths = piecePaths(scene.seed, scene.shape);
    art = drawBoard({ seed: scene.seed, name: scene.name, shape: scene.shape });
    artFor = scene.key;
    $('board').querySelector('.board-art')?.remove();
    $('board').prepend(art.svg);
    if (!sameBoard) $('pay-amount').value = String(board.perPay);
    if (!sameBoard) note(B.saved(board) === 0 ? 'Start with the jar: put in what you have set aside from this pay. Then you can buy a piece.' : '', { toJar: B.saved(board) === 0 });
    animate = false;
  }
  art.update((slot) => isIn(board, slot), { animate });
  renderTray();
  renderWall(board);
  renderSlots();
  renderNumbers(board);
}

/* ---------- A year of crosswords ---------- */

let wordsPage = null; // the crossword code, loaded when a crossword board is first shown
let wordsAsked = false;

function loadWords() {
  if (wordsAsked) return;
  wordsAsked = true;
  import('./words-view.js').then((m) => {
    wordsPage = {
      titleOfMonth: m.titleOfMonth,
      allSolved: m.allSolved,
      drawPaper: m.drawPaper,
      ...m.createWords({
        money,
        dayLabel: (day) => (dateOf(current(), day) === today() ? 'today' : shortDay.format(at(dateOf(current(), day)))),
        longLabel: (day) => showDay(dateOf(current(), day)),
        openDay,
        allDone: () => renderWall(current()),
        kept(ok) {
          lettersKept = ok;
          if (!ok) $('storage-warning').hidden = false;
        },
      }),
    };
    if (current() && !planning) render();
  }, () => {
    wordsAsked = false;
    $('words-note').textContent = 'The crossword did not load. Check your connection, then reload the page.';
  });
}

function openDay(day) {
  const before = current();
  const after = B.place(before, day, Date.now(), today());
  if (after === before) return false;
  change(after);
  $('words-note').textContent = '';
  render();
  return true;
}

function renderWords(board) {
  if (artFor !== scene.key) {
    if (!artFor?.startsWith(board.id)) {
      $('pay-amount').value = String(board.perPay);
      $('words-note').textContent = '';
    }
    artFor = scene.key;
  }
  $('words-body').hidden = !wordsPage;
  renderWall(board);
  renderNumbers(board);
  if (!wordsPage) {
    loadWords();
    return;
  }
  const come = B.daysCome(board, today());
  const elsewhere = B.waiting(board, today()).filter((day) => !inPicture(day, scene.picture));
  let quiet = 'You are up to date. The next word comes tomorrow.';
  if (come === 0) quiet = `The first word comes on ${showDay(board.startDate)}.${['', ' Until then there is one free word to solve.'][31 - scene.picture.count] ?? ' Until then there are free words to solve.'}`;
  else if (elsewhere.length) {
    const next = pictureOf(scene.list, elsewhere[0]);
    quiet = `Nothing is waiting in this month. ${titleOf(next)} has ${plural(elsewhere.filter((day) => inPicture(day, next)).length, 'word')} to open.`;
    $('other-month').textContent = `Go to ${titleOf(next)}`;
    $('other-month').dataset.to = String(next.k);
  } else if (come === DAYS) quiet = 'Every day of the year is paid for.';
  const waiting = waitingHere(board);
  $('other-month').hidden = waiting.length > 0 || elsewhere.length === 0;
  wordsPage.show(board, scene.picture, { waiting, jar: B.jar(board), monthName: titleOf(scene.picture), quiet });
}

$('other-month').addEventListener('click', () => showPicture(Number($('other-month').dataset.to)));
$('word-jar').addEventListener('click', toJar);

$('more-pieces').addEventListener('click', () => {
  turn += 1;
  held = null;
  renderTray();
  renderSlots();
  note('New pieces on the table.');
});
function toJar() {
  $('pay-amount').focus();
  $('pay-amount').select();
}
$('to-jar').addEventListener('click', toJar);
$('next-picture').addEventListener('click', () => showPicture(Number($('next-picture').dataset.to)));
$('place-it').addEventListener('click', () => { if (held !== null) putIn(held); });

/* ---------- Money in and out ---------- */

function readWhole(input, error) {
  const v = readMoney(input.value);
  const ok = v !== null && Math.round(v) >= 1 && v <= B.MAX_AMOUNT;
  error.hidden = ok;
  error.textContent = ok ? '' : 'Use an amount of $1 or more.';
  input.setAttribute('aria-invalid', String(!ok));
  if (!ok) input.focus();
  return ok ? Math.round(v) : null;
}

$('pay-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const put = readWhole($('pay-amount'), $('pay-error'));
  if (put === null) return;
  const before = current();
  const board = B.addEntry(before, { id: crypto.randomUUID(), kind: 'in', amount: put, on: today(), now: Date.now() });
  if (board === before) {
    note('This board has reached its limit of 400 jar entries.');
    return;
  }
  const r = B.settle(board, Date.now());
  change(r.board);
  render();
  const canBuy = onTable(r.board).some((slot) => r.board.prices[slot] <= B.jar(r.board));
  note(canBuy ? `${money(put)} in the jar. ${B.isWords(r.board) ? 'Now open a word.' : 'Pick a piece.'}` : `${money(put)} in the jar.`);
});

function lifted(list) {
  if (!list.length) return '';
  if (B.isWords(current())) return ` ${plural(list.length, 'word')} closed and can be opened again later. Your letters are kept.`;
  return ` ${plural(list.length, 'piece')} came off the board and can go back in later.`;
}

function removeEntry(entry) {
  if (B.saved(B.removeEntry(current(), entry.id, Date.now())) < 0) {
    note('That money has gone on a bill. Remove the bill first.');
    return;
  }
  const r = B.settle(B.removeEntry(current(), entry.id, Date.now()), Date.now());
  held = null;
  view = null;
  change(r.board);
  render();
  note(`Removed.${lifted(r.lifted)}`);
  $('history').querySelector('summary').focus();
}

const billPlan = () => {
  const board = current();
  const v = readMoney($('bill-amount').value);
  if (v === null || Math.round(v) < 1) return null;
  const used = Math.min(Math.round(v), B.saved(board));
  const next = B.addEntry(board, { id: crypto.randomUUID(), kind: 'bill', amount: used, on: today(), now: Date.now() });
  return { used, bill: Math.round(v), ...B.settle(next, Date.now()) };
};

function previewBill() {
  const p = billPlan();
  if (!p) {
    $('bill-preview').textContent = '';
    return;
  }
  const parts = [];
  if (p.used < p.bill) parts.push(`Your savings cover ${money(p.used)} of it.`);
  if (!p.lifted.length) parts.push(`The jar covers it. No ${unit(current())}s ${B.isWords(current()) ? 'close' : 'come off'}.`);
  else if (B.isWords(current())) parts.push(`${plural(p.lifted.length, 'word')} will close, the latest first. Your letters are kept.`);
  else {
    const edges = p.lifted.every(isEdge) && current().edgeFirst;
    parts.push(`${plural(p.lifted.length, edges ? 'edge piece' : 'piece')} will come off${edges ? '. That is what the edge is for' : ''}.`);
  }
  $('bill-preview').textContent = parts.join(' ');
}

$('open-bill').addEventListener('click', () => {
  $('bill-amount').value = '';
  $('bill-error').hidden = true;
  previewBill();
  $('bill-dialog').showModal();
});
$('bill-amount').addEventListener('input', previewBill);
$('bill-form').addEventListener('submit', (e) => {
  e.preventDefault();
  if (readWhole($('bill-amount'), $('bill-error')) === null) return;
  const p = billPlan();
  held = null;
  view = null;
  change(p.board);
  $('bill-dialog').close();
  render();
  note(`Bill paid.${lifted(p.lifted)}`);
});

/* ---------- Calendar, print, boards ---------- */

$('calendar').addEventListener('click', () => {
  const board = current();
  const first = nextPayday(board);
  const count = Math.max(1, Math.ceil((B.total(board) - B.saved(board)) / board.perPay));
  const text = paydayCalendar({ id: board.id, frequency: board.payFrequency, startDate: board.startDate, first, count, words: B.isWords(board), now: Date.now() });
  saveCalendar(text, 'edges-first-paydays.ics');
});

$('daily').addEventListener('click', () => {
  const board = current();
  const come = B.daysCome(board, today());
  const first = come ? dayAfter(today()) : board.startDate;
  saveCalendar(dailyCalendar({ id: board.id, first, count: DAYS - come, words: B.isWords(board), now: Date.now() }), 'edges-first-daily.ics');
});

function saveCalendar(text, name) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/calendar' }));
  const link = el('a', { href: url, download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

addEventListener('beforeprint', () => {
  const board = current();
  $('sheet').classList.toggle('is-words', Boolean(board) && !planning && B.isWords(board));
  if (!board || planning) return;
  if (B.isWords(board)) {
    if (wordsPage) $('sheet').replaceChildren(...wordsPage.drawPaper({ board, picture: scene.picture, money, monthName: titleOf(scene.picture), dayLabel: (day) => shortDay.format(at(dateOf(board, day))) }));
    return;
  }
  if (board.kind === 'year') {
    $('sheet').replaceChildren(
      el('h1', {}, board.title),
      el('p', {}, `${money(B.total(board))} in 365 pieces, one a day from ${showDay(board.startDate)} ${board.startDate.slice(0, 4)}. Find the day, save what it says, then colour it in. Grey pieces are free. reju.nz/puzzles`),
      drawYearSheet({ seed: board.seed, prices: board.prices, startDate: board.startDate, money, title: titleOf, dayOf: (day) => Number(dateOf(board, day).slice(8)) }),
    );
    return;
  }
  const edge = board.prices.filter((_, slot) => isEdge(slot)).reduce((a, b) => a + b, 0);
  $('sheet').replaceChildren(
    el('h1', {}, board.title),
    el('p', {}, `${money(B.total(board))} in ${COUNT} pieces. Save what a piece says, then colour it in.`
      + (board.edgeFirst ? ` Edge first: those pieces are ${money(edge)} of emergency cash.` : '')),
    drawSheet({ seed: board.seed, prices: board.prices, money }),
    el('p', {}, 'reju.nz/puzzles'),
  );
});
$('print').addEventListener('click', () => window.print());

const startPlan = () => {
  planning = true;
  fillForm();
  render();
  $('plan-title').focus();
};
$('new-board').addEventListener('click', startPlan);
$('next-board').addEventListener('click', startPlan);
$('back-to-board').addEventListener('click', () => {
  planning = false;
  render();
  $('board-title').focus();
});

let onYes = null;
function confirmFirst({ title, text, yes, then }) {
  $('confirm-title').textContent = title;
  $('confirm-text').textContent = text;
  $('confirm-yes').textContent = yes;
  $('confirm-error').textContent = '';
  onYes = then;
  $('confirm-dialog').showModal();
}
$('confirm-yes').addEventListener('click', async () => {
  const button = $('confirm-yes');
  button.disabled = true;
  try {
    if (await onYes?.() !== false) $('confirm-dialog').close();
  } catch (error) {
    $('confirm-error').textContent = Sync.explain(error);
  } finally {
    button.disabled = false;
  }
});
for (const button of document.querySelectorAll('[data-close]')) {
  button.addEventListener('click', () => button.closest('dialog').close());
}

$('delete-board').addEventListener('click', () => {
  const board = current();
  confirmFirst({
    title: `Delete “${board.title}”?`,
    text: `It goes from this device${state.signedIn ? ' and from your account' : ''}${B.isWords(board) ? ', with the letters you typed' : ''}. This cannot be undone.`,
    yes: 'Delete board',
    then() {
      const boards = state.boards.filter((b) => b.id !== board.id);
      const deleted = state.signedIn || state.synced.includes(board.id) ? [...state.deleted, board.id] : state.deleted;
      state = { ...state, boards, deleted, active: boards.at(-1)?.id ?? null, dirty: state.dirty.filter((id) => id !== board.id), synced: state.synced.filter((id) => id !== board.id) };
      Letters.forget([board.id]);
      held = null;
      view = null;
      keep();
      queueSync();
      if (!boards.length) fillForm();
      render();
      say('Board deleted.');
    },
  });
});

$('clear-device').addEventListener('click', () => {
  confirmFirst({
    title: state.signedIn ? 'Sign out?' : 'Clear this device?',
    text: (state.signedIn
      ? 'You will be signed out, and your pay, costs and boards go from this browser. Boards saved to your account stay there.'
      : 'Your pay, costs and boards go from this browser. They are not saved anywhere else.')
      + (state.signedIn && state.boards.some(B.isWords) ? ' The letters you typed in crosswords are only in this browser, so they go for good.' : ''),
    yes: state.signedIn ? 'Sign out and clear' : 'Clear this device',
    async then() {
      if (state.signedIn) {
        try {
          await syncNow();
        } catch (error) {
          if (state.signedIn) {
            clearAnyway(error);
            return false;
          }
        }
        if (state.signedIn) await Sync.signOut();
      }
      wipe();
      say('This device is clear.');
      return true;
    },
  });
});

// On a shared computer, clearing must work even when the account cannot be reached.
function clearAnyway(error) {
  $('confirm-title').textContent = 'The last save did not go through';
  $('confirm-text').textContent = `${Sync.explain(error)} You can clear this device anyway, but changes since the last save will be lost.`;
  $('confirm-yes').textContent = 'Clear anyway';
  onYes = async () => {
    const out = await Sync.signOut().then(() => true, () => false);
    wipe();
    syncNote = '';
    say(out ? 'This device is clear.' : 'This device is clear, but the sign-in could not be ended. Clear this site’s cookies too if others use this computer.');
  };
}

function wipe() {
  epoch += 1;
  clearTimeout(timer);
  state = Store.clear();
  Letters.clear();
  held = null;
  planning = false;
  fillForm();
  render();
}

/* ---------- Account ---------- */

let timer;
let running = null;
let epoch = 0; // goes up when this device is cleared or changes account, so a late answer is thrown away
let syncNote = '';

function queueSync() {
  if (!state.signedIn) return;
  clearTimeout(timer);
  timer = setTimeout(() => { syncNow().catch(() => {}); }, 1200);
}

// One exchange at a time; a change made meanwhile stays marked and goes next.
async function syncNow() {
  clearTimeout(timer);
  while (running) await running.catch(() => {});
  if (!state.signedIn) return undefined;
  const started = epoch;
  running = (async () => {
    syncNote = 'Saving…';
    renderAccount();
    try {
      const next = await Sync.exchange(() => state);
      if (started !== epoch || !state.signedIn) return;
      // A board deleted on another device takes its crossword letters with it.
      Letters.forget(state.boards.filter((b) => !next.boards.some((n) => n.id === b.id)).map((b) => b.id));
      state = next;
      let closed = [];
      for (const board of state.boards) {
        const r = B.settle(board, Date.now());
        if (r.lifted.length) change(r.board);
        if (board.id === state.active) closed = r.lifted;
      }
      syncNote = 'Saved to your account.';
      keep();
      if (state.dirty.length || state.deleted.length) queueSync();
      render();
      if (closed.length && !planning) note(`The jar was short after a change on another device.${lifted(closed)}`);
    } catch (error) {
      if (started !== epoch) return;
      syncNote = Sync.explain(error);
      if (error.status === 401) {
        state = { ...state, signedIn: false };
        syncNote = 'You have been signed out. Sign in again to keep saving to your account.';
        keep();
      }
      renderAccount();
      throw error;
    } finally {
      running = null;
    }
  })();
  return running;
}

function renderAccount() {
  $('signed-out').hidden = state.signedIn;
  $('signed-in').hidden = !state.signedIn;
  $('clear-device').textContent = state.signedIn ? 'Sign out and clear this device' : 'Clear this device';
  $('delete-account').hidden = !state.signedIn;
  $('sync-note').textContent = syncNote;
}

let check = null;
const show = (step) => {
  $('email-form').hidden = step !== 'email';
  $('code-form').hidden = step !== 'code';
};
const signInError = (text) => { $('sign-in-error').textContent = text; };

$('open-sign-in').addEventListener('click', async () => {
  show('email');
  signInError('');
  $('sign-in-dialog').showModal();
  if (check) {
    check.reset();
    return;
  }
  try {
    check = await Sync.personCheck($('person-check'));
  } catch (error) {
    signInError(Sync.explain(error));
  }
});

async function busy(button, label, work) {
  const text = button.textContent;
  button.disabled = true;
  button.textContent = label;
  signInError('');
  try {
    await work();
  } catch (error) {
    signInError(Sync.explain(error));
  } finally {
    button.disabled = false;
    button.textContent = text;
  }
}

$('email-form').addEventListener('submit', (e) => {
  e.preventDefault();
  busy($('send-code'), 'Sending…', async () => {
    const token = check?.token();
    if (!token) throw new Sync.ApiError('check_failed', 400);
    try {
      await Sync.askForCode($('email').value, token);
    } catch (error) {
      check.reset();
      throw error;
    }
    $('code-sent').textContent = `A code is on its way to ${$('email').value.trim()}. It works for 10 minutes.`;
    $('code').value = '';
    show('code');
    $('code').focus();
  });
});

$('code-form').addEventListener('submit', (e) => {
  e.preventDefault();
  busy($('use-code'), 'Checking…', async () => {
    await Sync.enterCode($('code').value);
    epoch += 1;
    state = { ...state, signedIn: true, synced: [], dirty: [] };
    keep();
    $('email').value = '';
    $('sign-in-dialog').close();
    await syncNow().catch(() => {});
    say('Signed in.');
  });
});
$('other-email').addEventListener('click', () => {
  show('email');
  signInError('');
  check?.reset();
  $('email').focus();
});

$('delete-account').addEventListener('click', () => {
  confirmFirst({
    title: 'Delete your account?',
    text: 'Your account and the boards saved in it are deleted. You cannot get them back. The copy on this device stays.',
    yes: 'Delete account',
    async then() {
      await Sync.deleteAccount();
      epoch += 1;
      state = { ...state, signedIn: false, synced: [], dirty: [], deleted: [] };
      syncNote = 'Account deleted.';
      keep();
      render();
    },
  });
});

function reload(cleared) {
  const was = state.signedIn;
  const shown = state.active;
  state = Store.load();
  held = null;
  if (state.active !== shown) view = null;
  if (cleared || was !== state.signedIn) epoch += 1;
  if (cleared) fillForm();
  render();
  renderAccount();
}

addEventListener('storage', (e) => {
  if (Letters.isOurs(e)) {
    Letters.reread();
    if (current() && !planning && B.isWords(current())) render();
  }
  if (!Store.isOurs(e)) return;
  reload(e.newValue === null);
});
// A page brought back by the Back button can be older than what another page has saved since.
addEventListener('pageshow', (e) => {
  if (!e.persisted) return;
  Letters.reread();
  reload(false);
});
let lastDay = today();
document.addEventListener('visibilitychange', () => {
  // A phone can put a tab to sleep and not tell it what other tabs saved.
  if (document.visibilityState === 'visible' && current() && !planning && B.isWords(current())) {
    Letters.reread();
    render();
  }
  // A page left open overnight has a new piece in the morning.
  if (document.visibilityState === 'visible' && lastDay !== today()) {
    lastDay = today();
    view = null;
    render();
  }
  if (!state.signedIn) return;
  if (document.visibilityState === 'visible' || state.dirty.length) syncNow().catch(() => {});
});

fillForm();
// The Puzzles page links here with a mode already chosen.
const asked = new URLSearchParams(location.search).get('mode');
if (['payday', 'year', 'words'].includes(asked)) {
  planning = true;
  form.elements.mode.value = asked;
  history.replaceState(null, '', location.pathname);
}
render();
document.documentElement.classList.add('is-ready');
if (state.signedIn) syncNow().catch(() => {});
