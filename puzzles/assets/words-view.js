// The crossword side of a year board: the grid, the clue being worked on, the list of words and the printed page.
// The board and the jar belong to app.js. This file only asks for a day to be opened.

import { CROSSWORDS } from './crosswords.js';
import * as Letters from './letters.js';
import { el, pictureUrl, PICTURE_NAMES } from './view.js';
import * as W from './words.js';

const $ = (id) => document.getElementById(id);
const puzzleOf = (picture) => CROSSWORDS[Number(picture.from.slice(5, 7)) - 1];
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export const titleOfMonth = (picture) => puzzleOf(picture).title;

// True when every word of the month is open and right, on this device.
export function allSolved(board, picture) {
  const puzzle = puzzleOf(picture);
  const { letters } = Letters.get(board.id, picture.k);
  return W.openWords(board, picture).size === W.WORDS && puzzle.words.every((_, i) => W.isSolved(puzzle, letters, i));
}

/* ---------- The grid ---------- */

function drawGrid(puzzle, { letterAt = () => '', classesAt = () => [], button = false }) {
  const grid = W.build(puzzle);
  const first = new Map(puzzle.words.map((w, i) => [W.squaresOf(w)[0], i]));
  const out = [];
  for (let row = 0; row < W.SIZE; row++) {
    for (let col = 0; col < W.SIZE; col++) {
      const square = `${row},${col}`;
      const cell = grid.get(square);
      if (!cell) {
        out.push(el('span', { class: 'xw-gap' }));
        continue;
      }
      const kids = [el('b', {}, letterAt(square, cell))];
      if (first.has(square)) kids.unshift(el('i', {}, String(first.get(square) + 1)));
      const cls = ['xw-square', ...classesAt(square, cell)].join(' ');
      out.push(button ? el('button', { type: 'button', tabindex: '-1', class: cls, 'data-square': square }, ...kids) : el('span', { class: cls }, ...kids));
    }
  }
  return out;
}

const wayOf = (word) => (word.down ? 'down' : 'across');

// One month on paper: the crossword with its clues and amounts, then the answers on their own page.
export function drawPaper({ board, picture, money, monthName, dayLabel }) {
  const puzzle = puzzleOf(picture);
  const free = W.freeWords(picture);
  const total = board.prices.slice(picture.first, picture.first + picture.count).reduce((a, b) => a + b, 0);
  const clues = puzzle.words.map((w, i) => {
    const day = W.dayOfWord(picture, i);
    return el('li', {}, el('b', {}, `${i + 1} ${wayOf(w)}`), el('span', {}, `${w.clue} (${W.plain(w.answer).length})`),
      el('span', { class: 'xw-when' }, day === null ? 'free' : dayLabel(day)), el('strong', {}, day === null ? '' : money(board.prices[day])));
  });
  return [
    el('section', { class: 'xw-page' },
      el('h1', {}, `${monthName}: ${puzzle.title}`),
      el('p', {}, `${board.title}. Each day, put that day’s amount aside, then solve its word. This month comes to ${money(total)}.${free ? ` The first ${plural(free, 'word')} cost${free === 1 ? 's' : ''} nothing.` : ''} reju.nz/puzzles`),
      el('div', { class: 'xw' }, ...drawGrid(puzzle, {})),
      el('ol', { class: 'xw-clues' }, ...clues)),
    el('section', { class: 'xw-page' },
      el('h1', {}, `${monthName}: answers`),
      el('div', { class: 'xw' }, ...drawGrid(puzzle, { letterAt: (_, cell) => cell.letter }))),
  ];
}

/* ---------- The page ---------- */

// `openDay(day)` pays for a day and returns true when it is open. `kept(ok)` hears whether letters could be saved.
// `allDone()` is called when the last word of a month is solved.
export function createWords({ money, dayLabel, longLabel, openDay, kept, allDone }) {
  let board = null;
  let picture = null;
  let puzzle = null;
  let now = null; // what app.js last said: { waiting, come, jar, monthName }
  let key = '';
  let chosen = 0; // the word being worked on
  let cursor = 0; // the square in it that the next letter goes into
  let moved = false; // the player put the cursor there, so deleting starts at that square
  let full = false; // the word is full but wrong: typing starts over, deleting starts at the end
  let stepped = 0; // how many settled letters were typed last; they changed nothing, so deleting only steps back
  let run = ''; // letters typed one after another since the word was chosen

  const mine = () => Letters.get(board.id, picture.k);
  const letters = () => mine().letters;
  const open = () => W.openWords(board, picture);
  const solved = (i) => W.isSolved(puzzle, letters(), i);
  const squares = () => W.squaresOf(puzzle.words[chosen]);
  const settled = () => W.locked(puzzle, letters(), open());
  const keep = (change) => kept(Letters.set(board.id, picture.k, { ...mine(), ...change }));

  function choose(i, at) {
    chosen = i;
    const list = squares();
    const fixed = settled();
    let gap = list.findIndex((s) => !letters()[s]);
    while (gap > 0 && fixed.has(list[gap - 1])) gap -= 1; // so the settled letters before it can be typed too
    cursor = at ?? (gap < 0 ? 0 : gap);
    moved = at != null;
    full = at == null && gap < 0;
    stepped = 0;
    run = '';
    $('verdict').textContent = '';
  }

  // The square the next letter goes into: the first one from the cursor on that is not settled.
  function caret(fixed) {
    const k = squares().findIndex((s, i) => i >= cursor && !fixed.has(s));
    return k < 0 ? null : k;
  }

  // Past the end of a word with a gap left in it, typing goes on at the first gap.
  function target(fixed, have = letters()) {
    const gap = squares().findIndex((s) => !have[s]);
    return caret(fixed) ?? (gap < 0 ? null : gap);
  }

  // The day the button would open: the chosen word if it is waiting, otherwise the oldest one.
  function nextDay() {
    const day = W.dayOfWord(picture, chosen);
    return now.waiting.includes(day) ? day : now.waiting[0];
  }

  function drawOpen() {
    const { waiting, jar } = now;
    const day = nextDay();
    const short = day === undefined ? 0 : Math.max(0, board.prices[day] - jar);
    $('open-word').hidden = day === undefined || short > 0;
    $('word-jar').hidden = short === 0;
    const text = [];
    if (day !== undefined) {
      if (waiting.length > 1) text.push(`${waiting.length} words are waiting. The oldest comes first, because its letters help most, but you can pick any from the list.`);
      if (short > 0) text.push(`The word for ${dayLabel(day)} costs ${money(board.prices[day])} and the jar has ${money(jar)}.`);
      $('open-word').textContent = `Use ${money(board.prices[day])} from the jar for ${dayLabel(day)}`;
    } else text.push(now.quiet);
    $('word-text').textContent = text.join(' ');
  }

  function headline(isOpen) {
    if (isOpen) return puzzle.words[chosen].clue;
    const day = W.dayOfWord(picture, chosen);
    return now.waiting.includes(day) ? 'This word is waiting to be opened' : `This word opens on ${longLabel(day)}`;
  }

  function drawWord(opened, seen, fixed) {
    const word = puzzle.words[chosen];
    const list = squares();
    const isOpen = opened.has(chosen);
    const isDone = isOpen && solved(chosen);
    const have = letters();
    $('which').textContent = `Word ${chosen + 1}, ${wayOf(word)}, ${list.length} letters`;
    $('clue').textContent = headline(isOpen);
    const spelt = W.spelling(word);
    $('letter-row').replaceChildren(...list.map((s, k) => el('span', {
      class: ['letter', fixed.has(s) && 'is-fixed', isOpen && !isDone && k === target(fixed) && 'is-here'].filter(Boolean).join(' '),
    }, isDone ? spelt[k] : seen.has(s) ? have[s] ?? '' : '')));
    $('word-type').classList.toggle('is-shut', !isOpen);
    $('word-type').style.setProperty('--n', list.length);
    const entry = $('word-entry');
    entry.disabled = !isOpen;
    entry.readOnly = isDone; // still holds the keyboard focus, so Enter goes on to the next word
    $('known').textContent = isDone ? `Solved: ${word.answer}` : `So far: ${list.map((s) => (seen.has(s) && have[s]) || 'blank').join(', ')}`;
    $('show-letter').hidden = !isOpen || isDone;
    $('next-word').hidden = ![...opened].some((i) => i !== chosen && !solved(i));
  }

  function drawList(opened, seen) {
    const count = [...opened].filter(solved).length;
    const { letters: have, shown } = mine();
    $('word-count').textContent = opened.size ? `${opened.size} of ${W.WORDS} open, ${count} solved.` : 'No words are open yet.';
    const listed = [...puzzle.words.keys()].filter((i) => opened.has(i) || now.waiting.includes(W.dayOfWord(picture, i)));
    const held = document.activeElement?.dataset?.word;
    $('word-list').replaceChildren(...listed.map((i) => {
      const word = puzzle.words[i];
      const list = W.squaresOf(word);
      const day = W.dayOfWord(picture, i);
      const kids = [el('span', { class: 'word-no' }, `${i + 1} ${wayOf(word)}`)];
      if (opened.has(i)) {
        const done = solved(i);
        const pattern = done ? W.spelling(word).join('') : list.map((s) => (seen.has(s) && have[s]) || '·').join('');
        const alone = done && !list.some((s) => shown.includes(s));
        kids.push(el('span', { class: 'word-clue' }, word.clue), el('span', { class: 'word-pattern', translate: 'no' }, pattern),
          el('span', { class: 'word-mark' }, done ? (alone ? 'Solved unaided' : 'Solved') : `${list.length} letters`));
      } else kids.push(el('span', { class: 'word-clue is-shut' }, `${dayLabel(day)}, not open yet`), el('span', { class: 'word-pattern' }), el('span', { class: 'word-mark' }, money(board.prices[day])));
      return el('li', {}, el('button', { type: 'button', 'data-word': i, 'aria-current': i === chosen ? 'true' : false }, ...kids));
    }));
    if (held != null) $('word-list').querySelector(`[data-word="${held}"]`)?.focus();
  }

  function drawDone(opened) {
    const done = opened.size === W.WORDS;
    $('month-done').hidden = !done;
    if (!done) return;
    const art = $('month-picture');
    if (art.dataset.name !== picture.name) {
      art.dataset.name = picture.name;
      art.replaceChildren(el('img', { src: pictureUrl(picture.name), width: 1500, height: 1050, alt: PICTURE_NAMES[picture.name] }));
    }
    const total = board.prices.slice(picture.first, picture.first + picture.count).reduce((a, b) => a + b, 0);
    $('month-done-title').textContent = `${now.monthName} is finished`;
    $('month-done-text').textContent = `${money(total)} saved. ${allSolved(board, picture) ? 'Every word is solved, too.' : 'There are still words to solve, whenever you like.'}`;
  }

  function draw() {
    const opened = open();
    const seen = W.visible(puzzle, opened);
    const fixed = settled();
    const own = new Set(squares());
    const here = opened.has(chosen) ? squares()[target(fixed)] : null;
    const have = letters();
    $('crossword').replaceChildren(...drawGrid(puzzle, {
      button: true,
      letterAt: (s) => (seen.has(s) ? have[s] ?? '' : ''),
      classesAt: (s, cell) => [!cell.words.some((i) => opened.has(i)) && 'is-shut', own.has(s) && 'is-mine', s === here && 'is-here', fixed.has(s) && 'is-fixed'].filter(Boolean),
    }));
    drawOpen();
    drawWord(opened, seen, fixed);
    drawList(opened, seen);
    drawDone(opened);
  }

  /* ---------- Typing ---------- */

  // The box always holds one space, so a phone keyboard has something to delete and tells us about it.
  const entry = $('word-entry');
  const rest = () => {
    entry.value = ' ';
    if (document.activeElement === entry) entry.setSelectionRange(1, 1);
  };
  const solvedNow = () => new Set([...open()].filter(solved));

  function judge(before) {
    const gained = [...solvedNow()].filter((i) => !before.has(i));
    const also = gained.filter((i) => i !== chosen).map((i) => puzzle.words[i].answer).join(' and ');
    let text = also ? `That finishes ${also}.` : '';
    if (gained.includes(chosen)) text = `Yes, ${puzzle.words[chosen].answer}.${also ? ` That finishes ${also}, too.` : ''}`;
    else if (W.isFull(puzzle, letters(), chosen) && !solved(chosen)) text = `${text} Not that one yet. Change any letter, or ask for one.`.trim();
    $('verdict').textContent = text;
    if (gained.length && allSolved(board, picture)) allDone();
  }

  function put(text) {
    if (solved(chosen)) return;
    const before = solvedNow();
    const fixed = settled();
    const list = squares();
    const chars = W.plain(text);
    let next = { ...letters() };
    const lay = (where, line) => where.forEach((s, k) => { if (!fixed.has(s)) next[s] = line[k]; });
    run += chars;
    if (chars.length === list.length) { // the whole word pasted, dictated or swiped
      lay(list, chars);
      cursor = list.length;
      stepped = 0;
    } else {
      for (const letter of chars) {
        // Someone typing every letter types the settled ones as well; someone else leaves them out.
        if (fixed.has(list[cursor]) && next[list[cursor]] === letter) {
          cursor += 1;
          stepped += 1;
          continue;
        }
        const k = target(fixed, next);
        if (k === null) break;
        next[list[k]] = letter;
        cursor = k + 1;
        stepped = 0;
      }
    }
    // Where a settled letter is next to the same letter, both readings are possible. Take the one that is right.
    for (const where of [list, list.filter((s) => !fixed.has(s))]) {
      if (run.length < where.length) continue;
      const was = next;
      next = { ...next };
      lay(where, run.slice(-where.length));
      if (!W.isSolved(puzzle, next, chosen)) next = was;
    }
    moved = false;
    keep({ letters: next });
    full = W.isFull(puzzle, next, chosen) && caret(fixed) === null;
    if (full) {
      cursor = 0;
      stepped = 0;
    }
    judge(before);
    draw();
  }

  function rub() {
    if (solved(chosen)) return;
    if (stepped > 0) {
      stepped -= 1;
      cursor -= 1;
      run = run.slice(0, -1);
      return;
    }
    const fixed = settled();
    const list = squares();
    const next = { ...letters() };
    let k = cursor;
    if (!(moved && !fixed.has(list[k]) && next[list[k]])) {
      k = (full ? list.length : cursor) - 1;
      while (k >= 0 && fixed.has(list[k])) k -= 1;
    }
    if (k < 0) return;
    delete next[list[k]];
    cursor = k;
    moved = false;
    full = false;
    run = run.slice(0, -1);
    keep({ letters: next });
    $('verdict').textContent = '';
    draw();
  }

  function move(k) {
    cursor = k;
    moved = true;
    full = false;
    stepped = 0;
    run = '';
  }

  // While a phone keyboard is still composing a word, its text stays in the box. Each change is passed on at once.
  let taken = '';
  function typed(finished) {
    const text = W.plain(entry.value);
    if (entry.value === '' && !taken) rub();
    let same = 0;
    while (same < taken.length && taken[same] === text[same]) same += 1;
    for (let i = taken.length; i > same; i--) rub();
    if (text.length > same) put(text.slice(same));
    taken = finished ? '' : text;
    if (finished) rest();
  }

  entry.addEventListener('focus', () => { taken = ''; rest(); });
  entry.addEventListener('input', (e) => typed(!e.isComposing));
  entry.addEventListener('compositionend', () => typed(true));
  entry.addEventListener('keydown', (e) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (step) {
      e.preventDefault();
      const fixed = settled();
      const list = squares();
      let k = (caret(fixed) ?? list.length) + step;
      while (fixed.has(list[k])) k += step;
      if (list[k]) move(k);
      draw();
    } else if (['ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) e.preventDefault(); // the one space stays before the text cursor
    else if (e.key === 'Enter' && !e.isComposing) nextWord();
  });
  entry.addEventListener('click', (e) => {
    rest();
    const n = squares().length;
    move(Math.max(0, Math.min(n - 1, Math.floor((e.offsetX / entry.clientWidth) * n))));
    draw();
  });

  /* ---------- Buttons ---------- */

  function start(i, at) {
    const typing = document.activeElement === entry;
    choose(i, at);
    draw();
    // Focus does not move from one word to the next, so a screen reader is told.
    if (typing) $('status').textContent = `${$('which').textContent}. ${$('clue').textContent}`;
    if (!entry.disabled) entry.focus({ preventScroll: true });
    $('word-side').scrollIntoView({ block: 'nearest' });
  }

  function nextWord() {
    const list = [...open()].filter((i) => i !== chosen && !solved(i));
    if (list.length) start(list.find((i) => i > chosen) ?? list[0]);
  }

  $('open-word').addEventListener('click', () => {
    const day = nextDay();
    if (openDay(day)) start(W.wordOfDay(picture, day));
  });
  $('next-word').addEventListener('click', nextWord);
  $('show-letter').addEventListener('click', () => {
    const before = solvedNow();
    const square = W.reveal(puzzle, letters(), chosen);
    if (!square) return;
    keep({ letters: { ...letters(), [square]: W.build(puzzle).get(square).letter }, shown: [...new Set([...mine().shown, square])] });
    choose(chosen);
    judge(before);
    draw();
    entry.focus({ preventScroll: true });
  });
  $('crossword').addEventListener('click', (e) => {
    const square = e.target.closest('[data-square]')?.dataset.square;
    if (!square) return;
    const opened = open();
    const all = W.build(puzzle).get(square).words;
    const list = all.some((i) => opened.has(i)) ? all.filter((i) => opened.has(i)) : all;
    // In the word being worked on, the first tap moves to that square. A second tap turns to the crossing word.
    const at = squares().indexOf(square);
    const stay = list.includes(chosen) && at !== caret(settled()) && !(moved && at === cursor);
    const i = stay ? chosen : list[(list.indexOf(chosen) + 1) % list.length];
    start(i, W.squaresOf(puzzle.words[i]).indexOf(square));
  });
  $('word-list').addEventListener('click', (e) => {
    const button = e.target.closest('[data-word]');
    if (button) start(Number(button.dataset.word));
  });

  return {
    // `news`: { waiting: the days of this month to open, jar, monthName, quiet: what to say when none are }
    show(nextBoard, nextPicture, news) {
      board = nextBoard;
      picture = nextPicture;
      puzzle = puzzleOf(picture);
      now = news;
      const nextKey = `${board.id}:${picture.k}`;
      if (key !== nextKey) {
        key = nextKey;
        const opened = [...open()];
        choose(opened.find((i) => !solved(i)) ?? (now.waiting.length ? W.wordOfDay(picture, now.waiting[0]) : opened.at(-1) ?? 0));
      } else if (!open().has(chosen)) $('verdict').textContent = ''; // a bill closed it
      draw();
    },
  };
}
