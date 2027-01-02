import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as B from '../assets/board.js';
import { LEAST, STEPS, dailyOf, readDaily } from '../assets/balloons.js';
import { dailyCalendar } from '../assets/calendar.js';
import { CROSSWORDS } from '../assets/crosswords.js';
import * as Letters from '../assets/letters.js';
import * as W from '../assets/words.js';
import { addDays } from '../assets/money.js';
import { DAYS, pictures } from '../assets/year.js';
import { faults } from './crossword-faults.mjs';

const id = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
const make = (over = {}) => B.createBoard({ kind: 'year', picture: 'words', id: id(1), seed: 99, title: 'Trip', payFrequency: 'fortnightly', perPay: 140, goalCost: 0, startDate: '2027-01-15', now: 1, ...over });
const fund = (board, amount) => B.addEntry(board, { id: id(50 + Object.keys(board.entries).length), kind: 'in', amount, on: '2027-01-15', now: 5 });
const fill = (puzzle, list) => Object.fromEntries(list.flatMap((i) => W.squaresOf(puzzle.words[i]).map((s, k) => [s, W.plain(puzzle.words[i].answer)[k]])));

test('twelve crosswords, each sound', () => {
  assert.equal(CROSSWORDS.length, 12);
  CROSSWORDS.forEach((m, i) => assert.deepEqual(faults(m), [], `month ${i + 1}`));
});

test('no answer or clue is used twice in the year', () => {
  for (const list of [CROSSWORDS.flatMap((m) => m.words.map((w) => W.plain(w.answer))), CROSSWORDS.flatMap((m) => m.words.map((w) => w.clue))]) {
    assert.equal(list.length, 372);
    assert.deepEqual(list.filter((x, i) => list.indexOf(x) !== i), []);
  }
});

test('a title does not give an answer away, and no answer sits inside another', () => {
  for (const m of CROSSWORDS) {
    const answers = m.words.map((w) => W.plain(w.answer));
    for (const a of answers) {
      assert.ok(!m.title.split(' ').some((t) => [a, `${a}S`].includes(W.plain(t))), `${a} in ${m.title}`);
      if (a.length > 3) assert.ok(!answers.some((b) => a !== b && b.includes(a)), a);
    }
  }
});

test('from any start, every day has one word and every month has 31', () => {
  for (let n = 0; n < 800; n++) {
    const start = addDays('2027-01-01', n); // takes in the leap day of 2028
    const seen = [];
    for (const p of pictures(start)) {
      const days = Array.from({ length: W.WORDS }, (_, i) => W.dayOfWord(p, i));
      assert.equal(days.filter((d) => d === null).length, W.freeWords(p));
      days.forEach((d, i) => { if (d !== null) { seen.push(d); assert.equal(W.wordOfDay(p, d), i); } });
    }
    assert.deepEqual(seen, Array.from({ length: DAYS }, (_, d) => d), start);
  }
});

test('free words are open from the start, and a paid day opens its own word', () => {
  let board = fund(make({ startDate: '2027-02-01' }), 140);
  const [feb] = pictures(board.startDate);
  assert.equal(feb.count, 28);
  assert.deepEqual([...W.openWords(board, feb)], [0, 1, 2]);
  board = B.place(board, 0, 10, '2027-02-01');
  assert.deepEqual([...W.openWords(board, feb)], [0, 1, 2, 3]);
});

test('a crossword board is stored and read back; only a year board can be one', () => {
  const board = fund(make(), 140);
  assert.equal(board.picture, 'words');
  assert.deepEqual(B.readBoard(JSON.parse(JSON.stringify(board))), board);
  assert.equal(B.readBoard({ ...board, picture: 'word' }), null);
  assert.equal(B.readBoard({ ...B.createBoard({ id: id(2), seed: 1, title: 'x', picture: 'lake', payFrequency: 'weekly', perPay: 50, edge: 300, middle: 700, goalCost: 1, startDate: '2027-01-06', now: 1 }), picture: 'words' }), null);
  assert.equal(make({ picture: 'bach' }).picture, 'year');
});

test('a bill closes the latest words, and only crossings with open words stay in view', () => {
  let board = fund(make({ startDate: '2027-01-01' }), 140);
  for (let day = 0; day < 14; day++) board = B.place(board, day, 10, '2027-01-14');
  board = B.addEntry(board, { id: id(900), kind: 'bill', amount: 30, on: '2027-01-14', now: 20 });
  board = B.settle(board, 30).board;
  const open = W.openWords(board, pictures(board.startDate)[0]);
  assert.ok(open.size < 14 && open.size > 8);
  assert.deepEqual([...open], Array.from({ length: open.size }, (_, i) => i));
  const seen = W.visible(CROSSWORDS[0], open);
  for (const s of W.squaresOf(CROSSWORDS[0].words[13])) assert.equal(seen.has(s), W.build(CROSSWORDS[0]).get(s).words.some((i) => open.has(i)));
});

test('macrons are not needed, and come back in the finished word', () => {
  const puzzle = CROSSWORDS[0];
  const i = puzzle.words.findIndex((w) => w.answer === 'pōhutukawa');
  assert.ok(W.isSolved(puzzle, fill(puzzle, [i]), i));
  assert.equal(W.spelling(puzzle.words[i]).join(''), 'PŌHUTUKAWA');
});

test('a shown letter is the first one missing or wrong', () => {
  const puzzle = CROSSWORDS[0];
  const [a, b] = W.squaresOf(puzzle.words[0]);
  assert.equal(W.reveal(puzzle, {}, 0), a);
  assert.equal(W.reveal(puzzle, { [a]: W.plain(puzzle.words[0].answer)[0] }, 0), b);
  assert.equal(W.reveal(puzzle, fill(puzzle, [0]), 0), null);
});

test('stored letters are checked, and damaged storage is a blank start', () => {
  for (const text of [null, '', '{', '5', '[]', 'null', '{"x":{"0":{}}}']) assert.deepEqual(Letters.parse(text), {});
  const good = { [id(1)]: { 0: { letters: { '3,14': 'A' }, shown: ['3,14'] } } };
  assert.deepEqual(Letters.parse(JSON.stringify(good)), good);
  const bad = `{"${id(1)}":{"12":{},"0":{"letters":{"15,0":"A","1,1":"AB","1,2":"<","__proto__":"A","2,2":"B"},"shown":["9",4]}}}`;
  assert.deepEqual(Letters.parse(bad), { [id(1)]: { 0: { letters: { '2,2': 'B' }, shown: [] } } });
});

test('letters go with their board', () => {
  Letters.set(id(1), 0, { letters: { '1,1': 'A' }, shown: [] });
  Letters.set(id(2), 3, { letters: { '1,1': 'B' }, shown: [] });
  Letters.forget([id(1)]);
  assert.deepEqual(Letters.get(id(1), 0), { letters: {}, shown: [] });
  assert.equal(Letters.get(id(2), 3).letters['1,1'], 'B');
  Letters.clear();
  assert.deepEqual(Letters.get(id(2), 3).letters, {});
});

test('the daily reminder names the right game', () => {
  const day = { id: id(1), first: '2027-01-16', count: 3, now: 0 };
  assert.match(dailyCalendar({ ...day, words: true }), /SUMMARY:Open today’s crossword word/);
  assert.match(dailyCalendar(day), /SUMMARY:Put in today’s jigsaw piece/);
});

test('the balloon sheet has each day once, and every 7 days come to 7 times the daily amount', () => {
  const svg = readFileSync(new URL('../balloons/sheet.svg', import.meta.url), 'utf8');
  const [days, letters] = [...svg.matchAll(/<g text-anchor="middle"[^>]*>(.*?)<\/g>/gs)].map((g) => [...g[1].matchAll(/>([^<]+)<\/text>/g)].map((m) => m[1]));
  const steps = [];
  days.forEach((d, i) => { steps[Number(d) - 1] = STEPS[letters[i]]; });
  assert.equal(steps.length, DAYS);
  assert.ok(steps.every(Number.isInteger));
  for (let w = 0; w < 52; w++) assert.equal(steps.slice(w * 7, w * 7 + 7).reduce((a, b) => a + b, 0), 0, `week ${w + 1}`);
  assert.equal(steps.reduce((a, b) => a + b, 0), 0);
  assert.equal(LEAST + Math.min(...Object.values(STEPS)), 1);
});

test('the balloon page shows the amounts its script would', () => {
  const html = readFileSync(new URL('../balloons/index.html', import.meta.url), 'utf8');
  const shown = [...html.matchAll(/data-colour="(\w)">\$(\d+)</g)];
  assert.equal(shown.length, 20);
  for (const [, letter, amount] of shown) assert.equal(Number(amount), 10 + STEPS[letter]);
});

test('the daily amount is a whole number of dollars in range', () => {
  for (const [text, want] of [['10', 10], [' $25 ', 25], ['12.00', 12], ['3', 3], ['2', null], ['501', null], ['12.50', null], ['', null], ['-5', null], ['1e2', null]]) assert.equal(readDaily(text), want, text);
  assert.equal(dailyOf(make()), 10);
  assert.equal(dailyOf(make({ perPay: 14, payFrequency: 'fortnightly' })), LEAST);
});

test('a tab with an old copy does not wipe what another tab saved', () => {
  const store = new Map();
  globalThis.localStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) };
  try {
    Letters.set(id(1), 0, { letters: { '1,1': 'A' }, shown: [] });
    const [[key, text]] = store;
    store.set(key, JSON.stringify({ ...JSON.parse(text), [id(2)]: { 4: { letters: { '2,2': 'B' }, shown: [] } } })); // the other tab
    assert.equal(Letters.set(id(1), 1, { letters: { '1,1': 'C' }, shown: [] }), true);
    assert.deepEqual(Object.keys(JSON.parse(store.get(key))), [id(1), id(2)]);
    localStorage.setItem = () => { throw new Error('full'); };
    assert.equal(Letters.set(id(1), 1, { letters: { '1,1': 'D' }, shown: [] }), false);
    Letters.reread();
    assert.equal(Letters.get(id(1), 1).letters['1,1'], 'D'); // kept in memory while storage is full
    localStorage.setItem = (k, v) => store.set(k, v);
    Letters.clear();
    assert.equal(store.size, 0);
  } finally {
    delete globalThis.localStorage;
  }
});
