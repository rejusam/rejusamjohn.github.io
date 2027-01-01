// The state of one board and every rule that changes it. No DOM, no storage.
//
// A board is fixed when it is made (prices, picture, seed). After that only two things change:
//   pieces[slot] = { placed, at }              the last move of that piece
//   entries[id]  = { kind, amount, on, at, removed }   money into or out of the jar
// `at` is a millisecond clock. When two devices disagree, the later move of each piece or entry wins.

import { COUNT, isEdge, priceList, rng, shuffled } from './jigsaw.js';

export const PICTURES = ['lake', 'bach', 'market'];
export const MAX_ENTRIES = 400;
export const MAX_AMOUNT = 1_000_000;
const TRAY = 6;
const ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const DAY = /^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$/;
const FREQUENCIES = ['weekly', 'fortnightly', 'fourweekly', 'monthly'];

// One line of plain text: no tabs or line breaks, and no half of an emoji at the cut.
export const cleanTitle = (text) => text.replace(/\p{Cc}+/gu, ' ').trim().slice(0, 40).replace(/[\uD800-\uDBFF]$/, '').trim();

export function createBoard({ id, seed, title, picture, payFrequency, perPay, edge, middle, goalCost, startDate, now }) {
  return {
    id, title, picture, seed, payFrequency, perPay, goalCost, startDate, createdAt: now,
    edgeFirst: edge > 0 && middle > 0,
    prices: priceList({ edge, middle, seed }),
    pieces: Array.from({ length: COUNT }, () => ({ placed: false, at: 0 })),
    entries: {},
  };
}

const sum = (list) => list.reduce((a, b) => a + b, 0);
const live = (board) => Object.values(board.entries).filter((e) => !e.removed);

export const total = (board) => sum(board.prices);
export const saved = (board) => sum(live(board).map((e) => (e.kind === 'in' ? e.amount : -e.amount)));
export const placedValue = (board) => sum(board.prices.filter((_, slot) => board.pieces[slot].placed));
export const jar = (board) => saved(board) - placedValue(board);
export const placedCount = (board) => board.pieces.filter((p) => p.placed).length;
export const isDone = (board) => board.pieces.every((p) => p.placed);
export const edgesDone = (board) => board.pieces.every((p, slot) => !isEdge(slot) || p.placed);

export function history(board) {
  return Object.entries(board.entries)
    .filter(([, e]) => !e.removed)
    .map(([id, e]) => ({ id, ...e }))
    .sort((a, b) => (a.on === b.on ? b.at - a.at : a.on < b.on ? 1 : -1));
}

// Pieces that may go in now: the edge first when the edge is the emergency cash.
export function loose(board) {
  const order = shuffled(Array.from({ length: COUNT }, (_, i) => i), rng(board.seed ^ 0x2545f491));
  const open = order.filter((slot) => !board.pieces[slot].placed);
  return board.edgeFirst && !edgesDone(board) ? open.filter(isEdge) : open;
}

// Six pieces to choose from. The cheapest loose piece is always one of them.
export function tray(board, turn = 0) {
  const open = loose(board);
  if (open.length <= TRAY) return byPrice(board, open);
  const cheapest = open.reduce((a, b) => (board.prices[b] < board.prices[a] ? b : a));
  const rest = open.filter((slot) => slot !== cheapest);
  const picks = Array.from({ length: TRAY - 1 }, (_, i) => rest[(turn * (TRAY - 1) + i) % rest.length]);
  return byPrice(board, [cheapest, ...new Set(picks)]);
}

const byPrice = (board, slots) => [...slots].sort((a, b) => board.prices[a] - board.prices[b] || a - b);

const clock = (previous, now) => Math.max(now, previous + 1);

function move(board, slots, placed, now) {
  const pieces = board.pieces.slice();
  for (const slot of slots) pieces[slot] = { placed, at: clock(pieces[slot].at, now) };
  return { ...board, pieces };
}

export function place(board, slot, now) {
  if (board.pieces[slot].placed || board.prices[slot] > jar(board) || !loose(board).includes(slot)) return board;
  return move(board, [slot], true, now);
}

export function addEntry(board, { id, kind, amount, on, now }) {
  if (!Number.isInteger(amount) || amount < 1 || amount > MAX_AMOUNT) return board;
  if (Object.keys(board.entries).length >= MAX_ENTRIES) return board;
  return { ...board, entries: { ...board.entries, [id]: { kind, amount, on, at: now, removed: false } } };
}

export function removeEntry(board, id, now) {
  const entry = board.entries[id];
  if (!entry || entry.removed) return board;
  return { ...board, entries: { ...board.entries, [id]: { ...entry, removed: true, at: clock(entry.at, now) } } };
}

// Which pieces to lift so the jar is not below zero: the edge first, because that is what it is for.
// Takes the cheapest single piece that covers the gap, otherwise the dearest piece and looks again.
export function toLift(board) {
  const out = [];
  let short = -jar(board);
  const placed = new Set(board.pieces.flatMap((p, slot) => (p.placed ? [slot] : [])));
  while (short > 0 && placed.size > 0) {
    const all = [...placed];
    const edges = all.filter(isEdge);
    const pool = byPrice(board, board.edgeFirst && edges.length ? edges : all);
    const pick = pool.find((slot) => board.prices[slot] >= short) ?? pool.at(-1);
    placed.delete(pick);
    out.push(pick);
    short -= board.prices[pick];
  }
  return out;
}

export function settle(board, now) {
  const lifted = toLift(board);
  return { board: lifted.length ? move(board, lifted, false, now) : board, lifted };
}

// Later change wins, piece by piece and entry by entry. On a tie the second argument (the account) wins.
export function merge(mine, theirs) {
  const later = (a, b) => (a && (!b || a.at > b.at) ? a : b);
  const entries = {};
  for (const id of new Set([...Object.keys(mine.entries), ...Object.keys(theirs.entries)])) {
    entries[id] = later(mine.entries[id], theirs.entries[id]);
  }
  return { ...theirs, pieces: theirs.pieces.map((p, slot) => later(mine.pieces[slot], p)), entries };
}

const int = (v, min, max) => Number.isInteger(v) && v >= min && v <= max;

// Storage and the network can hold anything, so a board is rebuilt field by field or dropped.
export function readBoard(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const ok =
    typeof raw.id === 'string' && ID.test(raw.id) &&
    typeof raw.title === 'string' && raw.title.length <= 40 &&
    PICTURES.includes(raw.picture) &&
    int(raw.seed, 0, 0xffffffff) &&
    FREQUENCIES.includes(raw.payFrequency) &&
    int(raw.perPay, 1, MAX_AMOUNT) &&
    int(raw.goalCost, 0, 100 * MAX_AMOUNT) &&
    typeof raw.startDate === 'string' && DAY.test(raw.startDate) &&
    int(raw.createdAt, 0, Number.MAX_SAFE_INTEGER) &&
    typeof raw.edgeFirst === 'boolean' &&
    Array.isArray(raw.prices) && raw.prices.length === COUNT && raw.prices.every((p) => int(p, 1, MAX_AMOUNT)) &&
    Array.isArray(raw.pieces) && raw.pieces.length === COUNT &&
    raw.pieces.every((p) => p && typeof p.placed === 'boolean' && int(p.at, 0, Number.MAX_SAFE_INTEGER)) &&
    raw.entries && typeof raw.entries === 'object' && !Array.isArray(raw.entries);
  if (!ok) return null;
  const entries = {};
  for (const [id, e] of Object.entries(raw.entries).slice(0, MAX_ENTRIES)) {
    if (!ID.test(id) || !e || !['in', 'bill'].includes(e.kind) || !int(e.amount, 1, MAX_AMOUNT)) continue;
    if (typeof e.on !== 'string' || !DAY.test(e.on) || !int(e.at, 0, Number.MAX_SAFE_INTEGER) || typeof e.removed !== 'boolean') continue;
    entries[id] = { kind: e.kind, amount: e.amount, on: e.on, at: e.at, removed: e.removed };
  }
  const { id, title, picture, seed, payFrequency, perPay, goalCost, startDate, createdAt, edgeFirst } = raw;
  return {
    id, title: cleanTitle(title), picture, seed, payFrequency, perPay, goalCost, startDate, createdAt, edgeFirst,
    prices: [...raw.prices],
    pieces: raw.pieces.map(({ placed, at }) => ({ placed, at })),
    entries,
  };
}
