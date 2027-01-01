// What this browser remembers. Everything is under one key and survives missing, full or damaged storage.

import { readBoard } from './board.js';

const KEY = 'rsj-edges-first:v1';
const FIELD = /^[a-zA-Z]{1,24}$/;

const blank = () => ({ form: {}, boards: [], active: null, signedIn: false, synced: [], dirty: [], deleted: [] });
const ids = (v) => (Array.isArray(v) ? v.filter((x) => typeof x === 'string').slice(0, 100) : []);

export function parseState(text) {
  const state = blank();
  let raw;
  try {
    raw = JSON.parse(text);
  } catch {
    return state;
  }
  if (!raw || typeof raw !== 'object') return state;
  for (const [key, value] of Object.entries(raw.form ?? {})) {
    if (FIELD.test(key) && typeof value === 'string' && value.length <= 60) state.form[key] = value;
  }
  state.boards = (Array.isArray(raw.boards) ? raw.boards : []).map(readBoard).filter(Boolean);
  state.active = state.boards.some((b) => b.id === raw.active) ? raw.active : null;
  state.signedIn = raw.signedIn === true;
  state.synced = ids(raw.synced);
  state.dirty = ids(raw.dirty);
  state.deleted = ids(raw.deleted);
  return state;
}

export function load() {
  try {
    return parseState(localStorage.getItem(KEY));
  } catch {
    return blank();
  }
}

// False when nothing could be saved, so the page can say so.
export function save(state) {
  try {
    localStorage.setItem(KEY, JSON.stringify(state));
    return true;
  } catch {
    return false;
  }
}

export function clear() {
  try {
    localStorage.removeItem(KEY);
  } catch { /* nothing was stored */ }
  return blank();
}

export const isOurs = (event) => event.key === KEY || event.key === null;
