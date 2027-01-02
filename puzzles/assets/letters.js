// The letters typed into crosswords. They stay in this browser, apart from the boards, and are never sent.
// One record for each month of each board: { letters: { 'row,col': 'A' }, shown: ['row,col'] }.

const KEY = 'rsj-year-of-words:v1';
const ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const MONTH = /^(\d|1[01])$/;
const SQUARE = /^(\d|1[0-4]),(\d|1[0-4])$/;

const isFields = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

// Storage can hold anything, so only what fits is kept.
export function parse(text) {
  let raw;
  try {
    raw = JSON.parse(text);
  } catch {
    return {};
  }
  const out = {};
  if (!isFields(raw)) return out;
  for (const [id, months] of Object.entries(raw)) {
    if (!ID.test(id) || !isFields(months)) continue;
    out[id] = {};
    for (const [k, month] of Object.entries(months)) {
      if (!MONTH.test(k) || !isFields(month)) continue;
      const letters = Object.entries(isFields(month.letters) ? month.letters : {}).filter(([s, l]) => SQUARE.test(s) && typeof l === 'string' && /^[A-Z]$/.test(l));
      const shown = (Array.isArray(month.shown) ? month.shown : []).filter((s) => typeof s === 'string' && SQUARE.test(s));
      out[id][k] = { letters: Object.fromEntries(letters), shown: [...new Set(shown)] };
    }
  }
  return out;
}

let all = {};
let held = false; // the last save failed, so memory has letters that storage does not

export function reread() {
  if (held) return;
  try {
    all = parse(localStorage.getItem(KEY));
  } catch { /* storage is off: what is in memory stands */ }
}

// False when nothing could be saved, so the page can say so.
function save() {
  try {
    if (Object.keys(all).length) localStorage.setItem(KEY, JSON.stringify(all));
    else localStorage.removeItem(KEY);
    held = false;
  } catch {
    held = true;
  }
  return !held;
}

export const get = (id, k) => all[id]?.[k] ?? { letters: {}, shown: [] };

export function set(id, k, month) {
  reread(); // another tab may have saved since
  all = { ...all, [id]: { ...all[id], [k]: month } };
  return save();
}

export function forget(ids) {
  reread();
  if (!ids.some((id) => all[id])) return;
  all = Object.fromEntries(Object.entries(all).filter(([id]) => !ids.includes(id)));
  save();
}

export function clear() {
  all = {};
  save();
}

export const isOurs = (event) => event.key === KEY || event.key === null;

reread();
