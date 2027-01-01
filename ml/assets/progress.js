// Lesson progress for the ML Explorer, kept in localStorage under one key.
// Every read and write is wrapped: the pages must work when storage is
// missing, full, blocked or holding something unexpected.

import { PATH, TOOLKIT } from './path.js';

const KEY = 'rsj-ml:v1';
const MOVED_KEY = 'rsj-ml:moved';

// Only lessons on the current path count towards progress, so a renamed or
// retired lesson left in storage never inflates the total.
const LIVE = new Set([...PATH.flatMap((level) => level.lessons), ...TOOLKIT.lessons].map((l) => l.slug));

const blank = () => ({ v: 1, lessons: {} });

function cleanLesson(raw) {
  const out = { step: 0, done: false, quiz: Object.create(null) };
  if (!raw || typeof raw !== 'object') return out;
  if (Number.isInteger(raw.step) && raw.step >= 0) out.step = raw.step;
  if (raw.done === true) out.done = true;
  if (raw.quiz && typeof raw.quiz === 'object' && !Array.isArray(raw.quiz)) {
    for (const [k, v] of Object.entries(raw.quiz)) {
      if (typeof v === 'string') out.quiz[k] = v;
    }
  }
  return out;
}

// Progress saved at the site's earlier address arrives in the URL fragment as
// #progress=<JSON> (see /ml/move/). Returns the parsed value, or null.
const MOVED = '#progress=';
export function readMoved(hash) {
  if (typeof hash !== 'string' || !hash.startsWith(MOVED) || hash.length > 200000) return null;
  try {
    return JSON.parse(decodeURIComponent(hash.slice(MOVED.length)));
  } catch {
    return null;
  }
}

// A fragment can be written by anyone, so keep only what a lesson could have saved.
function cleanMoved(raw) {
  const out = cleanLesson(raw);
  if (out.step > 200) out.step = 0;
  for (const [k, v] of Object.entries(out.quiz)) {
    if (!/^[\w-]{1,40}$/.test(k) || !/^[\w .-]{1,40}$/.test(v)) delete out.quiz[k];
  }
  return out;
}

// Reading globalThis.localStorage itself throws in some privacy modes, so the
// default is fetched inside a try.
function defaultStorage() {
  try {
    return globalThis.localStorage;
  } catch {
    return undefined;
  }
}

export function createProgress(storage = defaultStorage()) {
  function load() {
    try {
      const text = storage && storage.getItem(KEY);
      if (!text) return blank();
      const data = JSON.parse(text);
      if (!data || data.v !== 1 || !data.lessons || typeof data.lessons !== 'object' || Array.isArray(data.lessons)) return blank();
      return data;
    } catch {
      return blank();
    }
  }

  function save(data) {
    try {
      if (storage) storage.setItem(KEY, JSON.stringify(data));
    } catch {
      // Storage is full or blocked; progress simply is not kept.
    }
  }

  return {
    get(slug) {
      return cleanLesson(load().lessons[slug]);
    },
    set(slug, patch = {}) {
      try {
        const state = load();
        const cur = cleanLesson(state.lessons[slug]);
        const next = cleanLesson({
          ...cur,
          ...patch,
          quiz: { ...cur.quiz, ...(patch.quiz || {}) },
        });
        state.lessons[slug] = next;
        save(state);
      } catch {
        // Never throw from here.
      }
    },
    // Whether progress from the earlier address has been fetched in this browser.
    moved() {
      try {
        return storage.getItem(MOVED_KEY) === '1';
      } catch {
        return false;
      }
    },
    markMoved() {
      try {
        storage.setItem(MOVED_KEY, '1');
      } catch {
        // Storage is blocked; the offer simply shows again.
      }
    },
    // Adds progress from elsewhere without undoing any made here. Returns how
    // many lessons it brought.
    merge(data) {
      if (!data || data.v !== 1 || !data.lessons || typeof data.lessons !== 'object') return 0;
      let count = 0;
      for (const slug of LIVE) {
        if (!Object.hasOwn(data.lessons, slug)) continue;
        const from = cleanMoved(data.lessons[slug]);
        const cur = this.get(slug);
        this.set(slug, {
          step: Math.max(cur.step, from.step),
          done: cur.done || from.done,
          quiz: { ...from.quiz, ...cur.quiz },
        });
        count += 1;
      }
      return count;
    },
    doneCount() {
      try {
        return Object.entries(load().lessons)
          .filter(([slug, l]) => LIVE.has(slug) && cleanLesson(l).done).length;
      } catch {
        return 0;
      }
    },
  };
}
