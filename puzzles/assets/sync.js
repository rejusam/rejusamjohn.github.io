// Optional sign-in, and keeping boards in step with the account. Only boards are sent, never pay or bills.

import { merge, readBoard } from './board.js';

const BASE = '/puzzles/api';
const LOCAL = ['localhost', '127.0.0.1'].includes(globalThis.location?.hostname);
// On a local server, Cloudflare's published always-passes test key.
export const SITE_KEY = LOCAL ? '1x00000000000000000000AA' : '0x4AAAAAAHL_wPZmmQQq8h1A';

export class ApiError extends Error {
  constructor(code, status) {
    super(code);
    this.code = code;
    this.status = status;
  }
}

async function call(method, path, body) {
  let res;
  try {
    res = await fetch(BASE + path, {
      method,
      credentials: 'same-origin',
      headers: body ? { 'Content-Type': 'application/json' } : {},
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(15000),
    });
  } catch {
    throw new ApiError('offline', 0);
  }
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new ApiError(typeof data.error === 'string' ? data.error : 'try_later', res.status);
  return data;
}

export const askForCode = (email, check) => call('POST', '/sign-in', { email, check });
export const enterCode = (code) => call('POST', '/sign-in/code', { code });
export const signOut = () => call('POST', '/sign-out');
export const deleteAccount = () => call('DELETE', '/account');

const MESSAGES = {
  offline: 'No connection. Your board is still saved on this device.',
  bad_email: 'That does not look like an email address. Check it and try again.',
  check_failed: 'The check that you are a person did not pass. Try again.',
  too_many_codes: 'Too many codes have been sent for now. Try again in an hour; your board is safe on this device.',
  slow_down: 'Too many tries in a short time. Wait a minute, then try again.',
  wrong_code: 'That code is not right. Check the email and try again.',
  code_expired: 'That code has run out. Ask for a new one.',
  mail_failed: 'The email could not be sent. Check the address, or try again later.',
  too_many_boards: 'An account holds 12 boards. Delete an old one to save this one.',
};
export const explain = (error) => MESSAGES[error?.code] ?? 'Something went wrong. Try again in a minute; your board is safe on this device.';

// Works out the next local state from what was sent and what the account returned.
// A board the account used to have and no longer has was deleted on another device.
// `removed` lists boards that were sent but had already been deleted on another device.
export function afterSync(state, sent, returned, removed = []) {
  const theirs = new Map(returned.map((b) => [b.id, b]));
  const sentById = new Map(sent.map((b) => [b.id, b]));
  const known = new Set(state.synced);
  const gone = new Set(state.deleted);
  const boards = [];
  const dirty = [];
  for (const mine of state.boards) {
    if (removed.includes(mine.id)) continue;
    const account = theirs.get(mine.id);
    const changedSince = sentById.has(mine.id) ? sentById.get(mine.id) !== mine : state.dirty.includes(mine.id);
    // Nothing new here: the account's copy stands, even if this device's clock runs ahead.
    if (account) boards.push(changedSince ? merge(mine, account) : account);
    else if (!known.has(mine.id) || changedSince) boards.push(mine);
    else continue;
    if (changedSince || !account) dirty.push(mine.id);
    theirs.delete(mine.id);
  }
  for (const board of theirs.values()) if (!gone.has(board.id)) boards.push(board);
  boards.sort((a, b) => a.createdAt - b.createdAt || (a.id < b.id ? -1 : 1));
  const active = boards.some((b) => b.id === state.active) ? state.active : boards.at(-1)?.id ?? null;
  return { ...state, boards, active, dirty, synced: returned.map((b) => b.id) };
}

export async function exchange(getState) {
  const deleted = [...getState().deleted];
  for (const id of deleted) await call('DELETE', `/boards/${id}`);
  const before = getState();
  const sent = before.boards.filter((b) => !before.synced.includes(b.id) || before.dirty.includes(b.id));
  const { boards, removed } = await call('POST', '/sync', { boards: sent });
  const now = getState();
  const next = afterSync(now, sent, boards.map(readBoard).filter(Boolean), removed);
  return { ...next, deleted: now.deleted.filter((id) => !deleted.includes(id)) };
}

let loading;
function turnstile() {
  loading ??= new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';
    script.onload = () => resolve(window.turnstile);
    script.onerror = () => {
      loading = undefined;
      script.remove();
      reject(new ApiError('offline', 0));
    };
    document.head.append(script);
  });
  return loading;
}

// Loads only when the sign-in window is first opened.
export async function personCheck(holder) {
  const api = await turnstile();
  let id;
  let token = '';
  id = api.render(holder, {
    sitekey: SITE_KEY,
    theme: 'dark',
    size: 'flexible',
    callback: (t) => { token = t; },
    'expired-callback': () => { token = ''; },
    'error-callback': () => { token = ''; },
  });
  return {
    token: () => token,
    reset() {
      token = '';
      api.reset(id);
    },
  };
}
