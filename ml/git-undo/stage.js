// Toolkit T2, "See changes and undo them": the stage.
// The pure helpers at the top are tested in Node (ml/tests/tk-git-undo.test.mjs); the DOM is only
// touched inside createStage. Every step starts from the scripted history in toolkit-story.js
// (stepState), never from earlier clicks. Every id, score and message in the page's text comes from
// pageValues. All text goes in with textContent.

import { add, commit, diff, restore, checkout, switchTo, revert, status, log } from '../assets/git.js';
import { T2, t2StepState, t2BadId, t2Final, t1Final } from '../assets/toolkit-story.js';
import { fit, meanMiss, parseSettings, THRESHOLD, SETTINGS_GOOD, SETTINGS_FAST, SETTINGS_SHORT } from '../assets/toy-ci.js';
import { createGraphView, renderDiff, renderFiles } from '../assets/graph-view.js';

// ---- the scripted states and what the reader can do -------------------------------------------

export const COUNT = 6;
export const stepState = (i) => t2StepState(i);
export const CONTEXT = 3; // lines of context around a change, as git shows by default

// The buttons of each step, in order.
export const ACTIONS = Object.freeze([
  ['diff-all', 'diff-readme', 'diff-model'],
  ['add-readme', 'add-model', 'commit'],
  ['restore-model'],
  ['checkout', 'switch-main'],
  ['revert'],
  [],
]);

// Step 1 shows one of these (the files git diff covers).
export const DIFF_VIEWS = Object.freeze({ 'diff-all': ['README.md', 'model.py'], 'diff-readme': ['README.md'], 'diff-model': ['model.py'] });

const headId = (s) => ('branch' in s.head ? s.branches[s.head.branch] : s.head.detached);
const headTree = (s) => s.commits[headId(s)].tree;

// The mean miss of a model.py text, from the settings written in it.
export function scoreOf(modelText) {
  const st = parseSettings(modelText);
  return st ? meanMiss(fit(st)) : NaN;
}
export const passes = (score) => Number.isFinite(score) && score < THRESHOLD;

// Commits oldest first (the slider and the score table read left to right, like the graph).
// It follows main, so a look back (HEAD on an older commit) still lists every commit.
export const chain = (s) => log(s, 'main').slice().reverse();

// git diff: working folder against the staging area; git diff --staged: staging area against the last commit.
export function unstagedDiff(s, path) { return diff(s.index[path] ?? '', s.files[path] ?? ''); }
export function stagedDiff(s, path) { return diff(headTree(s)[path] ?? '', s.index[path] ?? ''); }
// What one commit changed in a file (against its first parent).
export function commitDiff(s, id, path) {
  const c = s.commits[id];
  const before = c.parents[0] ? s.commits[c.parents[0]].tree[path] : '';
  return diff(before ?? '', c.tree[path] ?? '');
}
const changed = (rows) => rows.some((r) => r.kind !== 'same');

// Cut a diff down to the changed lines and CONTEXT unchanged lines either side, in separate hunks.
export function hunks(rows, context = CONTEXT) {
  const keep = rows.map(() => false);
  rows.forEach((r, i) => {
    if (r.kind === 'same') return;
    for (let k = Math.max(0, i - context); k <= Math.min(rows.length - 1, i + context); k++) keep[k] = true;
  });
  const out = [];
  let cur = null;
  rows.forEach((r, i) => {
    if (!keep[i]) { cur = null; return; }
    if (!cur) { cur = []; out.push(cur); }
    cur.push(r);
  });
  return out;
}

// The default slider position in step 4: the commit before the bad one.
export const lookDefault = () => chain(stepState(3)).length - 2;

// What the stage holds while the reader clicks: a git state, plus the step's own picks.
export const startOf = (i) => ({ state: stepState(i), view: 'diff-all', look: lookDefault() });

function stagedSet(s) {
  const st = status(s).staged;
  return st.includes('README.md') && st.includes('model.py') ? 'both' : st.includes('model.py') ? 'model.py' : 'README.md';
}
export const commitMessage = (s) => T2.messages[stagedSet(s)];

const lookId = (live) => chain(live.state)[live.look]?.id ?? '';

// The real command a button stands for, as shown beside it.
export function commandFor(live, id) {
  switch (id) {
    case 'diff-all': return 'git diff';
    case 'diff-readme': return 'git diff README.md';
    case 'diff-model': return 'git diff model.py';
    case 'add-readme': return 'git add README.md';
    case 'add-model': return 'git add model.py';
    case 'commit': return `git commit -m "${commitMessage(live.state)}"`;
    case 'restore-model': return 'git restore model.py';
    case 'checkout': return `git checkout ${lookId(live)}`;
    case 'switch-main': return 'git switch main';
    case 'revert': return `git revert ${t2BadId()}`;
    default: return '';
  }
}

// Can the button be pressed? Commands git would refuse stay pressable, so the refusal shows.
export function canAct(live, id) {
  const s = live.state;
  if (id === 'add-readme') return status(s).changed.includes('README.md');
  if (id === 'add-model') return status(s).changed.includes('model.py');
  if (id === 'restore-model') return changed(unstagedDiff(s, 'model.py'));
  if (id === 'switch-main') return 'detached' in s.head;
  return true;
}

// Press a button: {live, command, error?}. On error, live is the input unchanged.
export function act(live, id) {
  const command = commandFor(live, id);
  if (id in DIFF_VIEWS) return { live: { ...live, view: id }, command };
  let r;
  if (id === 'add-readme') r = add(live.state, 'README.md');
  else if (id === 'add-model') r = add(live.state, 'model.py');
  else if (id === 'commit') r = commit(live.state, commitMessage(live.state));
  else if (id === 'restore-model') r = restore(live.state, 'model.py');
  else if (id === 'checkout') r = checkout(live.state, lookId(live));
  else if (id === 'switch-main') r = switchTo(live.state, 'main');
  else if (id === 'revert') r = revert(live.state, t2BadId());
  else return { live, command, error: `unknown action ${id}` };
  if (r.error) return { live, command, error: r.error };
  return { live: { ...live, state: r.state }, command };
}

// Step 4's slider: pick a commit to look at (0 = oldest).
export function pick(live, k) {
  const n = chain(live.state).length;
  return { ...live, look: Math.max(0, Math.min(n - 1, Math.round(k))) };
}

// The status box: git status's lists, in plain words (simplified).
export function statusLines(s) {
  const st = status(s);
  const lines = ['branch' in s.head ? `On branch ${s.head.branch}` : `HEAD detached at ${s.head.detached}`];
  if (st.staged.length) lines.push(`Staged for the next commit: ${st.staged.join(', ')}`);
  if (st.changed.length) lines.push(`Changed, not staged: ${st.changed.join(', ')}`);
  if (st.untracked.length) lines.push(`Untracked: ${st.untracked.join(', ')}`);
  if (!st.staged.length && !st.changed.length && !st.untracked.length) lines.push('nothing to commit, working tree clean');
  return lines;
}

// Step 4's table: every commit with the settings and mean miss of its own model.py.
export function scoreRows(s) {
  const hid = headId(s);
  return chain(s).map((c) => {
    const st = parseSettings(c.tree['model.py']);
    const score = scoreOf(c.tree['model.py']);
    return { id: c.id, message: c.message, steps: st.steps, learningRate: st.learningRate, score, pass: passes(score), head: c.id === hid };
  });
}

// Step 6's table: which undo when.
export const UNDO_TABLE = Object.freeze([
  Object.freeze({ when: 'An unstaged edit you are sure you can lose', command: 'git restore <file>', changes: 'The file goes back to its staged copy. The edit is gone for good.' }),
  Object.freeze({ when: 'A file you staged by mistake', command: 'git restore --staged <file>', changes: 'It is no longer staged. The edit stays in the folder.' }),
  Object.freeze({ when: 'To see an old version', command: 'git checkout <id>, then git switch main', changes: 'Only the folder and HEAD move. The history stays as it is.' }),
  Object.freeze({ when: 'A commit others already have', command: 'git revert <id>', changes: 'A new commit undoes it. The history only grows.' }),
  Object.freeze({ when: 'A commit only you have (with care)', command: 'git reset --hard <id>', changes: 'The branch moves back and drops later commits; unsaved edits are lost too.' }),
]);

// ---- values written into the page ------------------------------------------------------------

export function pageValues() {
  const s0 = stepState(0);
  const s2 = stepState(2);
  const s3 = stepState(3);
  const fin = t2Final();
  const readme = log(s2)[0];
  const bad = s3.commits[t2BadId()];
  const rev = log(fin)[0];
  const modelRows = unstagedDiff(s0, 'model.py');
  const good = scoreOf(log(t1Final())[0].tree['model.py']);
  return {
    'lr-good': String(SETTINGS_GOOD.learningRate),
    'lr-fast': String(SETTINGS_FAST.learningRate),
    'steps-good': String(SETTINGS_GOOD.steps),
    'steps-short': String(SETTINGS_SHORT.steps),
    'readme-id': readme.id,
    'bad-msg': bad.message,
    'bad-id': bad.id,
    'revert-id': rev.id,
    'revert-msg': rev.message,
    'miss-good': good.toFixed(2),
    'miss-fast': scoreOf(s0.files['model.py']).toFixed(2),
    'miss-short': scoreOf(bad.tree['model.py']).toFixed(2),
    'threshold': String(THRESHOLD),
    'n-before': String(log(s3).length),
    'n-after': String(log(fin).length),
    'context': String(CONTEXT),
    'n-start': String(log(t1Final()).length),
    'ignore-id': log(t1Final())[0].id,
    'model-lines': String(modelRows.filter((r) => r.kind !== 'add').length),
    'model-shared': String(modelRows.filter((r) => r.kind === 'same').length),
  };
}

// ---- the stage -------------------------------------------------------------------------------

const STRONG = 'var(--ml-strong, #f1f5f9)';
const MUTED = 'var(--ml-muted, #94a3b8)';
const CYAN = 'var(--ml-cyan, #22d3ee)';
const VIOLET = 'var(--ml-violet, #a78bfa)';
const LINE = 'var(--ml-line, #334155)';
const MONO = 'var(--ml-mono, monospace)';

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  void controls; void reduced;
  const doc = svg.ownerDocument;
  let step = 0;
  let live = startOf(0);

  const filled = pageValues();
  for (const span of doc.querySelectorAll('main.lesson [data-value]')) {
    const val = filled[span.dataset.value];
    if (val !== undefined) span.textContent = val;
  }

  const make = (tag, props = {}, css = {}) => {
    const n = Object.assign(doc.createElement(tag), props);
    Object.assign(n.style, css);
    return n;
  };
  const heading = (text) => make('h3', { textContent: text }, {
    margin: '14px 0 6px', fontFamily: MONO, fontSize: '0.75rem', fontWeight: '600',
    letterSpacing: '0.04em', textTransform: 'uppercase', color: MUTED,
  });
  const btnCss = {
    font: 'inherit', fontFamily: MONO, fontSize: '0.8125rem', padding: '5px 10px', borderRadius: '6px',
    border: `1px solid ${CYAN}`, background: 'transparent', color: CYAN, cursor: 'pointer', textAlign: 'left',
  };
  const boxCss = { listStyle: 'none', margin: '0', padding: '8px 10px', border: `1px solid ${LINE}`, borderRadius: '6px', fontFamily: MONO, fontSize: '0.8125rem' };

  svg.style.display = 'none';
  const host = make('div', { className: 'tk-stage' }, { fontSize: '0.875rem' });
  svg.after(host);

  const bar = make('div', {}, { display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' });
  bar.setAttribute('role', 'group');
  bar.setAttribute('aria-label', 'Commands');
  const again = make('button', { type: 'button', textContent: 'Start this step again' }, { ...btnCss, borderColor: LINE, color: STRONG, fontFamily: 'inherit' });
  again.addEventListener('click', () => { restart(); announce('This step is back at its start.'); });
  const result = make('p', {}, { margin: '8px 0 0', minHeight: '1.4em', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' });

  // Step 4's slider over the commits.
  const lookWrap = make('label', {}, { display: 'flex', flexWrap: 'wrap', gap: '6px 10px', alignItems: 'center', color: MUTED, width: '100%' });
  const slider = make('input', { type: 'range', min: '0', step: '1' }, { flex: '1 1 160px', maxWidth: '320px' });
  const lookOut = make('span', {}, { fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' });
  lookWrap.append('Commit to look at', slider, lookOut);
  slider.addEventListener('input', () => { live = pick(live, Number(slider.value)); refresh(); });

  const extra = make('div');
  const filesHead = heading('Files');
  const filesBox = make('div');
  const statusHead = heading('git status (simplified)');
  const statusBox = make('ul', {}, boxCss);
  statusBox.setAttribute('aria-label', 'git status, simplified');
  const graphHead = heading('Commits, oldest on the left');
  const graphBox = make('div');
  host.append(bar, result, extra, filesHead, filesBox, statusHead, statusBox, graphHead, graphBox);
  const gv = createGraphView(graphBox, { label: 'Commits, oldest on the left' });

  let buttons = {};
  function buildBar() {
    buttons = {};
    const parts = [];
    if (step === 3) parts.push(lookWrap);
    for (const id of ACTIONS[step]) {
      const b = make('button', { type: 'button' }, btnCss);
      b.addEventListener('click', () => press(id));
      buttons[id] = b;
      parts.push(b);
    }
    if (ACTIONS[step].length && step !== 0) parts.push(again);
    bar.replaceChildren(...parts);
    bar.hidden = !parts.length;
  }

  function refreshBar() {
    for (const [id, b] of Object.entries(buttons)) {
      b.textContent = commandFor(live, id);
      b.disabled = !canAct(live, id);
      Object.assign(b.style, b.disabled ? { opacity: '0.45', cursor: 'default' } : { opacity: '1', cursor: 'pointer' });
      if (id in DIFF_VIEWS) {
        const on = live.view === id;
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
        Object.assign(b.style, { background: on ? CYAN : 'transparent', color: on ? 'var(--ml-bg, #0f172a)' : CYAN });
      }
    }
    if (step === 3) {
      const rows = chain(live.state);
      slider.max = String(rows.length - 1);
      slider.value = String(live.look);
      const c = rows[live.look];
      const text = `${c.id} ${c.message}`;
      lookOut.textContent = text;
      slider.setAttribute('aria-valuetext', text);
    }
  }

  function press(id) {
    const r = act(live, id);
    if (r.error) {
      result.textContent = `${r.command}: refused, ${r.error}`;
      result.style.color = VIOLET;
      announce(`${r.command} was refused: ${r.error}.`);
    } else {
      live = r.live;
      result.textContent = id in DIFF_VIEWS ? `${r.command}: showing the changes not yet staged` : `${r.command}: done`;
      result.style.color = STRONG;
      announce(`${r.command}: done. ${statusLines(live.state).join('. ')}.`);
    }
    refresh();
    // Keep focus on the pressed button, or the next one that can still be pressed.
    const b = buttons[id];
    if (b && !b.disabled) b.focus();
    else {
      const next = Object.values(buttons).find((x) => !x.disabled) || (again.isConnected ? again : null);
      if (next) next.focus();
    }
  }

  // A labelled diff, cut into hunks; each hunk gets a "lines a to b" line above it.
  function diffBlock(title, rows) {
    const box = make('section');
    box.append(heading(title));
    const parts = hunks(rows);
    if (!parts.length) {
      const empty = make('div');
      renderDiff(empty, [], { label: title });
      box.append(empty);
      return box;
    }
    for (const h of parts) {
      const nums = h.map((r) => r.bLine ?? r.aLine);
      box.append(make('p', { textContent: `lines ${Math.min(...nums)} to ${Math.max(...nums)}` }, { margin: '4px 0 2px', color: MUTED, fontSize: '0.75rem', fontFamily: MONO }));
      const d = make('div');
      renderDiff(d, h, { label: `${title}, lines ${Math.min(...nums)} to ${Math.max(...nums)}` });
      box.append(d);
    }
    return box;
  }

  function drawExtra() {
    const s = live.state;
    const nodes = [];
    if (step === 0) {
      for (const p of DIFF_VIEWS[live.view]) nodes.push(diffBlock(`git diff: ${p}`, unstagedDiff(s, p)));
    } else if (step === 1) {
      const files = ['README.md', 'model.py'];
      const st = files.filter((p) => changed(stagedDiff(s, p)));
      const un = files.filter((p) => changed(unstagedDiff(s, p)));
      const grid = make('div', {}, { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '0 12px' });
      const col = (title, list, fn) => {
        const c = make('div', {}, { minWidth: '0' });
        if (!list.length) c.append(diffBlock(title, []));
        for (const p of list) c.append(diffBlock(`${title}: ${p}`, fn(s, p)));
        return c;
      };
      grid.append(col('Staged (git diff --staged)', st, stagedDiff), col('Not staged (git diff)', un, unstagedDiff));
      nodes.push(grid);
    } else if (step === 2) {
      nodes.push(diffBlock('git diff: model.py', unstagedDiff(s, 'model.py')));
    } else if (step === 3) {
      nodes.push(heading('Each commit\'s model.py and its mean miss'));
      const ul = make('ul', {}, { listStyle: 'none', margin: '0', padding: '0', display: 'grid', gap: '4px' });
      ul.setAttribute('aria-label', 'Mean miss of each commit, oldest first');
      scoreRows(s).forEach((r, k) => {
        const li = make('li', {}, {
          display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: '0 10px', padding: '4px 8px',
          border: `1px ${r.pass ? 'solid' : 'dashed'} ${k === live.look ? CYAN : LINE}`, borderRadius: '6px',
          fontFamily: MONO, fontSize: '0.8125rem',
        });
        const left = `${r.head ? 'HEAD ' : ''}${r.id} ${r.message}`;
        const right = `STEPS = ${r.steps} · mean miss ${r.score.toFixed(2)} ${r.pass ? '✓ tests pass' : '✗ tests fail'}`;
        li.append(make('span', { textContent: left }, { color: r.head ? STRONG : 'inherit', fontWeight: r.head ? '600' : '400', overflowWrap: 'anywhere' }),
          make('span', { textContent: right }, { color: r.pass ? MUTED : VIOLET }));
        ul.append(li);
      });
      nodes.push(ul);
    } else if (step === 4) {
      const bad = t2BadId();
      nodes.push(diffBlock(`What ${bad} changed: model.py`, commitDiff(s, bad, 'model.py')));
      const top = log(s)[0];
      if (top.id !== bad) nodes.push(diffBlock(`What ${top.id} changed: model.py`, commitDiff(s, top.id, 'model.py')));
      const score = scoreOf(top.tree['model.py']);
      nodes.push(make('p', { textContent: `Newest commit on main: ${top.id}, mean miss ${score.toFixed(2)} ${passes(score) ? '✓ tests pass' : '✗ tests fail'}` },
        { margin: '10px 0 0', fontFamily: MONO, fontSize: '0.8125rem', color: passes(score) ? STRONG : VIOLET, overflowWrap: 'anywhere' }));
    } else {
      nodes.push(heading('Which undo when'));
      const ul = make('ul', {}, { listStyle: 'none', margin: '0', padding: '0', display: 'grid', gap: '6px' });
      ul.setAttribute('aria-label', 'Which undo when');
      for (const r of UNDO_TABLE) {
        const li = make('li', {}, { padding: '6px 10px', border: `1px solid ${LINE}`, borderRadius: '6px' });
        li.append(make('div', { textContent: r.when }, { color: STRONG, fontWeight: '600' }),
          make('div', { textContent: r.command }, { fontFamily: MONO, fontSize: '0.8125rem', color: CYAN, overflowWrap: 'anywhere' }),
          make('div', { textContent: r.changes }, { color: MUTED, fontSize: '0.8125rem' }));
        ul.append(li);
      }
      nodes.push(ul);
    }
    extra.replaceChildren(...nodes);
  }

  function refresh() {
    const last = step === 5;
    for (const n of [result, filesHead, filesBox, statusHead, statusBox]) n.hidden = last;
    refreshBar();
    drawExtra();
    if (!last) {
      renderFiles(filesBox, live.state, { status: status(live.state) });
      statusBox.replaceChildren(...statusLines(live.state).map((t) => make('li', { textContent: t })));
    }
    gv.draw(live.state);
    gv.select(headId(live.state));
  }

  function restart() {
    live = startOf(step);
    result.textContent = '';
    refresh();
  }

  return {
    count: COUNT,
    show(i) {
      step = i;
      live = startOf(i);
      result.textContent = '';
      buildBar();
      refresh();
    },
  };
}
