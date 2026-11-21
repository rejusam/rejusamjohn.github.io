// Toolkit T3, "Branches: try ideas safely": the stage.
// The pure helpers at the top are tested in Node (ml/tests/tk-git-branches.test.mjs); the DOM is
// only touched inside createStage. Every step starts from the scripted history in toolkit-story.js
// (stepState), never from earlier clicks. Every id, score and message in the page's text comes from
// pageValues. All text goes in with textContent.

import { add, commit, edit, switchTo, branch, deleteBranch, merge, status, log } from '../assets/git.js';
import {
  T3, T3_BRANCH, STEPS_MORE, MODEL_MORE, t3StepState, t3MovedBefore, t3MovedMerged, t2Final,
} from '../assets/toolkit-story.js';
import { fit, meanMiss, parseSettings, THRESHOLD, SETTINGS_GOOD } from '../assets/toy-ci.js';
import { createGraphView, renderFiles } from '../assets/graph-view.js';

// ---- the scripted states and what the reader can do -------------------------------------------

export const COUNT = 5;
export const stepState = (i) => t3StepState(i);

// Step 4's two histories: main has not moved (a fast-forward), or main moved on (a merge commit).
export const VARIANTS = Object.freeze([
  Object.freeze({ id: 'ff', label: 'main has not moved' }),
  Object.freeze({ id: 'moved', label: 'main moved on' }),
]);
// The state a step starts from, for a step 4 variant (other steps have only one).
export const variantState = (i, variant = 'ff') => (i === 3 && variant === 'moved' ? t3MovedBefore() : stepState(i));

// The buttons of each step, in order.
export const ACTIONS = Object.freeze([
  ['branch', 'switch-branch'],
  ['switch-create', 'edit-steps', 'add-model', 'commit-more'],
  ['switch-main', 'switch-branch'],
  ['merge'],
  ['delete'],
]);

// Buttons that stand for an edit in your editor, not a git command.
export const EDIT_LABEL = Object.freeze({ 'edit-steps': `Edit model.py: STEPS = ${STEPS_MORE}` });

const headId = (s) => ('branch' in s.head ? s.branches[s.head.branch] : s.head.detached);

// The mean miss of a model.py text, from the settings written in it.
export function scoreOf(modelText) {
  const st = parseSettings(modelText);
  return st ? meanMiss(fit(st)) : NaN;
}
export const passes = (score) => Number.isFinite(score) && score < THRESHOLD;

// What the stage holds while the reader clicks: a git state and the step 4 history picked.
export const startOf = (i, variant = 'ff') => ({ state: variantState(i, variant), variant });

// The real command a button stands for, as shown beside it ('' for an edit, which is not git).
export function commandFor(live, id) {
  switch (id) {
    case 'branch': return `git branch ${T3_BRANCH}`;
    case 'switch-branch': return `git switch ${T3_BRANCH}`;
    case 'switch-create': return `git switch -c ${T3_BRANCH}`;
    case 'edit-steps': return '';
    case 'add-model': return 'git add model.py';
    case 'commit-more': return `git commit -m "${T3.more}"`;
    case 'switch-main': return 'git switch main';
    case 'merge': return `git merge ${T3_BRANCH}`;
    case 'delete': return `git branch -d ${T3_BRANCH}`;
    default: return '';
  }
}
export const labelFor = (live, id) => commandFor(live, id) || EDIT_LABEL[id] || id;

const onBranch = (s, name) => 'branch' in s.head && s.head.branch === name;
const hasBranch = (s, name) => Object.hasOwn(s.branches, name);

// Can the button be pressed? Commands git would refuse stay pressable, so the refusal shows.
export function canAct(live, id) {
  const s = live.state;
  if (id === 'switch-branch') return hasBranch(s, T3_BRANCH) && !onBranch(s, T3_BRANCH);
  if (id === 'switch-main') return !onBranch(s, 'main');
  if (id === 'edit-steps') return s.files['model.py'] !== MODEL_MORE;
  if (id === 'add-model') return status(s).changed.includes('model.py');
  if (id === 'delete') return hasBranch(s, T3_BRANCH);
  return true;
}

// Press a button: {live, command, kind?, error?}. On error, live is the input unchanged.
// `kind` is a merge's outcome: 'fast-forward', 'merge' or 'up to date'.
export function act(live, id) {
  const command = commandFor(live, id);
  const s = live.state;
  let r;
  if (id === 'branch') r = branch(s, T3_BRANCH);
  else if (id === 'switch-branch') r = switchTo(s, T3_BRANCH);
  else if (id === 'switch-create') r = switchTo(s, T3_BRANCH, { create: true });
  else if (id === 'edit-steps') r = edit(s, 'model.py', MODEL_MORE);
  else if (id === 'add-model') r = add(s, 'model.py');
  else if (id === 'commit-more') r = commit(s, T3.more);
  else if (id === 'switch-main') r = switchTo(s, 'main');
  else if (id === 'merge') r = merge(s, T3_BRANCH);
  else if (id === 'delete') r = deleteBranch(s, T3_BRANCH);
  else return { live, command, error: `unknown action ${id}` };
  if (r.error) return { live, command, error: r.error };
  const out = { live: { ...live, state: r.state }, command };
  if (r.kind) out.kind = r.kind;
  return out;
}

// Step 4's menu: start the step again on the other history.
export const pickVariant = (variant) => startOf(3, variant);

// The line printed after a press, in plain words.
export function resultText(r) {
  if (r.error) return `${r.command}: refused, ${r.error}`;
  if (r.kind === 'fast-forward') return `${r.command}: fast-forward, main now points at ${headId(r.live.state)}; no new commit`;
  if (r.kind === 'merge') return `${r.command}: made the merge commit ${headId(r.live.state)}, with two parents`;
  if (r.kind === 'up to date') return `${r.command}: already up to date, nothing to merge`;
  return `${r.command || EDIT_LABEL[r.id] || ''}: done`;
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

// What `git branch` lists: every branch in name order, the current one marked with *.
export function branchList(s) {
  return Object.keys(s.branches).sort().map((n) => `${onBranch(s, n) ? '*' : ' '} ${n}`);
}

// The folder's model.py: its STEPS and mean miss.
export function folderLine(s) {
  const text = s.files['model.py'];
  const st = parseSettings(text);
  const score = scoreOf(text);
  return `In the folder: model.py has STEPS = ${st.steps}, mean miss ${score.toFixed(2)}`;
}

// The commits this lesson adds, with the commit it starts from: oldest first, each with the STEPS
// and mean miss of its own model.py and the branch labels on it.
export function scoreRows(s) {
  const startId = log(t2Final())[0].id;
  const old = new Set(log(t2Final()).map((c) => c.id));
  const seen = new Map();
  for (const name of Object.keys(s.branches)) for (const c of log(s, name)) seen.set(c.id, c);
  const rows = [...seen.values()].filter((c) => !old.has(c.id) || c.id === startId);
  const depth = (c) => log(s, c.id).length;
  rows.sort((x, y) => depth(x) - depth(y) || (x.id < y.id ? -1 : 1));
  const hid = headId(s);
  return rows.map((c) => {
    const st = parseSettings(c.tree['model.py']);
    const score = scoreOf(c.tree['model.py']);
    const labels = Object.keys(s.branches).sort().filter((n) => s.branches[n] === c.id);
    return { id: c.id, message: c.message, steps: st.steps, score, pass: passes(score), labels, head: c.id === hid, parents: c.parents };
  });
}

// Step 5's naming habits: names that say what the branch tries, and names that say nothing.
export const NAMES = Object.freeze({
  good: Object.freeze([T3_BRANCH, 'fix-slope-test', 'add-csv-export']),
  vague: Object.freeze(['test', 'my-branch', 'new-stuff']),
});

// ---- values written into the page ------------------------------------------------------------

export function pageValues() {
  const start = log(stepState(0))[0];
  const more = log(stepState(2))[0];
  const keep = log(stepState(3), T3_BRANCH)[0];
  const moved = log(t3MovedBefore())[0];
  const mergeCommit = log(t3MovedMerged())[0];
  return {
    'start-id': start.id,
    'more-id': more.id,
    'keep-id': keep.id,
    'moved-id': moved.id,
    'merge-id': mergeCommit.id,
    'merge-msg': mergeCommit.message,
    'steps-good': String(SETTINGS_GOOD.steps),
    'steps-more': String(STEPS_MORE),
    'miss-good': scoreOf(start.tree['model.py']).toFixed(2),
    'miss-more': scoreOf(more.tree['model.py']).toFixed(2),
    'threshold': String(THRESHOLD),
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

  // Step 4's history menu.
  const menuWrap = make('label', {}, { display: 'flex', flexWrap: 'wrap', gap: '6px 10px', alignItems: 'center', color: MUTED, width: '100%' });
  const menu = make('select', {}, { font: 'inherit', fontSize: '0.8125rem', padding: '4px 6px', borderRadius: '6px', border: `1px solid ${LINE}`, background: 'var(--ml-bg, #0f172a)', color: STRONG });
  for (const v of VARIANTS) menu.append(make('option', { value: v.id, textContent: v.label }));
  menuWrap.append('History', menu);
  menu.addEventListener('change', () => {
    live = pickVariant(menu.value);
    result.textContent = '';
    refresh();
    announce(`History: ${VARIANTS.find((v) => v.id === live.variant).label}. ${statusLines(live.state).join('. ')}.`);
  });

  const folder = make('p', {}, { margin: '10px 0 0', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' });
  const extra = make('div');
  const filesHead = heading('Files');
  const filesBox = make('div');
  const statusHead = heading('git status (simplified)');
  const statusBox = make('ul', {}, boxCss);
  statusBox.setAttribute('aria-label', 'git status, simplified');
  const branchHead = heading('git branch');
  const branchBox = make('ul', {}, { ...boxCss, whiteSpace: 'pre' });
  branchBox.setAttribute('aria-label', 'Branches, the current one marked with a star');
  const graphHead = heading('Commits, oldest on the left');
  const graphBox = make('div');
  host.append(bar, result, folder, graphHead, graphBox, extra, filesHead, filesBox, statusHead, statusBox, branchHead, branchBox);
  const gv = createGraphView(graphBox, { label: 'Commits, oldest on the left' });

  let buttons = {};
  function buildBar() {
    buttons = {};
    const parts = [];
    if (step === 3) parts.push(menuWrap);
    for (const id of ACTIONS[step]) {
      const b = make('button', { type: 'button' }, btnCss);
      if (EDIT_LABEL[id]) b.title = 'An edit you make in your editor, not a git command';
      b.addEventListener('click', () => press(id));
      buttons[id] = b;
      parts.push(b);
    }
    parts.push(again);
    bar.replaceChildren(...parts);
  }

  function refreshBar() {
    for (const [id, b] of Object.entries(buttons)) {
      b.textContent = labelFor(live, id);
      b.disabled = !canAct(live, id);
      Object.assign(b.style, b.disabled ? { opacity: '0.45', cursor: 'default' } : { opacity: '1', cursor: 'pointer' });
    }
    if (step === 3) menu.value = live.variant;
  }

  function press(id) {
    const r = act(live, id);
    const line = resultText({ ...r, id });
    if (r.error) {
      result.style.color = VIOLET;
      announce(`${r.command} was refused: ${r.error}.`);
    } else {
      live = r.live;
      result.style.color = STRONG;
      announce(`${line}. ${statusLines(live.state).join('. ')}.`);
    }
    result.textContent = line;
    refresh();
    // Keep focus on the pressed button, or the next one that can still be pressed.
    const b = buttons[id];
    if (b && !b.disabled) b.focus();
    else {
      const next = Object.values(buttons).find((x) => !x.disabled) || again;
      next.focus();
    }
  }

  function drawExtra() {
    const s = live.state;
    const nodes = [];
    if (step === 1 || step === 2 || step === 3) {
      nodes.push(heading('Each commit\'s model.py and its mean miss'));
      const ul = make('ul', {}, { listStyle: 'none', margin: '0', padding: '0', display: 'grid', gap: '4px' });
      ul.setAttribute('aria-label', 'Mean miss of each commit, oldest first');
      for (const r of scoreRows(s)) {
        const li = make('li', {}, {
          display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: '0 10px', padding: '4px 8px',
          border: `1px ${r.pass ? 'solid' : 'dashed'} ${r.head ? CYAN : LINE}`, borderRadius: '6px',
          fontFamily: MONO, fontSize: '0.8125rem',
        });
        const tags = r.labels.length ? ` (${r.labels.join(', ')})` : '';
        const left = `${r.head ? 'HEAD ' : ''}${r.id}${tags} ${r.message}`;
        const right = `STEPS = ${r.steps} · mean miss ${r.score.toFixed(2)} ${r.pass ? '✓ tests pass' : '✗ tests fail'}`;
        li.append(make('span', { textContent: left }, { color: r.head ? STRONG : 'inherit', fontWeight: r.head ? '600' : '400', overflowWrap: 'anywhere' }),
          make('span', { textContent: right }, { color: r.pass ? MUTED : VIOLET }));
        ul.append(li);
      }
      nodes.push(ul);
    } else if (step === 4) {
      nodes.push(heading('Branch names'));
      const grid = make('div', {}, { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '8px' });
      const col = (title, list, mark) => {
        const c = make('ul', {}, { ...boxCss, display: 'grid', gap: '2px' });
        c.setAttribute('aria-label', title);
        c.append(make('li', { textContent: title }, { fontFamily: 'inherit', color: MUTED }));
        for (const n of list) c.append(make('li', { textContent: `${mark} ${n}` }));
        return c;
      };
      grid.append(col('Say what they try', NAMES.good, '✓'), col('Say nothing later', NAMES.vague, '✗'));
      nodes.push(grid);
    }
    extra.replaceChildren(...nodes);
  }

  function refresh() {
    const s = live.state;
    refreshBar();
    folder.textContent = folderLine(s);
    drawExtra();
    const files = step === 1;
    filesHead.hidden = !files;
    filesBox.hidden = !files;
    if (files) renderFiles(filesBox, s, { status: status(s) });
    statusBox.replaceChildren(...statusLines(s).map((t) => make('li', { textContent: t })));
    branchBox.replaceChildren(...branchList(s).map((t) => make('li', { textContent: t })));
    gv.draw(s);
    gv.select(headId(s));
  }

  function restart() {
    live = startOf(step, live.variant);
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
