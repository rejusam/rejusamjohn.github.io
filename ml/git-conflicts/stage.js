// Toolkit T4, "Merge conflicts": the stage.
// The pure helpers at the top are tested in Node (ml/tests/tk-git-conflicts.test.mjs); the DOM is
// only touched inside createStage. Every step starts from the scripted history in toolkit-story.js
// (stepState), never from earlier clicks. Every id, score and message in the page's text comes from
// pageValues. All text goes in with textContent.

import { commit, merge, add, deleteBranch, status, log, diff, merge3 } from '../assets/git.js';
import {
  T4_SIDE, T4_BRANCH, T4_CHOICES, t4StepState, t4CleanMerged, t4Edited, t4Resolved, t3Final,
} from '../assets/toolkit-story.js';
import { fit, meanMiss, parseSettings, THRESHOLD, SETTINGS_GOOD, SETTINGS_FAST } from '../assets/toy-ci.js';
import { createGraphView } from '../assets/graph-view.js';

// ---- the scripted states and what the reader can do -------------------------------------------

export const COUNT = 5;
export const stepState = (i) => t4StepState(i);

// The buttons of each step, in order.
export const ACTIONS = Object.freeze([
  ['merge-side'],
  ['merge'],
  ['add-model', 'commit-merge'],
  ['commit-merge'],
  ['delete'],
]);

// Step 3's menu: which lines to keep in place of the conflict block.
export const CHOICES = Object.freeze([
  Object.freeze({ id: 'ours', label: 'main\'s line (HEAD)' }),
  Object.freeze({ id: 'theirs', label: `${T4_BRANCH}'s line` }),
  Object.freeze({ id: 'both', label: 'both lines, one after the other' }),
]);
if (CHOICES.map((c) => c.id).join() !== T4_CHOICES.join()) throw new Error('T4 choices out of step with the story');

const headId = (s) => ('branch' in s.head ? s.branches[s.head.branch] : s.head.detached);
const MARKER = /^(<<<<<<< |=======$|>>>>>>> )/;
export const hasMarkers = (text) => String(text).split('\n').some((l) => MARKER.test(l));

// The mean miss of a model.py text, from the settings Python would use (the last assignment of each
// name). A file with conflict markers does not run at all, so it has no score.
export function scoreOf(modelText) {
  if (hasMarkers(modelText)) return NaN;
  const st = parseSettings(modelText);
  return st ? meanMiss(fit(st)) : NaN;
}
export const passes = (score) => Number.isFinite(score) && score < THRESHOLD;

// What the stage holds while the reader clicks: a git state and the step 3 choice (null until the
// reader picks; step 3 then starts with that choice already written into the folder).
export const startOf = (i, choice = null) => ({ state: i === 2 && choice ? t4Edited(choice) : stepState(i), choice });

export function commandFor(live, id) {
  switch (id) {
    case 'merge-side': return `git merge ${T4_SIDE}`;
    case 'merge': return `git merge ${T4_BRANCH}`;
    case 'add-model': return 'git add model.py';
    case 'commit-merge': return 'git commit --no-edit';
    case 'delete': return `git branch -d ${T4_BRANCH}`;
    default: return '';
  }
}
export const labelFor = (live, id) => commandFor(live, id) || id;

// Why a button is off, when the page (not git) keeps it off.
export function offReason(live, id) {
  const s = live.state;
  if (id === 'add-model' && s.conflict && s.conflict.paths.includes('model.py') && hasMarkers(s.files['model.py'])) {
    return 'Off until you pick in the Keep menu: real git would stage the conflict markers too.';
  }
  return '';
}

// Can the button be pressed? Commands git would refuse stay pressable, so the refusal shows. One
// exception: real git would stage a file that still holds markers, so the page keeps git add off
// until a pick in the menu (and says why: offReason).
export function canAct(live, id) {
  const s = live.state;
  if (id === 'add-model') return Boolean(s.conflict && s.conflict.paths.includes('model.py') && !hasMarkers(s.files['model.py']));
  if (id === 'delete') return Object.hasOwn(s.branches, T4_BRANCH);
  if (id === 'commit-merge') return Boolean(s.conflict);
  return true;
}

// Press a button: {live, command, kind?, error?}. On error, live is the input unchanged.
export function act(live, id) {
  const command = commandFor(live, id);
  const s = live.state;
  let r;
  if (id === 'merge-side') r = merge(s, T4_SIDE);
  else if (id === 'merge') r = merge(s, T4_BRANCH);
  else if (id === 'add-model') r = add(s, 'model.py');
  else if (id === 'commit-merge') r = commit(s);
  else if (id === 'delete') r = deleteBranch(s, T4_BRANCH);
  else return { live, command, error: `unknown action ${id}` };
  if (r.error) return { live, command, error: r.error };
  const out = { live: { ...live, state: r.state }, command };
  if (r.kind) out.kind = r.kind;
  return out;
}

// Step 3's menu: edit model.py in the folder with that choice (git.js edit()). The conflict stays
// open until git add. Picking after git add (or after the commit) starts the step again from the
// conflict, so `undone` says what had to be undone.
export function pickChoice(choice, from = startOf(2)) {
  const was = from.state;
  const undone = !was.conflict ? 'commit' : was.conflict.paths.length ? '' : 'add';
  return { live: startOf(2, choice), undone };
}
export function pickText(r) {
  const label = CHOICES.find((c) => c.id === r.live.choice).label;
  const tail = r.undone === 'add' ? ' git add undone; press it again.'
    : r.undone === 'commit' ? ' git add and the merge commit undone; press git add again.' : '';
  return `model.py edited: kept ${label}.${tail}`;
}

export function resultText(r) {
  if (r.error) return `${r.command}: refused, ${r.error}`;
  const s = r.live.state;
  if (r.kind === 'merge') return `${r.command}: no conflict; made the merge commit ${headId(s)}, with two parents`;
  if (r.kind === 'conflict') return `${r.command}: conflict in ${s.conflict.paths.join(', ')}; no commit made yet`;
  if (r.kind === 'up to date') return `${r.command}: already up to date, nothing to merge`;
  if (r.command === 'git commit --no-edit') return `${r.command}: made the merge commit ${headId(s)}, with two parents`;
  if (r.command === 'git add model.py') return `${r.command}: model.py marked as resolved`;
  return `${r.command}: done`;
}

// The status box: git status in plain words (simplified).
export function statusLines(s) {
  const st = status(s);
  const lines = [`On branch ${s.head.branch}`];
  if (s.conflict && st.conflicted.length) {
    lines.push('In the middle of a merge: fix the conflicts, then git add and git commit');
    lines.push(`Unmerged, both modified: ${st.conflicted.join(', ')}`);
  } else if (s.conflict) {
    lines.push('All conflicts fixed, still merging: git commit finishes the merge');
  }
  if (st.staged.length) lines.push(`Staged for the next commit: ${st.staged.join(', ')}`);
  if (st.changed.length) lines.push(`Changed, not staged: ${st.changed.join(', ')}`);
  if (!s.conflict && !st.staged.length && !st.changed.length && !st.untracked.length) lines.push('nothing to commit, working tree clean');
  return lines;
}

export function branchList(s) {
  return Object.keys(s.branches).sort().map((n) => `${s.head.branch === n ? '*' : ' '} ${n}`);
}

// The folder's model.py: its settings and mean miss, or why it has none.
export function folderLine(s) {
  const text = s.files['model.py'];
  if (hasMarkers(text)) return 'In the folder: model.py holds conflict markers, so Python cannot run it until they are gone';
  const st = parseSettings(text);
  const score = scoreOf(text);
  return `In the folder: model.py has LEARNING_RATE = ${st.learningRate}, STEPS = ${st.steps}; mean miss ${score.toFixed(2)} ${passes(score) ? '✓ tests pass' : '✗ tests fail'}`;
}

// The newest commit both main and `other` reach: where the two sides started.
export function baseId(s, other) {
  const mine = new Set(log(s, 'main').map((c) => c.id));
  const hit = log(s, other).find((c) => mine.has(c.id));
  return hit ? hit.id : null;
}

// The three-way view of merging `other` into main: for every file either side changed since the
// base, the lines each side removed (−) and added (+), and what git does with the file.
export function threeWay(s, other) {
  const base = s.commits[baseId(s, other)].tree;
  const ours = s.commits[s.branches.main].tree;
  const theirs = s.commits[s.branches[other]].tree;
  const paths = [...new Set([...Object.keys(base), ...Object.keys(ours), ...Object.keys(theirs)])].sort();
  const changes = (a, b) => diff(a ?? '', b ?? '').filter((r) => r.kind !== 'same').map((r) => `${r.kind === 'del' ? '−' : '+'} ${r.text || '(blank line)'}`);
  const rows = [];
  for (const p of paths) {
    const o = changes(base[p], ours[p]), t = changes(base[p], theirs[p]);
    if (!o.length && !t.length) continue;
    let outcome;
    if (!o.length) outcome = `only ${other} changed it: git takes the lines from ${other}`;
    else if (!t.length) outcome = 'only main changed it: git keeps main\'s lines';
    else if (merge3(base[p] ?? '', ours[p] ?? '', theirs[p] ?? '').clean) outcome = 'both changed it, on different lines: git combines them';
    else outcome = 'both changed the same line: conflict, git stops and asks you';
    rows.push({ path: p, ours: o, theirs: t, outcome });
  }
  return rows;
}

// The lines of `text` from the first conflict marker to the last, exactly as written in the file.
export function markerBlock(text) {
  const lines = String(text).split('\n');
  const a = lines.findIndex((l) => l.startsWith('<<<<<<< '));
  const b = lines.findIndex((l) => l.startsWith('>>>>>>> '));
  return a < 0 || b < 0 ? '' : lines.slice(a, b + 1).join('\n');
}

// The stretch of model.py around the LEARNING_RATE / STEPS lines (one line either side), numbered
// from 1: what the stage shows of the file.
export function excerpt(text) {
  const lines = String(text).split('\n');
  const a = lines.findIndex((l) => l.startsWith('<<<<<<< ') || l.startsWith('LEARNING_RATE'));
  let b = lines.findIndex((l) => l.startsWith('STEPS'));
  if (a < 0 || b < 0) return [];
  b = Math.min(lines.length - 1, b + 1);
  return lines.slice(Math.max(0, a - 1), b + 1).map((t, k) => ({ n: Math.max(0, a - 1) + k + 1, text: t, marker: MARKER.test(t) }));
}

// Step 3: what a choice leaves in model.py, the setting Python reads and its score.
export function choiceOutcome(choice) {
  const text = t4Resolved(choice).files['model.py'];
  const st = parseSettings(text);
  const score = scoreOf(text);
  const rates = text.split('\n').filter((l) => l.startsWith('LEARNING_RATE'));
  return { choice, text, rates, learningRate: st.learningRate, score, pass: passes(score) };
}
export function choiceLine(choice) {
  const o = choiceOutcome(choice);
  const which = o.rates.length > 1 ? 'Python keeps the later line, so it runs with' : 'Python runs with';
  return `${which} LEARNING_RATE = ${o.learningRate}: mean miss ${o.score.toFixed(2)} ${o.pass ? '✓ tests pass' : '✗ tests fail'}`;
}

// Step 4: the merge commit and its parents.
export function parentsLines(s) {
  const c = s.commits[headId(s)];
  if (c.parents.length < 2) return ['No merge commit yet: press git commit --no-edit.'];
  const where = (id) => Object.keys(s.branches).filter((n) => n !== 'main' && s.branches[n] === id);
  return [
    `Merge commit ${c.id}: ${c.message}`,
    `Parent 1: ${c.parents[0]} (main before the merge)`,
    `Parent 2: ${c.parents[1]} (${where(c.parents[1]).join(', ') || T4_BRANCH})`,
  ];
}

// ---- values written into the page ------------------------------------------------------------

export function pageValues() {
  const top = (s, ref) => log(s, ref)[0];
  const s0 = stepState(0), s1 = stepState(1), done = stepState(4);
  const fmt = (c) => scoreOf(t4Resolved(c).files['model.py']).toFixed(2);
  return {
    'start-id': top(t3Final()).id,
    'side-id': top(s0, T4_SIDE).id,
    'readme-id': top(s0, 'main').id,
    'merge1-id': top(t4CleanMerged()).id,
    'fast-id': top(s1, T4_BRANCH).id,
    'rate-id': top(s1, 'main').id,
    'merge2-id': top(done).id,
    'merge-msg': top(done).message,
    'lr-good': String(SETTINGS_GOOD.learningRate),
    'lr-fast': String(SETTINGS_FAST.learningRate),
    'miss-ours': fmt('ours'),
    'miss-theirs': fmt('theirs'),
    'miss-both': fmt('both'),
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

  // Step 3's menu.
  const menuWrap = make('label', {}, { display: 'flex', flexWrap: 'wrap', gap: '6px 10px', alignItems: 'center', color: MUTED, width: '100%' });
  const menu = make('select', {}, { font: 'inherit', fontSize: '0.8125rem', padding: '4px 6px', borderRadius: '6px', border: `1px solid ${LINE}`, background: 'var(--ml-bg, #0f172a)', color: STRONG, maxWidth: '100%' });
  for (const c of CHOICES) menu.append(make('option', { value: c.id, textContent: c.label }));
  menuWrap.append('Keep', menu);
  menu.prepend(make('option', { value: '', textContent: 'pick a version…', disabled: true }));
  menu.addEventListener('change', () => {
    const r = pickChoice(menu.value, live);
    live = r.live;
    result.style.color = STRONG;
    result.textContent = pickText(r);
    refresh();
    announce(`${pickText(r)} ${choiceLine(live.choice)}. ${statusLines(live.state).join('. ')}.`);
  });

  const folder = make('p', {}, { margin: '10px 0 0', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' });
  const extra = make('div');
  const statusHead = heading('git status (simplified)');
  const statusBox = make('ul', {}, boxCss);
  statusBox.setAttribute('aria-label', 'git status, simplified');
  const branchHead = heading('git branch');
  const branchBox = make('ul', {}, { ...boxCss, whiteSpace: 'pre' });
  branchBox.setAttribute('aria-label', 'Branches, the current one marked with a star');
  const graphHead = heading('Commits, oldest on the left');
  const graphBox = make('div');
  host.append(bar, result, folder, extra, graphHead, graphBox, statusHead, statusBox, branchHead, branchBox);
  const gv = createGraphView(graphBox, { label: 'Commits, oldest on the left' });

  let buttons = {};
  // The reason a button is off, read out with it (aria-describedby); not shown on screen.
  const offNote = make('span', { id: 'tk-off-reason', hidden: true });
  host.append(offNote);
  function buildBar() {
    buttons = {};
    const parts = [];
    if (step === 2) parts.push(menuWrap);
    for (const id of ACTIONS[step]) {
      const b = make('button', { type: 'button' }, btnCss);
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
      const why = b.disabled ? offReason(live, id) : '';
      if (why) {
        offNote.textContent = why;
        b.setAttribute('aria-describedby', offNote.id);
      } else b.removeAttribute('aria-describedby');
    }
    if (step === 2) menu.value = live.choice || '';
  }

  function press(id) {
    const r = act(live, id);
    const line = resultText(r);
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
    const b = buttons[id];
    if (b && !b.disabled) b.focus();
    else {
      const next = Object.values(buttons).find((x) => !x.disabled) || (step === 2 ? menu : again);
      next.focus();
    }
  }

  // A file excerpt as numbered lines; marker lines are marked by text (the markers themselves) and
  // by weight. The box scrolls sideways inside itself on narrow screens.
  function codeBox(rows, label) {
    const pre = make('pre', { className: 'code-out' }, { maxHeight: 'none', whiteSpace: 'pre' });
    pre.setAttribute('aria-label', label);
    pre.tabIndex = 0;
    for (const r of rows) {
      const line = make('span', {}, { display: 'block', color: r.marker ? VIOLET : 'inherit', fontWeight: r.marker ? '600' : '400' });
      line.append(make('span', { textContent: `${String(r.n).padStart(2, ' ')}  ` }, { color: MUTED }), r.text);
      pre.append(line);
    }
    return pre;
  }

  function threeWayBox(other) {
    const nodes = [heading(`Merging ${other} into main: what each side changed since they split`)];
    const ul = make('ul', {}, { listStyle: 'none', margin: '0', padding: '0', display: 'grid', gap: '6px' });
    for (const row of threeWay(stepState(step), other)) {
      const li = make('li', {}, { ...boxCss, display: 'grid', gap: '2px', overflowX: 'auto' });
      li.append(make('strong', { textContent: row.path }, { color: STRONG }));
      const side = (who, lines) => {
        li.append(make('span', { textContent: `${who}: ${lines.length ? '' : 'no change'}` }, { color: MUTED }));
        for (const t of lines) li.append(make('span', { textContent: `  ${t}` }, { whiteSpace: 'pre' }));
      };
      side('main', row.ours);
      side(other, row.theirs);
      li.append(make('span', { textContent: `→ ${row.outcome}` }, { color: row.outcome.includes('conflict') ? VIOLET : CYAN, overflowWrap: 'anywhere' }));
      ul.append(li);
    }
    nodes.push(ul);
    return nodes;
  }

  function drawExtra() {
    const s = live.state;
    const nodes = [];
    if (step === 0) nodes.push(...threeWayBox(T4_SIDE));
    else if (step === 1 && !s.conflict) nodes.push(...threeWayBox(T4_BRANCH));
    if (step === 1 || step === 2) {
      const text = s.files['model.py'];
      if (hasMarkers(text)) {
        nodes.push(heading('model.py in the folder, with git\'s conflict markers'));
        nodes.push(codeBox(excerpt(text), 'model.py around the conflict'));
      } else if (step === 2) {
        const staged = !s.conflict || !s.conflict.paths.length;
        nodes.push(heading(staged ? 'model.py in the folder, edited and staged' : 'model.py in the folder, edited, not staged yet'));
        nodes.push(codeBox(excerpt(text), 'model.py with the chosen lines'));
        nodes.push(make('p', { textContent: choiceLine(live.choice) }, { margin: '6px 0 0', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' }));
      }
    }
    if (step === 3 || step === 4) {
      nodes.push(heading('The newest commit on main'));
      const ul = make('ul', {}, { ...boxCss, display: 'grid', gap: '2px', overflowWrap: 'anywhere' });
      ul.setAttribute('aria-label', 'The newest commit on main and its parents');
      for (const t of parentsLines(s)) ul.append(make('li', { textContent: t }));
      nodes.push(ul);
    }
    extra.replaceChildren(...nodes);
  }

  function refresh() {
    const s = live.state;
    refreshBar();
    folder.textContent = folderLine(s);
    drawExtra();
    statusBox.replaceChildren(...statusLines(s).map((t) => make('li', { textContent: t })));
    branchBox.replaceChildren(...branchList(s).map((t) => make('li', { textContent: t })));
    gv.draw(s);
    gv.select(headId(s));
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
