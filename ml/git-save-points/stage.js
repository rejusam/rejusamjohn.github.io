// Toolkit T1, "Save points: commits": the stage.
// The pure helpers at the top are tested in Node (ml/tests/tk-git-save-points.test.mjs); the DOM
// is only touched inside createStage. Every step starts from the scripted history in
// toolkit-story.js (stepState), never from earlier clicks. Every id, count and message in the
// page's text comes from pageValues. All text goes in with textContent.

import { init, add, commit, edit, status, log } from '../assets/git.js';
import { T1, EXPORT_PATH, t1StepState, t1VagueHistory, t1ClearHistory, t1Final, t1Folder } from '../assets/toolkit-story.js';
import { fit, meanMiss, ROUNDED_DATA, SETTINGS_GOOD } from '../assets/toy-ci.js';
import { createGraphView, renderFiles } from '../assets/graph-view.js';

// ---- the scripted states and what the reader can do -------------------------------------------

export const COUNT = 5;
export const stepState = (i) => t1StepState(i);

// What the stage holds while the reader clicks: a git state, and whether git init has run yet.
export const startOf = (i) => ({ state: stepState(i), inited: i > 0 });

// The buttons of each step, in order.
export const ACTIONS = Object.freeze([
  ['init'],
  ['add-all', 'commit-first'],
  ['stage-next', 'commit-next'],
  ['make-gitignore', 'add-all', 'commit-ignore'],
  [],
]);

export const STYLES = Object.freeze(['clear', 'vague']);

const headTree = (s) => {
  const top = log(s)[0];
  return top ? top.tree : {};
};

// The first of step 3's edits not yet committed (null when both are).
export function nextEdit(s) {
  const head = headTree(s);
  return T1.edits.find((e) => head[e.path] !== e.text && s.files[e.path] === e.text) || null;
}

function commitMessage(live, id, style) {
  const st = status(live.state);
  if (id === 'commit-first') return T1.firstMessage;
  if (id === 'commit-ignore') return st.staged.includes(EXPORT_PATH) ? T1.junkMessage : T1.ignoreMessage;
  const e = T1.edits.find((x) => st.staged.includes(x.path)) || nextEdit(live.state) || T1.edits[T1.edits.length - 1];
  return e[style];
}

const quote = (m) => `git commit -m "${m}"`;

// The real command a button stands for, as shown beside it ('' for an edit, which is not git).
export function commandFor(live, id, style = 'clear') {
  switch (id) {
    case 'init': return 'git init';
    case 'add-all': return 'git add .';
    case 'stage-next': {
      const e = nextEdit(live.state);
      return `git add ${e ? e.path : T1.edits[T1.edits.length - 1].path}`;
    }
    case 'make-gitignore': return '';
    default: return quote(commitMessage(live, id, style));
  }
}

// Can the button be pressed? Buttons that git would refuse stay pressable, so the refusal shows.
export function canAct(live, id) {
  if (id === 'init') return !live.inited;
  if (!live.inited) return false;
  if (id === 'stage-next') return nextEdit(live.state) !== null;
  if (id === 'make-gitignore') return !('.gitignore' in live.state.files);
  return true;
}

// Press a button: {live, command, error?}. On error, live is the input unchanged.
export function act(live, id, style = 'clear') {
  const command = commandFor(live, id, style);
  const refuse = (error) => ({ live, command, error });
  if (id === 'init') {
    if (live.inited) return refuse('this folder is already a repository');
    return { live: { state: init(live.state.files).state, inited: true }, command };
  }
  if (!live.inited) return refuse('not a git repository: run git init first');
  let r;
  if (id === 'add-all') r = add(live.state, '.');
  else if (id === 'stage-next') {
    const e = nextEdit(live.state);
    if (!e) return refuse('both edits are already committed');
    r = add(live.state, e.path);
  } else if (id === 'make-gitignore') {
    if ('.gitignore' in live.state.files) return refuse('.gitignore is already there');
    r = edit(live.state, '.gitignore', T1.gitignore);
  } else if (id === 'commit-first' || id === 'commit-next' || id === 'commit-ignore') {
    r = commit(live.state, commitMessage(live, id, style));
  } else return refuse(`unknown action ${id}`);
  if (r.error) return refuse(r.error);
  return { live: { state: r.state, inited: true }, command };
}

const listText = (xs) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`);

// Files in the folder that .gitignore keeps out (git status does not list them).
export function ignoredFiles(s) {
  const st = status(s);
  return Object.keys(s.files).filter((p) => !(p in s.index) && !st.untracked.includes(p)).sort();
}

// The status box: git status's three lists, in plain words (simplified).
export function statusLines(live) {
  if (!live.inited) return ['not a git repository yet'];
  const s = live.state;
  const st = status(s);
  const lines = ['On branch main'];
  if (!log(s).length) lines.push('No commits yet');
  if (st.staged.length) lines.push(`Staged for the next commit: ${st.staged.join(', ')}`);
  if (st.changed.length) lines.push(`Changed, not staged: ${st.changed.join(', ')}`);
  if (st.untracked.length) lines.push(`Untracked: ${st.untracked.join(', ')}`);
  if (!st.staged.length && !st.changed.length && !st.untracked.length) lines.push('nothing to commit, working tree clean');
  return lines;
}

// git log --oneline: newest first.
export const logLines = (s) => log(s).map((c) => `${c.id} ${c.message}`);

// One commit's snapshot: every file it holds, and how each compares with its parent.
export function snapshotRows(s, id) {
  const c = s.commits[id];
  const parent = c.parents[0] ? s.commits[c.parents[0]].tree : {};
  return Object.keys(c.tree).sort().map((path) => ({
    path,
    word: !(path in parent) ? 'new in this commit' : parent[path] !== c.tree[path] ? 'changed in this commit' : 'same as parent',
  }));
}

// ---- values written into the page ------------------------------------------------------------

export function pageValues() {
  const fin = t1Final();
  const hist = log(fin);
  const first = hist[hist.length - 1];
  const vague = log(t1VagueHistory());
  const clear = log(t1ClearHistory());
  const rule = fit(SETTINGS_GOOD);
  return {
    'n-files': String(Object.keys(t1Folder()).length),
    'first-msg': T1.firstMessage,
    'first-id': first.id,
    'first-files': String(Object.keys(first.tree).length),
    'id-len': String(first.id.length),
    'e1-vague': T1.edits[0].vague,
    'e2-vague': T1.edits[1].vague,
    'e1-clear': T1.edits[0].clear,
    'e2-clear': T1.edits[1].clear,
    'e2-clear-len': String(T1.edits[1].clear.length),
    'vague-top-id': vague[0].id,
    'clear-top-id': clear[0].id,
    'export': EXPORT_PATH,
    'n-commits': String(hist.length),
    'last-files': String(Object.keys(hist[0].tree).length),
    'n-students': String(ROUNDED_DATA.xs.length),
    'lr': String(SETTINGS_GOOD.learningRate),
    'steps': String(SETTINGS_GOOD.steps),
    'slope': rule.b.toFixed(2),
    'intercept': rule.a.toFixed(2),
    'miss': meanMiss(rule).toFixed(2),
  };
}

// ---- the stage -------------------------------------------------------------------------------

const STRONG = 'var(--ml-strong, #f1f5f9)';
const MUTED = 'var(--ml-muted, #94a3b8)';
const CYAN = 'var(--ml-cyan, #22d3ee)';
const VIOLET = 'var(--ml-violet, #a78bfa)';
const LINE = 'var(--ml-line, #334155)';
const MONO = 'var(--ml-mono, monospace)';

const LABELS = {
  'make-gitignore': 'Create .gitignore',
};

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  void controls; void reduced;
  const doc = svg.ownerDocument;
  let step = 0;
  let live = startOf(0);
  let style = 'clear';
  let picked = null;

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

  svg.style.display = 'none';
  const host = make('div', { className: 'tk-stage' }, { fontSize: '0.875rem' });
  svg.after(host);

  // Buttons: each shows the real command it stands for.
  const bar = make('div', {}, { display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' });
  bar.setAttribute('role', 'group');
  bar.setAttribute('aria-label', 'Commands');
  const styleWrap = make('label', {}, { display: 'inline-flex', gap: '6px', alignItems: 'center', color: MUTED });
  const styleSel = make('select', {}, { font: 'inherit' });
  for (const k of STYLES) styleSel.append(make('option', { value: k, textContent: k === 'clear' ? 'clear messages' : 'vague messages' }));
  styleWrap.append('Message style', styleSel);
  styleSel.addEventListener('change', () => { style = styleSel.value; drawBar(); });
  const again = make('button', { type: 'button', textContent: 'Start this step again' }, { ...btnCss, borderColor: LINE, color: STRONG, fontFamily: 'inherit' });
  again.addEventListener('click', () => { restart(); announce('This step is back at its start.'); });
  const result = make('p', {}, { margin: '8px 0 0', minHeight: '1.4em', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' });

  const filesBox = make('div');
  const statusBox = make('ul', {}, { listStyle: 'none', margin: '0', padding: '8px 10px', border: `1px solid ${LINE}`, borderRadius: '6px', fontFamily: MONO, fontSize: '0.8125rem' });
  statusBox.setAttribute('aria-label', 'git status, simplified');
  const graphBox = make('div');
  const extra = make('div');

  const statusHead = heading('git status (simplified)');
  const graphHead = heading('Commits, oldest on the left');
  const filesHead = heading('Files');
  host.append(bar, result, extra, filesHead, filesBox, statusHead, statusBox, graphHead, graphBox);

  const gv = createGraphView(graphBox, {
    label: 'Commits, oldest on the left',
    onSelect: (id) => { picked = id; if (step === 4) drawSnapshot(); },
  });

  function drawBar() {
    const buttons = ACTIONS[step].map((id) => {
      const cmd = commandFor(live, id, style);
      const b = make('button', { type: 'button', textContent: cmd || LABELS[id] }, btnCss);
      if (!cmd) b.title = 'An edit you make in your editor, not a git command';
      b.disabled = !canAct(live, id);
      if (b.disabled) Object.assign(b.style, { opacity: '0.45', cursor: 'default' });
      b.addEventListener('click', () => press(id));
      return b;
    });
    const parts = [...buttons];
    if (ACTIONS[step].includes('make-gitignore')) {
      parts.splice(1, 0, make('span', { textContent: '(an edit, not a git command)' }, { color: MUTED, fontSize: '0.75rem', alignSelf: 'center' }));
    }
    if (step === 2) parts.unshift(styleWrap);
    if (ACTIONS[step].length) parts.push(again);
    bar.replaceChildren(...parts);
    bar.style.display = parts.length ? 'flex' : 'none';
  }

  function press(id) {
    const r = act(live, id, style);
    const shown = r.command || LABELS[id];
    if (r.error) {
      result.textContent = `${shown}: refused, ${r.error}`;
      result.style.color = VIOLET;
      announce(`${shown} was refused: ${r.error}.`);
    } else {
      live = r.live;
      result.textContent = `${shown}: done`;
      result.style.color = STRONG;
      announce(`${shown}: done. ${statusLines(live).join('. ')}.`);
    }
    // Keep focus on the pressed button (the bar is rebuilt).
    const k = ACTIONS[step].indexOf(id);
    drawAll();
    // If that button is now disabled (git init has run, both edits are in), the next one takes focus.
    const btns = [...bar.querySelectorAll('button')];
    const btn = btns.slice(k).find((b) => !b.disabled) || btns.find((b) => !b.disabled);
    if (btn) btn.focus();
  }

  function drawFiles() {
    if (!live.inited) {
      const ul = make('ul', {}, { listStyle: 'none', margin: '0', padding: '0', display: 'flex', flexWrap: 'wrap', gap: '6px' });
      ul.setAttribute('aria-label', 'The project folder');
      for (const p of Object.keys(live.state.files).sort()) {
        ul.append(make('li', { textContent: p }, { fontFamily: MONO, padding: '6px 10px', border: `1px solid ${LINE}`, borderRadius: '6px' }));
      }
      filesBox.replaceChildren(make('p', { textContent: 'A plain folder: git is not keeping any history here yet.' }, { margin: '0 0 6px', color: MUTED }), ul);
      return;
    }
    renderFiles(filesBox, live.state, { status: status(live.state) });
    const ignored = ignoredFiles(live.state);
    if (ignored.length) {
      filesBox.append(make('p', { textContent: `Ignored, so git status does not list it: ${ignored.join(', ')}` }, { margin: '6px 0 0', color: MUTED, fontSize: '0.8125rem' }));
    }
  }

  function drawStatus() {
    statusBox.replaceChildren(...statusLines(live).map((t) => make('li', { textContent: t })));
  }

  function drawGraph() {
    if (!live.inited) {
      graphBox.replaceChildren(make('p', { textContent: 'No repository yet, so no commits.' }, { margin: '0', color: MUTED }));
      return;
    }
    if (!graphBox.contains(gvRoot[0])) graphBox.replaceChildren(...gvRoot);
    gv.draw(live.state);
    // After a command the newest commit is the one to read; in step 5 the reader's pick stays.
    const top = log(live.state)[0];
    if (step !== 4 && top) gv.select(top.id);
  }
  const gvRoot = [...graphBox.childNodes];

  // Step 3: the same two edits under vague and under clear messages.
  function drawLogs() {
    const wrap = make('div', {}, { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '12px' });
    for (const [title, s] of [['Vague messages', t1VagueHistory()], ['Clear messages', t1ClearHistory()]]) {
      const box = make('section');
      box.append(heading(`${title}: git log --oneline`));
      const ol = make('ol', {}, { listStyle: 'none', margin: '0', padding: '8px 10px', border: `1px ${title.startsWith('Vague') ? 'dashed' : 'solid'} ${LINE}`, borderRadius: '6px', fontFamily: MONO, fontSize: '0.8125rem' });
      ol.setAttribute('aria-label', `${title}, newest first`);
      for (const t of logLines(s)) ol.append(make('li', { textContent: t }, { overflowWrap: 'anywhere' }));
      box.append(ol);
      wrap.append(box);
    }
    extra.replaceChildren(wrap);
  }

  // Step 5: the files of the selected commit.
  function drawSnapshot() {
    const s = live.state;
    const c = s.commits[picked];
    if (!c) { extra.replaceChildren(); return; }
    const parent = c.parents[0] ? `parent ${c.parents[0]}` : 'no parent: the first commit';
    const box = make('section');
    box.append(heading(`Snapshot of ${c.id}`));
    box.append(make('p', { textContent: `"${c.message}", ${parent}` }, { margin: '0 0 6px', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' }));
    const ul = make('ul', {}, { listStyle: 'none', margin: '0', padding: '0', display: 'grid', gap: '4px' });
    ul.setAttribute('aria-label', `Files in commit ${c.id}`);
    for (const r of snapshotRows(s, c.id)) {
      const li = make('li', {}, {
        display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: '0 8px', padding: '5px 8px',
        border: `1px solid ${LINE}`, borderLeft: r.word === 'same as parent' ? `1px solid ${LINE}` : `3px solid ${CYAN}`, borderRadius: '6px',
      });
      li.append(make('span', { textContent: r.path }, { fontFamily: MONO }), make('span', { textContent: r.word }, { color: MUTED }));
      ul.append(li);
    }
    box.append(ul);
    extra.replaceChildren(box);
  }

  function drawAll() {
    // Step 5 is about the history: the commits come first and the selected snapshot under them.
    const last = step === 4;
    for (const n of [result, filesHead, filesBox, statusHead, statusBox]) n.hidden = last;
    if (last) graphBox.after(extra); else result.after(extra);
    drawBar();
    drawFiles();
    drawStatus();
    drawGraph();
    if (step === 2) drawLogs();
    else if (step === 4) drawSnapshot();
    else extra.replaceChildren();
  }

  function restart() {
    live = startOf(step);
    result.textContent = '';
    drawAll();
  }

  return {
    count: COUNT,
    show(i) {
      step = i;
      live = startOf(i);
      result.textContent = '';
      styleSel.value = style;
      const top = log(live.state)[0];
      picked = top ? top.id : null;
      drawAll();
      if (picked) gv.select(picked);
      if (step === 4) drawSnapshot();
    },
  };
}
