// Toolkit T6, "Automatic checks with GitHub Actions": the stage.
// The pure helpers at the top are tested in Node (ml/tests/tk-git-ci.test.mjs); the DOM is only
// touched inside createStage. Every step starts from the scripted history in toolkit-story.js
// (stepState), never from earlier clicks. Every id, score and message in the page's text comes from
// pageValues. All text goes in with textContent.

import { add, commit } from '../assets/git.js';
import {
  T6, T6_BRANCH, CI_PATH, CI_YML,
  t6StepState, t6AfterStep, t5Final,
  onRepo, ciPush, ciPrOpen, ciPrMerge, prRun, prFiles, setProtected,
} from '../assets/toolkit-story.js';
import { canMerge, fit, meanMiss, THRESHOLD, SETTINGS_GOOD, SETTINGS_SHORT } from '../assets/toy-ci.js';
import { createGraphView, renderDiff, renderPipeline } from '../assets/graph-view.js';

// ---- the scripted states and what the reader can do -------------------------------------------

export const COUNT = 5;
// The world each step starts from: {mine, team, agent, github, prs, runs, protected}.
export const stepState = (i) => t6StepState(i);

// The buttons of each step, in order. Step 4 also has the protection checkbox (PROTECT_STEP).
export const ACTIONS = Object.freeze([
  ['add-ci', 'commit-ci'],
  ['push'],
  ['push-branch', 'pr-create'],
  ['pr-merge'],
  ['add-fix', 'commit-fix', 'push', 'pr-merge'],
]);
export const PROTECT_STEP = 3;

export const startOf = (i) => ({ world: stepState(i) });

const pr = (w, n) => w.prs.find((p) => p.number === n) || null;
const short = (t, words = 4) => {
  const w = String(t).split(' ');
  return w.length > words ? `${w.slice(0, words).join(' ')}…` : t;
};

// The YAML of ci.yml, line by line, with a label on the lines that start each part.
const PART_LABELS = Object.freeze({
  'on:': 'when to run: on every push and every pull request',
  'jobs:': 'the work: here one job, named test',
  'runs-on:': 'the machine: a fresh Linux machine for each job',
  'steps:': 'what the job does, in order',
});
export function yamlRows(text = CI_YML) {
  return text.replace(/\n$/, '').split('\n').map((line) => {
    const key = Object.keys(PART_LABELS).find((k) => line.trimStart().startsWith(k));
    return { line, label: key ? PART_LABELS[key] : '' };
  });
}

// The setting step 4's checkbox stands for: a branch protection rule (or ruleset) for main on GitHub.
export const PROTECT_LABEL = 'Protect main: "Require status checks to pass before merging", with the check test, and "Do not allow bypassing the above settings"';
export const PROTECT_NOTE = 'Two settings in the repository\'s settings on GitHub, not git commands. The second makes the rule apply to admins too.';

export function commandFor(live, id, { full = true } = {}) {
  const body = (t) => (full ? t : short(t));
  switch (id) {
    case 'add-ci': return `git add ${CI_PATH}`;
    case 'commit-ci': return `git commit -m "${T6.ci}"`;
    case 'push': return 'git push';
    case 'push-branch': return `git push -u origin ${T6_BRANCH}`;
    case 'pr-create': return `gh pr create --base main --head ${T6_BRANCH} --title "${T6.pr3.title}" --body "${body(T6.pr3.body)}"`;
    case 'pr-merge': return 'gh pr merge 3 --merge';
    case 'add-fix': return 'git add model.py';
    case 'commit-fix': return `git commit -m "${T6.fix}"`;
    default: return '';
  }
}
export const labelFor = (live, id) => commandFor(live, id, { full: false });

// Why a button is off, when the page (not git or GitHub) keeps it off.
export function offReason(live, id) {
  const w = live.world;
  if (id === 'pr-create' && !Object.hasOwn(w.github.branches, T6_BRANCH)) return `Off until ${T6_BRANCH} is on GitHub: push it first.`;
  if (id === 'pr-create' && pr(w, 3)) return 'Off: pull request #3 is open.';
  return '';
}

// Commands git or GitHub would refuse stay pressable, so the refusal shows (commit with nothing
// staged, a merge the protection blocks).
export const canAct = (live, id) => !offReason(live, id);

// Press a button: {live, command, error?, same?}. On error, live is the input unchanged.
export function act(live, id) {
  const command = commandFor(live, id);
  const w = live.world;
  let r;
  switch (id) {
    case 'add-ci': r = onRepo(w, 'mine', add, CI_PATH); break;
    case 'commit-ci': r = onRepo(w, 'mine', commit, T6.ci); break;
    case 'push': case 'push-branch': r = ciPush(w); break;
    case 'pr-create': r = ciPrOpen(w, T6.pr3); break;
    case 'pr-merge': r = ciPrMerge(w, 3); break;
    case 'add-fix': r = onRepo(w, 'mine', add, 'model.py'); break;
    case 'commit-fix': r = onRepo(w, 'mine', commit, T6.fix); break;
    default: return { live, command, error: `unknown action ${id}` };
  }
  if (r.error) return { live, command, error: r.error };
  const out = { live: { ...live, world: r.world }, command };
  if (JSON.stringify(r.world) === JSON.stringify(w)) out.same = true;
  return out;
}

// The checkbox: protection on or off for main.
export const toggleProtect = (live, on) => ({ ...live, world: setProtected(live.world, on) });

const headId = (s) => ('branch' in s.head ? s.branches[s.head.branch] : s.head.detached);
const passWord = (status) => (status === 'success' ? '✓ passed' : '✗ failed');

// Where a run came from, in words.
export function triggerText(run) {
  if (run.event === 'push') return `push to ${run.branch}, commit ${run.sha}`;
  return `pull request #${run.pr}: ${run.branch} merged into main, as a test (head ${run.sha})`;
}
// One line per run: result, trigger, and the detail of the test that decides it.
export function runLine(run) {
  const miss = run.checks[0];
  return `${passWord(run.status)} · ${triggerText(run)} · ${miss.detail}`;
}

export function resultText(r, before) {
  if (r.error) return `${r.command}: refused, ${r.error.charAt(0).toLowerCase()}${r.error.slice(1)}`;
  const w = r.live.world;
  const c = r.command;
  const fresh = w.runs.slice(before ? before.runs.length : w.runs.length);
  const ran = fresh.length ? `; ${fresh.map((x) => `${x.event === 'push' ? 'run for the push' : `run for pull request #${x.pr}`}: ${passWord(x.status)}`).join('; ')}` : '';
  if (c.startsWith('git add')) return `${c}: staged`;
  if (c.startsWith('git commit')) return `${c}: made commit ${headId(w.mine)}`;
  if (c.startsWith('git push')) {
    if (r.same) return `${c}: everything up to date, nothing to send`;
    const name = w.mine.head.branch;
    return `${c}: sent; ${name} on GitHub is now ${w.github.branches[name]}${ran}`;
  }
  if (c.startsWith('gh pr create')) return `${c}: opened pull request #3${ran}`;
  if (c.startsWith('gh pr merge')) return `${c}: merged on GitHub; main there is now ${w.github.branches.main}${ran}`;
  return `${c}: done`;
}

// The pull request's merge box: its check and whether GitHub lets it merge.
export function mergeBox(w, n = 3) {
  const p = pr(w, n);
  if (!p) return null;
  const run = prRun(w, n);
  const gate = canMerge(run, w.protected);
  return {
    head: `Pull request #${p.number}: ${p.title}`,
    meta: `${p.branch} → main · ${p.state === 'merged' ? `Merged as ${p.merge}` : 'Open'}`,
    check: run ? `Check test: ${passWord(run.status)}; ${run.checks.map((c) => `${c.pass ? '✓' : '✗'} ${c.name} (${c.detail})`).join('; ')}` : 'Check test: not run yet',
    protection: w.protected ? 'main is protected: the check test must pass before merging.' : 'main is not protected.',
    merge: p.state === 'merged' ? 'Merged.' : gate.ok && run && run.status === 'success' ? 'Merge allowed: the check passed.' : gate.reason,
    ok: p.state !== 'merged' && gate.ok,
  };
}

// One repository's summary lines (yours or GitHub's).
export function repoLines(who, w) {
  if (who === 'github') {
    const g = w.github;
    return Object.keys(g.branches).sort((a, b) => (a === 'main' ? -1 : b === 'main' ? 1 : a < b ? -1 : 1))
      .map((b) => `${b} at ${g.branches[b]}`);
  }
  const s = w.mine;
  const lines = [`On branch ${s.head.branch}, at ${headId(s)}`];
  const changed = Object.keys({ ...s.files, ...s.index }).filter((p) => s.files[p] !== s.index[p]).sort();
  const head = s.commits[headId(s)].tree;
  const staged = Object.keys({ ...s.index, ...head }).filter((p) => s.index[p] !== head[p]).sort();
  if (staged.length) lines.push(`Staged: ${staged.join(', ')}`);
  if (changed.length) lines.push(`Changed, not staged: ${changed.join(', ')}`);
  return lines;
}

// A diff cut to the changed lines with one line around them; '…' rows mark the gaps.
export function hunkRows(rows, ctx = 1) {
  const keep = rows.map((r, i) => rows.slice(Math.max(0, i - ctx), i + ctx + 1).some((x) => x.kind !== 'same'));
  const out = [];
  let gap = false;
  rows.forEach((r, i) => {
    if (keep[i]) {
      if (gap && out.length) out.push({ kind: 'same', text: '…' });
      out.push(r);
      gap = false;
    } else gap = true;
  });
  return out;
}

// ---- values written into the page ------------------------------------------------------------

export function pageValues() {
  const a = (i) => t6AfterStep(i);
  return {
    'start-id': t5Final().mine.branches.main,
    'ci-id': a(0).mine.branches.main,
    'branch-id': stepState(2).mine.branches[T6_BRANCH],
    'fix-id': a(4).mine.branches[T6_BRANCH],
    'merge-id': a(4).github.branches.main,
    'steps-good': String(SETTINGS_GOOD.steps),
    'steps-short': String(SETTINGS_SHORT.steps),
    'threshold': String(THRESHOLD),
    'miss-good': meanMiss(fit(SETTINGS_GOOD)).toFixed(2),
    'miss-short': meanMiss(fit(SETTINGS_SHORT)).toFixed(2),
  };
}

// ---- the stage -------------------------------------------------------------------------------

const STRONG = 'var(--ml-strong, #f1f5f9)';
const MUTED = 'var(--ml-muted, #94a3b8)';
const CYAN = 'var(--ml-cyan, #22d3ee)';
const VIOLET = 'var(--ml-violet, #a78bfa)';
const LINE = 'var(--ml-line, #334155)';
const MONO = 'var(--ml-mono, monospace)';

const REPOS = [
  ['mine', 'Your copy'],
  ['github', 'GitHub\'s copy (origin)'],
];

export function createStage(svg, { controls, reduced = false, announce = () => {} }) {
  void controls;
  const doc = svg.ownerDocument;
  let step = 0;
  let live = startOf(0);
  let player = null;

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
  const heading = (text, tag = 'h3') => make(tag, { textContent: text }, {
    margin: '14px 0 6px', fontFamily: MONO, fontSize: '0.75rem', fontWeight: '600',
    letterSpacing: '0.04em', textTransform: 'uppercase', color: MUTED,
  });
  const btnCss = {
    font: 'inherit', fontFamily: MONO, fontSize: '0.8125rem', padding: '5px 10px', borderRadius: '6px',
    border: `1px solid ${CYAN}`, background: 'transparent', color: CYAN, cursor: 'pointer', textAlign: 'left',
    maxWidth: '100%', overflowWrap: 'anywhere',
  };
  const boxCss = { listStyle: 'none', margin: '0', padding: '8px 10px', border: `1px solid ${LINE}`, borderRadius: '6px', fontFamily: MONO, fontSize: '0.8125rem', overflowWrap: 'anywhere' };
  const failCss = (bad) => (bad ? { color: VIOLET, borderLeft: `2px dashed ${VIOLET}`, paddingLeft: '6px' } : { color: CYAN });

  svg.style.display = 'none';
  const host = make('div', { className: 'tk-stage' }, { fontSize: '0.875rem' });
  svg.after(host);

  const bar = make('div', {}, { display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' });
  bar.setAttribute('role', 'group');
  bar.setAttribute('aria-label', 'Commands');
  const again = make('button', { type: 'button', textContent: 'Start this step again' }, { ...btnCss, borderColor: LINE, color: STRONG, fontFamily: 'inherit' });
  again.addEventListener('click', () => { restart(); announce('This step is back at its start.'); });

  // Step 4's checkbox.
  const protWrap = make('div', {}, { marginTop: '8px', display: 'grid', gap: '2px' });
  const protLabel = make('label', {}, { display: 'flex', gap: '8px', alignItems: 'flex-start', cursor: 'pointer' });
  const protBox = make('input', { type: 'checkbox', id: 'tk-protect' }, { marginTop: '3px' });
  protLabel.append(protBox, make('span', { textContent: PROTECT_LABEL }));
  const protNote = make('span', { id: 'tk-protect-note', textContent: PROTECT_NOTE }, { color: MUTED, fontSize: '0.8125rem' });
  protBox.setAttribute('aria-describedby', 'tk-protect-note');
  protWrap.append(protLabel, protNote);
  protBox.addEventListener('change', () => {
    live = toggleProtect(live, protBox.checked);
    const line = protBox.checked ? 'main is now protected: the check test must pass before merging' : 'main is no longer protected';
    result.style.color = STRONG;
    result.textContent = line;
    announce(`${line}.`);
    refresh();
  });

  const result = make('p', {}, { margin: '8px 0 0', minHeight: '1.4em', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' });
  const extra = make('div');
  const repoWrap = make('div');
  host.append(bar, protWrap, result, extra, repoWrap);

  const views = {};
  for (const [key, title] of REPOS) {
    const sec = make('section', {}, { marginTop: '4px' });
    const lines = make('ul', {}, boxCss);
    lines.setAttribute('aria-label', `${title}: summary`);
    const gbox = make('div', {}, { marginTop: '6px' });
    sec.append(heading(title), lines, gbox);
    repoWrap.append(sec);
    views[key] = { lines, gv: createGraphView(gbox, { label: `${title}: commits, oldest on the left` }) };
  }

  let buttons = {};
  const offNote = make('span', { hidden: true });
  host.append(offNote);
  function buildBar() {
    buttons = {};
    const parts = [];
    for (const id of ACTIONS[step]) {
      const b = make('button', { type: 'button' }, btnCss);
      b.addEventListener('click', () => press(id));
      buttons[id] = b;
      parts.push(b);
    }
    parts.push(again);
    bar.replaceChildren(...parts);
    protWrap.hidden = step !== PROTECT_STEP;
    protWrap.style.display = step === PROTECT_STEP ? 'grid' : 'none';
  }

  function refreshBar() {
    const notes = [];
    for (const [id, b] of Object.entries(buttons)) {
      b.textContent = labelFor(live, id);
      b.title = commandFor(live, id);
      b.disabled = !canAct(live, id);
      Object.assign(b.style, b.disabled ? { opacity: '0.45', cursor: 'default' } : { opacity: '1', cursor: 'pointer' });
      const why = b.disabled ? offReason(live, id) : '';
      if (why) {
        const nid = `tk-off-${id}`;
        notes.push(make('span', { id: nid, textContent: why }));
        b.setAttribute('aria-describedby', nid);
      } else b.removeAttribute('aria-describedby');
    }
    offNote.replaceChildren(...notes);
    protBox.checked = live.world.protected;
  }

  function press(id) {
    const before = live.world;
    const r = act(live, id);
    const line = resultText(r, before);
    if (r.error) {
      result.style.color = VIOLET;
      announce(`${r.command} was refused: ${r.error}.`);
    } else {
      live = r.live;
      result.style.color = STRONG;
      announce(`${line}.`);
    }
    result.textContent = line;
    refresh(!r.error && r.live.world.runs.length > before.runs.length);
    const b = buttons[id];
    if (b && !b.disabled) b.focus();
    else (Object.values(buttons).find((x) => !x.disabled) || again).focus();
  }

  function yamlBox() {
    const box = make('ol', {}, { ...boxCss, display: 'grid', gap: '0', overflowX: 'auto' });
    box.setAttribute('aria-label', `${CI_PATH}, with its parts labelled`);
    for (const r of yamlRows()) {
      const li = make('li', {}, { display: 'flex', flexWrap: 'wrap', columnGap: '12px', alignItems: 'baseline' });
      li.append(make('span', { textContent: r.line || ' ' }, { whiteSpace: 'pre', color: STRONG }));
      if (r.label) li.append(make('span', { textContent: `← ${r.label}` }, { color: CYAN, fontFamily: 'inherit', fontSize: '0.75rem' }));
      box.append(li);
    }
    return box;
  }

  function runsBox(animate) {
    const w = live.world;
    const wrap = make('div', {}, { display: 'grid', gap: '6px' });
    if (!w.runs.length) {
      wrap.append(make('p', { textContent: 'No runs yet: GitHub runs ci.yml only on commits that hold it.' }, { margin: '0', color: MUTED }));
      return wrap;
    }
    const last = w.runs[w.runs.length - 1];
    wrap.append(make('p', { textContent: `Newest run: ${triggerText(last)} → job test` }, { margin: '0', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' }));
    const strip = make('div');
    wrap.append(strip);
    if (player) player.stop();
    player = renderPipeline(strip, last, { animate, reduced, interval: 350 });
    const ul = make('ul', {}, { ...boxCss, display: 'grid', gap: '4px' });
    ul.setAttribute('aria-label', 'All runs, newest first');
    for (const run of [...w.runs].reverse()) ul.append(make('li', { textContent: runLine(run) }, failCss(run.status !== 'success')));
    wrap.append(make('span', { textContent: 'All runs, newest first:' }, { color: MUTED, fontSize: '0.8125rem' }), ul);
    return wrap;
  }

  function prCard() {
    const w = live.world;
    const m = mergeBox(w);
    const box = make('section', {}, { ...boxCss, display: 'grid', gap: '6px' });
    box.setAttribute('aria-label', m.head);
    box.append(make('strong', { textContent: m.head }, { color: STRONG }));
    box.append(make('span', { textContent: m.meta }, { color: MUTED }));
    box.append(make('span', { textContent: `Description: ${pr(w, 3).body}` }, { fontFamily: 'inherit' }));
    box.append(make('span', { textContent: 'Files changed (− a line taken out, + a line put in):' }, { color: MUTED }));
    for (const f of prFiles(w, 3)) {
      box.append(make('span', { textContent: f.path }, { color: STRONG }));
      const d = make('div', {}, { overflowX: 'auto' });
      renderDiff(d, hunkRows(f.rows), { label: `Changes to ${f.path}` });
      box.append(d);
    }
    const run = prRun(w, 3);
    box.append(make('span', { textContent: m.check }, failCss(!run || run.status !== 'success')));
    box.append(make('span', { textContent: m.protection }, { color: MUTED }));
    box.append(make('span', { textContent: m.merge }, failCss(!m.ok && pr(w, 3).state !== 'merged')));
    return box;
  }

  function drawExtra(animate) {
    const nodes = [];
    if (step === 0) nodes.push(heading(`${CI_PATH} in your folder`), yamlBox());
    else {
      nodes.push(heading('Runs on GitHub'), runsBox(animate));
      if (pr(live.world, 3)) nodes.push(heading('On GitHub'), prCard());
    }
    extra.replaceChildren(...nodes);
  }

  function refresh(animate = false) {
    const w = live.world;
    refreshBar();
    drawExtra(animate);
    for (const [key] of REPOS) {
      const v = views[key];
      v.lines.replaceChildren(...repoLines(key, w).map((t) => make('li', { textContent: t })));
      const s = w[key];
      const view = key === 'github' ? { ...s, head: {}, tracking: {} } : s;
      v.gv.draw(view);
      if (key !== 'github') v.gv.select(headId(s));
    }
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
