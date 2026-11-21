// Toolkit T5, "GitHub and pull requests": the stage.
// The pure helpers at the top are tested in Node (ml/tests/tk-git-remotes.test.mjs); the DOM is only
// touched inside createStage. Every step starts from the scripted history in toolkit-story.js
// (stepState), never from earlier clicks. Every id, score and message in the page's text comes from
// pageValues. All text goes in with textContent.

import { push, fetch, merge, pull, switchTo, deleteBranch, log } from '../assets/git.js';
import {
  T5, T5_URL, T5_BRANCH, THRESHOLD_LOOSE, SHORT_MISS,
  t5StepState, t5AfterStep, t4Final,
  remoteAdd, onRepo, cloneInto, prOpen, prReview, prMerge, prFiles, reviewCommand,
} from '../assets/toolkit-story.js';
import { runTests, THRESHOLD, SETTINGS_GOOD, SETTINGS_SHORT } from '../assets/toy-ci.js';
import { createGraphView, renderDiff } from '../assets/graph-view.js';

// ---- the scripted states and what the reader can do -------------------------------------------

export const COUNT = 6;
// The world each step starts from: {mine, team, agent, github, prs}.
export const stepState = (i) => t5StepState(i);

// The buttons of each step, in order.
export const ACTIONS = Object.freeze([
  ['remote-add', 'push-u', 'clone'],
  ['push', 'team-fetch'],
  ['push', 'fetch', 'merge-origin'],
  ['push-branch', 'pr-create', 'team-comment', 'team-approve', 'pr-merge'],
  ['request-changes'],
  ['switch-main', 'pull', 'delete-branch'],
]);

// Who runs each command (the label says so when it is not you).
const TEAM = new Set(['clone', 'team-fetch', 'team-comment', 'team-approve']);

export const startOf = (i) => ({ world: stepState(i) });

const pr = (w, n) => w.prs.find((p) => p.number === n) || null;
const short = (t, words = 4) => {
  const w = String(t).split(' ');
  return w.length > words ? `${w.slice(0, words).join(' ')}…` : t;
};

export function commandFor(live, id, { full = true } = {}) {
  const body = (t) => (full ? t : short(t));
  switch (id) {
    case 'remote-add': return `git remote add origin ${T5_URL}`;
    case 'push-u': return 'git push -u origin main';
    case 'clone': return `git clone ${T5_URL}`;
    case 'push': return 'git push';
    case 'team-fetch': return 'git fetch';
    case 'fetch': return 'git fetch';
    case 'merge-origin': return 'git merge origin/main';
    case 'push-branch': return `git push -u origin ${T5_BRANCH}`;
    case 'pr-create': return `gh pr create --base main --head ${T5_BRANCH} --title "${T5.pr1.title}" --body "${body(T5.pr1.body)}"`;
    case 'team-comment': return reviewCommand(1, 'comment', body(T5.pr1.comment));
    case 'team-approve': return reviewCommand(1, 'approve', body(T5.pr1.approve));
    case 'pr-merge': return 'gh pr merge 1 --merge';
    case 'request-changes': return reviewCommand(2, 'changes', body(T5.pr2.review));
    case 'switch-main': return 'git switch main';
    case 'pull': return 'git pull';
    case 'delete-branch': return `git branch -d ${T5_BRANCH}`;
    default: return '';
  }
}
// The button's text: the command (long --body texts cut short), with "Teammate:" when the teammate runs it.
export const labelFor = (live, id) => `${TEAM.has(id) ? 'Teammate: ' : ''}${commandFor(live, id, { full: false })}`;

// Why a button is off, when the page (not git or GitHub) keeps it off.
export function offReason(live, id) {
  const w = live.world;
  if (id === 'push-u' && !w.mine.remote) return 'Off until origin exists: press git remote add first.';
  if (id === 'clone' && !(w.github && w.github.branches.main)) return 'Off until GitHub\'s copy has commits: push first.';
  if (id === 'pr-create' && !(w.github && Object.hasOwn(w.github.branches, T5_BRANCH))) return `Off until ${T5_BRANCH} is on GitHub: push it first.`;
  if (['team-comment', 'team-approve', 'pr-merge'].includes(id)) {
    const p = pr(w, 1);
    if (!p) return 'Off until pull request #1 is open.';
    if (p.state === 'merged') return 'Off: pull request #1 is merged.';
  }
  if (id === 'request-changes' && pr(w, 2).events.some((e) => e.who === 'you')) return 'Off: your review is in.';
  if (id === 'delete-branch' && Object.hasOwn(w.mine.branches, T5_BRANCH) && !mainHasBranch(w.mine)) return 'Off until main holds the merged pull request: press git switch main, then git pull.';
  return '';
}

function mainHasBranch(s) {
  if (!Object.hasOwn(s.branches, T5_BRANCH)) return false;
  return log(s, 'main').some((c) => c.id === s.branches[T5_BRANCH]);
}

// Can the button be pressed? Commands git would refuse stay pressable, so the refusal shows (a second
// clone, deleting a branch already deleted); the page keeps a button off only where pressing it would
// need a step it skips, and offReason says which.
export function canAct(live, id) {
  if (offReason(live, id)) return false;
  return true;
}

// Press a button: {live, command, kind?, error?, same?}. On error, live is the input unchanged.
// `same` is true when the command ran but changed nothing (already up to date).
export function act(live, id) {
  const command = commandFor(live, id);
  const w = live.world;
  let r;
  switch (id) {
    case 'remote-add': {
      const x = remoteAdd(w.mine);
      r = x.error ? { world: w, error: x.error } : { world: Object.freeze({ ...w, mine: x.state, github: x.state.remote }) };
      break;
    }
    case 'push-u': case 'push': case 'push-branch': r = onRepo(w, 'mine', push); break;
    case 'clone': r = cloneInto(w, 'team'); break;
    case 'team-fetch': r = onRepo(w, 'team', fetch); break;
    case 'fetch': r = onRepo(w, 'mine', fetch); break;
    case 'merge-origin': r = onRepo(w, 'mine', merge, 'origin/main'); break;
    case 'pr-create': r = prOpen(w, T5.pr1); break;
    case 'team-comment': r = prReview(w, 1, 'teammate', 'comment', T5.pr1.comment); break;
    case 'team-approve': r = prReview(w, 1, 'teammate', 'approve', T5.pr1.approve); break;
    case 'pr-merge': r = prMerge(w, 1); break;
    case 'request-changes': r = prReview(w, 2, 'you', 'changes', T5.pr2.review); break;
    case 'switch-main': r = onRepo(w, 'mine', switchTo, 'main'); break;
    case 'pull': r = onRepo(w, 'mine', pull); break;
    case 'delete-branch': r = onRepo(w, 'mine', deleteBranch, T5_BRANCH); break;
    default: return { live, command, error: `unknown action ${id}` };
  }
  if (r.error) return { live, command, error: r.error };
  const out = { live: { ...live, world: r.world }, command };
  if (r.kind) out.kind = r.kind;
  if (JSON.stringify(r.world) === JSON.stringify(w)) out.same = true;
  return out;
}

const headId = (s) => ('branch' in s.head ? s.branches[s.head.branch] : s.head.detached);

export function resultText(r) {
  if (r.error) return `${r.command}: refused, ${r.error}`;
  const w = r.live.world;
  const c = r.command;
  if (c.startsWith('git push')) {
    if (r.same) return `${c}: everything up to date, nothing to send`;
    const name = w.mine.head.branch;
    return `${c}: sent; ${name} on GitHub is now ${w.github.branches[name]}`;
  }
  if (c.startsWith('git remote add')) return `${c}: done; origin names the empty repository on GitHub`;
  if (c.startsWith('git clone')) return `${c}: the teammate has a copy, main at ${w.team.branches.main}`;
  if (c === 'git fetch') {
    return r.same ? `${c}: nothing new on GitHub` : `${c}: origin/main is now ${w.mine.tracking.main}; no branch of yours moved`;
  }
  if (c === 'git merge origin/main') {
    if (r.kind === 'up to date') return `${c}: already up to date (origin/main has nothing you lack)`;
    if (r.kind === 'fast-forward') return `${c}: fast-forward to ${headId(w.mine)}`;
    return `${c}: no conflict; made the merge commit ${headId(w.mine)}, with two parents`;
  }
  if (c === 'git pull') {
    if (r.kind === 'up to date') return `${c}: fetched; already up to date`;
    return `${c}: fetched, then moved main forward to ${headId(w.mine)} (a fast-forward)`;
  }
  if (c.startsWith('gh pr create')) return `${c}: opened pull request #1`;
  if (c.startsWith('gh pr review 1 --comment')) return 'Teammate commented on pull request #1';
  if (c.startsWith('gh pr review 1 --approve')) return 'Teammate approved pull request #1';
  if (c.startsWith('gh pr merge')) return `${c}: merged on GitHub; main there is now ${w.github.branches.main}`;
  if (c.startsWith('gh pr review 2')) return 'You requested changes on pull request #2';
  if (c === 'git switch main') return `${c}: on main, at ${headId(w.mine)}`;
  if (c.startsWith('git branch -d')) return `${c}: deleted the label in your copy`;
  return `${c}: done`;
}

// git fetch is run by you or the teammate: say whose origin/main moved.
export function pressText(r, id) {
  if (!r.error && id === 'team-fetch') {
    return r.same ? 'Teammate: git fetch: nothing new on GitHub'
      : `Teammate: git fetch: the teammate's origin/main is now ${r.live.world.team.tracking.main}`;
  }
  if (!r.error && id === 'clone') return `Teammate: ${resultText(r)}`;
  return resultText(r);
}

// Where a repository's current branch stands against its last look at GitHub, in the words of git
// status (simplified). Counts only commits the repository has (a fetch brings GitHub's).
export function trackLine(s) {
  if (!s.remote && !Object.keys(s.tracking).length) return 'No remote yet.';
  const name = s.head.branch;
  const t = s.tracking[name];
  if (!t) return `${name} is not on GitHub yet.`;
  const mine = new Set(log(s, name).map((c) => c.id));
  const theirs = new Set(log(s, t).map((c) => c.id));
  const ahead = [...mine].filter((id) => !theirs.has(id)).length;
  const behind = [...theirs].filter((id) => !mine.has(id)).length;
  const n = (k) => `${k} commit${k === 1 ? '' : 's'}`;
  if (ahead && behind) return `${name} and origin/${name} have diverged: ${n(ahead)} and ${n(behind)} different.`;
  if (ahead) return `${name} is ahead of origin/${name} by ${n(ahead)}.`;
  if (behind) return `${name} is behind origin/${name} by ${n(behind)}.`;
  return `${name} is up to date with origin/${name} (as last seen).`;
}

// One repository's summary lines.
export function repoLines(who, w) {
  if (who === 'github') {
    const g = w.github;
    if (!g || !g.branches.main) return ['Empty: made on GitHub, no commits yet.'];
    return Object.keys(g.branches).sort((a, b) => (a === 'main' ? -1 : b === 'main' ? 1 : a < b ? -1 : 1))
      .map((b) => `${b} at ${g.branches[b]}`);
  }
  const s = w[who];
  if (!s) return ['No copy yet.'];
  const lines = [`On branch ${s.head.branch}, at ${headId(s)}`];
  if (s.tracking.main) lines.push(`origin/main at ${s.tracking.main}`);
  lines.push(trackLine(s));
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

// The tests on a pull request's branch: with its own test_model.py, and with main's (the base).
export function prTests(w, n) {
  const p = pr(w, n);
  const g = w.github;
  const tip = g.commits[g.branches[p.branch]].tree;
  const base = g.commits[p.base].tree;
  return {
    own: runTests(tip['model.py'], tip['test_model.py']),
    main: runTests(tip['model.py'], base['test_model.py']),
    sameTests: tip['test_model.py'] === base['test_model.py'],
  };
}
const passWord = (t) => (t.pass ? '✓ tests pass' : '✗ tests fail');
const missOf = (t) => t.checks[0].detail;
export function prTestLines(w, n) {
  const t = prTests(w, n);
  if (t.sameTests) return [`python3 -m unittest on ${pr(w, n).branch} (computed here): ${passWord(t.own)}; ${missOf(t.own)}`];
  return [
    `With the pull request's test_model.py: ${passWord(t.own)}; ${missOf(t.own)}`,
    `With main's test_model.py: ${passWord(t.main)}; ${missOf(t.main)}`,
  ];
}

const KIND_WORD = { opened: 'opened it', comment: 'commented', approve: 'approved', changes: 'requested changes' };
export function prSummary(w, n) {
  const p = pr(w, n);
  const reviews = p.events.filter((e) => e.kind === 'approve' || e.kind === 'changes');
  const last = reviews[reviews.length - 1];
  const state = p.state === 'merged' ? `Merged as ${p.merge}` : last ? (last.kind === 'approve' ? 'Open, approved' : 'Open, changes requested') : 'Open';
  return {
    head: `Pull request #${p.number}: ${p.title}`,
    meta: `${p.branch} → main · ${state}`,
    events: p.events.map((e) => `${e.who} ${KIND_WORD[e.kind]}${e.kind === 'opened' ? '' : e.text ? `: “${e.text}”` : ''}`),
  };
}

// The THRESHOLD a test_model.py text sets (null when it has none).
export const thresholdOf = (testText) => {
  const m = /^THRESHOLD = ([0-9.]+)/m.exec(String(testText));
  return m ? Number(m[1]) : null;
};

// Step 6: the habits, checked on both pull requests from what they hold: which files they change,
// whether they raise the test's THRESHOLD, and whether main's tests pass on them.
export function habitRows(w) {
  return [1, 2].map((n) => {
    const p = pr(w, n);
    const g = w.github;
    const files = prFiles(w, n);
    const before = thresholdOf(g.commits[p.base].tree['test_model.py']);
    const after = thresholdOf(g.commits[g.branches[p.branch]].tree['test_model.py']);
    return {
      n, title: p.title,
      change: `${files.length} file${files.length === 1 ? '' : 's'}: ${files.map((f) => f.path).join(', ')}`,
      loosens: after > before,
      thresholds: [before, after],
      mainTests: prTests(w, n).main.pass,
    };
  });
}

// ---- values written into the page ------------------------------------------------------------

export function pageValues() {
  const a = (i) => t5AfterStep(i);
  const s1 = stepState(1), s2 = stepState(2), s3 = stepState(3);
  const fin = a(5);
  return {
    'start-id': t4Final().branches.main,
    'readme-id': s1.mine.branches.main,
    'team-id': s2.github.branches.main,
    'mine3-id': s2.mine.branches.main,
    'merge3-id': a(2).mine.branches.main,
    'branch-id': s3.mine.branches[T5_BRANCH],
    'pr1-merge-id': a(3).github.branches.main,
    'pr1-merge-msg': a(3).github.commits[a(3).github.branches.main].message,
    'final-id': fin.mine.branches.main,
    'steps-good': String(SETTINGS_GOOD.steps),
    'steps-short': String(SETTINGS_SHORT.steps),
    'threshold': String(THRESHOLD),
    'threshold-loose': String(THRESHOLD_LOOSE),
    'miss-short': SHORT_MISS.toFixed(2),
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
  ['team', 'Teammate\'s copy'],
];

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

  svg.style.display = 'none';
  const host = make('div', { className: 'tk-stage' }, { fontSize: '0.875rem' });
  svg.after(host);

  const bar = make('div', {}, { display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' });
  bar.setAttribute('role', 'group');
  bar.setAttribute('aria-label', 'Commands');
  const again = make('button', { type: 'button', textContent: 'Start this step again' }, { ...btnCss, borderColor: LINE, color: STRONG, fontFamily: 'inherit' });
  again.addEventListener('click', () => { restart(); announce('This step is back at its start.'); });
  const result = make('p', {}, { margin: '8px 0 0', minHeight: '1.4em', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' });
  const extra = make('div');
  const repoWrap = make('div');
  host.append(bar, result, extra, repoWrap);

  // One block per repository: a heading, its summary lines and its commit graph.
  const views = {};
  for (const [key, title] of REPOS) {
    const sec = make('section', {}, { marginTop: '4px' });
    const h = heading(title);
    const lines = make('ul', {}, boxCss);
    lines.setAttribute('aria-label', `${title}: summary`);
    const gbox = make('div', {}, { marginTop: '6px' });
    sec.append(h, lines, gbox);
    repoWrap.append(sec);
    views[key] = { sec, lines, gbox, gv: createGraphView(gbox, { label: `${title}: commits, oldest on the left` }) };
  }

  let buttons = {};
  const offNote = make('span', { id: 'tk-off-reason', hidden: true });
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
  }

  function press(id) {
    const r = act(live, id);
    const line = pressText(r, id);
    if (r.error) {
      result.style.color = VIOLET;
      announce(`${r.command} was refused: ${r.error}.`);
    } else {
      live = r.live;
      result.style.color = STRONG;
      announce(`${line}.`);
    }
    result.textContent = line;
    refresh();
    const b = buttons[id];
    if (b && !b.disabled) b.focus();
    else (Object.values(buttons).find((x) => !x.disabled) || again).focus();
  }

  function prCard(n) {
    const w = live.world;
    const sum = prSummary(w, n);
    const p = pr(w, n);
    const box = make('section', {}, { ...boxCss, display: 'grid', gap: '6px' });
    box.setAttribute('aria-label', sum.head);
    box.append(make('strong', { textContent: sum.head }, { color: STRONG }));
    box.append(make('span', { textContent: sum.meta }, { color: p.state === 'merged' ? CYAN : MUTED }));
    box.append(make('span', { textContent: `Description: ${p.body}` }, { fontFamily: 'inherit' }));
    box.append(make('span', { textContent: 'Files changed (− a line taken out, + a line put in):' }, { color: MUTED }));
    for (const f of prFiles(w, n)) {
      box.append(make('span', { textContent: f.path }, { color: STRONG }));
      const d = make('div', {}, { overflowX: 'auto' });
      renderDiff(d, hunkRows(f.rows), { label: `Changes to ${f.path}` });
      box.append(d);
    }
    for (const t of prTestLines(w, n)) {
      box.append(make('span', { textContent: t }, { color: t.includes('✗') ? VIOLET : CYAN }));
    }
    box.append(make('span', { textContent: 'Conversation:' }, { color: MUTED }));
    const ul = make('ul', {}, { listStyle: 'none', margin: '0', padding: '0', display: 'grid', gap: '2px' });
    for (const e of sum.events) ul.append(make('li', { textContent: e }));
    box.append(ul);
    return box;
  }

  function habitsBox() {
    const ul = make('ul', {}, { ...boxCss, display: 'grid', gap: '8px' });
    ul.setAttribute('aria-label', 'The two pull requests against the habits');
    for (const h of habitRows(live.world)) {
      const li = make('li', {}, { display: 'grid', gap: '2px' });
      li.append(make('strong', { textContent: `#${h.n} ${h.title}` }, { color: STRONG }));
      li.append(make('span', { textContent: `Changes ${h.change}` }));
      li.append(make('span', { textContent: h.loosens ? `✗ raises THRESHOLD in test_model.py, ${h.thresholds[0]} → ${h.thresholds[1]}` : '✓ leaves the test\'s THRESHOLD alone' }, { color: h.loosens ? VIOLET : CYAN }));
      li.append(make('span', { textContent: h.mainTests ? '✓ passes main\'s tests' : '✗ fails main\'s tests' }, { color: h.mainTests ? CYAN : VIOLET }));
      ul.append(li);
    }
    return ul;
  }

  function drawExtra() {
    const w = live.world;
    const nodes = [];
    if (step === 3 && pr(w, 1)) nodes.push(heading('On GitHub'), prCard(1));
    if (step === 4) nodes.push(heading('On GitHub'), prCard(2));
    if (step === 5) nodes.push(heading('Pull requests, checked against the habits'), habitsBox());
    extra.replaceChildren(...nodes);
  }

  function refresh() {
    const w = live.world;
    refreshBar();
    drawExtra();
    for (const [key] of REPOS) {
      const v = views[key];
      v.lines.replaceChildren(...repoLines(key, w).map((t) => make('li', { textContent: t })));
      const s = w[key];
      if (s && Object.keys(s.commits).length) {
        // GitHub's copy is drawn with its branches only (no HEAD label, no origin/main).
        const view = key === 'github' ? { ...s, head: {}, tracking: {} } : s;
        v.gbox.hidden = false;
        v.gv.draw(view);
        if (key !== 'github') v.gv.select(headId(s));
      } else v.gbox.hidden = true;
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
