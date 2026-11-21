// Toolkit T7, "Deploy and release": the stage.
// The pure helpers at the top are tested in Node (ml/tests/tk-git-deploy.test.mjs); the DOM is only
// touched inside createStage. Every step starts from the scripted history in toolkit-story.js
// (stepState), never from earlier clicks. Every id, score and message in the page's text comes from
// pageValues. All text goes in with textContent.

import { switchTo, revert, pull, status } from '../assets/git.js';
import { kitFiles, WALKTHROUGH } from '../assets/git-kit.js';
import {
  T7, T7_BRANCH, T7_UNDO_BRANCH, T7_TAG, DEPLOY_PATH, DEPLOY_YML, BUILD_PATH, SITE_PATH, PAGES_URL,
  t7StepState, t7AfterStep, t7Bad, t7BadId, t7RunsBefore, t6Final,
  onRepo, cdPush, cdPrOpen, cdPrMerge, tagAnnotated, tagCommand, tagPush, showAt, buildLocal, prRun, prFiles,
} from '../assets/toolkit-story.js';
import { canMerge, deployPage, THRESHOLD, SETTINGS_GOOD, SETTINGS_WORSE } from '../assets/toy-ci.js';
import { createGraphView, renderDiff, renderPipeline } from '../assets/graph-view.js';

// ---- the scripted states and what the reader can do -------------------------------------------

export const COUNT = 6;
// The world each step starts from: {mine, team, agent, github, prs, runs, protected, pages}.
export const stepState = (i) => t7StepState(i);

// The buttons of each step, in order. Step 6 has the kit's Copy buttons instead.
export const ACTIONS = Object.freeze([
  ['pr-merge-4'],
  ['build'],
  ['tag', 'push-tag'],
  ['pr-merge-5', 'pull', 'switch-undo', 'revert', 'push-undo', 'pr-create-6', 'pr-merge-6'],
  ['show-main', 'show-bad'],
  [],
]);
export const KIT_STEP = 5;

// live: {world, shown} (shown: the last git show result, step 5 only).
export const startOf = (i) => ({ world: stepState(i), shown: null });

const pr = (w, n) => w.prs.find((p) => p.number === n) || null;
const headId = (s) => ('branch' in s.head ? s.branches[s.head.branch] : s.head.detached);
const short = (t, words = 4) => {
  const w = String(t).split(' ');
  return w.length > words ? `${w.slice(0, words).join(' ')}…` : t;
};

export function commandFor(live, id, { full = true } = {}) {
  const body = (t) => (full ? t : short(t));
  switch (id) {
    case 'pr-merge-4': return 'gh pr merge 4 --merge';
    case 'build': return `python3 ${BUILD_PATH}`;
    case 'tag': return tagCommand(T7_TAG, T7.tagMessage);
    case 'push-tag': return `git push origin ${T7_TAG}`;
    case 'pr-merge-5': return 'gh pr merge 5 --merge';
    case 'pull': return 'git pull';
    case 'switch-undo': return `git switch -c ${T7_UNDO_BRANCH}`;
    case 'revert': return `git revert --no-edit -m 1 ${t7BadId()}`;
    case 'push-undo': return `git push -u origin ${T7_UNDO_BRANCH}`;
    case 'pr-create-6': return `gh pr create --base main --head ${T7_UNDO_BRANCH} --title "${full ? T7.pr6.title : short(T7.pr6.title)}" --body "${body(T7.pr6.body)}"`;
    case 'pr-merge-6': return 'gh pr merge 6 --merge';
    case 'show-main': return 'git show main:model.py';
    case 'show-bad': return `git show ${t7BadId()}:model.py`;
    default: return '';
  }
}
export const labelFor = (live, id) => commandFor(live, id, { full: false });

// Why a button is off, when the page (not git or GitHub) keeps it off.
export function offReason(live, id) {
  const w = live.world;
  const on = w.mine.head.branch;
  if (id === 'switch-undo' && !Object.hasOwn(w.mine.commits, t7BadId())) return 'Off until your copy has the merge of pull request #5: press git pull first.';
  if ((id === 'revert' || id === 'push-undo') && on !== T7_UNDO_BRANCH) return `Off until you are on ${T7_UNDO_BRANCH}: main is protected, so the revert goes on a branch.`;
  if (id === 'pr-create-6' && !Object.hasOwn(w.github.branches, T7_UNDO_BRANCH)) return `Off until ${T7_UNDO_BRANCH} is on GitHub: push it first.`;
  if (id === 'pr-create-6' && pr(w, 6)) return `Off: pull request #6 is ${pr(w, 6).state === 'merged' ? 'merged' : 'open'}.`;
  if (id === 'pr-merge-6' && !pr(w, 6)) return 'Off until pull request #6 is open.';
  return '';
}

// Commands git or GitHub would refuse stay pressable, so the refusal shows.
export const canAct = (live, id) => !offReason(live, id);

// Press a button: {live, command, error?, same?, kind?}. On error, live is the input unchanged.
export function act(live, id) {
  const command = commandFor(live, id);
  const w = live.world;
  if (id === 'show-main' || id === 'show-bad') {
    const r = showAt(w.mine, id === 'show-main' ? 'main' : t7BadId(), 'model.py');
    if (r.error) return { live, command, error: r.error };
    return { live: { ...live, shown: r }, command };
  }
  let r;
  switch (id) {
    case 'pr-merge-4': r = cdPrMerge(w, 4); break;
    case 'build': r = buildLocal(w); break;
    case 'tag': r = tagAnnotated(w, T7_TAG, T7.tagMessage); break;
    case 'push-tag': r = tagPush(w, T7_TAG); break;
    case 'pr-merge-5': r = cdPrMerge(w, 5); break;
    case 'pull': r = onRepo(w, 'mine', pull); break;
    case 'switch-undo': r = onRepo(w, 'mine', switchTo, T7_UNDO_BRANCH, { create: true }); break;
    case 'revert': r = onRepo(w, 'mine', revert, t7BadId(), { mainline: 1 }); break;
    case 'push-undo': r = cdPush(w); break;
    case 'pr-create-6': r = cdPrOpen(w, T7.pr6); break;
    case 'pr-merge-6': r = cdPrMerge(w, 6); break;
    default: return { live, command, error: `unknown action ${id}` };
  }
  if (r.error) return { live, command, error: r.error };
  const out = { live: { ...live, world: r.world }, command };
  if (r.kind) out.kind = r.kind;
  if (r.same || JSON.stringify(r.world) === JSON.stringify(w)) out.same = true;
  return out;
}

// ---- words for runs, pages and pull requests ---------------------------------------------------

const passWord = (st) => (st === 'success' ? '✓ passed' : '✗ failed');
const FILE_OF = { CI: 'ci.yml', Deploy: 'deploy.yml' };
const fileOf = (run) => FILE_OF[run.workflow || 'CI'];

export function triggerText(run) {
  if (run.tag) return `push of tag ${run.tag}, commit ${run.sha}`;
  if (run.event === 'push') return `push to ${run.branch}, commit ${run.sha}`;
  return `pull request #${run.pr}: ${run.branch} merged into main, as a test (head ${run.sha})`;
}
export function runLine(run) {
  const tail = run.page ? `published mean miss ${run.page.score.toFixed(2)}` : run.checks[0].detail;
  return `${passWord(run.status)} · ${fileOf(run)} · ${triggerText(run)} · ${tail}`;
}
// This lesson's runs (the world also holds the earlier lessons').
export const lessonRuns = (w) => w.runs.slice(t7RunsBefore());

// The published page, as the stand-in box shows it, or null before the first deploy.
export function pageLines(w) {
  const p = w.pages;
  if (!p) return null;
  return {
    url: PAGES_URL,
    title: 'Exam marks model',
    miss: `Mean miss: ${p.score.toFixed(2)} marks`,
    line: `Fitted line: mark = ${p.a.toFixed(2)} + ${p.b.toFixed(2)} × hours`,
    from: `Published from commit ${p.sha}`,
  };
}
// Every page deploy.yml has published in this lesson, oldest first: "5.65 (commit …)".
export const pageHistory = (w) => lessonRuns(w).filter((r) => r.page).map((r) => `${r.page.score.toFixed(2)} (commit ${r.page.sha})`);

export function mergeBox(w, n) {
  const p = pr(w, n);
  if (!p) return null;
  const run = prRun(w, n);
  const gate = canMerge(run, w.protected);
  return {
    head: `Pull request #${p.number}: ${p.title}`,
    meta: `${p.branch} → main · ${p.state === 'merged' ? `Merged as ${p.merge}` : 'Open'}`,
    body: `Description: ${p.body}`,
    check: run ? `Check test: ${passWord(run.status)}; ${run.checks.map((c) => `${c.pass ? '✓' : '✗'} ${c.name} (${c.detail})`).join('; ')}` : 'Check test: not run yet',
    merge: p.state === 'merged' ? 'Merged.' : gate.ok && run && run.status === 'success' ? 'Merge allowed: the required check passed.' : gate.reason,
    ok: p.state !== 'merged' && gate.ok,
  };
}

export function resultText(r, before) {
  if (r.error) return `${r.command}: refused, ${r.error.charAt(0).toLowerCase()}${r.error.slice(1)}`;
  const w = r.live.world;
  const c = r.command;
  const fresh = before ? w.runs.slice(before.runs.length) : [];
  const ran = fresh.map((x) => `${fileOf(x)}: ${passWord(x.status)}${x.page ? `, page published, mean miss ${x.page.score.toFixed(2)}` : ''}`).join('; ');
  if (c.startsWith('git show')) return `${c}: ${r.live.shown.text.split('\n').find((l) => l.startsWith('STEPS'))} (one line of the file)`;
  if (c.startsWith('python3')) return `${c}: wrote ${SITE_PATH}; git status shows nothing new, as .gitignore lists site/`;
  if (c.startsWith('git tag')) return `${c}: tag ${T7_TAG} now names commit ${w.mine.tags[T7_TAG]}`;
  if (c === `git push origin ${T7_TAG}`) {
    if (r.same) return `${c}: everything up to date, nothing to send`;
    return `${c}: sent the tag; ${ran}; deploy.yml did not run, as it runs only for pushes to main`;
  }
  if (c === 'git pull') {
    if (r.kind === 'up to date') return `${c}: already up to date`;
    return `${c}: ${w.mine.head.branch} moved forward to ${headId(w.mine)}`;
  }
  if (c.startsWith('git switch')) return `${c}: on a new branch ${w.mine.head.branch}, at ${headId(w.mine)}`;
  if (c.startsWith('git revert')) return `${c}: made commit ${headId(w.mine)}, ${w.mine.commits[headId(w.mine)].message}`;
  if (c.startsWith('git push')) {
    if (r.same) return `${c}: everything up to date, nothing to send`;
    const name = w.mine.head.branch;
    return `${c}: sent; ${name} on GitHub is now ${w.github.branches[name]}${ran ? `; ${ran}` : ''}`;
  }
  if (c.startsWith('gh pr create')) return `${c}: opened pull request #6; ${ran}`;
  if (c.startsWith('gh pr merge')) return `${c}: merged on GitHub; main there is now ${w.github.branches.main}; ${ran}`;
  return `${c}: done`;
}

// deploy.yml line by line, with a label on the lines that start each part.
const DEPLOY_LABELS = Object.freeze([
  ['on:', 'when: a push to main, nothing else'],
  ['test:', 'job 1: the same tests as ci.yml'],
  ['build:', 'job 2: build the page'],
  ['needs: test', 'starts only after test passes'],
  ['run: python build_page.py', 'writes site/index.html'],
  ['path: site', 'the folder to publish'],
  ['deploy:', 'job 3: publish the page'],
  ['needs: build', 'starts only after build passes'],
  ['pages: write', 'may publish to GitHub Pages'],
  ['id-token: write', 'also needed to publish, says the Pages documentation'],
]);
export function yamlRows(text = DEPLOY_YML) {
  return text.replace(/\n$/, '').split('\n').map((line) => {
    const hit = DEPLOY_LABELS.find(([k]) => line.trim() === k);
    return { line, label: hit ? hit[1] : '' };
  });
}

// The settings lines of model.py (git show prints the whole file; the stage shows these).
export const settingsLines = (text) => text.split('\n').filter((l) => /^(LEARNING_RATE|STEPS) =/.test(l));

// The take-home kit: one block per file, in kitFiles order.
export const kitBlocks = () => Object.entries(kitFiles()).map(([path, text]) => ({ path, text }));

// ---- copy --------------------------------------------------------------------------------------

export const COPY_LABEL = 'Copy';
export const COPIED_LABEL = 'Copied';
export const SELECTED_LABEL = 'Selected: press Ctrl+C (⌘C on Mac)';

// Copy on click. With no clipboard, or when writing to it fails, select the code instead.
export async function copyCode(text, { clipboard, select, setLabel }) {
  try {
    if (!clipboard || typeof clipboard.writeText !== 'function') throw new Error('no clipboard');
    await clipboard.writeText(text);
    setLabel(COPIED_LABEL);
    return 'copied';
  } catch {
    select();
    setLabel(SELECTED_LABEL);
    return 'selected';
  }
}

// ---- values written into the page ------------------------------------------------------------

export function pageValues() {
  const a = (i) => t7AfterStep(i);
  const good = deployPage(t7AfterStep(0).github.commits[a(0).github.branches.main].tree['model.py']);
  const worse = t7Bad().pages;
  return {
    'start-id': t6Final().github.branches.main,
    'deploy-id': stepState(0).github.branches[T7_BRANCH],
    'merge4-id': a(0).github.branches.main,
    'tag-id': a(2).github.tags[T7_TAG],
    'bad-id': t7BadId(),
    'revert-id': a(3).github.branches[T7_UNDO_BRANCH],
    'merge6-id': a(3).github.branches.main,
    'miss-good': good.score.toFixed(2),
    'miss-worse': worse.score.toFixed(2),
    'a-good': good.a.toFixed(2),
    'b-good': good.b.toFixed(2),
    'threshold': String(THRESHOLD),
    'steps-good': String(SETTINGS_GOOD.steps),
    'steps-worse': String(SETTINGS_WORSE.steps),
    'kit-files': String(kitBlocks().length),
    'walk-steps': String(WALKTHROUGH.length),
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
  let kitPick = 0;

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
  const preCss = { ...boxCss, whiteSpace: 'pre', overflowX: 'auto', overflowWrap: 'normal', color: STRONG, maxHeight: '420px', overflowY: 'auto' };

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
    if (parts.length) parts.push(again);
    bar.replaceChildren(...parts);
    bar.hidden = !parts.length;
    result.hidden = step === KIT_STEP;
    repoWrap.hidden = step === KIT_STEP;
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
    box.setAttribute('aria-label', `${DEPLOY_PATH}, with its parts labelled`);
    for (const r of yamlRows()) {
      const li = make('li', {}, { display: 'flex', flexWrap: 'wrap', columnGap: '12px', alignItems: 'baseline' });
      li.append(make('span', { textContent: r.line || ' ' }, { whiteSpace: 'pre', color: STRONG }));
      if (r.label) li.append(make('span', { textContent: `← ${r.label}` }, { color: CYAN, fontFamily: 'inherit', fontSize: '0.75rem' }));
      box.append(li);
    }
    return box;
  }

  function runsBox(animate) {
    const runs = lessonRuns(live.world);
    const wrap = make('div', {}, { display: 'grid', gap: '6px' });
    const deploys = runs.filter((r) => r.workflow === 'Deploy');
    if (deploys.length) {
      const last = deploys[deploys.length - 1];
      wrap.append(make('p', { textContent: `Newest deploy.yml run: ${triggerText(last)} → test, then build, then deploy` }, { margin: '0', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' }));
      const strip = make('div');
      wrap.append(strip);
      if (player) player.stop();
      const fresh = animate && runs[runs.length - 1] === last;
      player = renderPipeline(strip, last, { animate: fresh, reduced, interval: 300 });
    } else {
      wrap.append(make('p', { textContent: 'deploy.yml has not run yet: it is not on main.' }, { margin: '0', color: MUTED }));
    }
    if (runs.length) {
      const ul = make('ul', {}, { ...boxCss, display: 'grid', gap: '4px' });
      ul.setAttribute('aria-label', 'This lesson\'s runs, newest first');
      for (const run of [...runs].reverse()) ul.append(make('li', { textContent: runLine(run) }, failCss(run.status !== 'success')));
      wrap.append(make('span', { textContent: 'This lesson\'s runs, newest first:' }, { color: MUTED, fontSize: '0.8125rem' }), ul);
    }
    return wrap;
  }

  function pageBox() {
    const w = live.world;
    const box = make('section', {}, { border: `1px solid ${LINE}`, borderRadius: '8px', overflow: 'hidden' });
    box.setAttribute('aria-label', 'The published page (a stand-in)');
    const p = pageLines(w);
    const top = make('div', { textContent: p ? p.url : PAGES_URL }, { fontFamily: MONO, fontSize: '0.75rem', color: MUTED, padding: '6px 10px', borderBottom: `1px solid ${LINE}`, overflowWrap: 'anywhere' });
    const body = make('div', {}, { padding: '10px 12px', display: 'grid', gap: '4px' });
    if (!p) body.append(make('span', { textContent: 'Nothing published yet.' }, { color: MUTED }));
    else {
      body.append(make('strong', { textContent: p.title }, { color: STRONG, fontSize: '1rem' }));
      body.append(make('span', { textContent: p.miss }, { color: STRONG }));
      body.append(make('span', { textContent: p.line }, { color: STRONG }));
      body.append(make('span', { textContent: p.from }, { color: MUTED, fontFamily: MONO, fontSize: '0.75rem' }));
    }
    box.append(top, body);
    const wrap = make('div', {}, { display: 'grid', gap: '4px' });
    wrap.append(box, make('span', { textContent: 'A stand-in for the GitHub Pages site, drawn by this page.' }, { color: MUTED, fontSize: '0.8125rem' }));
    const hist = pageHistory(w);
    if (hist.length > 1) wrap.append(make('span', { textContent: `Published so far, mean miss: ${hist.join(' → ')}` }, { fontFamily: MONO, fontSize: '0.8125rem', color: STRONG, overflowWrap: 'anywhere' }));
    return wrap;
  }

  function prCard(n) {
    const w = live.world;
    const m = mergeBox(w, n);
    const box = make('section', {}, { ...boxCss, display: 'grid', gap: '6px' });
    box.setAttribute('aria-label', m.head);
    box.append(make('strong', { textContent: m.head }, { color: STRONG }));
    box.append(make('span', { textContent: m.meta }, { color: MUTED }));
    box.append(make('span', { textContent: m.body }, { fontFamily: 'inherit' }));
    if (n !== 4) {
      box.append(make('span', { textContent: 'Files changed (− a line taken out, + a line put in):' }, { color: MUTED }));
      for (const f of prFiles(w, n)) {
        box.append(make('span', { textContent: f.path }, { color: STRONG }));
        const d = make('div', {}, { overflowX: 'auto' });
        renderDiff(d, f.rows.filter((r) => r.kind !== 'same'), { label: `Changes to ${f.path}` });
        box.append(d);
      }
    } else box.append(make('span', { textContent: `Files changed: ${BUILD_PATH}, ${DEPLOY_PATH} (both new)` }, { color: MUTED }));
    const run = prRun(w, n);
    box.append(make('span', { textContent: m.check }, failCss(!run || run.status !== 'success')));
    box.append(make('span', { textContent: 'main is protected: the check test must pass before merging.' }, { color: MUTED }));
    box.append(make('span', { textContent: m.merge }, failCss(!m.ok && pr(w, n).state !== 'merged')));
    return box;
  }

  function siteBox() {
    const s = live.world.mine;
    const text = s.files[SITE_PATH];
    if (text === undefined) return [make('p', { textContent: `No ${SITE_PATH} in your folder yet.` }, { margin: '0', color: MUTED })];
    const st = status(s);
    return [
      make('pre', { textContent: text, tabIndex: 0 }, preCss),
      make('p', { textContent: `git status: ${st.untracked.length || st.changed.length || st.staged.length ? 'changes' : 'nothing to commit'} (site/ is in .gitignore)` }, { margin: '4px 0 0', fontFamily: MONO, fontSize: '0.8125rem', color: STRONG }),
    ];
  }

  function shownBox() {
    const r = live.shown;
    if (!r) return [make('p', { textContent: 'Press a git show button to read model.py as it was in that commit.' }, { margin: '0', color: MUTED })];
    const pre = make('pre', { textContent: settingsLines(r.text).join('\n') }, preCss);
    pre.setAttribute('aria-label', `${r.command}: the settings lines`);
    return [make('p', { textContent: `${r.command} (commit ${r.id}), the two settings lines of the file it prints:` }, { margin: '0 0 4px', color: MUTED, overflowWrap: 'anywhere' }), pre];
  }

  function kitBox() {
    const blocks = kitBlocks();
    const wrap = make('div', {}, { display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: '8px' });
    const tabs = make('div', {}, { display: 'flex', flexWrap: 'wrap', gap: '6px' });
    tabs.setAttribute('role', 'group');
    tabs.setAttribute('aria-label', 'Kit files');
    const head = make('div', {}, { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px 14px' });
    const name = make('span', {}, { fontFamily: MONO, color: STRONG, overflowWrap: 'anywhere' });
    const copyBtn = make('button', { type: 'button', textContent: COPY_LABEL }, btnCss);
    const pre = make('pre', { tabIndex: 0 }, preCss);
    const show = (k) => {
      kitPick = k;
      const b = blocks[k];
      name.textContent = b.path;
      pre.textContent = b.text;
      pre.setAttribute('aria-label', `The file ${b.path}`);
      copyBtn.textContent = COPY_LABEL;
      copyBtn.setAttribute('aria-label', `Copy ${b.path}`);
      [...tabs.children].forEach((t, j) => {
        t.setAttribute('aria-pressed', String(j === k));
        Object.assign(t.style, j === k ? { background: CYAN, color: 'var(--ml-bg, #0f172a)' } : { background: 'transparent', color: CYAN });
      });
    };
    blocks.forEach((b, k) => {
      const t = make('button', { type: 'button', textContent: b.path }, { ...btnCss, fontSize: '0.75rem', padding: '3px 8px' });
      t.addEventListener('click', () => { show(k); announce(`Showing ${b.path}.`); });
      tabs.append(t);
    });
    const selectCode = () => {
      if (!pre.isConnected) return; // the stage was redrawn while the clipboard answered
      const range = doc.createRange();
      range.selectNodeContents(pre);
      const sel = doc.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
    };
    copyBtn.addEventListener('click', async () => {
      const nav = doc.defaultView && doc.defaultView.navigator;
      const path = blocks[kitPick].path;
      const how = await copyCode(pre.textContent, {
        clipboard: nav ? nav.clipboard : undefined,
        select: selectCode,
        setLabel: (t) => { copyBtn.textContent = t; },
      });
      if (!copyBtn.isConnected) return;
      announce(how === 'copied' ? `${path} copied.` : `${path} is selected: press Ctrl+C, or ⌘C on a Mac, to copy it.`);
    });
    head.append(name, copyBtn);
    wrap.append(tabs, head, pre);
    show(kitPick);

    const ol = make('ol', {}, { margin: '0', paddingLeft: '1.4em', display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: '10px' });
    ol.setAttribute('aria-label', 'Walkthrough');
    for (const s of WALKTHROUGH) {
      const li = make('li', {}, { minWidth: '0' });
      li.append(make('strong', { textContent: s.title }, { color: STRONG }));
      if (s.commands.length) li.append(make('pre', { textContent: s.commands.join('\n') }, { ...preCss, margin: '4px 0', maxHeight: 'none' }));
      li.append(make('p', { textContent: s.note }, { margin: '4px 0 0' }));
      ol.append(li);
    }
    return [heading('The kit: the project\'s files'), wrap, heading('Walkthrough'), ol];
  }

  function drawExtra(animate) {
    const w = live.world;
    const nodes = [];
    if (step === KIT_STEP) { extra.replaceChildren(...kitBox()); return; }
    if (step === 0) nodes.push(heading(`${DEPLOY_PATH}, in pull request #4`), yamlBox());
    if (step === 0) nodes.push(heading('On GitHub'), prCard(4));
    if (step === 3) for (const n of [5, 6]) if (pr(w, n)) nodes.push(heading(n === 5 ? 'On GitHub' : 'The rollback'), prCard(n));
    if (step === 1) nodes.push(heading(`${SITE_PATH} in your folder`), ...siteBox());
    if (step === 4) nodes.push(heading('git show'), ...shownBox());
    nodes.push(heading('The published page'), pageBox());
    if (step <= 3) nodes.push(heading('Runs on GitHub'), runsBox(animate));
    extra.replaceChildren(...nodes);
  }

  function refresh(animate = false) {
    const w = live.world;
    refreshBar();
    drawExtra(animate);
    if (step === KIT_STEP) return;
    for (const [key] of REPOS) {
      const v = views[key];
      const s = w[key];
      v.lines.replaceChildren(...repoLines(key, w).map((t) => make('li', { textContent: t })));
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

// One repository's summary lines (yours or GitHub's).
export function repoLines(who, w) {
  if (who === 'github') {
    const g = w.github;
    const lines = Object.keys(g.branches).sort((a, b) => (a === 'main' ? -1 : b === 'main' ? 1 : a < b ? -1 : 1))
      .map((b) => `${b} at ${g.branches[b]}`);
    for (const t of Object.keys(g.tags).sort()) lines.push(`tag ${t} at ${g.tags[t]}`);
    return lines;
  }
  const s = w.mine;
  const lines = [`On branch ${s.head.branch}, at ${headId(s)}`];
  for (const t of Object.keys(s.tags).sort()) lines.push(`tag ${t} at ${s.tags[t]}`);
  const st = status(s);
  if (st.staged.length) lines.push(`Staged: ${st.staged.join(', ')}`);
  if (st.changed.length) lines.push(`Changed, not staged: ${st.changed.join(', ')}`);
  return lines;
}

