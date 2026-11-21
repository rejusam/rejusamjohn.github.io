import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { status, log, add, commit } from '../assets/git.js';
import { kitFiles } from '../assets/git-kit.js';
import { fit, meanMiss, SETTINGS_GOOD, ROUNDED_DATA } from '../assets/toy-ci.js';
import * as story from '../assets/toolkit-story.js';
import * as S from '../git-save-points/stage.js';

const html = readFileSync(new URL('../git-save-points/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../git-save-points/stage.js', import.meta.url), 'utf8');
const storySrc = readFileSync(new URL('../assets/toolkit-story.js', import.meta.url), 'utf8');
const KIT = kitFiles();
const step = (n) => html.slice(html.indexOf(`id="step-${n}"`), n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"'));
const text = (h) => h.replace(/<[^>]+>/g, ' ').replace(/&amp;/g, '&').replace(/&quot;/g, '"');

test('the T1 story, pinned', () => {
  const fin = story.t1Final();
  assert.deepEqual(log(fin).map((c) => [c.id, c.message, c.parents.length]), [
    ['75d9ee6', 'Keep data exports out of the repository', 1],
    ['1175d03', 'Print slope and intercept to show the fitted line', 1],
    ['ee4bab7', 'Say how to run the tests in the README', 1],
    ['ba139ed', 'First version of the exam-mark model', 0],
  ]);
  assert.deepEqual(log(story.t1VagueHistory()).map((c) => [c.id, c.message]), [
    ['e38e056', 'fix stuff'], ['627dd5c', 'update'], ['ba139ed', 'First version of the exam-mark model'],
  ]);
  assert.deepEqual(Object.keys(story.t1Folder()), ['model.py', 'test_model.py', 'README.md']);
  // The story ends on the kit's own model.py, test_model.py and .gitignore.
  for (const p of ['model.py', 'test_model.py', '.gitignore']) assert.equal(fin.files[p], KIT[p], p);
  assert.equal(story.MODEL_V2, KIT['model.py']);
  assert.ok(!story.MODEL_V1.includes('print(f"slope'));
  assert.ok(story.MODEL_V1.includes('print(f"mean miss'));
  assert.equal(story.EXPORT_TEXT.split('\n').length, ROUNDED_DATA.xs.length + 2);
  // The story types no numbers of its own.
  assert.doesNotMatch(storySrc.replace(/\/\/.*$/gm, ''), /\b\d+\.\d+\b/);
});

test('first commit has no parent', () => {
  const s = S.stepState(2);
  const [first] = log(s);
  assert.deepEqual(first.parents, []);
  assert.equal(first.message, story.T1.firstMessage);
  assert.deepEqual(Object.keys(first.tree).sort(), ['README.md', 'model.py', 'test_model.py']);
  // Each later commit's parent is the one before it.
  const h = log(story.t1Final());
  for (let i = 0; i < h.length - 1; i++) assert.deepEqual(h[i].parents, [h[i + 1].id]);
  // Committing before staging is refused, and the state is unchanged.
  const live = S.startOf(1);
  const r = S.act(live, 'commit-first');
  assert.equal(r.error, 'nothing to commit');
  assert.equal(r.live, live);
  const a = S.act(live, 'add-all');
  const c = S.act(a.live, 'commit-first');
  assert.equal(c.command, 'git commit -m "First version of the exam-mark model"');
  assert.equal(log(c.live.state)[0].id, 'ba139ed');
});

test('gitignore story', () => {
  const live = S.startOf(3);
  const st = status(live.state);
  assert.deepEqual(st.untracked, ['marks-export.csv']);
  assert.deepEqual(S.ignoredFiles(live.state), []);
  // Without .gitignore, "git add ." stages the export, and the commit says so.
  const junk = S.act(live, 'add-all');
  assert.deepEqual(status(junk.live.state).staged, ['marks-export.csv']);
  assert.equal(S.commandFor(junk.live, 'commit-ignore'), 'git commit -m "Add the marks export"');
  // With .gitignore first: the export is ignored, only .gitignore is staged and committed.
  const g = S.act(live, 'make-gitignore');
  assert.equal(g.command, '');
  assert.deepEqual(status(g.live.state).untracked, ['.gitignore']);
  assert.deepEqual(S.ignoredFiles(g.live.state), ['marks-export.csv']);
  assert.equal(add(g.live.state, 'marks-export.csv').error, 'ignored by .gitignore');
  const a = S.act(g.live, 'add-all');
  assert.deepEqual(status(a.live.state).staged, ['.gitignore']);
  const c = S.act(a.live, 'commit-ignore');
  assert.equal(c.command, 'git commit -m "Keep data exports out of the repository"');
  assert.deepEqual(c.live.state, S.stepState(4));
  const top = log(c.live.state)[0];
  assert.ok(!('marks-export.csv' in top.tree));
  assert.ok('marks-export.csv' in c.live.state.files);
  assert.deepEqual(S.statusLines(c.live), ['On branch main', 'nothing to commit, working tree clean']);
  // The lines the step describes: the export and two folders.
  assert.equal(story.T1.gitignore, 'marks-export.csv\n__pycache__/\nsite/\n');
  assert.equal(S.canAct(g.live, 'make-gitignore'), false);
});

test('log order and messages', () => {
  const clear = S.startOf(2);
  let live = clear;
  for (const id of ['stage-next', 'commit-next', 'stage-next', 'commit-next']) {
    const r = S.act(live, id, 'clear');
    assert.ok(!r.error, `${id}: ${r.error}`);
    live = r.live;
  }
  assert.deepEqual(live.state, story.t1ClearHistory());
  assert.deepEqual(S.logLines(live.state), [
    '1175d03 Print slope and intercept to show the fitted line',
    'ee4bab7 Say how to run the tests in the README',
    'ba139ed First version of the exam-mark model',
  ]);
  live = clear;
  const cmds = [];
  for (const id of ['stage-next', 'commit-next', 'stage-next', 'commit-next']) {
    cmds.push(S.commandFor(live, id, 'vague'));
    live = S.act(live, id, 'vague').live;
  }
  assert.deepEqual(cmds, ['git add README.md', 'git commit -m "update"', 'git add model.py', 'git commit -m "fix stuff"']);
  assert.deepEqual(live.state, story.t1VagueHistory());
  assert.equal(S.canAct(live, 'stage-next'), false);
  assert.equal(S.act(live, 'commit-next', 'vague').error, 'nothing to commit');
  // Same files, different messages, different ids.
  const v = log(story.t1VagueHistory())[0], c = log(story.t1ClearHistory())[0];
  assert.deepEqual(v.tree, c.tree);
  assert.notEqual(v.id, c.id);
  // The clear first lines keep to git's 50-character advice.
  for (const e of story.T1.edits) assert.ok(e.clear.length <= 50, e.clear);
  assert.ok(story.T1.firstMessage.length <= 50 && story.T1.ignoreMessage.length <= 50);
});

test('stepState(i) is the same after any prior clicks', () => {
  const fresh = Array.from({ length: S.COUNT }, (_, i) => JSON.stringify(S.stepState(i)));
  for (let i = 0; i < S.COUNT; i++) {
    let live = S.startOf(i);
    for (let k = 0; k < 3; k++) {
      for (const id of [...S.ACTIONS[i], 'init', 'add-all', 'commit-next', 'stage-next', 'make-gitignore', 'commit-ignore']) {
        for (const style of S.STYLES) {
          const r = S.act(live, id, style);
          if (!r.error) live = r.live;
        }
      }
    }
    for (let j = 0; j < S.COUNT; j++) assert.equal(JSON.stringify(S.stepState(j)), fresh[j]);
    assert.deepEqual(S.startOf(i), { state: S.stepState(i), inited: i > 0 });
  }
  assert.ok(Object.isFrozen(S.stepState(0)) && Object.isFrozen(S.stepState(4).commits));
});

test('step 1: git init turns the folder into a repository', () => {
  const live = S.startOf(0);
  assert.equal(live.inited, false);
  assert.deepEqual(S.statusLines(live), ['not a git repository yet']);
  assert.equal(S.act(live, 'add-all').error, 'not a git repository: run git init first');
  const r = S.act(live, 'init');
  assert.equal(r.command, 'git init');
  assert.equal(r.live.inited, true);
  assert.deepEqual(S.statusLines(r.live), ['On branch main', 'No commits yet', 'Untracked: README.md, model.py, test_model.py']);
  assert.equal(S.canAct(r.live, 'init'), false);
  assert.deepEqual(r.live.state, S.stepState(1));
});

test('every button command is the command its press reports', () => {
  for (let i = 0; i < S.COUNT; i++) {
    const live = S.startOf(i);
    for (const id of S.ACTIONS[i]) for (const style of S.STYLES) assert.equal(S.act(live, id, style).command, S.commandFor(live, id, style));
  }
});

test('step 5: every commit holds the whole project', () => {
  const s = S.stepState(4);
  const h = log(s);
  assert.equal(h.length, 4);
  assert.deepEqual(S.snapshotRows(s, h[3].id).map((r) => r.word), ['new in this commit', 'new in this commit', 'new in this commit']);
  assert.deepEqual(S.snapshotRows(s, h[0].id), [
    { path: '.gitignore', word: 'new in this commit' },
    { path: 'README.md', word: 'same as parent' },
    { path: 'model.py', word: 'same as parent' },
    { path: 'test_model.py', word: 'same as parent' },
  ]);
  assert.deepEqual(S.snapshotRows(s, h[1].id).filter((r) => r.word !== 'same as parent').map((r) => r.path), ['model.py']);
  assert.deepEqual(S.snapshotRows(s, h[2].id).filter((r) => r.word !== 'same as parent').map((r) => r.path), ['README.md']);
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  const rule = fit(SETTINGS_GOOD);
  assert.equal(v['first-id'], 'ba139ed');
  assert.equal(v['n-files'], '3');
  assert.equal(v['first-files'], '3');
  assert.equal(v['last-files'], '4');
  assert.equal(v['n-commits'], '4');
  assert.equal(v['id-len'], '7');
  assert.equal(v['e2-clear-len'], String(v['e2-clear'].length));
  assert.equal(v['slope'], rule.b.toFixed(2));
  assert.equal(v['intercept'], rule.a.toFixed(2));
  assert.equal(v['miss'], meanMiss(rule).toFixed(2));
  assert.equal(v['n-students'], String(ROUNDED_DATA.xs.length));
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 20);
  for (const [, key, t] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(t.replace(/&amp;/g, '&'), v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, S.COUNT);
  assert.match(html, /<title>Save points: commits · ML Explorer<\/title>/);
  assert.match(html, /<h1>Save points: commits<\/h1>/);
  assert.match(html, /<p class="crumbs"><a href="\/ml\/">ML Explorer<\/a> · Toolkit · Git<\/p>/);
  assert.match(html, /data-lesson="git-save-points"/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/git-save-points\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/git-undo\/">Next lesson: See changes and undo them →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /<legend>What does a commit save\?<\/legend>/);
  assert.match(html, /<legend>Which message is better for the edit to model\.py\?<\/legend>/);
  // The honesty sentence, in full, in step 1.
  assert.match(text(step(1)), /this page runs a small model of git's ideas, written for this page\. Real git has many more commands, and its ids look different\./);
  // Real ids differ.
  assert.match(text(step(2)), /real ids are 40 characters by default and also depend on who committed and when, so yours will differ/);
  // The commands fold lists every command a button stands for.
  const fold = html.slice(html.indexOf('<summary>Commands in this lesson</summary>'), html.indexOf('</details>', html.indexOf('Commands in this lesson')));
  for (const c of ['git init', 'git status', 'git add README.md', 'git add .', 'git commit -m "message"', 'git log --oneline', '.gitignore']) assert.ok(fold.includes(`<code>${c}</code>`), c);
  // Links back to earlier lessons by name.
  assert.match(html, /href="\/ml\/what-is-a-model\/"/);
  assert.match(html, /href="\/ml\/gradient-descent\/"/);
  // Further reading, checked against git-scm.com.
  assert.match(html, /Chacon &amp; Straub, <cite>Pro Git<\/cite> \(2nd ed\., Apress, 2014; free at git-scm\.com\/book\), section 1\.3, "What is Git\?"/);
  assert.match(html, /section 2\.2, "Recording Changes to the Repository"/);
  assert.match(html, /class="katex"/);
});

test('claims in the step text hold', () => {
  // Step 1: the files are untracked after git init.
  assert.match(text(step(1)), /The files now show as untracked/);
  assert.deepEqual(status(S.stepState(1)).untracked.length, 3);
  // Step 3: the two edits wait unstaged, one line in README.md and two in model.py.
  const s2 = S.stepState(2);
  assert.deepEqual(status(s2).changed, ['README.md', 'model.py']);
  const added = (a, b) => b.split('\n').length - a.split('\n').length;
  assert.equal(added(story.README_V1, story.README_V2), 1);
  assert.equal(added(story.MODEL_V1, story.MODEL_V2), 2);
  // Step 4: "git add ." stages only .gitignore once it exists (tested above); the commit saves it.
  assert.ok('.gitignore' in log(S.stepState(4))[0].tree);
  // Quiz: a commit holds every tracked file; the ignored export is in no commit.
  const fin = story.t1Final();
  for (const c of log(fin)) assert.ok(!('marks-export.csv' in c.tree), c.id);
  assert.match(html, /Every commit holds every tracked file, changed or not/);
  // The page's first branch is main; the fold says real git may say master and how the kit renames it.
  assert.deepEqual(fin.head, { branch: 'main' });
  assert.match(html, /names the first branch master unless set otherwise; the take-home steps at the end of the Toolkit rename it with <code>git branch -M main<\/code>/);
  assert.match(text(step(3)), /A message like "Changed model\.py" adds nothing: git already shows which files changed\./);
  // Step 5: "the last holds 4, with .gitignore" and only that file is new.
  assert.match(text(step(5)), /Files a commit did not change read "same as parent"/);
});

test('wording and brand rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body, /\b(thinks?|knows?|understands?|wants?|decides)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src + storySrc, /innerHTML|\beval\(|new Function/);
  assert.doesNotMatch(body, /\b(color|behavior|optimiz|center)\b/i);
});

test('commit in the story uses git.js only (no hand-made ids)', () => {
  // Rebuilding the first commit by hand gives the same id as the story.
  const s = commit(add(S.stepState(1), '.').state, story.T1.firstMessage).state;
  assert.equal(log(s)[0].id, log(S.stepState(2))[0].id);
});
