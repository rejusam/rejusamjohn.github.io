import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { status, log, diff } from '../assets/git.js';
import { kitFiles } from '../assets/git-kit.js';
import { fit, meanMiss, SETTINGS_GOOD, SETTINGS_FAST, SETTINGS_SHORT, THRESHOLD, runTests } from '../assets/toy-ci.js';
import * as story from '../assets/toolkit-story.js';
import * as S from '../git-undo/stage.js';

const html = readFileSync(new URL('../git-undo/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../git-undo/stage.js', import.meta.url), 'utf8');
const storySrc = readFileSync(new URL('../assets/toolkit-story.js', import.meta.url), 'utf8');
const KIT = kitFiles();
const step = (n) => html.slice(html.indexOf(`id="step-${n}"`), n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"'));
const text = (h) => h.replace(/<[^>]+>/g, ' ').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/\s+/g, ' ');
const score = (st) => meanMiss(fit(st)).toFixed(2);
const changedOnly = (rows) => rows.filter((r) => r.kind !== 'same').map((r) => [r.kind, r.text]);

test('the T2 story, pinned', () => {
  const fin = story.t2Final();
  assert.deepEqual(log(fin).map((c) => [c.id, c.message, c.parents]), [
    ['ce5c319', 'Revert "Train for 5 steps so the tests run faster"', ['adc8d0a']],
    ['adc8d0a', 'Train for 5 steps so the tests run faster', ['dbdb28a']],
    ['dbdb28a', 'Say in the README what the tests check', ['75d9ee6']],
    ['75d9ee6', 'Keep data exports out of the repository', ['1175d03']],
    ['1175d03', 'Print slope and intercept to show the fitted line', ['ee4bab7']],
    ['ee4bab7', 'Say how to run the tests in the README', ['ba139ed']],
    ['ba139ed', 'First version of the exam-mark model', []],
  ]);
  // Scores of each commit, oldest first (from toy-ci, pinned as literals).
  assert.deepEqual(S.scoreRows(fin).map((r) => [r.id, r.steps, r.score.toFixed(2), r.pass]), [
    ['ba139ed', 2000, '5.65', true], ['ee4bab7', 2000, '5.65', true], ['1175d03', 2000, '5.65', true],
    ['75d9ee6', 2000, '5.65', true], ['dbdb28a', 2000, '5.65', true], ['adc8d0a', 5, '10.70', false],
    ['ce5c319', 2000, '5.65', true],
  ]);
  // T2 starts where T1 ends, and ends on the kit's model.py and test_model.py, clean, on main.
  assert.equal(log(story.t2StepState(0))[0].id, log(story.t1Final())[0].id);
  for (const p of ['model.py', 'test_model.py', '.gitignore']) assert.equal(fin.files[p], KIT[p], p);
  assert.equal(fin.files['README.md'], story.README_V3);
  assert.deepEqual(fin.head, { branch: 'main' });
  assert.deepEqual(Object.keys(fin.branches), ['main']);
  assert.deepEqual(status(fin), { staged: [], changed: [], untracked: [], conflicted: [] });
  assert.ok('marks-export.csv' in fin.files);
  assert.equal(story.t2BadId(), 'adc8d0a');
  assert.doesNotMatch(storySrc.replace(/\/\/.*$/gm, ''), /\b\d+\.\d+\b/);
});

test('diff story rows', () => {
  const s = S.stepState(0);
  assert.deepEqual(status(s).changed, ['README.md', 'model.py']);
  assert.deepEqual(changedOnly(S.unstagedDiff(s, 'model.py')), [
    ['del', 'LEARNING_RATE = 0.01'], ['add', 'LEARNING_RATE = 0.02'],
  ]);
  assert.deepEqual(changedOnly(S.unstagedDiff(s, 'README.md')), [
    ['add', ''], ['add', 'The tests check that the mean miss is below 7.5 marks and that the slope is positive.'],
  ]);
  // Context: 3 unchanged lines either side, one hunk each.
  const h = S.hunks(S.unstagedDiff(s, 'model.py'));
  assert.equal(h.length, 1);
  assert.deepEqual(h[0].map((r) => r.kind), ['same', 'same', 'same', 'del', 'add', 'same', 'same', 'same']);
  assert.deepEqual(S.hunks(S.unstagedDiff(s, 'README.md'))[0].map((r) => r.kind), ['same', 'same', 'same', 'add', 'add']);
  assert.deepEqual(S.hunks(diff('a\nb\n', 'a\nb\n')), []);
  // Two changes far apart make two hunks.
  const lines = Array.from({ length: 20 }, (_, i) => `l${i}`);
  const b = [...lines]; b[1] = 'x'; b[18] = 'y';
  assert.equal(S.hunks(diff(lines.join('\n'), b.join('\n'))).length, 2);
  // The fold: 41 old lines, 40 shared.
  const rows = S.unstagedDiff(s, 'model.py');
  assert.equal(rows.filter((r) => r.kind !== 'add').length, 41);
  assert.equal(rows.filter((r) => r.kind === 'same').length, 40);
  // Step 1 buttons choose which files the diff shows; nothing in the repository changes.
  let live = S.startOf(0);
  for (const id of S.ACTIONS[0]) {
    const r = S.act(live, id);
    assert.equal(r.live.state, live.state);
    assert.equal(r.live.view, id);
  }
  assert.deepEqual(S.DIFF_VIEWS['diff-all'], ['README.md', 'model.py']);
});

test('staging one edit commits only that edit', () => {
  const live = S.startOf(1);
  const r0 = S.act(live, 'commit');
  assert.equal(r0.error, 'nothing to commit');
  assert.equal(r0.live, live);
  const a = S.act(live, 'add-readme');
  assert.deepEqual(status(a.live.state).staged, ['README.md']);
  assert.deepEqual(status(a.live.state).changed, ['model.py']);
  assert.ok(S.stagedDiff(a.live.state, 'README.md').some((r) => r.kind === 'add'));
  assert.ok(!S.unstagedDiff(a.live.state, 'README.md').some((r) => r.kind !== 'same'));
  assert.ok(S.unstagedDiff(a.live.state, 'model.py').some((r) => r.kind === 'del'));
  assert.ok(!S.stagedDiff(a.live.state, 'model.py').some((r) => r.kind !== 'same'));
  const c = S.act(a.live, 'commit');
  assert.equal(c.command, 'git commit -m "Say in the README what the tests check"');
  assert.deepEqual(c.live.state, S.stepState(2));
  const top = log(c.live.state)[0];
  assert.equal(top.id, 'dbdb28a');
  assert.equal(top.tree['model.py'], story.MODEL_V2);
  assert.equal(top.tree['README.md'], story.README_V3);
  // Other choices give honest messages.
  const m = S.act(live, 'add-model').live;
  assert.equal(S.commandFor({ ...live, state: m.state }, 'commit'), 'git commit -m "Try a learning rate of 0.02"');
  const both = S.act(S.act(live, 'add-model').live, 'add-readme').live;
  assert.equal(S.commandFor(both, 'commit'), 'git commit -m "Explain the tests and try a faster learning rate"');
  for (const msg of Object.values(story.T2.messages)) assert.ok(msg.length <= 50, msg);
});

test('restore throws away the unsaved edit', () => {
  const live = S.startOf(2);
  assert.deepEqual(status(live.state).changed, ['model.py']);
  assert.equal(live.state.files['model.py'], story.MODEL_FAST);
  assert.equal(S.canAct(live, 'restore-model'), true);
  const r = S.act(live, 'restore-model');
  assert.equal(r.command, 'git restore model.py');
  assert.equal(r.live.state.files['model.py'], story.MODEL_V2);
  assert.deepEqual(S.statusLines(r.live.state), ['On branch main', 'nothing to commit, working tree clean']);
  assert.equal(S.unstagedDiff(r.live.state, 'model.py').some((x) => x.kind !== 'same'), false);
  assert.equal(S.canAct(r.live, 'restore-model'), false);
  // The edit was in no commit: no commit holds LEARNING_RATE = 0.02.
  for (const c of log(story.t2Final())) assert.notEqual(c.tree['model.py'], story.MODEL_FAST);
  // The step's numbers: 0.02 gives 5.66, 0.01 gives 5.65.
  assert.equal(score(SETTINGS_FAST), '5.66');
  assert.equal(score(SETTINGS_GOOD), '5.65');
  assert.deepEqual(r.live.state.commits, live.state.commits);
});

test('detached look-back changes files only', () => {
  const s = S.stepState(3);
  assert.equal(S.lookDefault(), 4);
  const live = S.startOf(3);
  assert.equal(S.commandFor(live, 'checkout'), 'git checkout dbdb28a');
  assert.equal(S.canAct(live, 'switch-main'), false);
  const r = S.act(live, 'checkout');
  const t = r.live.state;
  assert.deepEqual(t.head, { detached: 'dbdb28a' });
  assert.equal(t.commits, s.commits);
  assert.equal(t.branches, s.branches);
  assert.deepEqual(t.tags, s.tags);
  assert.equal(t.files['model.py'], story.MODEL_V2);
  assert.equal(s.files['model.py'], story.MODEL_SHORT);
  assert.equal(S.statusLines(t)[0], 'HEAD detached at dbdb28a');
  assert.deepEqual(t, story.t2LookBack('dbdb28a'));
  // While HEAD is detached the list and the slider still cover every commit on main, with HEAD marked.
  assert.equal(S.chain(t).length, 6);
  assert.deepEqual(S.scoreRows(t).filter((x) => x.head).map((x) => x.id), ['dbdb28a']);
  assert.equal(S.commandFor(S.pick(r.live, 5), 'checkout'), 'git checkout adc8d0a');
  // Every commit can be looked at; switching back gives the start state.
  for (let k = 0; k < S.chain(s).length; k++) {
    const look = S.act(S.pick(live, k), 'checkout').live;
    assert.equal(look.state.commits, s.commits);
    assert.equal(look.state.branches, s.branches);
    const back = S.act(look, 'switch-main');
    assert.equal(back.command, 'git switch main');
    assert.deepEqual(back.live.state, s);
  }
  // The fold: commits before 75d9ee6 have no .gitignore, so the export shows as untracked.
  assert.deepEqual(status(story.t2LookBack('1175d03')).untracked, ['marks-export.csv']);
  assert.deepEqual(status(story.t2LookBack('75d9ee6')).untracked, []);
  // Checking out the commit main points at still detaches HEAD, as in git.
  assert.deepEqual(S.act(S.pick(live, 5), 'checkout').live.state.head, { detached: 'adc8d0a' });
  // The slider stays inside the history.
  assert.equal(S.pick(live, 99).look, 5);
  assert.equal(S.pick(live, -3).look, 0);
});

test('revert restores the score', () => {
  const live = S.startOf(4);
  const before = log(live.state);
  const bad = before[0];
  assert.equal(bad.id, story.t2BadId());
  const prev = live.state.commits[bad.parents[0]];
  // The bad commit's diff and the revert's diff are opposites.
  assert.deepEqual(changedOnly(S.commitDiff(live.state, bad.id, 'model.py')), [['del', 'STEPS = 2000'], ['add', 'STEPS = 5']]);
  const r = S.act(live, 'revert');
  assert.equal(r.command, 'git revert adc8d0a');
  const after = log(r.live.state);
  assert.deepEqual(changedOnly(S.commitDiff(r.live.state, after[0].id, 'model.py')), [['del', 'STEPS = 5'], ['add', 'STEPS = 2000']]);
  // Score before the bad commit = score after the revert, from toy-ci.
  const sPrev = S.scoreOf(prev.tree['model.py']);
  const sBad = S.scoreOf(bad.tree['model.py']);
  const sAfter = S.scoreOf(after[0].tree['model.py']);
  assert.equal(sAfter, sPrev);
  assert.equal(sPrev.toFixed(2), score(SETTINGS_GOOD));
  assert.equal(sBad.toFixed(2), score(SETTINGS_SHORT));
  assert.ok(sBad > THRESHOLD && sPrev < THRESHOLD);
  assert.equal(runTests(bad.tree['model.py'], bad.tree['test_model.py']).pass, false);
  assert.equal(runTests(after[0].tree['model.py'], after[0].tree['test_model.py']).pass, true);
  // History only grows: every old commit is still there, unchanged, and one is added on top.
  assert.equal(after.length, before.length + 1);
  for (const c of before) assert.equal(r.live.state.commits[c.id], c);
  assert.deepEqual(after[0].parents, [bad.id]);
  assert.equal(after[0].tree['model.py'], prev.tree['model.py']);
  assert.deepEqual(r.live.state, S.stepState(5));
  // Reverting again is refused and changes nothing.
  const again = S.act(r.live, 'revert');
  assert.equal(again.error, 'nothing to commit');
  assert.equal(again.live, r.live);
});

test('stepState(i) is the same after any prior clicks', () => {
  const fresh = Array.from({ length: S.COUNT }, (_, i) => JSON.stringify(S.stepState(i)));
  const all = [...new Set(S.ACTIONS.flat())];
  for (let i = 0; i < S.COUNT; i++) {
    let live = S.startOf(i);
    for (let k = 0; k < 3; k++) {
      for (const id of all) {
        live = S.pick(live, k * 2);
        const r = S.act(live, id);
        if (!r.error) live = r.live;
      }
    }
    for (let j = 0; j < S.COUNT; j++) assert.equal(JSON.stringify(S.stepState(j)), fresh[j]);
    assert.deepEqual(S.startOf(i), { state: S.stepState(i), view: 'diff-all', look: S.lookDefault() });
  }
  assert.ok(Object.isFrozen(S.stepState(0)) && Object.isFrozen(S.stepState(5).commits));
  // T1's states are untouched by T2's section.
  assert.equal(log(story.t1Final())[0].id, '75d9ee6');
});

test('every button command is the command its press reports', () => {
  for (let i = 0; i < S.COUNT; i++) {
    const live = S.startOf(i);
    for (const id of S.ACTIONS[i]) assert.equal(S.act(live, id).command, S.commandFor(live, id));
  }
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.equal(v['readme-id'], 'dbdb28a');
  assert.equal(v['bad-id'], 'adc8d0a');
  assert.equal(v['revert-id'], 'ce5c319');
  assert.equal(v['miss-good'], score(SETTINGS_GOOD));
  assert.equal(v['miss-short'], score(SETTINGS_SHORT));
  assert.equal(v['miss-fast'], score(SETTINGS_FAST));
  assert.equal(v['threshold'], String(THRESHOLD));
  assert.equal(v['n-before'], '6');
  assert.equal(v['n-after'], '7');
  assert.equal(v['n-start'], '4');
  assert.equal(v['ignore-id'], '75d9ee6');
  assert.equal(v['steps-short'], String(SETTINGS_SHORT.steps));
  assert.equal(v['context'], '3');
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 30);
  for (const [, key, t] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(t.replace(/&amp;/g, '&'), v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  // No id from the story is typed outside a span.
  const bare = html.replace(/<span data-value="[^"]+">[^<]*<\/span>/g, '');
  for (const c of log(story.t2Final())) assert.ok(!bare.includes(c.id), `bare id ${c.id}`);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, S.COUNT);
  assert.match(html, /<title>See changes and undo them · ML Explorer<\/title>/);
  assert.match(html, /<h1>See changes and undo them<\/h1>/);
  assert.match(html, /<p class="crumbs"><a href="\/ml\/">ML Explorer<\/a> · Toolkit · Git<\/p>/);
  assert.match(html, /data-lesson="git-undo"/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/git-undo\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/git-branches\/">Next lesson: Branches: try ideas safely →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 3);
  for (const f of html.matchAll(/<form class="q" id="(q\d)" data-answer="([^"]+)">([\s\S]*?)<\/form>/g)) {
    const values = [...f[3].matchAll(/value="([^"]+)"/g)].map((m) => m[1]);
    assert.ok(values.includes(f[2]), f[1]);
    for (const val of values) assert.ok(f[3].includes(`data-for="${val}"`), `${f[1]} ${val}`);
  }
  // The honesty clause in step 1.
  assert.match(text(step(1)), /this page runs a small model of git's ideas, not git itself/);
  // The commands fold lists every command a button stands for.
  const fold = html.slice(html.indexOf('<summary>Commands in this lesson</summary>'), html.indexOf('</details>', html.indexOf('Commands in this lesson')));
  const foldText = text(fold);
  for (const c of ['git diff', 'git diff model.py', 'git diff --staged', 'git add README.md', 'git commit -m "message"', 'git restore model.py',
    'git restore --staged README.md', 'git checkout dbdb28a', 'git switch main', 'git revert adc8d0a', 'git reset --hard']) assert.ok(foldText.includes(c), c);
  assert.match(html, /href="\/ml\/git-save-points\/"/);
  assert.match(html, /section 2\.4, "Undoing Things"/);
  assert.match(html, /section 7\.7, "Reset Demystified"/);
});

test('claims in the step text hold', () => {
  const v = S.pageValues();
  // Step 1: a changed line shows as − then +; README.md has only + lines (a blank and a sentence).
  assert.match(text(step(1)), /README\.md has only \+ lines: a blank line and a new sentence/);
  // Step 2: after staging README.md, model.py stays changed; the commit holds the README sentence only.
  assert.match(text(step(2)), /model\.py stays changed in the working folder/);
  // Step 3: the restored folder is clean (tested above), and git status says so.
  assert.match(text(step(3)), /git status says the working tree is clean/);
  // Step 4: every older commit scores miss-good; the bad one is above the threshold.
  const rows = S.scoreRows(S.stepState(3));
  assert.ok(rows.slice(0, -1).every((r) => r.score.toFixed(2) === v['miss-good']));
  assert.equal(rows.at(-1).id, v['bad-id']);
  assert.match(text(step(4)), /No commit or branch changed/);
  // Step 5: the bad commit stays in the history after the revert.
  assert.ok(v['bad-id'] in story.t2Final().commits);
  assert.match(text(step(5)), /the bad commit is still there, followed by its undo/);
  // Step 6's table names the commands the step text names.
  const cmds = S.UNDO_TABLE.map((r) => r.command).join(' ');
  for (const c of ['git restore <file>', 'git revert <id>', 'git switch main', 'git reset --hard']) assert.ok(cmds.includes(c), c);
  // Review fixes: looking back moves the folder and HEAD, but no commit or branch; reset --hard names its target.
  assert.match(text(step(6)), /To look at an old version without changing any commit or branch: check out the commit, then git switch main ?\./);
  assert.match(text(step(5)), /git reset --hard &lt;id&gt; ?instead moves the branch back to that commit, dropping later commits from it\./);
  assert.match(html, /<code>git reset --hard &lt;id&gt;<\/code>: not used here; moves the branch back to that commit, dropping later commits from it, and discards unsaved edits\./);
  // The revert message matches git.js's.
  assert.equal(v['revert-msg'], `Revert "${v['bad-msg']}"`);
});

test('wording and brand rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body, /\b(thinks?|knows?|understands?|wants?|decides)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src + storySrc, /innerHTML|\beval\(|new Function/);
  assert.doesNotMatch(body, /\b(color|behavior|optimiz|center)\b/i);
  assert.doesNotMatch(body, /GitHub/);
});
