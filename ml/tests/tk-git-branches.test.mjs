import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { status, log } from '../assets/git.js';
import { kitFiles } from '../assets/git-kit.js';
import { fit, meanMiss, ROUNDED_DATA, SETTINGS_GOOD, THRESHOLD, runTests } from '../assets/toy-ci.js';
import * as story from '../assets/toolkit-story.js';
import * as S from '../git-branches/stage.js';

const html = readFileSync(new URL('../git-branches/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../git-branches/stage.js', import.meta.url), 'utf8');
const storySrc = readFileSync(new URL('../assets/toolkit-story.js', import.meta.url), 'utf8');
const KIT = kitFiles();
const step = (n) => html.slice(html.indexOf(`id="step-${n}"`), n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"'));
const text = (h) => h.replace(/<[^>]+>/g, ' ').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/\s+/g, ' ');
const flat = (h) => text(h).replace(/ ([.,:;)])/g, '$1');
const score = (st) => meanMiss(fit(st)).toFixed(2);
const MORE = { learningRate: SETTINGS_GOOD.learningRate, steps: story.STEPS_MORE };
const press = (live, ...ids) => ids.reduce((l, id) => {
  const r = S.act(l, id);
  assert.ok(!r.error, `${id}: ${r.error}`);
  return r.live;
}, live);

test('the T3 story, pinned', () => {
  const fin = story.t3Final();
  assert.deepEqual(log(fin).slice(0, 3).map((c) => [c.id, c.message, c.parents]), [
    ['af65b8e', 'Keep 2000 steps: 4000 did not improve the fit', ['6fc99c3']],
    ['6fc99c3', 'Try 4000 training steps', ['ce5c319']],
    ['ce5c319', 'Revert "Train for 5 steps so the tests run faster"', ['adc8d0a']],
  ]);
  assert.equal(log(fin).length, 9);
  // T3 starts where T2 ends, and ends clean on main with only main, model.py back to the kit's.
  assert.equal(S.stepState(0), story.t2Final());
  for (const p of ['model.py', 'test_model.py', '.gitignore']) assert.equal(fin.files[p], KIT[p], p);
  assert.equal(fin.files['README.md'], story.README_V4);
  assert.deepEqual(fin.head, { branch: 'main' });
  assert.deepEqual(Object.keys(fin.branches), ['main']);
  assert.deepEqual(status(fin), { staged: [], changed: [], untracked: [], conflicted: [] });
  assert.equal(story.STEPS_MORE, 2 * SETTINGS_GOOD.steps);
  assert.match(story.README_V4, /Tried 4000 training steps: the mean miss did not improve, so STEPS stays at 2000\.\n$/);
  // Step starts: 1 and 2 at ce5c319 on main; 3 on the branch after 6fc99c3; 4 on main with the
  // branch at af65b8e; 5 after the fast-forward, branch still there.
  const where = (s) => [s.head.branch, { ...s.branches }];
  assert.deepEqual(where(S.stepState(1)), ['main', { main: 'ce5c319' }]);
  assert.deepEqual(where(S.stepState(2)), ['try-more-steps', { main: 'ce5c319', 'try-more-steps': '6fc99c3' }]);
  assert.deepEqual(where(S.stepState(3)), ['main', { main: 'ce5c319', 'try-more-steps': 'af65b8e' }]);
  assert.deepEqual(where(S.stepState(4)), ['main', { main: 'af65b8e', 'try-more-steps': 'af65b8e' }]);
  assert.doesNotMatch(storySrc.replace(/\/\/.*$/gm, ''), /\b\d+\.\d+\b/);
});

test('scores per commit equal meanMiss', () => {
  const rows = (s) => S.scoreRows(s).map((r) => [r.id, r.labels.join('+'), r.steps, r.score.toFixed(2), r.pass]);
  assert.deepEqual(rows(S.stepState(2)), [
    ['ce5c319', 'main', 2000, '5.65', true],
    ['6fc99c3', 'try-more-steps', 4000, '5.66', true],
  ]);
  assert.deepEqual(rows(story.t3MovedMerged()), [
    ['ce5c319', '', 2000, '5.65', true],
    ['6fc99c3', '', 4000, '5.66', true],
    ['ae555ce', '', 2000, '5.65', true],
    ['af65b8e', 'try-more-steps', 2000, '5.65', true],
    ['5e0323e', 'main', 2000, '5.65', true],
  ]);
  // Each row's score is meanMiss(fit(settings of its own model.py)), from toy-ci.
  for (const s of [S.stepState(2), S.stepState(3), story.t3MovedMerged()]) {
    for (const r of S.scoreRows(s)) {
      const settings = { learningRate: SETTINGS_GOOD.learningRate, steps: r.steps };
      assert.equal(r.score, meanMiss(fit(settings)));
      assert.equal(r.score, S.scoreOf(s.commits[r.id].tree['model.py']));
    }
  }
  assert.equal(score(MORE), '5.66');
  assert.equal(score(SETTINGS_GOOD), '5.65');
  const t = S.stepState(2).commits['6fc99c3'].tree;
  assert.equal(runTests(t['model.py'], t['test_model.py']).pass, true);
});

test('the step 2 fold: more steps barely move the line', () => {
  // "By 2000 steps the line had almost stopped moving": 2000 → 4000 moves a and b far less than 1000 → 2000.
  const p1 = fit({ ...SETTINGS_GOOD, steps: SETTINGS_GOOD.steps / 2 }), p2 = fit(SETTINGS_GOOD), p4 = fit(MORE);
  assert.ok(Math.abs(p4.a - p2.a) < 0.1 && Math.abs(p4.b - p2.b) < 0.02);
  assert.ok(Math.abs(p2.a - p1.a) > 10 * Math.abs(p4.a - p2.a));
  // The mean squared miss falls at every step up to 4000; the mean plain miss is a hair higher at 4000.
  const { xs, ys } = ROUNDED_DATA;
  const mse = ({ a, b }) => xs.reduce((t, x, i) => t + (a + b * x - ys[i]) ** 2, 0) / xs.length;
  let prev = Infinity;
  let a = 0, b = 0;
  const n = xs.length;
  for (let k = 0; k < story.STEPS_MORE; k++) {
    let ga = 0, gb = 0;
    for (let i = 0; i < n; i++) { const e = a + b * xs[i] - ys[i]; ga += e; gb += e * xs[i]; }
    a -= SETTINGS_GOOD.learningRate * 2 * ga / n;
    b -= SETTINGS_GOOD.learningRate * 2 * gb / n;
    const m = mse({ a, b });
    assert.ok(m <= prev, `step ${k}`);
    prev = m;
  }
  assert.ok(mse(p4) < mse(p2));
  assert.ok(meanMiss(p4) > meanMiss(p2));
});

test('a branch is a label: git branch and git switch', () => {
  const live = S.startOf(0);
  assert.equal(S.canAct(live, 'switch-branch'), false);
  const b = S.act(live, 'branch');
  assert.equal(b.command, 'git branch try-more-steps');
  const s = b.live.state;
  // Same commit, same files, no new commit, HEAD still on main.
  assert.deepEqual(s.branches, { main: 'ce5c319', 'try-more-steps': 'ce5c319' });
  assert.equal(s.commits, live.state.commits);
  assert.equal(s.files, live.state.files);
  assert.deepEqual(s.head, { branch: 'main' });
  assert.deepEqual(S.branchList(s), ['* main', '  try-more-steps']);
  // Making it twice is refused, state unchanged.
  const again = S.act(b.live, 'branch');
  assert.equal(again.error, "a branch named 'try-more-steps' already exists");
  assert.equal(again.live, b.live);
  const sw = S.act(b.live, 'switch-branch');
  assert.deepEqual(sw.live.state.head, { branch: 'try-more-steps' });
  assert.deepEqual(sw.live.state.files, s.files);
  assert.deepEqual(S.branchList(sw.live.state), ['  main', '* try-more-steps']);
});

test('a commit on the branch moves only its label', () => {
  const live = S.startOf(1);
  const r0 = S.act(live, 'commit-more');
  assert.equal(r0.error, 'nothing to commit');
  assert.equal(r0.live, live);
  const done = press(live, 'switch-create', 'edit-steps', 'add-model', 'commit-more');
  assert.deepEqual(done.state, S.stepState(2));
  assert.equal(done.state.branches.main, 'ce5c319');
  assert.equal(done.state.branches['try-more-steps'], '6fc99c3');
  assert.equal(S.commandFor(live, 'commit-more'), 'git commit -m "Try 4000 training steps"');
  assert.equal(S.commandFor(live, 'edit-steps'), '');
  assert.equal(S.labelFor(live, 'edit-steps'), 'Edit model.py: STEPS = 4000');
  // switch -c twice is refused.
  const twice = S.act(done, 'switch-create');
  assert.equal(twice.error, "a branch named 'try-more-steps' already exists");
  for (const m of [story.T3.more, story.T3.keep, story.T3.venv]) assert.ok(m.length <= 50, m);
});

test('switching back brings main\'s files', () => {
  const live = S.startOf(2);
  assert.equal(S.folderLine(live.state), 'In the folder: model.py has STEPS = 4000, mean miss 5.66');
  assert.equal(S.canAct(live, 'switch-branch'), false);
  const m = press(live, 'switch-main');
  assert.deepEqual(m.state.head, { branch: 'main' });
  assert.equal(m.state.files['model.py'], story.MODEL_V2);
  assert.equal(S.folderLine(m.state), 'In the folder: model.py has STEPS = 2000, mean miss 5.65');
  assert.equal(m.state.commits, live.state.commits);
  assert.equal(m.state.branches, live.state.branches);
  const t = m.state.commits[m.state.branches.main].tree;
  assert.equal(runTests(t['model.py'], t['test_model.py']).pass, true);
  const back = press(m, 'switch-branch');
  assert.deepEqual(back.state, live.state);
  // With an unsaved edit the switch would overwrite, git refuses and nothing changes.
  const dirty = { ...live, state: { ...live.state, files: { ...live.state.files, 'model.py': story.MODEL_V2 + '# note\n' } } };
  const refused = S.act(dirty, 'switch-main');
  assert.equal(refused.error, 'your changes would be lost: commit or restore them first');
  assert.equal(refused.live, dirty);
});

test('fast-forward story', () => {
  const live = S.startOf(3);
  const before = live.state;
  const r = S.act(live, 'merge');
  assert.equal(r.command, 'git merge try-more-steps');
  assert.equal(r.kind, 'fast-forward');
  const s = r.live.state;
  assert.equal(s.branches.main, 'af65b8e');
  assert.equal(s.branches.main, before.branches['try-more-steps']);
  // No new commit; the folder now holds the branch's files.
  assert.deepEqual(Object.keys(s.commits).sort(), Object.keys(before.commits).sort());
  assert.equal(s.files['README.md'], story.README_V4);
  assert.equal(s.files['model.py'], story.MODEL_V2);
  assert.deepEqual(s, S.stepState(4));
  assert.equal(S.resultText(r), 'git merge try-more-steps: fast-forward, main now points at af65b8e; no new commit');
  // Merging again: already up to date, nothing changes.
  const again = S.act(r.live, 'merge');
  assert.equal(again.kind, 'up to date');
  assert.equal(again.live.state, s);
  // The branch's commits are 6fc99c3 then af65b8e (STEPS back, README note).
  const keep = before.commits.af65b8e;
  assert.deepEqual(keep.parents, ['6fc99c3']);
  assert.equal(keep.tree['model.py'], story.MODEL_V2);
});

test('merge-commit story', () => {
  const live = S.pickVariant('moved');
  assert.equal(live.state, story.t3MovedBefore());
  const before = live.state;
  // main moved on: one commit of its own (.venv/ in .gitignore), parent ce5c319.
  const moved = before.commits[before.branches.main];
  assert.equal(moved.id, 'ae555ce');
  assert.equal(moved.message, 'Keep the virtual environment out of the repository');
  assert.deepEqual(moved.parents, ['ce5c319']);
  assert.equal(before.branches['try-more-steps'], 'af65b8e');
  const r = S.act(live, 'merge');
  assert.equal(r.kind, 'merge');
  const s = r.live.state;
  const mc = s.commits[s.branches.main];
  assert.equal(mc.id, '5e0323e');
  assert.equal(mc.message, "Merge branch 'try-more-steps'");
  assert.deepEqual(mc.parents, ['ae555ce', 'af65b8e']);
  // Both changes: main's .gitignore line and the branch's README note.
  assert.equal(mc.tree['.gitignore'], story.GITIGNORE_VENV);
  assert.equal(mc.tree['README.md'], story.README_V4);
  assert.equal(mc.tree['model.py'], story.MODEL_V2);
  assert.deepEqual(s, story.t3MovedMerged());
  assert.equal(S.resultText(r), 'git merge try-more-steps: made the merge commit 5e0323e, with two parents');
  assert.equal(S.act(r.live, 'merge').kind, 'up to date');
  // The variant menu restarts step 4 on either history.
  assert.equal(S.pickVariant('ff').state, S.stepState(3));
  assert.deepEqual(S.VARIANTS.map((v) => v.label), ['main has not moved', 'main moved on']);
});

test('deleting the merged branch keeps every commit', () => {
  const live = S.startOf(4);
  const r = S.act(live, 'delete');
  assert.equal(r.command, 'git branch -d try-more-steps');
  assert.deepEqual(r.live.state, story.t3Final());
  assert.equal(r.live.state.commits, live.state.commits);
  assert.deepEqual(S.branchList(r.live.state), ['* main']);
  assert.equal(S.canAct(r.live, 'delete'), false);
  // Step 5's Note: -d refuses a branch with unmerged commits (here, the branch at step 3 start from main).
  const unmerged = S.startOf(3);
  const t = { ...unmerged, state: unmerged.state };
  const refused = S.act(t, 'delete');
  assert.equal(refused.error, "the branch 'try-more-steps' is not fully merged");
  assert.equal(refused.live, t);
  assert.ok(S.NAMES.good.includes('try-more-steps') && S.NAMES.good.every((n) => !/\s/.test(n)));
});

test('stepState(i) is the same after any prior clicks', () => {
  const fresh = Array.from({ length: S.COUNT }, (_, i) => JSON.stringify(S.stepState(i)));
  const freshMoved = JSON.stringify(story.t3MovedBefore());
  const all = [...new Set(S.ACTIONS.flat())];
  for (let i = 0; i < S.COUNT; i++) {
    for (const v of ['ff', 'moved']) {
      let live = S.startOf(i, v);
      for (let k = 0; k < 3; k++) {
        for (const id of all) {
          const r = S.act(live, id);
          if (!r.error) live = r.live;
        }
      }
    }
    for (let j = 0; j < S.COUNT; j++) assert.equal(JSON.stringify(S.stepState(j)), fresh[j]);
    assert.equal(JSON.stringify(story.t3MovedBefore()), freshMoved);
    assert.deepEqual(S.startOf(i), { state: S.stepState(i), variant: 'ff' });
  }
  assert.ok(Object.isFrozen(S.stepState(0)) && Object.isFrozen(S.stepState(4).commits));
  // T1 and T2 states are untouched by T3's section.
  assert.equal(log(story.t1Final())[0].id, '75d9ee6');
  assert.equal(log(story.t2Final())[0].id, 'ce5c319');
});

test('every button command is the command its press reports', () => {
  for (let i = 0; i < S.COUNT; i++) {
    const live = S.startOf(i);
    for (const id of S.ACTIONS[i]) {
      assert.equal(S.act(live, id).command, S.commandFor(live, id));
      assert.ok(S.labelFor(live, id).length > 0);
    }
  }
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.deepEqual(v, {
    'start-id': 'ce5c319', 'more-id': '6fc99c3', 'keep-id': 'af65b8e', 'moved-id': 'ae555ce', 'merge-id': '5e0323e',
    'merge-msg': "Merge branch 'try-more-steps'",
    'steps-good': '2000', 'steps-more': '4000',
    'miss-good': score(SETTINGS_GOOD), 'miss-more': score(MORE), 'threshold': String(THRESHOLD),
  });
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 20);
  for (const [, key, t] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(t.replace(/&amp;/g, '&'), v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  const bare = html.replace(/<span data-value="[^"]+">[^<]*<\/span>/g, '');
  for (const c of [...log(story.t3MovedMerged()), ...log(story.t3Final())]) assert.ok(!bare.includes(c.id), `bare id ${c.id}`);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, S.COUNT);
  assert.match(html, /<title>Branches: try ideas safely · ML Explorer<\/title>/);
  assert.match(html, /<h1>Branches: try ideas safely<\/h1>/);
  assert.equal((html.match(/<h1>/g) || []).length, 1);
  assert.equal((html.match(/class="crumbs"/g) || []).length, 1);
  assert.match(html, /<p class="crumbs"><a href="\/ml\/">ML Explorer<\/a> · Toolkit · Git<\/p>/);
  assert.match(html, /data-lesson="git-branches"/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/git-branches\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/git-conflicts\/">Next lesson: Merge conflicts →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 3);
  for (const f of html.matchAll(/<form class="q" id="(q\d)" data-answer="([^"]+)">([\s\S]*?)<\/form>/g)) {
    const values = [...f[3].matchAll(/name="q\d" value="([^"]+)"/g)].map((m) => m[1]);
    assert.ok(values.includes(f[2]), f[1]);
    for (const val of values) assert.ok(f[3].includes(`data-for="${val}"`), `${f[1]} ${val}`);
  }
  assert.match(text(step(1)), /this page runs a small model of git's ideas, not git itself/);
  const at = html.indexOf('<summary>Commands in this lesson</summary>');
  const foldText = text(html.slice(at, html.indexOf('</details>', at)));
  for (const c of ['git branch try-more-steps', 'git branch :', 'git switch try-more-steps', 'git switch -c try-more-steps', 'git add model.py',
    'git commit -m "message"', 'git switch main', 'git merge try-more-steps', 'git branch -d try-more-steps', 'git branch -D try-more-steps']) {
    assert.ok(foldText.includes(c), c);
  }
  // Every command a button stands for is in the fold (with its message as "message").
  for (let i = 0; i < S.COUNT; i++) for (const id of S.ACTIONS[i]) {
    const c = S.commandFor(S.startOf(i), id).replace(/-m ".*"/, '-m "message"');
    if (c) assert.ok(foldText.includes(c), c);
  }
  assert.match(html, /section 3\.1, "Branches in a Nutshell"/);
  assert.match(html, /section 3\.2, "Basic Branching and Merging"/);
});

test('claims in the step text hold', () => {
  // Step 1: git branch leaves commits, files and HEAD alone (tested above); the text says so.
  assert.match(flat(step(1)), /Nothing else changes: no new commit, the same files, and HEAD still on main\./);
  assert.match(flat(step(1)), /The files stay the same, because both labels point at the same commit\./);
  // Step 2: only the branch label moves.
  assert.match(flat(step(2)), /moves only the try-more-steps label forward\. main still points at ce5c319\./);
  // Step 2 Note: committing before switching lands on main (git allows it, and so does the page).
  assert.match(flat(step(2)), /If you commit before switching, the commit lands on main: press "Start this step again"\./);
  const onMain = press(S.startOf(1), 'edit-steps', 'add-model', 'commit-more');
  assert.equal(S.canAct(S.startOf(1), 'edit-steps') && S.canAct(S.startOf(1), 'commit-more'), true);
  assert.notEqual(onMain.state.branches.main, 'ce5c319');
  assert.equal(onMain.state.head.branch, 'main');
  assert.ok(!('try-more-steps' in onMain.state.branches));
  // Step 5 and quiz 2 wording (review fixes).
  assert.match(flat(step(5)), /Name a branch for what it does, short: try-more-steps, fix-slope-test\./);
  assert.match(html, /<legend>You merge a branch into main\. The branch has new commits, and main has no commit the branch lacks\. What does git do\?<\/legend>/);
  assert.match(src, /'Say what they do'/);
  // Step 3: the folder line says what the text says.
  assert.match(flat(step(3)), /model\.py has STEPS = 2000 again, mean miss 5\.65/);
  assert.match(flat(step(3)), /git refuses to switch if the switch would overwrite your unsaved edits/);
  // Step 4: fast-forward makes no commit; the merge commit has two parents.
  assert.match(flat(step(4)), /This is a fast-forward: no new commit\./);
  assert.match(flat(step(4)), /git makes a merge commit, 5e0323e, with two parents/);
  assert.match(flat(step(4)), /git says it is already up to date/);
  assert.match(flat(step(4)), /Real git suggests Merge branch 'try-more-steps' into main/);
  // Step 5: every commit stays after the delete; one label left.
  assert.match(flat(step(5)), /The label goes; every commit stays, because main reaches them all\./);
  assert.match(flat(step(5)), /git branch -d refuses to delete a branch with commits that are not merged yet\./);
  assert.match(flat(step(5)), /The next lesson, merge conflicts/);
});

test('wording and brand rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body, /\b(thinks?|knows?|understands?|wants?|decides)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src + storySrc, /innerHTML|\beval\(|new Function/);
  assert.doesNotMatch(body, /\b(color|behavior|optimiz|center)\b/i);
  assert.doesNotMatch(body, /GitHub/);
});
