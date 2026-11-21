import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { status, log, merge3, commit, merge, add, edit, resolve } from '../assets/git.js';
import { kitFiles } from '../assets/git-kit.js';
import { fit, meanMiss, parseSettings, runTests, SETTINGS_GOOD, SETTINGS_FAST, THRESHOLD } from '../assets/toy-ci.js';
import * as story from '../assets/toolkit-story.js';
import * as S from '../git-conflicts/stage.js';

const html = readFileSync(new URL('../git-conflicts/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../git-conflicts/stage.js', import.meta.url), 'utf8');
const storySrc = readFileSync(new URL('../assets/toolkit-story.js', import.meta.url), 'utf8');
const KIT = kitFiles();
const step = (n) => html.slice(html.indexOf(`id="step-${n}"`), n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"'));
const unesc = (h) => h.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/&quot;/g, '"');
const text = (h) => unesc(h.replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ');
const flat = (h) => text(h).replace(/ ([.,:;)])/g, '$1').replace(/\( /g, '(');
const score = (st) => meanMiss(fit(st)).toFixed(2);
const press = (live, ...ids) => ids.reduce((l, id) => {
  const r = S.act(l, id);
  assert.ok(!r.error, `${id}: ${r.error}`);
  return r.live;
}, live);
const happening = (n) => step(n).slice(step(n).indexOf('class="happening"'), step(n).indexOf('</div>'));

test('the T4 story, pinned', () => {
  const fin = story.t4Final();
  assert.deepEqual(log(fin).slice(0, 7).map((c) => [c.id, c.message, c.parents]), [
    ['1339b1d', "Merge branch 'try-faster-rate'", ['268750d', '6925205']],
    ['268750d', 'Say what LEARNING_RATE does', ['ca389a1']],
    ['6925205', 'Try a learning rate of 0.02', ['ca389a1']],
    ['ca389a1', "Merge branch 'note-steps'", ['20d9fa0', '28438ac']],
    ['20d9fa0', 'Say in the README where the settings are', ['af65b8e']],
    ['28438ac', 'Say what STEPS counts', ['af65b8e']],
    ['af65b8e', 'Keep 2000 steps: 4000 did not improve the fit', ['6fc99c3']],
  ]);
  assert.equal(log(fin).length, 15);
  assert.equal(log(fin, '1339b1d').length, 15);
  // T4 starts where T3 ends; it ends clean on main with only main.
  assert.equal(story.t3Final().branches.main, 'af65b8e');
  assert.deepEqual(fin.head, { branch: 'main' });
  assert.deepEqual(Object.keys(fin.branches), ['main']);
  assert.equal(fin.conflict, null);
  assert.deepEqual(status(fin), { staged: [], changed: [], untracked: [], conflicted: [] });
  // model.py is the kit's with a comment on each settings line; the settings are the kit's.
  const expected = KIT['model.py']
    .replace('LEARNING_RATE = 0.01\n', 'LEARNING_RATE = 0.01  # how big each nudge is\n')
    .replace('STEPS = 2000\n', 'STEPS = 2000  # how many times the fit nudges a and b\n');
  assert.equal(fin.files['model.py'], expected);
  assert.deepEqual(parseSettings(fin.files['model.py']), SETTINGS_GOOD);
  assert.equal(fin.files['README.md'], story.README_V5);
  for (const p of ['test_model.py', '.gitignore']) assert.equal(fin.files[p], KIT[p], p);
  // Step starts.
  const where = (s) => [s.head.branch, { ...s.branches }, s.conflict ? [...s.conflict.paths] : null];
  assert.deepEqual(where(S.stepState(0)), ['main', { main: '20d9fa0', 'note-steps': '28438ac' }, null]);
  assert.deepEqual(where(S.stepState(1)), ['main', { main: '268750d', 'try-faster-rate': '6925205' }, null]);
  assert.deepEqual(where(S.stepState(2)), ['main', { main: '268750d', 'try-faster-rate': '6925205' }, ['model.py']]);
  assert.deepEqual(where(S.stepState(3)), ['main', { main: '268750d', 'try-faster-rate': '6925205' }, []]);
  assert.deepEqual(where(S.stepState(4)), ['main', { main: '1339b1d', 'try-faster-rate': '6925205' }, null]);
  assert.equal(story.T4.choice, 'ours');
  assert.doesNotMatch(storySrc.replace(/\/\/.*$/gm, ''), /\b\d+\.\d+\b/);
  for (const m of [story.T4.steps, story.T4.readme, story.T4.faster, story.T4.rate]) assert.ok(m.length <= 50, m);
});

test('marker text exact', () => {
  const s = S.stepState(2);
  // As git writes them: <<<<<<< HEAD, our lines, =======, their lines, >>>>>>> <branch merged in>.
  assert.equal(S.markerBlock(s.files['model.py']), [
    '<<<<<<< HEAD',
    'LEARNING_RATE = 0.01  # how big each nudge is',
    '=======',
    'LEARNING_RATE = 0.02',
    '>>>>>>> try-faster-rate',
  ].join('\n'));
  // Everything else in the file is main's text (the block replaces just the LEARNING_RATE line).
  assert.equal(s.files['model.py'].replace(`${S.markerBlock(s.files['model.py'])}\n`, 'LEARNING_RATE = 0.01  # how big each nudge is\n'), story.MODEL_RATE_NOTE);
  assert.ok(S.hasMarkers(s.files['model.py']));
  assert.ok(Number.isNaN(S.scoreOf(s.files['model.py'])));
  assert.deepEqual(s.conflict.hunks['model.py'], [{
    base: 'LEARNING_RATE = 0.01\n', ours: 'LEARNING_RATE = 0.01  # how big each nudge is\n', theirs: 'LEARNING_RATE = 0.02\n',
  }]);
  // The page's own marker text matches.
  const s2 = flat(happening(2));
  assert.ok(s2.includes('<<<<<<< HEAD starts main\'s version'));
  assert.ok(s2.includes('======= divides them'));
  assert.ok(s2.includes('>>>>>>> try-faster-rate ends the branch\'s version'));
  assert.deepEqual(S.excerpt(s.files['model.py']).filter((r) => r.marker).map((r) => [r.n, r.text]),
    [[8, '<<<<<<< HEAD'], [10, '======='], [12, '>>>>>>> try-faster-rate']]);
  assert.equal(S.folderLine(s), 'In the folder: model.py holds conflict markers, so Python cannot run it until they are gone');
});

test('the markers are not Python', { skip: spawnSync('python3', ['--version']).error ? 'python3 is not installed' : false }, () => {
  const dir = mkdtempSync(join(tmpdir(), 'tk4-'));
  try {
    writeFileSync(join(dir, 'model.py'), S.stepState(2).files['model.py']);
    const r = spawnSync('python3', ['-I', '-m', 'py_compile', 'model.py'], { cwd: dir, encoding: 'utf8' });
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /SyntaxError/);
    // "Both lines": Python keeps the later assignment, as parseSettings does.
    writeFileSync(join(dir, 'both.py'), story.t4Resolved('both').files['model.py']);
    const b = spawnSync('python3', ['-I', '-c', "g = {'__name__': 'both'}; exec(open('both.py').read(), g); print(g['LEARNING_RATE'], g['STEPS'])"], { cwd: dir, encoding: 'utf8' });
    assert.equal(b.status, 0, b.stderr);
    assert.equal(b.stdout.trim(), `${SETTINGS_FAST.learningRate} ${SETTINGS_GOOD.steps}`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('each choice\'s score', () => {
  const rows = S.CHOICES.map((c) => {
    const o = S.choiceOutcome(c.id);
    return [c.id, o.rates, o.learningRate, o.score.toFixed(2), o.pass];
  });
  assert.deepEqual(rows, [
    ['ours', ['LEARNING_RATE = 0.01  # how big each nudge is'], 0.01, '5.65', true],
    ['theirs', ['LEARNING_RATE = 0.02'], 0.02, '5.66', true],
    ['both', ['LEARNING_RATE = 0.01  # how big each nudge is', 'LEARNING_RATE = 0.02'], 0.02, '5.66', true],
  ]);
  // Every score is meanMiss(fit(settings)) from toy-ci, and every rate offered is a stable setting.
  assert.equal(score(SETTINGS_GOOD), '5.65');
  assert.equal(score(SETTINGS_FAST), '5.66');
  for (const c of story.T4_CHOICES) {
    const o = S.choiceOutcome(c);
    assert.ok([SETTINGS_GOOD.learningRate, SETTINGS_FAST.learningRate].includes(o.learningRate));
    assert.ok(Number.isFinite(o.score));
    assert.equal(o.score, meanMiss(fit(parseSettings(o.text))));
    assert.ok(!S.hasMarkers(o.text));
    const t = story.t4Resolved(c);
    assert.equal(runTests(t.files['model.py'], t.files['test_model.py']).pass, true);
    // git add staged it: the conflict is closed for model.py, the merge still open.
    assert.deepEqual(t.conflict.paths, []);
    assert.equal(t.index['model.py'], t.files['model.py']);
  }
  assert.ok(!src.includes('0.05') && !html.includes('0.05'));
  assert.equal(S.choiceLine('both'), 'Python keeps the later line, so it runs with LEARNING_RATE = 0.02: mean miss 5.66 ✓ tests pass');
  assert.equal(S.choiceLine('ours'), 'Python runs with LEARNING_RATE = 0.01: mean miss 5.65 ✓ tests pass');
  // The menu edits model.py in the folder (edit()); the conflict stays open until git add, which
  // only stages (add()), as git.js resolve() would in one go.
  const open = S.startOf(2);
  assert.equal(S.canAct(open, 'add-model'), false);
  assert.equal(S.offReason(open, 'add-model'), 'Off until you pick in the Keep menu: real git would stage the conflict markers too.');
  assert.equal(S.offReason(S.pickChoice('ours', open).live, 'add-model'), '');
  for (const c of story.T4_CHOICES) {
    const r = S.pickChoice(c, open);
    assert.equal(r.undone, '');
    const s = r.live.state;
    assert.deepEqual(s, edit(S.stepState(2), 'model.py', S.choiceOutcome(c).text).state);
    assert.deepEqual(s, story.t4Edited(c));
    assert.deepEqual(s.conflict.paths, ['model.py']);
    assert.equal(s.index['model.py'], S.stepState(2).index['model.py']);
    assert.deepEqual(status(s).conflicted, ['model.py']);
    assert.ok(S.statusLines(s).includes('Unmerged, both modified: model.py'));
    const o = S.choiceOutcome(c);
    assert.equal(S.folderLine(s), `In the folder: model.py has LEARNING_RATE = ${o.learningRate}, STEPS = 2000; mean miss ${o.score.toFixed(2)} ✓ tests pass`);
    assert.equal(S.pickText(r), `model.py edited: kept ${S.CHOICES.find((x) => x.id === c).label}.`);
    assert.equal(S.canAct(r.live, 'add-model'), true);
    const added = S.act(r.live, 'add-model');
    assert.deepEqual(added.live.state, add(s, 'model.py').state);
    assert.deepEqual(added.live.state, story.t4Resolved(c));
    assert.deepEqual(added.live.state, resolve(S.stepState(2), 'model.py', c).state);
    assert.equal(added.live.state.files['model.py'], s.files['model.py']);
    // Changing the menu after git add (or after the commit) undoes them, and says so.
    const again = S.pickChoice(c, added.live);
    assert.equal(again.undone, 'add');
    assert.deepEqual(again.live.state, story.t4Edited(c));
    assert.ok(S.pickText(again).endsWith(' git add undone; press it again.'));
    const committed = S.act(added.live, 'commit-merge').live;
    assert.equal(S.pickChoice(c, committed).undone, 'commit');
  }
  assert.deepEqual(S.CHOICES.map((c) => c.label), ["main's line (HEAD)", "try-faster-rate's line", 'both lines, one after the other']);
});

test('different lines merge by themselves', () => {
  const live = S.startOf(0);
  assert.deepEqual(S.threeWay(live.state, 'note-steps').map((r) => [r.path, r.ours.length > 0, r.theirs.length > 0, r.outcome]), [
    ['README.md', true, false, "only main changed it: git keeps main's lines"],
    ['model.py', false, true, 'only note-steps changed it: git takes the lines from note-steps'],
  ]);
  assert.equal(S.baseId(live.state, 'note-steps'), 'af65b8e');
  const r = S.act(live, 'merge-side');
  assert.equal(r.kind, 'merge');
  const s = r.live.state;
  assert.deepEqual(s, story.t4CleanMerged());
  const mc = s.commits[s.branches.main];
  assert.equal(mc.id, 'ca389a1');
  assert.deepEqual(mc.parents, ['20d9fa0', '28438ac']);
  assert.equal(mc.tree['model.py'], story.MODEL_STEPS_NOTE);
  assert.equal(mc.tree['README.md'], story.README_V5);
  assert.equal(s.conflict, null);
  assert.equal(S.resultText(r), 'git merge note-steps: no conflict; made the merge commit ca389a1, with two parents');
  // The fold: in one file, changes with an unchanged line between them merge; neighbouring lines clash.
  const base = 'a\nb\nc\n';
  assert.equal(merge3(base, 'A\nb\nc\n', 'a\nb\nC\n').text, 'A\nb\nC\n');
  assert.equal(merge3(base, 'A\nb\nc\n', 'a\nB\nc\n').clean, false);
  // The three-way rule: same change on both sides is taken once.
  assert.equal(merge3(base, 'a\nB\nc\n', 'a\nB\nc\n').text, 'a\nB\nc\n');
});

test('the same line conflicts and the merge stops', () => {
  const live = S.startOf(1);
  assert.deepEqual(S.threeWay(live.state, 'try-faster-rate').map((r) => [r.path, r.ours, r.theirs, r.outcome]), [
    ['model.py', ['− LEARNING_RATE = 0.01', '+ LEARNING_RATE = 0.01  # how big each nudge is'],
      ['− LEARNING_RATE = 0.01', '+ LEARNING_RATE = 0.02'], 'both changed the same line: conflict, git stops and asks you'],
  ]);
  assert.equal(S.baseId(live.state, 'try-faster-rate'), 'ca389a1');
  const r = S.act(live, 'merge');
  assert.equal(r.kind, 'conflict');
  assert.deepEqual(r.live.state, S.stepState(2));
  // No merge commit yet: main has not moved.
  assert.equal(r.live.state.branches.main, live.state.branches.main);
  assert.equal(r.live.state.commits, live.state.commits);
  assert.equal(S.resultText(r), 'git merge try-faster-rate: conflict in model.py; no commit made yet');
  assert.deepEqual(S.statusLines(r.live.state), ['On branch main', 'In the middle of a merge: fix the conflicts, then git add and git commit', 'Unmerged, both modified: model.py']);
  // Merging again is refused, state unchanged.
  const again = S.act(r.live, 'merge');
  assert.equal(again.error, 'fix the conflict and commit first');
  assert.equal(again.live, r.live);
});

test('merge commit has two parents', () => {
  // Committing before git add is refused, state unchanged.
  const open = S.startOf(2);
  const early = S.act(open, 'commit-merge');
  assert.equal(early.error, 'unresolved conflicts in model.py: resolve them and add them first');
  assert.equal(early.live, open);
  assert.equal(S.resultText(early), 'git commit --no-edit: refused, unresolved conflicts in model.py: resolve them and add them first');
  assert.equal(S.canAct(open, 'add-model'), false);
  const picked = S.pickChoice('ours', open).live;
  const early2 = S.act(picked, 'commit-merge');
  assert.equal(early2.error, 'unresolved conflicts in model.py: resolve them and add them first');
  const added = press(picked, 'add-model');
  assert.equal(S.canAct(added, 'add-model'), false);
  assert.deepEqual(S.statusLines(added.state), ['On branch main', 'All conflicts fixed, still merging: git commit finishes the merge']);
  // Step 4: the story's commit.
  const live = S.startOf(3);
  assert.deepEqual(live.state, added.state);
  assert.deepEqual(S.parentsLines(live.state), ['No merge commit yet: press git commit --no-edit.']);
  const r = S.act(live, 'commit-merge');
  assert.equal(r.command, 'git commit --no-edit');
  const s = r.live.state;
  const mc = s.commits[s.branches.main];
  assert.equal(mc.id, '1339b1d');
  assert.deepEqual(mc.parents, ['268750d', '6925205']);
  assert.equal(mc.message, "Merge branch 'try-faster-rate'");
  assert.equal(s.conflict, null);
  assert.deepEqual(s, S.stepState(4));
  assert.deepEqual(S.parentsLines(s), [
    "Merge commit 1339b1d: Merge branch 'try-faster-rate'",
    'Parent 1: 268750d (main before the merge)',
    'Parent 2: 6925205 (try-faster-rate)',
  ]);
  assert.equal(S.folderLine(s), 'In the folder: model.py has LEARNING_RATE = 0.01, STEPS = 2000; mean miss 5.65 ✓ tests pass');
  assert.equal(runTests(mc.tree['model.py'], mc.tree['test_model.py']).pass, true);
  assert.equal(S.canAct(r.live, 'commit-merge'), false);
  // The git.js equivalents agree: merge, add, commit.
  const g = commit(add(merge(story.t4StepState(1), 'try-faster-rate').state, 'model.py').state);
  assert.equal(g.state.commits[g.state.branches.main].parents.length, 2);
});

test('deleting the merged branch keeps its commit', () => {
  const live = S.startOf(4);
  const r = S.act(live, 'delete');
  assert.equal(r.command, 'git branch -d try-faster-rate');
  assert.deepEqual(r.live.state, story.t4Final());
  assert.ok('6925205' in r.live.state.commits);
  assert.ok(log(r.live.state).some((c) => c.id === '6925205'));
  assert.deepEqual(S.branchList(r.live.state), ['* main']);
  assert.equal(S.canAct(r.live, 'delete'), false);
});

test('stepState(i) is the same after any prior clicks', () => {
  const fresh = Array.from({ length: S.COUNT }, (_, i) => JSON.stringify(S.stepState(i)));
  const all = [...new Set(S.ACTIONS.flat())];
  for (let i = 0; i < S.COUNT; i++) {
    for (const c of story.T4_CHOICES) {
      let live = S.startOf(i, c);
      for (let k = 0; k < 3; k++) {
        for (const id of all) {
          const r = S.act(live, id);
          if (!r.error) live = r.live;
        }
      }
    }
    for (let j = 0; j < S.COUNT; j++) assert.equal(JSON.stringify(S.stepState(j)), fresh[j]);
    assert.deepEqual(S.startOf(i), { state: S.stepState(i), choice: null });
  }
  assert.ok(Object.isFrozen(S.stepState(2)) && Object.isFrozen(S.stepState(2).conflict));
  // Earlier lessons' states are untouched by T4's section.
  assert.equal(log(story.t1Final())[0].id, '75d9ee6');
  assert.equal(log(story.t2Final())[0].id, 'ce5c319');
  assert.equal(log(story.t3Final())[0].id, 'af65b8e');
});

test('every button command is the command its press reports', () => {
  for (let i = 0; i < S.COUNT; i++) {
    const live = S.startOf(i);
    for (const id of S.ACTIONS[i]) {
      assert.equal(S.act(live, id).command, S.commandFor(live, id));
      assert.ok(S.labelFor(live, id).startsWith('git '));
    }
  }
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.deepEqual(v, {
    'start-id': 'af65b8e', 'side-id': '28438ac', 'readme-id': '20d9fa0', 'merge1-id': 'ca389a1',
    'fast-id': '6925205', 'rate-id': '268750d', 'merge2-id': '1339b1d',
    'merge-msg': "Merge branch 'try-faster-rate'",
    'lr-good': String(SETTINGS_GOOD.learningRate), 'lr-fast': String(SETTINGS_FAST.learningRate),
    'miss-ours': score(SETTINGS_GOOD), 'miss-theirs': score(SETTINGS_FAST), 'miss-both': score(SETTINGS_FAST),
    'threshold': String(THRESHOLD),
  });
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 25);
  for (const [, key, t] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(t.replace(/&amp;/g, '&'), v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  const bare = html.replace(/<span data-value="[^"]+">[^<]*<\/span>/g, '');
  for (const c of log(story.t4Final())) assert.ok(!bare.includes(c.id), `bare id ${c.id}`);
  assert.doesNotMatch(bare.slice(bare.indexOf('<main')), /\b\d+\.\d\d\b/);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, S.COUNT);
  assert.match(html, /<title>Merge conflicts · ML Explorer<\/title>/);
  assert.match(html, /<h1>Merge conflicts<\/h1>/);
  assert.equal((html.match(/<h1>/g) || []).length, 1);
  assert.equal((html.match(/class="crumbs"/g) || []).length, 1);
  assert.match(html, /<p class="crumbs"><a href="\/ml\/">ML Explorer<\/a> · Toolkit · Git<\/p>/);
  assert.match(html, /data-lesson="git-conflicts"/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/git-conflicts\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/git-remotes\/">Next lesson: GitHub and pull requests →<\/a>/);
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
  for (const c of ['git merge note-steps', 'git merge try-faster-rate', 'git status', 'git add model.py', 'git commit --no-edit',
    'git merge --abort', 'git branch -d try-faster-rate']) assert.ok(foldText.includes(c), c);
  for (let i = 0; i < S.COUNT; i++) for (const id of S.ACTIONS[i]) assert.ok(foldText.includes(S.commandFor(S.startOf(i), id)), id);
  assert.match(html, /section 3\.2, "Basic Branching and Merging", including "Basic Merge Conflicts"/);
  assert.match(html, /"How conflicts are presented" and "How to resolve conflicts"/);
  assert.match(html, /<summary>The three-way merge rule<\/summary>/);
});

test('claims in the step text hold', () => {
  const s1 = flat(happening(1)), s2 = flat(happening(2)), s3 = flat(happening(3)), s4 = flat(happening(4)), s5 = flat(happening(5));
  assert.ok(s1.includes('so git keeps both and makes the merge commit ca389a1 without asking'));
  assert.ok(s1.includes('the commit where they split, af65b8e'));
  assert.ok(s2.includes('Git stops with no merge commit and writes both versions into model.py'));
  assert.ok(s2.includes('the markers are not Python, so the file cannot run until they are gone'));
  assert.ok(s3.includes("main's line keeps 0.01: mean miss 5.65. The branch's line gives 0.02: 5.66."));
  assert.ok(s3.includes('Python runs them in order, so the later one wins: 0.02, mean miss 5.66, and the first line does nothing'));
  assert.ok(s3.includes('staging the file tells git the conflict is resolved'));
  assert.ok(flat(step(3)).includes('The "Keep" menu edits model.py for you'));
  assert.ok(s3.includes('Press "git commit --no-edit" before git add and git refuses: the conflict is still open'));
  assert.ok(s4.includes('merge commit 1339b1d has two parents, 268750d (main\'s last commit) and 6925205 (the branch\'s)'));
  assert.ok(!s4.includes('refused'));
  assert.ok(s4.includes('git merge --abort tries to put everything back as it was before the merge'));
  assert.ok(s1.includes('a comment (a note after #, which Python skips)'));
  assert.ok(s2.includes('for git, that still changes it'));
  assert.ok(s2.includes('The branch note-steps is merged: its label is gone, its commit stays on the graph\'s lower line'));
  assert.ok(s2.includes('(− a line taken out, + a line put in)'));
  assert.ok(s5.includes('its commit, 6925205, stays, because main reaches it through the merge commit'));
  // Step 5's advice is advice, not a guarantee; pull is fetch + merge (as the next lesson shows).
  assert.ok(s5.includes('Some habits tend to make them rarer and smaller'));
  assert.ok(s5.includes('no habit stops conflicts for good'));
  assert.ok(s5.includes("shows pull: it fetches others' commits and merges them into yours"));
  assert.doesNotMatch(s5, /\b(always|never|guarantee|prevents?)\b/i);
  // Step 1's lede and the fold.
  assert.ok(flat(step(1)).includes("In this page's model, changes on neighbouring lines count as one stretch, so they clash."));
  // Word budget per step.
  for (let n = 1; n <= 5; n++) {
    const words = text(happening(n)).trim().split(' ').length;
    assert.ok(words <= 110, `step ${n}: ${words} words`);
  }
});

test('wording and brand rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body, /\b(thinks?|knows?|understands?|wants?|decides)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src + storySrc, /innerHTML|\beval\(|new Function/);
  assert.doesNotMatch(body, /\b(color|behavior|optimiz|center)\b/i);
  // GitHub is named only to point at the next lesson.
  assert.equal((body.match(/GitHub/g) || []).length, 2);
});

test('setLine keeps a trailing comment', () => {
  const fin = story.t4Final().files['model.py'];
  const five = story.setLine(fin, 'STEPS', 2000, 5);
  assert.ok(five.includes('\nSTEPS = 5  # how many times the fit nudges a and b\n'));
  assert.equal(five.replace('STEPS = 5 ', 'STEPS = 2000 '), fin);
  assert.equal(parseSettings(five).steps, 5);
  assert.equal(story.setLine('LEARNING_RATE = 0.01\n', 'LEARNING_RATE', 0.01, 0.02), 'LEARNING_RATE = 0.02\n');
  // Only the exact value matches: 0.01 is not 0.015, and 2000 is not 20000.
  assert.throws(() => story.setLine('LEARNING_RATE = 0.015\n', 'LEARNING_RATE', 0.01, 1));
  assert.throws(() => story.setLine('STEPS = 20000\n', 'STEPS', 2000, 5));
  assert.throws(() => story.setLine('STEPS = 2000x\n', 'STEPS', 2000, 5));
  // The comment must be on the same line: a # on the next line is not taken along.
  assert.equal(story.setLine('STEPS = 2000\n# note\n', 'STEPS', 2000, 5), 'STEPS = 5\n# note\n');
  assert.ok(flat(step(3)).includes('real git would stage the markers too. The page keeps "git add model.py" off until you pick.'));
});
