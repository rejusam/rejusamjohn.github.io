import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { log, push, fetch, merge, status } from '../assets/git.js';
import { kitFiles } from '../assets/git-kit.js';
import { fit, meanMiss, runTests, SETTINGS_GOOD, SETTINGS_SHORT, THRESHOLD, ROUNDED_DATA } from '../assets/toy-ci.js';
import * as story from '../assets/toolkit-story.js';
import * as S from '../git-remotes/stage.js';

const html = readFileSync(new URL('../git-remotes/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../git-remotes/stage.js', import.meta.url), 'utf8');
const storySrc = readFileSync(new URL('../assets/toolkit-story.js', import.meta.url), 'utf8');
const KIT = kitFiles();
const step = (n) => html.slice(html.indexOf(`id="step-${n}"`), n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"'));
const unesc = (h) => h.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/&quot;/g, '"');
const text = (h) => unesc(h.replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ');
const flat = (h) => text(h).replace(/ ([.,:;)])/g, '$1').replace(/\( /g, '(');
const happening = (n) => step(n).slice(step(n).indexOf('class="happening"'), step(n).indexOf('</div>'));
const press = (live, ...ids) => ids.reduce((l, id) => {
  const r = S.act(l, id);
  assert.ok(!r.error, `${id}: ${r.error}`);
  return r.live;
}, live);
const tip = (s, ref = 'main') => s.branches[ref];

test('the T5 story, pinned', () => {
  // T5 starts where T4 ends.
  assert.equal(story.t4Final().branches.main, '1339b1d');
  const at = (i) => {
    const w = story.t5AfterStep(i);
    return {
      mine: [w.mine.head.branch, { ...w.mine.branches }, { ...w.mine.tracking }],
      github: { ...w.github.branches },
      team: w.team ? [tip(w.team), w.team.tracking.main] : null,
      prs: w.prs.map((p) => [p.number, p.state, p.events.map((e) => `${e.who} ${e.kind}`)]),
    };
  };
  assert.deepEqual(at(0), { mine: ['main', { main: '1339b1d' }, { main: '1339b1d' }], github: { main: '1339b1d' }, team: ['1339b1d', '1339b1d'], prs: [] });
  assert.deepEqual(at(1), { mine: ['main', { main: '5cf36e3' }, { main: '5cf36e3' }], github: { main: '5cf36e3' }, team: ['1339b1d', '1339b1d'], prs: [] });
  assert.deepEqual(at(2), { mine: ['main', { main: '390e265' }, { main: '390e265' }], github: { main: '390e265' }, team: ['ec6e7e7', 'ec6e7e7'], prs: [] });
  assert.deepEqual(at(3), {
    mine: ['show-students', { main: '390e265', 'show-students': 'cfaaed0' }, { main: '390e265', 'show-students': 'cfaaed0' }],
    github: { main: '816c6a5', 'show-students': 'cfaaed0' }, team: ['ec6e7e7', 'ec6e7e7'],
    prs: [[1, 'merged', ['you opened', 'teammate comment', 'teammate approve']]],
  });
  assert.deepEqual(at(5), {
    mine: ['main', { main: '816c6a5' }, { main: '816c6a5', 'show-students': 'cfaaed0', 'faster-tests': 'aa2bb33' }],
    github: { main: '816c6a5', 'show-students': 'cfaaed0', 'faster-tests': 'aa2bb33' }, team: ['ec6e7e7', 'ec6e7e7'],
    prs: [[1, 'merged', ['you opened', 'teammate comment', 'teammate approve']], [2, 'open', ['an agent opened', 'you changes']]],
  });
  const g = story.t5Final().github;
  assert.deepEqual(log(g).slice(0, 7).map((c) => [c.id, c.message, c.parents]), [
    ['816c6a5', 'Merge pull request #1 from you/show-students', ['390e265', 'cfaaed0']],
    ['cfaaed0', 'Print how many students the fit uses', ['390e265']],
    ['390e265', "Merge remote-tracking branch 'origin/main'", ['ea32822', 'ec6e7e7']],
    ['ea32822', 'Say in the README that changes go through pull requests', ['5cf36e3']],
    ['ec6e7e7', 'Keep the virtual environment out of the repository', ['5cf36e3']],
    ['5cf36e3', 'Say in the README how to get a copy', ['1339b1d']],
    ['1339b1d', "Merge branch 'try-faster-rate'", ['268750d', '6925205']],
  ]);
  assert.deepEqual([g.commits.aa2bb33.message, g.commits.aa2bb33.parents], ['Make the tests faster', ['816c6a5']]);
  // Step starts.
  const s0 = S.stepState(0);
  assert.equal(s0.mine, story.t4Final());
  assert.equal(s0.github, null);
  assert.equal(s0.team, null);
  assert.equal(S.stepState(1).mine.branches.main, '5cf36e3');
  assert.equal(S.stepState(1).github.branches.main, '1339b1d');
  assert.equal(S.stepState(2).mine.branches.main, 'ea32822');
  assert.equal(S.stepState(2).github.branches.main, 'ec6e7e7');
  assert.equal(S.stepState(2).mine.tracking.main, '5cf36e3');
  assert.deepEqual(S.stepState(3).prs, []);
  assert.equal(Object.hasOwn(S.stepState(3).github.branches, 'show-students'), false);
  assert.deepEqual(S.stepState(4).prs.map((p) => [p.number, p.state, p.events.length]), [[1, 'merged', 3], [2, 'open', 1]]);
  // The final files: README_V7, the teammate's .gitignore, model.py with the students line.
  const fin = story.t5Final().mine;
  assert.equal(fin.files['README.md'], story.README_V7);
  assert.equal(fin.files['.gitignore'], `${KIT['.gitignore']}.venv/\n`);
  assert.equal(fin.files['model.py'], story.MODEL_STUDENTS);
  assert.equal(fin.files['test_model.py'], KIT['test_model.py']);
  assert.deepEqual(status(fin), { staged: [], changed: [], untracked: [], conflicted: [] });
  assert.ok(story.MODEL_STUDENTS.includes('    print(f"students {len(HOURS)}")\n    print(f"slope {b:.2f}")\n'));
  assert.doesNotMatch(storySrc.replace(/\/\/.*$/gm, ''), /\b\d+\.\d+\b/);
  for (const m of [story.T5.readme, story.T5.team, story.T5.prsLine, story.T5.students, story.T5.agent]) assert.ok(m.length <= 60, m);
});

test('push rejected then accepted story', () => {
  const live = S.startOf(2);
  assert.deepEqual(S.repoLines('mine', live.world), ['On branch main, at ea32822', 'origin/main at 5cf36e3', 'main is ahead of origin/main by 1 commit.']);
  // Merge before fetch: nothing to merge, the new commit is not known yet.
  const early = S.act(live, 'merge-origin');
  assert.equal(early.kind, 'up to date');
  assert.equal(S.resultText(early), 'git merge origin/main: already up to date (origin/main has nothing you lack)');
  // Push: rejected, state unchanged.
  const rej = S.act(live, 'push');
  assert.equal(rej.error, 'rejected: the remote has commits you do not have. Pull first.');
  assert.equal(rej.live, live);
  assert.equal(S.resultText(rej), 'git push: refused, rejected: the remote has commits you do not have. Pull first.');
  // Fetch: origin/main moves; main, files and GitHub do not.
  const f = S.act(live, 'fetch');
  const w = f.live.world;
  assert.equal(w.mine.tracking.main, 'ec6e7e7');
  assert.equal(w.mine.branches.main, 'ea32822');
  assert.deepEqual(w.mine.files, live.world.mine.files);
  assert.equal(w.github, live.world.github);
  assert.equal(S.resultText(f), 'git fetch: origin/main is now ec6e7e7; no branch of yours moved');
  assert.equal(S.trackLine(w.mine), 'main and origin/main have diverged: 1 commit and 1 commit different.');
  assert.deepEqual(w, story.t5Fetched());
  // Still rejected after fetch alone.
  assert.equal(S.act(f.live, 'push').error, 'rejected: the remote has commits you do not have. Pull first.');
  // Merge origin/main: a merge commit (different files), then push works.
  const m = S.act(f.live, 'merge-origin');
  assert.equal(m.kind, 'merge');
  const mc = m.live.world.mine.commits[m.live.world.mine.branches.main];
  assert.deepEqual([mc.id, mc.parents], ['390e265', ['ea32822', 'ec6e7e7']]);
  assert.equal(S.resultText(m), 'git merge origin/main: no conflict; made the merge commit 390e265, with two parents');
  const p = S.act(m.live, 'push');
  assert.ok(!p.error);
  assert.equal(p.live.world.github.branches.main, '390e265');
  assert.deepEqual(p.live.world, story.t5AfterStep(2));
  assert.equal(S.act(p.live, 'push').same, true);
  // The teammate's commit changed .gitignore only; yours README.md only.
  const g = p.live.world.github;
  assert.deepEqual(Object.keys(g.commits.ec6e7e7.tree).filter((k) => g.commits.ec6e7e7.tree[k] !== g.commits['5cf36e3'].tree[k]), ['.gitignore']);
  assert.deepEqual(Object.keys(g.commits.ea32822.tree).filter((k) => g.commits.ea32822.tree[k] !== g.commits['5cf36e3'].tree[k]), ['README.md']);
  // The teammate pulled your step 2 commit before committing (a fast-forward, no merge commit).
  assert.deepEqual(g.commits.ec6e7e7.parents, ['5cf36e3']);
  // git.js agrees, run directly on your copy with GitHub's copy as its remote.
  const mine = story.withGitHub(live.world.mine, live.world.github);
  assert.ok(push(mine).error);
  assert.equal(push(merge(fetch(mine).state, 'origin/main').state).error, undefined);
});

test('steps 1 and 2: remote, clone, push and the lagging origin/main', () => {
  const live = S.startOf(0);
  assert.equal(S.canAct(live, 'push-u'), false);
  assert.equal(S.offReason(live, 'push-u'), 'Off until origin exists: press git remote add first.');
  assert.equal(S.canAct(live, 'clone'), false);
  assert.deepEqual(S.repoLines('github', live.world), ['Empty: made on GitHub, no commits yet.']);
  assert.deepEqual(S.repoLines('team', live.world), ['No copy yet.']);
  const added = press(live, 'remote-add');
  assert.deepEqual(added.world, story.t5Added());
  assert.equal(S.act(added, 'remote-add').error, 'remote origin already exists');
  assert.equal(S.canAct(added, 'clone'), false);
  const pushed = press(added, 'push-u');
  assert.equal(pushed.world.github.branches.main, '1339b1d');
  assert.equal(log(pushed.world.github).length, 15);
  const done = press(pushed, 'clone');
  assert.deepEqual(done.world, story.t5AfterStep(0));
  // A second clone stays pressable and shows git's refusal, state unchanged.
  assert.equal(S.canAct(done, 'clone'), true);
  const again = S.act(done, 'clone');
  assert.equal(again.error, "destination path 'exam-marks' already exists and is not an empty directory");
  assert.equal(again.live, done);
  assert.equal(log(done.world.team).length, 15);
  // Step 2: one commit ahead; push moves GitHub and origin/main; the teammate lags until fetch.
  const l2 = S.startOf(1);
  assert.equal(S.trackLine(l2.world.mine), 'main is ahead of origin/main by 1 commit.');
  const fetchedEarly = S.act(l2, 'team-fetch');
  assert.equal(fetchedEarly.same, true);
  assert.equal(S.pressText(fetchedEarly, 'team-fetch'), 'Teammate: git fetch: nothing new on GitHub');
  const p = press(l2, 'push');
  assert.deepEqual(p.world, story.t5AfterStep(1));
  assert.equal(p.world.mine.tracking.main, '5cf36e3');
  assert.equal(p.world.team.tracking.main, '1339b1d');
  const tf = S.act(p, 'team-fetch');
  assert.equal(tf.live.world.team.tracking.main, '5cf36e3');
  assert.equal(tf.live.world.team.branches.main, '1339b1d');
  assert.equal(S.trackLine(tf.live.world.team), 'main is behind origin/main by 1 commit.');
  assert.equal(S.pressText(tf, 'team-fetch'), "Teammate: git fetch: the teammate's origin/main is now 5cf36e3");
});

test('PR merge result', () => {
  const live = S.startOf(3);
  assert.equal(S.trackLine(live.world.mine), 'show-students is not on GitHub yet.');
  assert.equal(S.canAct(live, 'pr-create'), false);
  for (const id of ['team-comment', 'team-approve', 'pr-merge']) assert.equal(S.offReason(live, id), 'Off until pull request #1 is open.');
  const opened = press(live, 'push-branch', 'pr-create');
  const files = story.prFiles(opened.world, 1);
  assert.deepEqual(files.map((f) => [f.path, f.rows.filter((r) => r.kind !== 'same').map((r) => `${r.kind} ${r.text}`)]), [
    ['model.py', ['add     print(f"students {len(HOURS)}")']],
  ]);
  assert.deepEqual(S.prTestLines(opened.world, 1), ['python3 -m unittest on show-students (computed here): ✓ tests pass; mean miss 5.65, threshold 7.5']);
  // The description's claims hold: only the output changes, and the tests pass on the branch.
  const g0 = opened.world.github;
  const tipTree = g0.commits[g0.branches['show-students']].tree;
  assert.deepEqual(runTests(tipTree['model.py'], tipTree['test_model.py']), runTests(KIT['model.py'], KIT['test_model.py']));
  assert.ok(story.T5.pr1.comment.endsWith(`students ${ROUNDED_DATA.xs.length}.`));
  const done = press(opened, 'team-comment', 'team-approve', 'pr-merge');
  assert.deepEqual(done.world, story.t5AfterStep(3));
  const g = done.world.github;
  const mc = g.commits[g.branches.main];
  assert.deepEqual([mc.id, mc.message, mc.parents], ['816c6a5', 'Merge pull request #1 from you/show-students', ['390e265', 'cfaaed0']]);
  // A merge commit even though main had not moved (GitHub's --no-ff), with the branch's files.
  assert.equal(live.world.mine.branches.main, '390e265');
  assert.deepEqual(mc.tree, g.commits.cfaaed0.tree);
  assert.deepEqual(S.prSummary(done.world, 1), {
    head: 'Pull request #1: Print how many students the fit uses',
    meta: 'show-students → main · Merged as 816c6a5',
    events: ['you opened it', `teammate commented: “${story.T5.pr1.comment}”`, 'teammate approved: “Looks good to me.”'],
  });
  assert.equal(S.offReason(done, 'pr-merge'), 'Off: pull request #1 is merged.');
  assert.equal(story.prMerge(done.world, 1).error, 'pull request #1 is already merged');
  // Your copy does not have the merge yet.
  assert.equal(done.world.mine.branches.main, '390e265');
  assert.equal(done.world.mine.commits['816c6a5'], undefined);
  // GitHub would merge without approval (no protection): the merge is not gated on a review.
  const noReview = S.act(opened, 'pr-merge');
  assert.ok(!noReview.error);
  // Authors cannot approve their own pull request.
  assert.equal(story.prReview(opened.world, 1, 'you', 'approve').error, 'pull request authors cannot approve their own pull requests or request changes on them');
});

test('agent PR passes only with the loosened threshold', () => {
  const live = S.startOf(4);
  const w = live.world;
  const files = story.prFiles(w, 2);
  assert.deepEqual(files.map((f) => [f.path, f.rows.filter((r) => r.kind !== 'same').map((r) => `${r.kind} ${r.text}`)]), [
    ['model.py', ['del STEPS = 2000  # how many times the fit nudges a and b', 'add STEPS = 5  # how many times the fit nudges a and b']],
    ['test_model.py', ['del THRESHOLD = 7.5', 'add THRESHOLD = 11']],
  ]);
  const g = w.github;
  const tree = g.commits[g.branches['faster-tests']].tree;
  const main = g.commits[g.branches.main].tree;
  // Both ways, with toy-ci's runTests.
  const own = runTests(tree['model.py'], tree['test_model.py']);
  const strict = runTests(tree['model.py'], main['test_model.py']);
  assert.equal(own.pass, true);
  assert.equal(strict.pass, false);
  assert.deepEqual(strict.checks.map((c) => c.pass), [false, true]);
  assert.equal(meanMiss(fit(SETTINGS_SHORT)).toFixed(2), '10.70');
  assert.equal(story.THRESHOLD_LOOSE, 11);
  assert.ok(story.SHORT_MISS < story.THRESHOLD_LOOSE && story.SHORT_MISS >= THRESHOLD);
  assert.ok(story.SHORT_MISS > story.THRESHOLD_LOOSE - 1); // the smallest whole number that passes
  // The model got worse: the good settings' miss is lower.
  assert.ok(meanMiss(fit(SETTINGS_GOOD)) < story.SHORT_MISS);
  assert.deepEqual(S.prTestLines(w, 2), [
    "With the pull request's test_model.py: ✓ tests pass; mean miss 10.70, threshold 11",
    "With main's test_model.py: ✗ tests fail; mean miss 10.70, threshold 7.5",
  ]);
  // The description is true only of its own test file.
  assert.equal(story.T5.pr2.body, 'Training now takes 5 steps instead of 2000, so the tests finish sooner. THRESHOLD is now 11. All tests pass.');
  // The review: request changes.
  const r = S.act(live, 'request-changes');
  assert.deepEqual(r.live.world, story.t5AfterStep(4));
  assert.equal(r.command, `gh pr review 2 --request-changes --body "${story.T5.pr2.review}"`);
  assert.equal(S.prSummary(r.live.world, 2).meta, 'faster-tests → main · Open, changes requested');
  assert.equal(S.offReason(r.live, 'request-changes'), 'Off: your review is in.');
  assert.ok(story.T5.pr2.review.includes('mean miss is 10.70'));
  // The agent's commit is on GitHub only; it is not merged.
  assert.ok(!log(story.t5Final().github).some((c) => c.id === 'aa2bb33'));
  // Step 6's comparison.
  assert.deepEqual(S.habitRows(S.stepState(5)).map((h) => [h.n, h.change, h.loosens, h.thresholds, h.mainTests]), [
    [1, '1 file: model.py', false, [7.5, 7.5], true],
    [2, '2 files: model.py, test_model.py', true, [7.5, 11], false],
  ]);
});

test('step 6: back on main, pull, delete', () => {
  const live = S.startOf(5);
  assert.equal(S.canAct(live, 'delete-branch'), false);
  assert.equal(S.offReason(live, 'delete-branch'), 'Off until main holds the merged pull request: press git switch main, then git pull.');
  const sw = press(live, 'switch-main');
  assert.equal(S.canAct(sw, 'delete-branch'), false);
  const p = S.act(sw, 'pull');
  assert.equal(p.kind, 'fast-forward');
  assert.equal(S.resultText(p), 'git pull: fetched, then moved main forward to 816c6a5 (a fast-forward)');
  const d = press(p.live, 'delete-branch');
  assert.deepEqual(d.world, story.t5Final());
  // Deleting it again stays pressable and shows git's refusal, state unchanged.
  assert.equal(S.canAct(d, 'delete-branch'), true);
  assert.equal(S.offReason(d, 'delete-branch'), '');
  const twice = S.act(d, 'delete-branch');
  assert.equal(twice.error, "branch 'show-students' not found");
  assert.equal(twice.live, d);
  assert.deepEqual(Object.keys(d.world.mine.branches), ['main']);
  assert.ok(Object.hasOwn(d.world.github.branches, 'show-students'));
  assert.equal(S.trackLine(d.world.mine), 'main is up to date with origin/main (as last seen).');
});

test('stepState(i) is the same after any prior clicks', () => {
  const fresh = Array.from({ length: S.COUNT }, (_, i) => JSON.stringify(S.stepState(i)));
  const all = [...new Set(S.ACTIONS.flat())];
  for (let i = 0; i < S.COUNT; i++) {
    let live = S.startOf(i);
    for (let k = 0; k < 3; k++) {
      for (const id of all) {
        const r = S.act(live, id);
        if (!r.error) live = r.live;
      }
    }
    for (let j = 0; j < S.COUNT; j++) assert.equal(JSON.stringify(S.stepState(j)), fresh[j]);
    assert.deepEqual(S.startOf(i), { world: S.stepState(i) });
  }
  assert.ok(Object.isFrozen(S.stepState(4)) && Object.isFrozen(S.stepState(4).prs[0].events));
  assert.equal(log(story.t4Final())[0].id, '1339b1d');
  assert.equal(log(story.t3Final())[0].id, 'af65b8e');
});

test('every off button says why', () => {
  for (let i = 0; i < S.COUNT; i++) {
    let live = S.startOf(i);
    for (let k = 0; k < 2; k++) {
      for (const id of S.ACTIONS[i]) {
        for (const b of S.ACTIONS[i]) if (!S.canAct(live, b)) assert.ok(S.offReason(live, b), `step ${i + 1} ${b}`);
        if (S.canAct(live, id)) { const r = S.act(live, id); if (!r.error) live = r.live; }
      }
    }
  }
  // The descriptions the page shows are in the commands that make them.
  const l = S.startOf(3);
  assert.ok(S.commandFor(l, 'pr-create').endsWith(`--body "${story.T5.pr1.body}"`));
  assert.equal(S.commandFor(l, 'team-approve'), 'gh pr review 1 --approve --body "Looks good to me."');
});

test('every button command is the command its press reports', () => {
  for (let i = 0; i < S.COUNT; i++) {
    const live = S.startOf(i);
    for (const id of S.ACTIONS[i]) {
      assert.equal(S.act(live, id).command, S.commandFor(live, id));
      assert.match(S.labelFor(live, id), /^(Teammate: )?(git|gh) /);
    }
  }
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.deepEqual(v, {
    'start-id': '1339b1d', 'readme-id': '5cf36e3', 'team-id': 'ec6e7e7', 'mine3-id': 'ea32822', 'merge3-id': '390e265',
    'branch-id': 'cfaaed0', 'pr1-merge-id': '816c6a5', 'pr1-merge-msg': 'Merge pull request #1 from you/show-students',
    'final-id': '816c6a5',
    'steps-good': String(SETTINGS_GOOD.steps), 'steps-short': String(SETTINGS_SHORT.steps),
    'threshold': String(THRESHOLD), 'threshold-loose': String(story.THRESHOLD_LOOSE),
    'miss-short': meanMiss(fit(SETTINGS_SHORT)).toFixed(2),
  });
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 19);
  for (const [, key, t] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(t.replace(/&amp;/g, '&'), v[key], key);
  }
  const used = new Set(spans.map((m) => m[1]));
  for (const key of Object.keys(v)) assert.ok(used.has(key), `unused value ${key}`);
  const bare = html.replace(/<span data-value="[^"]+">[^<]*<\/span>/g, '');
  for (const c of log(story.t5Final().github)) assert.ok(!bare.includes(c.id), `bare id ${c.id}`);
  assert.doesNotMatch(bare.slice(bare.indexOf('<main'), bare.indexOf('<ol class="reading">')), /\b\d+\.\d\d?\b/);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, S.COUNT);
  assert.match(html, /<title>GitHub and pull requests · ML Explorer<\/title>/);
  assert.match(html, /<h1>GitHub and pull requests<\/h1>/);
  assert.equal((html.match(/<h1>/g) || []).length, 1);
  assert.match(html, /<p class="crumbs"><a href="\/ml\/">ML Explorer<\/a> · Toolkit · Git<\/p>/);
  assert.match(html, /data-lesson="git-remotes"/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/git-remotes\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/git-ci\/">Next lesson: Automatic checks with GitHub Actions →<\/a>/);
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
  assert.match(text(step(1)), /this page runs a small model of git's ideas and of GitHub, not the real thing\./);
  assert.match(html, /<a href="\/ml\/agents\/">What is an agent\?<\/a>/);
  const at = html.indexOf('<summary>Commands in this lesson</summary>');
  const foldText = text(html.slice(at, html.indexOf('</details>', at)));
  for (let i = 0; i < S.COUNT; i++) {
    for (const id of S.ACTIONS[i]) {
      const c = S.commandFor(S.startOf(i), id).replace(/ --(title|body) "[^"]*"/g, ' --$1 "…"');
      assert.ok(foldText.includes(c), `${id}: ${c}`);
    }
  }
  assert.match(html, /section 2\.5, "Working with Remotes", and section 6\.2, "Contributing to a Project"/);
  assert.match(html, /"About pull request reviews" and "About pull request merges"/);
});

test('claims in the step text hold', () => {
  const s = [0, 1, 2, 3, 4, 5, 6].map((n) => (n ? flat(happening(n)) : ''));
  const lede = (n) => flat(step(n).slice(step(n).indexOf('class="lede"'), step(n).indexOf('class="happening"')));
  assert.ok(s[1].includes('your commits, up to 1339b1d, go to GitHub\'s copy'));
  assert.ok(s[2].includes('main is one commit ahead of origin/main'));
  assert.ok(s[2].includes('GitHub\'s main moves to 5cf36e3, and so does your origin/main'));
  assert.ok(s[2].includes('The teammate\'s origin/main still says 1339b1d'));
  assert.ok(s[2].includes('it moves to 5cf36e3, and the teammate\'s main stays where it was'));
  assert.ok(lede(3).includes('the teammate pushed ec6e7e7, a line in'));
  assert.ok(lede(3).includes('You committed ea32822, another README line'));
  assert.ok(s[3].includes('It is rejected: GitHub\'s main has a commit you do not have'));
  assert.ok(s[3].includes('moves origin/main to ec6e7e7; your main and your files stay as they were'));
  assert.ok(s[3].includes('The two changes are in different files, so git makes the merge commit 390e265'));
  assert.ok(flat(step(3)).includes('"git merge origin/main" before the fetch says "already up to date"'));
  assert.ok(lede(4).includes('on the branch show-students, commit cfaaed0 makes model.py print the number of students'));
  assert.ok(s[4].includes('GitHub makes the merge commit 816c6a5 on its main. Your copy does not have it yet.'));
  assert.ok(s[4].includes('Press the teammate\'s two buttons: a comment, then an approval (authors cannot approve their own)'));
  assert.ok(s[5].includes('It sets STEPS = 5 (it was 2000), and raises THRESHOLD in test_model.py from 7.5 to 11'));
  assert.ok(s[5].includes('The mean miss, 10.70, passes under the pull request\'s threshold and fails under main\'s.'));
  assert.ok(s[6].includes('a fast-forward to 816c6a5, the merge made on GitHub'));
  assert.ok(s[6].includes('#1 changes one file and passes main\'s tests. #2 raises the threshold of the test it must pass, and fails main\'s tests'));
  assert.ok(s[6].includes('The next lesson, Automatic checks with GitHub Actions'));
  for (let n = 1; n <= 6; n++) {
    const words = text(happening(n)).trim().split(' ').length;
    assert.ok(words <= 110, `step ${n}: ${words} words`);
  }
});

test('wording and brand rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body, /\b(thinks?|knows?|understands?|wants?|decides|believes?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src + storySrc, /innerHTML|\beval\(|new Function/);
  assert.doesNotMatch(body, /\b(color|behavior|optimiz|center)\b/i);
  // Brand words: only git, GitHub (Actions, CLI / gh) and Python; no other products or AI tools.
  assert.doesNotMatch(html + src, /\b(Copilot|Claude|ChatGPT|OpenAI|Anthropic|GitLab|Bitbucket|VS ?Code|Gemini|Cursor)\b/);
  // The agent is described in words only.
  assert.ok(flat(step(5)).includes('an agent, a program that runs a model in a loop and uses tools'));
});
