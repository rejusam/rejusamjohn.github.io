import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { log, status } from '../assets/git.js';
import { kitFiles } from '../assets/git-kit.js';
import { fit, meanMiss, runTests, canMerge, SETTINGS_GOOD, SETTINGS_SHORT, THRESHOLD } from '../assets/toy-ci.js';
import * as story from '../assets/toolkit-story.js';
import * as S from '../git-ci/stage.js';

const html = readFileSync(new URL('../git-ci/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../git-ci/stage.js', import.meta.url), 'utf8');
const storySrc = readFileSync(new URL('../assets/toolkit-story.js', import.meta.url), 'utf8');
const KIT = kitFiles();
const step = (n) => html.slice(html.indexOf(`id="step-${n}"`), n < 5 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"'));
const unesc = (h) => h.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/&quot;/g, '"');
const text = (h) => unesc(h.replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ');
const flat = (h) => text(h).replace(/ ([.,:;)])/g, '$1').replace(/\( /g, '(');
const happening = (n) => step(n).slice(step(n).indexOf('class="happening"'), step(n).indexOf('</div>'));
const lede = (n) => flat(step(n).slice(step(n).indexOf('class="lede"'), step(n).indexOf('class="happening"')));
const press = (live, ...ids) => ids.reduce((l, id) => {
  const r = S.act(l, id);
  assert.ok(!r.error, `${id}: ${r.error}`);
  return r.live;
}, live);
const runSig = (w) => w.runs.map((r) => [r.event, r.branch, r.sha, r.pr, r.status]);

test('the T6 story, pinned', () => {
  // T6 starts where T5 ends, with pull request #2 closed.
  assert.equal(story.t5Final().mine.branches.main, '816c6a5');
  const s0 = S.stepState(0);
  assert.equal(s0.mine.branches.main, '816c6a5');
  assert.deepEqual(s0.prs.map((p) => [p.number, p.state]), [[1, 'merged'], [2, 'closed']]);
  assert.deepEqual(s0.runs, []);
  assert.equal(s0.protected, false);
  assert.equal(s0.mine.files[story.CI_PATH], KIT['.github/workflows/ci.yml']);
  assert.deepEqual(status(s0.mine).untracked, [story.CI_PATH]);
  const at = (i) => {
    const w = story.t6AfterStep(i);
    return [w.mine.head.branch, { ...w.mine.branches }, { ...w.github.branches }, w.prs.map((p) => `${p.number} ${p.state}`), w.protected, runSig(w)];
  };
  const T5B = { 'show-students': 'cfaaed0', 'faster-tests': 'aa2bb33' };
  const okMain = ['push', 'main', '7b54e2e', null, 'success'];
  const bad = [['push', 'readme-checks', '6902815', null, 'failure'], ['pull_request', 'readme-checks', '6902815', 3, 'failure']];
  assert.deepEqual(at(0), ['main', { main: '7b54e2e' }, { main: '816c6a5', ...T5B }, ['1 merged', '2 closed'], false, []]);
  assert.deepEqual(at(1), ['main', { main: '7b54e2e' }, { main: '7b54e2e', ...T5B }, ['1 merged', '2 closed'], false, [okMain]]);
  assert.deepEqual(at(2), ['readme-checks', { main: '7b54e2e', 'readme-checks': '6902815' }, { main: '7b54e2e', ...T5B, 'readme-checks': '6902815' },
    ['1 merged', '2 closed', '3 open'], false, [okMain, ...bad]]);
  assert.deepEqual(at(3), ['readme-checks', { main: '7b54e2e', 'readme-checks': '6902815' }, { main: '7b54e2e', ...T5B, 'readme-checks': '6902815' },
    ['1 merged', '2 closed', '3 open'], true, [okMain, ...bad]]);
  assert.deepEqual(at(4), ['readme-checks', { main: '7b54e2e', 'readme-checks': '6aeaf0c' }, { main: 'e659f7c', ...T5B, 'readme-checks': '6aeaf0c' },
    ['1 merged', '2 closed', '3 merged'], true, [okMain, ...bad,
      ['push', 'readme-checks', '6aeaf0c', null, 'success'], ['pull_request', 'readme-checks', '6aeaf0c', 3, 'success'], ['push', 'main', 'e659f7c', null, 'success']]]);
  const g = story.t6AfterStep(4).github;
  assert.deepEqual(log(g).slice(0, 5).map((c) => [c.id, c.message, c.parents]), [
    ['e659f7c', 'Merge pull request #3 from you/readme-checks', ['7b54e2e', '6aeaf0c']],
    ['6aeaf0c', 'Put STEPS back to 2000', ['6902815']],
    ['6902815', 'Say in the README that GitHub runs the tests', ['7b54e2e']],
    ['7b54e2e', 'Run the tests on every push and pull request', ['816c6a5']],
    ['816c6a5', 'Merge pull request #1 from you/show-students', ['390e265', 'cfaaed0']],
  ]);
  // The slip commit changes README.md and model.py; the fix only model.py; the net change is the README line.
  const changed = (a, b) => Object.keys({ ...g.commits[a].tree, ...g.commits[b].tree }).filter((k) => g.commits[a].tree[k] !== g.commits[b].tree[k]).sort();
  assert.deepEqual(changed('7b54e2e', '6902815'), ['README.md', 'model.py']);
  assert.deepEqual(changed('6902815', '6aeaf0c'), ['model.py']);
  assert.deepEqual(changed('7b54e2e', 'e659f7c'), ['README.md']);
  assert.equal(g.commits['6902815'].tree['model.py'], story.MODEL_SLIP);
  assert.match(story.MODEL_SLIP, /^STEPS = 5  # how many times the fit nudges a and b$/m);
  assert.equal(g.commits.e659f7c.tree['README.md'], story.README_V8);
  // The ci commit adds only ci.yml.
  assert.deepEqual(changed('816c6a5', '7b54e2e'), [story.CI_PATH]);
  // Step starts.
  assert.deepEqual(S.stepState(1), story.t6AfterStep(0));
  assert.equal(S.stepState(2).github.branches['readme-checks'], undefined);
  assert.equal(S.stepState(2).mine.branches['readme-checks'], '6902815');
  assert.deepEqual(S.stepState(3), story.t6AfterStep(2));
  const s4 = S.stepState(4);
  assert.deepEqual(status(s4.mine), { staged: [], changed: ['model.py'], untracked: [], conflicted: [] });
  assert.equal(s4.mine.files['model.py'], story.MODEL_STUDENTS);
  // Final: back on main, pulled, branch deleted in your copy.
  const fin = story.t6Final();
  assert.deepEqual([fin.mine.head.branch, { ...fin.mine.branches }], ['main', { main: 'e659f7c' }]);
  assert.deepEqual(status(fin.mine), { staged: [], changed: [], untracked: [], conflicted: [] });
  assert.doesNotMatch(storySrc.replace(/\/\/.*$/gm, ''), /\b\d+\.\d+\b/);
  for (const m of [story.T6.ci, story.T6.readme, story.T6.fix]) assert.ok(m.length <= 60, m);
});

test('pipeline outcomes', () => {
  const w = story.t6AfterStep(4);
  const [good, push3, pr3, pushFix, prFix, mainRun] = w.runs;
  // Every run has the one job of ci.yml, test, with its three steps; no build or deploy job.
  for (const r of w.runs) {
    assert.deepEqual(r.jobs.map((j) => j.name), ['test']);
    assert.deepEqual(r.jobs[0].steps.map((s) => s.name), ['Check out the code', 'Set up Python', 'Run the tests']);
  }
  assert.deepEqual(good.jobs[0].steps.map((s) => s.status), ['success', 'success', 'success']);
  assert.deepEqual(push3.jobs[0].steps.map((s) => s.status), ['success', 'success', 'failure']);
  assert.deepEqual(good.checks.map((c) => [c.pass, c.detail]), [[true, 'mean miss 5.65, threshold 7.5'], [true, `slope ${fit(SETTINGS_GOOD).b.toFixed(2)}`]]);
  assert.deepEqual(pr3.checks.map((c) => [c.pass, c.detail]), [[false, 'mean miss 10.70, threshold 7.5'], [true, `slope ${fit(SETTINGS_SHORT).b.toFixed(2)}`]]);
  assert.ok(fit(SETTINGS_SHORT).b > 0);
  for (const r of [pushFix, prFix, mainRun]) assert.equal(r.status, 'success');
  // The runs equal runTests on the commit's own files.
  const g = w.github;
  for (const r of [good, push3, pushFix]) {
    const t = g.commits[r.sha].tree;
    assert.equal(r.status === 'success', runTests(t['model.py'], t['test_model.py']).pass);
  }
  assert.equal(meanMiss(fit(SETTINGS_SHORT)) >= THRESHOLD, true);
  assert.equal(meanMiss(fit(SETTINGS_GOOD)) < THRESHOLD, true);
  // Before ci.yml is in a pushed commit, a push makes no run.
  assert.equal(story.ciRun(S.stepState(0).github, 'push', 'main'), null);
  // Step 2: pushing makes one passing run; pushing again sends nothing and runs nothing.
  const p = press(S.startOf(1), 'push');
  assert.deepEqual(runSig(p.world), [['push', 'main', '7b54e2e', null, 'success']]);
  const again = S.act(p, 'push');
  assert.equal(again.same, true);
  assert.equal(S.resultText(again, p.world), 'git push: everything up to date, nothing to send');
  // Step 3: the push run, then the pull request run; both fail.
  const l3 = S.startOf(2);
  const pushed = S.act(l3, 'push-branch');
  assert.equal(S.resultText(pushed, l3.world), 'git push -u origin readme-checks: sent; readme-checks on GitHub is now 6902815; run for the push: ✗ failed');
  assert.deepEqual(pushed.live.world, story.t6Pushed());
  const opened = S.act(pushed.live, 'pr-create');
  assert.ok(S.resultText(opened, pushed.live.world).endsWith('opened pull request #3; run for pull request #3: ✗ failed'));
  assert.deepEqual(opened.live.world, story.t6AfterStep(2));
  assert.deepEqual(S.runLine(opened.live.world.runs[2]), '✗ failed · pull request #3: readme-checks merged into main, as a test (head 6902815) · mean miss 10.70, threshold 7.5');
  assert.deepEqual(S.runLine(good), '✓ passed · push to main, commit 7b54e2e · mean miss 5.65, threshold 7.5');
  // The pull request's diff shows both files: the README line and the STEPS line.
  assert.deepEqual(story.prFiles(opened.live.world, 3).map((f) => [f.path, f.rows.filter((r) => r.kind !== 'same').map((r) => `${r.kind} ${r.text}`)]), [
    ['README.md', ['add ', 'add GitHub runs the tests on every push and pull request.']],
    ['model.py', ['del STEPS = 2000  # how many times the fit nudges a and b', 'add STEPS = 5  # how many times the fit nudges a and b']],
  ]);
  // Its description mentions only the README.
  assert.doesNotMatch(story.T6.pr3.body, /model|STEPS/);
  // Step 5: commit, push: two passing runs; merge: one more for main.
  const l5 = press(S.startOf(4), 'add-fix', 'commit-fix');
  const before = l5.world;
  const pf = S.act(l5, 'push');
  assert.equal(S.resultText(pf, before), 'git push: sent; readme-checks on GitHub is now 6aeaf0c; run for the push: ✓ passed; run for pull request #3: ✓ passed');
  const m = S.act(pf.live, 'pr-merge');
  assert.equal(S.resultText(m, pf.live.world), 'gh pr merge 3 --merge: merged on GitHub; main there is now e659f7c; run for the push: ✓ passed');
  assert.deepEqual(m.live.world, story.t6AfterStep(4));
});

test('protection blocks only failing PRs', () => {
  // canMerge itself.
  const fail = { status: 'failure' }, pass = { status: 'success' };
  assert.equal(canMerge(fail, true).ok, false);
  assert.equal(canMerge(fail, false).ok, true);
  assert.equal(canMerge(pass, true).ok, true);
  assert.equal(canMerge(pass, false).ok, true);
  // Step 4: unprotected at the start; the box says the merge is allowed.
  const l4 = S.startOf(3);
  assert.equal(l4.world.protected, false);
  assert.deepEqual(S.mergeBox(l4.world), {
    head: 'Pull request #3: Say in the README that GitHub runs the tests',
    meta: 'readme-checks → main · Open',
    check: `Check test: ✗ failed; ✗ mean miss is below the threshold (mean miss 10.70, threshold 7.5); ✓ slope is positive (slope ${fit(SETTINGS_SHORT).b.toFixed(2)})`,
    protection: 'main is not protected.',
    merge: 'main is not protected, so the merge is allowed even though the check failed.',
    ok: true,
  });
  // Protected: refused, state unchanged.
  const on = S.toggleProtect(l4, true);
  assert.deepEqual(on.world, story.t6AfterStep(3));
  const refused = S.act(on, 'pr-merge');
  assert.equal(refused.error, 'Merging is blocked: the required check "test" has not passed.');
  assert.equal(refused.live, on);
  assert.equal(S.mergeBox(on.world).merge, 'Merging is blocked: the required check "test" has not passed.');
  // Unprotected: the merge goes through, and the run for main fails.
  const off = S.toggleProtect(on, false);
  const merged = S.act(off, 'pr-merge');
  assert.ok(!merged.error);
  const w = merged.live.world;
  const last = w.runs[w.runs.length - 1];
  assert.deepEqual([last.event, last.branch, last.sha, last.status], ['push', 'main', w.github.branches.main, 'failure']);
  assert.equal(w.github.commits[w.github.branches.main].tree['model.py'], story.MODEL_SLIP);
  // Step 5: protected; merge refused before the fix is pushed (also after commit), allowed after.
  const l5 = S.startOf(4);
  assert.equal(l5.world.protected, true);
  assert.equal(S.act(l5, 'pr-merge').error, 'Merging is blocked: the required check "test" has not passed.');
  const committed = press(l5, 'add-fix', 'commit-fix');
  assert.ok(S.act(committed, 'pr-merge').error);
  const pushed = press(committed, 'push');
  assert.equal(S.mergeBox(pushed.world).merge, 'Merge allowed: the check passed.');
  assert.ok(!S.act(pushed, 'pr-merge').error);
  // Refusals: commit with nothing staged; a second merge.
  assert.equal(S.act(l5, 'commit-fix').error, 'nothing to commit');
  const done = press(pushed, 'pr-merge');
  assert.equal(S.act(done, 'pr-merge').error, 'pull request #3 is already merged');
});

test('yaml shown equals kitFiles ci.yml', () => {
  assert.equal(story.CI_YML, KIT['.github/workflows/ci.yml']);
  assert.equal(S.yamlRows().map((r) => r.line).join('\n') + '\n', KIT['.github/workflows/ci.yml']);
  // The four parts are labelled, once each.
  const labelled = S.yamlRows().filter((r) => r.label).map((r) => r.line.trim().split(':')[0]);
  assert.deepEqual(labelled, ['on', 'jobs', 'runs-on', 'steps']);
  // The step names the stage CI uses are the ones in ci.yml.
  for (const name of ['Check out the code', 'Set up Python', 'Run the tests']) assert.ok(story.CI_YML.includes(`- name: ${name}`));
  assert.match(story.CI_YML, /^on: \[push, pull_request\]$/m);
  assert.match(story.CI_YML, /^ {4}runs-on: ubuntu-latest$/m);
  assert.match(story.CI_YML, /run: python -m unittest$/m);
  // The page names the file's folder.
  assert.ok(flat(step(1)).includes('.github/workflows'));
});

test('stepState(i) is the same after any prior clicks', () => {
  const fresh = Array.from({ length: S.COUNT }, (_, i) => JSON.stringify(S.stepState(i)));
  const all = [...new Set(S.ACTIONS.flat())];
  for (let i = 0; i < S.COUNT; i++) {
    let live = S.startOf(i);
    for (let k = 0; k < 3; k++) {
      live = S.toggleProtect(live, k % 2 === 0);
      for (const id of all) {
        const r = S.act(live, id);
        if (!r.error) live = r.live;
      }
    }
    for (let j = 0; j < S.COUNT; j++) assert.equal(JSON.stringify(S.stepState(j)), fresh[j]);
    assert.deepEqual(S.startOf(i), { world: S.stepState(i) });
  }
  assert.ok(Object.isFrozen(S.stepState(4)) && Object.isFrozen(S.stepState(4).runs[0].jobs));
  assert.equal(story.t5Final().mine.branches.main, '816c6a5');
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
  assert.equal(S.offReason(S.startOf(2), 'pr-create'), 'Off until readme-checks is on GitHub: push it first.');
  assert.equal(S.offReason(S.startOf(3), 'pr-create'), 'Off: pull request #3 is open.');
  assert.ok(S.commandFor(S.startOf(2), 'pr-create').endsWith(`--body "${story.T6.pr3.body}"`));
});

test('every button command is the command its press reports', () => {
  for (let i = 0; i < S.COUNT; i++) {
    const live = S.startOf(i);
    for (const id of S.ACTIONS[i]) {
      assert.equal(S.act(live, id).command, S.commandFor(live, id));
      assert.match(S.labelFor(live, id), /^(git|gh) /);
    }
  }
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.deepEqual(v, {
    'start-id': '816c6a5', 'ci-id': '7b54e2e', 'branch-id': '6902815', 'fix-id': '6aeaf0c', 'merge-id': 'e659f7c',
    'steps-good': String(SETTINGS_GOOD.steps), 'steps-short': String(SETTINGS_SHORT.steps), 'threshold': String(THRESHOLD),
    'miss-good': meanMiss(fit(SETTINGS_GOOD)).toFixed(2), 'miss-short': meanMiss(fit(SETTINGS_SHORT)).toFixed(2),
  });
  assert.deepEqual([v['miss-good'], v['miss-short']], ['5.65', '10.70']);
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 14);
  for (const [, key, t] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(t.replace(/&amp;/g, '&'), v[key], key);
  }
  const used = new Set(spans.map((m) => m[1]));
  for (const key of Object.keys(v)) assert.ok(used.has(key), `unused value ${key}`);
  const bare = html.replace(/<span data-value="[^"]+">[^<]*<\/span>/g, '');
  for (const c of log(story.t6AfterStep(4).github)) assert.ok(!bare.includes(c.id), `bare id ${c.id}`);
  assert.doesNotMatch(bare.slice(bare.indexOf('<main'), bare.indexOf('<ol class="reading">')), /\b\d+\.\d\d?\b/);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, S.COUNT);
  assert.match(html, /<title>Automatic checks with GitHub Actions · ML Explorer<\/title>/);
  assert.match(html, /<h1>Automatic checks with GitHub Actions<\/h1>/);
  assert.equal((html.match(/<h1>/g) || []).length, 1);
  assert.match(html, /<p class="crumbs"><a href="\/ml\/">ML Explorer<\/a> · Toolkit · Git<\/p>/);
  assert.match(html, /data-lesson="git-ci"/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/git-ci\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/git-deploy\/">Next lesson: Deploy and release →<\/a>/);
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
  const at = html.indexOf('<summary>Commands in this lesson</summary>');
  const foldText = text(html.slice(at, html.indexOf('</details>', at)));
  for (let i = 0; i < S.COUNT; i++) {
    for (const id of S.ACTIONS[i]) {
      const c = S.commandFor(S.startOf(i), id).replace(/ --(title|body) "[^"]*"/g, ' --$1 "…"');
      assert.ok(foldText.includes(c), `${id}: ${c}`);
    }
  }
  const foldFlat = flat(html.slice(at, html.indexOf('</details>', at)));
  assert.ok(foldFlat.includes('gh pr close 2: closes a pull request without merging it (done before this lesson)'));
  for (const c of ['git switch -c readme-checks', 'git add .', `git commit -m "${story.T6.readme}"`]) assert.ok(foldText.includes(c), c);
  assert.ok(foldFlat.includes('make the branch and its commit (done before step 3)'));
  assert.ok(foldText.includes('"Require status checks to pass before merging"'));
  assert.ok(text(step(4)).includes('"Require status checks to pass before merging"'));
  assert.ok(S.PROTECT_LABEL.includes('"Require status checks to pass before merging"'));
  // Without "Do not allow bypassing the above settings" the rule would not apply to the owner (an admin).
  for (const t of [S.PROTECT_LABEL, text(step(4)), foldText]) assert.ok(t.includes('"Do not allow bypassing the above settings"'));
  // A ruleset has no such box: its bypass list must stay empty, as the kit says too.
  assert.ok(html.includes('(for a ruleset, leave its bypass list empty)'));
  assert.match(html, /"Understanding GitHub Actions" and "Workflow syntax for GitHub Actions"/);
  assert.match(html, /"Events that trigger workflows"/);
  assert.match(html, /"About protected branches" and "Status checks"/);
});

test('claims in the step text hold', () => {
  const s = [0, 1, 2, 3, 4, 5].map((n) => (n ? flat(happening(n)) : ''));
  const ov = flat(html.slice(html.indexOf('class="overview"'), html.indexOf('<h2>You\'ll learn')));
  assert.ok(ov.includes('main at 816c6a5'));
  assert.ok(ov.includes('pull request #2 was closed without merging'));
  assert.equal(story.t5Final().github.branches.main, story.t5Final().mine.branches.main);
  // Step 1.
  assert.ok(s[1].includes('one job called test'));
  assert.ok(s[1].includes('steps run in order: check out the code, set up Python, run the tests'));
  assert.ok(s[1].includes('commit 7b54e2e'));
  // Step 2.
  assert.ok(s[2].includes('GitHub finds ci.yml in the pushed commit 7b54e2e and starts a run'));
  assert.ok(s[2].includes('The mean miss is 5.65, below 7.5, and the slope is positive, so the run passes'));
  // Step 3.
  assert.ok(lede(3).includes('On the branch readme-checks, commit 6902815 adds a README line'));
  assert.ok(s[3].includes('a leftover experiment in model.py: STEPS = 5'));
  assert.ok(s[3].includes('Look at the runs: both fail'));
  assert.ok(s[3].includes('mean miss 10.70, threshold 7.5'));
  assert.ok(s[3].includes('With STEPS = 5, gradient descent runs only five rounds'));
  assert.doesNotMatch(s[3], /steps of training/);
  const f3 = flat(step(3).slice(step(3).indexOf('<details')));
  assert.ok(f3.includes("the pull request box shows the pull request run's result. Here both runs agree, so the page shows one"));
  // Step 2 points at the stage's Newest run line, which shows the trigger.
  assert.ok(s[2].includes('Look at the "Newest run" line: the trigger, a push to main'));
  const l2 = press(S.startOf(1), 'push');
  assert.ok(S.triggerText(l2.world.runs[0]).startsWith('push to main'));
  // Step 1 fold: when a pull request starts a run.
  assert.ok(flat(step(1)).includes('for a pull request, a run starts when it is opened, reopened or gets new commits'));
  // Step 4 fold names the page that lists which repositories can use protection.
  assert.ok(flat(step(4)).includes('"About protected branches" lists which'));
  assert.equal(story.t6AfterStep(2).runs.filter((r) => r.status === 'failure').length, 2);
  // Step 4.
  assert.ok(s[4].includes('main is not protected, so the merge is allowed even though the check failed'));
  assert.ok(s[4].includes('it is refused, and main stays as it was'));
  assert.ok(s[4].includes('the merge goes through, and the run for main fails'));
  // Step 5.
  assert.ok(lede(5).includes('Last, the slip is fixed in your folder: STEPS is back to 2000 in model.py'));
  assert.equal(S.stepState(4).mine.files['model.py'], story.MODEL_STUDENTS);
  assert.ok(html.includes('Right. In step 4, unticking the box lets the merge go through, and the run for main fails.'));
  assert.ok(s[5].includes('Commit 6aeaf0c gets a run for the push and one for the pull request. Both pass'));
  assert.ok(s[5].includes('GitHub makes the merge commit e659f7c. Main moved, so it gets a run too'));
  assert.ok(s[5].includes('Pressing merge before that push is refused'));
  assert.ok(s[5].includes('The next lesson, Deploy and release'));
  for (let n = 1; n <= 5; n++) {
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
  assert.doesNotMatch(html + src, /\b(Copilot|Claude|ChatGPT|OpenAI|Anthropic|GitLab|Bitbucket|VS ?Code|Gemini|Cursor|Jenkins|CircleCI|Travis)\b/);
  // No figures about GitHub (prices, minutes allowances).
  assert.doesNotMatch(body, /\$|\bfree minutes\b|\bper month\b/i);
});
