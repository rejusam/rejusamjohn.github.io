import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { log, status, switchTo, edit, add, commit } from '../assets/git.js';
import { kitFiles, WALKTHROUGH } from '../assets/git-kit.js';
import { fit, meanMiss, deployPage, runTests, SETTINGS_GOOD, SETTINGS_WORSE, THRESHOLD } from '../assets/toy-ci.js';
import * as story from '../assets/toolkit-story.js';
import * as S from '../git-deploy/stage.js';

const html = readFileSync(new URL('../git-deploy/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../git-deploy/stage.js', import.meta.url), 'utf8');
const storySrc = readFileSync(new URL('../assets/toolkit-story.js', import.meta.url), 'utf8');
const KIT = kitFiles();
const step = (n) => html.slice(html.indexOf(`id="step-${n}"`), n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"'));
const unesc = (h) => h.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/&quot;/g, '"');
const text = (h) => unesc(h.replace(/<\/?(span|code)[^>]*>/g, '').replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ');
const flat = (h) => text(h).replace(/ ([.,:;)])(?=\s|$)/g, '$1').replace(/\( /g, '(');
const happening = (n) => step(n).slice(step(n).indexOf('class="happening"'), step(n).indexOf('</div>'));
const lede = (n) => flat(step(n).slice(step(n).indexOf('class="lede"'), step(n).indexOf('class="happening"')));
const press = (live, ...ids) => ids.reduce((l, id) => {
  const r = S.act(l, id);
  assert.ok(!r.error, `${id}: ${r.error}`);
  return r.live;
}, live);
const runSig = (w) => S.lessonRuns(w).map((r) => [r.workflow, r.event, r.branch || `tag ${r.tag}`, r.sha, r.pr, r.status]);
const score = (w) => (w.pages ? w.pages.score : null);
const MISS_GOOD = Number(meanMiss(fit(SETTINGS_GOOD)).toFixed(2));
const MISS_WORSE = Number(meanMiss(fit(SETTINGS_WORSE)).toFixed(2));

test('the T7 story, pinned', () => {
  // T7 starts where T6 ends: main at e659f7c, protected, nothing published.
  const fin6 = story.t6Final();
  assert.equal(fin6.github.branches.main, 'e659f7c');
  assert.equal(fin6.protected, true);
  const s0 = S.stepState(0);
  assert.equal(s0.pages, null);
  assert.equal(s0.protected, true);
  assert.deepEqual([s0.mine.head.branch, { ...s0.mine.branches }], ['add-deploy', { main: 'e659f7c', 'add-deploy': 'bae83c3' }]);
  assert.deepEqual(s0.prs.map((p) => `${p.number} ${p.state}`), ['1 merged', '2 closed', '3 merged', '4 open']);
  assert.deepEqual(runSig(s0), [['CI', 'push', 'add-deploy', 'bae83c3', null, 'success'], ['CI', 'pull_request', 'add-deploy', 'bae83c3', 4, 'success']]);
  // The deploy commit adds build_page.py and deploy.yml, exactly the kit's.
  const g = story.t7Final().github;
  const changed = (a, b) => Object.keys({ ...g.commits[a].tree, ...g.commits[b].tree }).filter((k) => g.commits[a].tree[k] !== g.commits[b].tree[k]).sort();
  assert.deepEqual(changed('e659f7c', 'bae83c3'), ['.github/workflows/deploy.yml', 'build_page.py']);
  assert.equal(g.commits['bae83c3'].tree['build_page.py'], KIT['build_page.py']);
  assert.equal(g.commits['bae83c3'].tree[story.DEPLOY_PATH], KIT['.github/workflows/deploy.yml']);
  // After each step.
  const at = (i) => {
    const w = story.t7AfterStep(i);
    return [w.mine.head.branch, w.github.branches.main, { ...w.github.tags }, w.prs.map((p) => `${p.number} ${p.state}`).slice(3), score(w), w.pages && w.pages.sha];
  };
  assert.deepEqual(at(0), ['add-deploy', 'f464e50', {}, ['4 merged'], MISS_GOOD, 'f464e50']);
  assert.deepEqual(at(1), ['main', 'f464e50', {}, ['4 merged'], MISS_GOOD, 'f464e50']);
  assert.deepEqual(at(2), ['main', 'f464e50', { 'v1.0': 'f464e50' }, ['4 merged'], MISS_GOOD, 'f464e50']);
  assert.deepEqual(at(3), ['undo-fewer-steps', '82ef59f', { 'v1.0': 'f464e50' }, ['4 merged', '5 merged', '6 merged'], MISS_GOOD, '82ef59f']);
  assert.deepEqual(log(g).slice(0, 6).map((c) => [c.id, c.message, c.parents]), [
    ['82ef59f', 'Merge pull request #6 from you/undo-fewer-steps', ['0f28634', '414ed69']],
    ['414ed69', 'Revert "Merge pull request #5 from you/fewer-steps"', ['0f28634']],
    ['0f28634', 'Merge pull request #5 from you/fewer-steps', ['f464e50', 'e6ec4f4']],
    ['e6ec4f4', 'Train for 250 steps so runs finish sooner', ['f464e50']],
    ['f464e50', 'Merge pull request #4 from you/add-deploy', ['e659f7c', 'bae83c3']],
    ['bae83c3', 'Publish the results page with GitHub Pages', ['e659f7c']],
  ]);
  assert.equal(story.t7BadId(), '0f28634');
  assert.equal(g.commits['e6ec4f4'].tree['model.py'], story.MODEL_WORSE);
  assert.match(story.MODEL_WORSE, /^STEPS = 250  # how many times the fit nudges a and b$/m);
  // Every run of the lesson, in order.
  assert.deepEqual(runSig(story.t7Final()), [
    ['CI', 'push', 'add-deploy', 'bae83c3', null, 'success'],
    ['CI', 'pull_request', 'add-deploy', 'bae83c3', 4, 'success'],
    ['CI', 'push', 'main', 'f464e50', null, 'success'],
    ['Deploy', 'push', 'main', 'f464e50', null, 'success'],
    ['CI', 'push', 'tag v1.0', 'f464e50', null, 'success'],
    ['CI', 'push', 'fewer-steps', 'e6ec4f4', null, 'success'],
    ['CI', 'pull_request', 'fewer-steps', 'e6ec4f4', 5, 'success'],
    ['CI', 'push', 'main', '0f28634', null, 'success'],
    ['Deploy', 'push', 'main', '0f28634', null, 'success'],
    ['CI', 'push', 'undo-fewer-steps', '414ed69', null, 'success'],
    ['CI', 'pull_request', 'undo-fewer-steps', '414ed69', 6, 'success'],
    ['CI', 'push', 'main', '82ef59f', null, 'success'],
    ['Deploy', 'push', 'main', '82ef59f', null, 'success'],
  ]);
  // Step starts.
  const s1 = S.stepState(1);
  assert.deepEqual([s1.mine.head.branch, s1.mine.branches.main], ['main', 'f464e50']);
  assert.equal(s1.mine.files[story.SITE_PATH], undefined);
  const s3 = S.stepState(3);
  assert.deepEqual([s3.mine.head.branch, s3.mine.branches.main, s3.github.branches.main], ['main', 'f464e50', 'f464e50']);
  assert.equal(s3.prs.find((p) => p.number === 5).state, 'open');
  assert.equal(story.prRun(s3, 5).status, 'success');
  const s4 = S.stepState(4);
  assert.deepEqual([s4.mine.head.branch, { ...s4.mine.branches }], ['main', { main: '82ef59f' }]);
  assert.deepEqual(status(s4.mine), { staged: [], changed: [], untracked: [], conflicted: [] });
  assert.deepEqual(S.stepState(5), s4);
  for (const m of [story.T7.deploy, story.T7.worse, story.T7.pr6.title]) assert.ok(m.length <= 60, m);
  assert.doesNotMatch(storySrc.replace(/\/\/.*$/gm, ''), /\b\d+\.\d+\b/);
});

test('pipeline outcomes', () => {
  const runs = S.lessonRuns(story.t7Final());
  const ci = runs.filter((r) => r.workflow === 'CI');
  const dep = runs.filter((r) => r.workflow === 'Deploy');
  for (const r of ci) assert.deepEqual(r.jobs.map((j) => j.name), ['test']);
  // deploy.yml: test, build, deploy, each with the steps named in the file, all passing.
  const yml = KIT['.github/workflows/deploy.yml'];
  const jobSteps = (job) => {
    const part = yml.slice(yml.indexOf(`\n  ${job}:\n`) + 1).split(/\n {2}[a-z]+:\n/)[0];
    return [...part.matchAll(/- name: (.+)/g)].map((m) => m[1]);
  };
  for (const r of dep) {
    assert.deepEqual(r.jobs.map((j) => j.name), ['test', 'build', 'deploy']);
    for (const j of r.jobs) assert.deepEqual(j.steps.map((x) => x.name), jobSteps(j.name), j.name);
    assert.equal(r.status, 'success');
  }
  assert.match(yml, /needs: test[\s\S]*needs: build/);
  // deploy.yml runs only on pushes to main: not on branches, pull requests or the tag push.
  assert.ok(dep.every((r) => r.event === 'push' && r.branch === 'main'));
  assert.equal(story.deployRun(story.t7Final().github, 'fewer-steps'), null);
  assert.equal(story.deployRun(story.t6Final().github, 'main'), null);
  assert.match(yml, /^on:\n {2}push:\n {4}branches:\n {6}- main$/m);
  // The published page is deployPage on the deployed commit's model.py.
  const g = story.t7Final().github;
  for (const r of dep) {
    const p = deployPage(g.commits[r.sha].tree['model.py']);
    assert.deepEqual([r.page.sha, r.page.score, r.page.html], [r.sha, p.score, p.html]);
  }
  // Every run's result equals runTests on its commit's files.
  for (const r of runs.filter((x) => x.event === 'push')) {
    const t = g.commits[r.sha].tree;
    assert.equal(r.status === 'success', runTests(t['model.py'], t['test_model.py']).pass);
  }
  // A deploy after failing tests is skipped and publishes nothing (only reachable with main unprotected).
  let w = S.stepState(4);
  const must = (r) => { assert.ok(!r.error, r.error); return r.world; };
  w = must(story.onRepo(w, 'mine', switchTo, 'slip', { create: true }));
  w = must(story.onRepo(w, 'mine', edit, 'model.py', story.MODEL_SLIP));
  w = must(story.onRepo(w, 'mine', add, 'model.py'));
  w = must(story.onRepo(w, 'mine', commit, 'Slip'));
  w = must(story.cdPush(w));
  w = must(story.cdPrOpen(w, { number: 9, branch: 'slip', author: 'you', title: 'Slip', body: 'Slip' }));
  assert.ok(story.cdPrMerge(w, 9).error, 'protected main refuses the failing pull request');
  const merged = must(story.cdPrMerge(story.setProtected(w, false), 9));
  const last = merged.runs[merged.runs.length - 1];
  assert.deepEqual([last.workflow, last.status, last.jobs.map((j) => j.status), last.page], ['Deploy', 'failure', ['failure', 'skipped', 'skipped'], null]);
  assert.deepEqual(merged.pages, w.pages);
  // Step 1: one press merges, both workflows run, the page appears.
  const l = S.startOf(0);
  const m = S.act(l, 'pr-merge-4');
  assert.equal(S.resultText(m, l.world), 'gh pr merge 4 --merge: merged on GitHub; main there is now f464e50; ci.yml: ✓ passed; deploy.yml: ✓ passed, page published, mean miss 5.65');
  assert.deepEqual(m.live.world, story.t7AfterStep(0));
  assert.deepEqual(S.pageLines(m.live.world), {
    url: 'https://you.github.io/exam-marks/', title: 'Exam marks model', miss: 'Mean miss: 5.65 marks',
    line: `Fitted line: mark = ${fit(SETTINGS_GOOD).a.toFixed(2)} + ${fit(SETTINGS_GOOD).b.toFixed(2)} × hours`, from: 'Published from commit f464e50',
  });
  assert.equal(S.pageLines(S.stepState(0)), null);
  // Step 3: tag, then push the tag: ci.yml runs for it, deploy.yml does not.
  const l3 = S.startOf(2);
  assert.equal(S.act(l3, 'push-tag').error, 'src refspec v1.0 does not match any');
  const t = press(l3, 'tag');
  assert.equal(t.world.mine.tags['v1.0'], 'f464e50');
  const pt = S.act(t, 'push-tag');
  assert.equal(S.resultText(pt, t.world), 'git push origin v1.0: sent the tag; ci.yml: ✓ passed; deploy.yml did not run, as it runs only for pushes to main');
  assert.deepEqual(pt.live.world, story.t7AfterStep(2));
  assert.equal(S.act(pt.live, 'push-tag').same, true);
  assert.equal(S.act(pt.live, 'tag').error, "tag 'v1.0' already exists");
  // Step 2: python3 build_page.py writes the published page's HTML; git status stays clean.
  const l2 = S.startOf(1);
  const b = S.act(l2, 'build');
  assert.equal(b.live.world.mine.files['site/index.html'], story.t7AfterStep(0).pages.html);
  assert.deepEqual(status(b.live.world.mine), { staged: [], changed: [], untracked: [], conflicted: [] });
  assert.match(KIT['.gitignore'], /^site\/$/m);
  assert.equal(S.resultText(b, l2.world), 'python3 build_page.py: wrote site/index.html; git status shows nothing new, as .gitignore lists site/');
});

test('rollback restores the earlier score', () => {
  const l = S.startOf(3);
  assert.equal(score(l.world), MISS_GOOD);
  // The worse release passes its check, so the merge is allowed and deploy publishes it.
  assert.ok(MISS_WORSE < THRESHOLD && MISS_WORSE > MISS_GOOD);
  assert.equal(S.mergeBox(l.world, 5).merge, 'Merge allowed: the required check passed.');
  const bad = S.act(l, 'pr-merge-5');
  assert.equal(S.resultText(bad, l.world), 'gh pr merge 5 --merge: merged on GitHub; main there is now 0f28634; ci.yml: ✓ passed; deploy.yml: ✓ passed, page published, mean miss 6.93');
  assert.equal(score(bad.live.world), MISS_WORSE);
  assert.deepEqual(bad.live.world, story.t7Bad());
  // Roll back through a pull request.
  const steps = ['pull', 'switch-undo', 'revert', 'push-undo', 'pr-create-6', 'pr-merge-6'];
  let live = bad.live;
  const lines = [];
  for (const id of steps) {
    const before = live.world;
    const r = S.act(live, id);
    assert.ok(!r.error, `${id}: ${r.error}`);
    lines.push(S.resultText(r, before));
    live = r.live;
  }
  assert.deepEqual(lines.slice(0, 4), [
    'git pull: main moved forward to 0f28634',
    'git switch -c undo-fewer-steps: on a new branch undo-fewer-steps, at 0f28634',
    'git revert --no-edit -m 1 0f28634: made commit 414ed69, Revert "Merge pull request #5 from you/fewer-steps"',
    'git push -u origin undo-fewer-steps: sent; undo-fewer-steps on GitHub is now 414ed69; ci.yml: ✓ passed',
  ]);
  assert.ok(lines[4].endsWith('opened pull request #6; ci.yml: ✓ passed'));
  assert.equal(lines[5], 'gh pr merge 6 --merge: merged on GitHub; main there is now 82ef59f; ci.yml: ✓ passed; deploy.yml: ✓ passed, page published, mean miss 5.65');
  assert.deepEqual(live.world, story.t7AfterStep(3));
  // The earlier score and the same page as the first deploy.
  const w = live.world;
  assert.equal(score(w), MISS_GOOD);
  assert.equal(w.pages.html, story.t7AfterStep(0).pages.html);
  assert.equal(w.github.commits['82ef59f'].tree['model.py'], story.t7AfterStep(0).github.commits['f464e50'].tree['model.py']);
  assert.deepEqual(S.pageHistory(w), ['5.65 (commit f464e50)', '6.93 (commit 0f28634)', '5.65 (commit 82ef59f)']);
  // The revert changed only model.py.
  const g = w.github;
  assert.deepEqual(Object.keys(g.commits['414ed69'].tree).filter((k) => g.commits['414ed69'].tree[k] !== g.commits['0f28634'].tree[k]), ['model.py']);
  // Every change to main went through a pull request: main moved only by merges #4, #5, #6.
  const firstParents = [];
  for (let id = g.branches.main; id !== 'e659f7c'; id = g.commits[id].parents[0]) firstParents.push(g.commits[id].message);
  assert.deepEqual(firstParents, ['Merge pull request #6 from you/undo-fewer-steps', 'Merge pull request #5 from you/fewer-steps', 'Merge pull request #4 from you/add-deploy']);
  // History keeps the bad version (step 5).
  const sh = S.act(S.startOf(4), 'show-bad');
  assert.deepEqual(S.settingsLines(sh.live.shown.text), ['LEARNING_RATE = 0.01  # how big each nudge is', 'STEPS = 250  # how many times the fit nudges a and b']);
  assert.equal(S.resultText(S.act(S.startOf(4), 'show-main'), S.startOf(4).world), 'git show main:model.py: STEPS = 2000  # how many times the fit nudges a and b (one line of the file)');
  // Out of order: refusals leave the state unchanged.
  const r1 = S.act(bad.live, 'pr-merge-5');
  assert.equal(r1.error, 'pull request #5 is already merged');
  assert.equal(r1.live, bad.live);
  const reverted = press(bad.live, 'pull', 'switch-undo', 'revert');
  assert.equal(S.act(reverted, 'revert').error, 'nothing to commit');
  assert.equal(S.act(reverted, 'switch-undo').error, "a branch named 'undo-fewer-steps' already exists");
});

test('kit blocks equal kitFiles', () => {
  const blocks = S.kitBlocks();
  assert.deepEqual(blocks.map((b) => b.path), Object.keys(KIT));
  for (const b of blocks) assert.equal(b.text, KIT[b.path]);
  assert.equal(blocks.length, 7);
  // The walkthrough is the kit's: every merge waits for the check, Pages is set before deploy merges.
  for (const s of WALKTHROUGH) {
    const c = s.commands;
    c.forEach((x, i) => { if (x.startsWith('gh pr merge')) assert.ok(c.slice(0, i).includes('gh pr checks --watch'), s.title); });
  }
  const titles = WALKTHROUGH.map((s) => s.title);
  assert.ok(titles.indexOf('Set GitHub Pages to publish from GitHub Actions') < titles.indexOf('Add the deploy workflow through a pull request'));
  assert.ok(WALKTHROUGH.some((s) => s.commands.includes('git tag -a v1.0 -m "First release"')));
  // The stage builds code blocks with textContent from these.
  assert.match(src, /pre\.textContent = b\.text/);
});

test('copy falls back to selection', async () => {
  assert.equal(S.COPY_LABEL, 'Copy');
  assert.equal(S.COPIED_LABEL, 'Copied');
  assert.equal(S.SELECTED_LABEL, 'Selected: press Ctrl+C (⌘C on Mac)');
  const run = async (clipboard) => {
    const seen = { selected: 0, label: S.COPY_LABEL };
    const out = await S.copyCode(KIT['model.py'], { clipboard, select: () => { seen.selected += 1; }, setLabel: (t) => { seen.label = t; } });
    return { out, ...seen };
  };
  let written = null;
  const ok = await run({ writeText: async (t) => { written = t; } });
  assert.deepEqual([ok.out, ok.selected, ok.label, written], ['copied', 0, S.COPIED_LABEL, KIT['model.py']]);
  const none = await run(undefined);
  assert.deepEqual([none.out, none.selected, none.label], ['selected', 1, S.SELECTED_LABEL]);
  const bare = await run({});
  assert.deepEqual([bare.out, bare.selected, bare.label], ['selected', 1, S.SELECTED_LABEL]);
  const no = await run({ writeText: () => Promise.reject(new Error('denied')) });
  assert.deepEqual([no.out, no.selected, no.label], ['selected', 1, S.SELECTED_LABEL]);
  const boom = await run({ writeText: () => { throw new Error('boom'); } });
  assert.deepEqual([boom.out, boom.selected, boom.label], ['selected', 1, S.SELECTED_LABEL]);
  // Copy only on a click.
  assert.match(src, /copyBtn\.addEventListener\('click'/);
});

test('yaml shown equals kitFiles deploy.yml', () => {
  assert.equal(story.DEPLOY_YML, KIT['.github/workflows/deploy.yml']);
  assert.equal(S.yamlRows().map((r) => r.line).join('\n') + '\n', KIT['.github/workflows/deploy.yml']);
  assert.deepEqual(S.yamlRows().filter((r) => r.label).map((r) => r.line.trim()),
    ['on:', 'test:', 'build:', 'needs: test', 'run: python build_page.py', 'path: site', 'deploy:', 'needs: build', 'pages: write', 'id-token: write']);
  assert.match(story.DEPLOY_YML, /^ {6}pages: write\n {6}id-token: write$/m);
  for (const a of ['actions/checkout@v7', 'actions/setup-python@v7', 'actions/configure-pages@v6', 'actions/upload-pages-artifact@v5', 'actions/deploy-pages@v5']) assert.ok(story.DEPLOY_YML.includes(a), a);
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
    assert.deepEqual(S.startOf(i), { world: S.stepState(i), shown: null });
  }
  assert.ok(Object.isFrozen(S.stepState(3)) && Object.isFrozen(S.stepState(3).pages));
  assert.equal(story.t6Final().mine.branches.main, 'e659f7c');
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
  const l = S.startOf(3);
  assert.equal(S.offReason(l, 'switch-undo'), 'Off until your copy has the merge of pull request #5: press git pull first.');
  assert.equal(S.offReason(l, 'revert'), 'Off until you are on undo-fewer-steps: main is protected, so the revert goes on a branch.');
  assert.equal(S.offReason(l, 'pr-create-6'), 'Off until undo-fewer-steps is on GitHub: push it first.');
  assert.equal(S.offReason(l, 'pr-merge-6'), 'Off until pull request #6 is open.');
  assert.ok(S.commandFor(l, 'pr-create-6').endsWith(`--body "${story.T7.pr6.body}"`));
});

test('every button command is the command its press reports', () => {
  for (let i = 0; i < S.COUNT; i++) {
    const live = S.startOf(i);
    for (const id of S.ACTIONS[i]) {
      assert.equal(S.act(live, id).command, S.commandFor(live, id));
      assert.match(S.labelFor(live, id), /^(git|gh|python3) /);
    }
  }
});

test('page values are computed and match the page', () => {
  const v = S.pageValues();
  assert.deepEqual(v, {
    'start-id': 'e659f7c', 'deploy-id': 'bae83c3', 'merge4-id': 'f464e50', 'tag-id': 'f464e50', 'bad-id': '0f28634', 'revert-id': '414ed69', 'merge6-id': '82ef59f',
    'miss-good': MISS_GOOD.toFixed(2), 'miss-worse': MISS_WORSE.toFixed(2),
    'a-good': fit(SETTINGS_GOOD).a.toFixed(2), 'b-good': fit(SETTINGS_GOOD).b.toFixed(2),
    'threshold': String(THRESHOLD), 'steps-good': String(SETTINGS_GOOD.steps), 'steps-worse': String(SETTINGS_WORSE.steps),
    'kit-files': '7', 'walk-steps': String(WALKTHROUGH.length),
  });
  assert.deepEqual([v['miss-good'], v['miss-worse']], ['5.65', '6.93']);
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  for (const [, key, t] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(t.replace(/&amp;/g, '&'), v[key], key);
  }
  const used = new Set(spans.map((m) => m[1]));
  for (const key of Object.keys(v)) assert.ok(used.has(key), `unused value ${key}`);
  const bare = html.replace(/<span data-value="[^"]+">[^<]*<\/span>/g, '');
  for (const c of log(story.t7Final().github)) assert.ok(!bare.includes(c.id), `bare id ${c.id}`);
  assert.doesNotMatch(bare.slice(bare.indexOf('<main'), bare.indexOf('<ol class="reading">')).replace(/v1\.0/g, ''), /\b\d+\.\d\d?\b/);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, S.COUNT);
  assert.match(html, /<title>Deploy and release · ML Explorer<\/title>/);
  assert.match(html, /<h1>Deploy and release<\/h1>/);
  assert.equal((html.match(/<h1>/g) || []).length, 1);
  assert.match(html, /<p class="crumbs"><a href="\/ml\/">ML Explorer<\/a> · Toolkit · Git<\/p>/);
  assert.match(html, /data-lesson="git-deploy"/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/git-deploy\/">/);
  // The last Toolkit lesson: back to the path, and what comes next.
  assert.match(html, /<a class="next-lesson" href="\/ml\/">Back to the path →<\/a>/);
  // git-deploy points to Level 7, Reinforcement learning, in both places.
  assert.match(html, /<p>That ends the Toolkit\. The path itself now runs to Level 7, Reinforcement learning\.<\/p>/);
  assert.match(html, /<p>This is the last lesson of the Toolkit\. The path itself now runs to Level 7, Reinforcement learning\.<\/p>/);
  assert.doesNotMatch(html, /In practice/);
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
  for (const c of ['git switch -c add-deploy', 'git add build_page.py .github/workflows/deploy.yml', `git commit -m "${story.T7.deploy}"`, 'git push -u origin add-deploy',
    'git switch -c fewer-steps', `git commit -m "${story.T7.worse}"`, 'git push -u origin fewer-steps', 'git switch main', 'gh pr checks 6 --watch',
    ...story.T7_DONE_BRANCHES.map((b) => `git branch -d ${b}`)]) assert.ok(foldText.includes(c), c);
  assert.ok(foldText.includes('(done before step 1)') && foldText.includes('(done before step 4)') && foldText.includes('(done before step 5)'));
  assert.match(html, /<cite>Pro Git<\/cite> \(2nd ed\.\), section 2\.6, "Tagging"/);
  assert.match(html, /"Using custom workflows with GitHub Pages"/);
  assert.match(html, /"Using secrets in GitHub Actions"/);
});

test('claims in the step text hold', () => {
  const s = [0, 1, 2, 3, 4, 5, 6].map((n) => (n ? flat(happening(n)) : ''));
  const ov = flat(html.slice(html.indexOf('class="overview"'), html.indexOf('<h2>You\'ll learn')));
  assert.ok(ov.includes('main is at e659f7c on GitHub and in your copy, and it is protected'));
  assert.equal(story.t6Final().mine.branches.main, story.t6Final().github.branches.main);
  // Step 1.
  assert.ok(s[1].includes('Pull request #4 (branch add-deploy, commit bae83c3) adds build_page.py and a second workflow, deploy.yml'));
  assert.equal(story.prRun(S.stepState(0), 4).status, 'success');
  assert.ok(s[1].includes('on a push to main it runs three jobs, test, build, deploy, each waiting (needs) for the one before to pass'));
  assert.ok(s[1].includes('Its check passed, so press "gh pr merge 4 --merge": merge commit f464e50 is a push to main, so both workflows run and deploy publishes the page'));
  // Step 2.
  assert.ok(lede(2).includes('Your copy is back on main, pulled up to f464e50'));
  assert.ok(s[2].includes(`mean miss 5.65 marks, and the fitted line, mark = ${fit(SETTINGS_GOOD).a.toFixed(2)} + ${fit(SETTINGS_GOOD).b.toFixed(2)} × hours`));
  assert.ok(s[2].includes('your-user-name.github.io/exam-marks'));
  assert.ok(story.PAGES_URL.includes(`${story.T5_OWNER}.github.io/exam-marks`));
  assert.ok(s[2].includes('git status shows nothing new, as .gitignore lists site/'));
  // Step 3.
  assert.ok(s[3].includes('v1.0 now names f464e50, the commit that is live'));
  assert.equal(story.t7AfterStep(2).pages.sha, story.t7AfterStep(2).github.tags['v1.0']);
  assert.ok(s[3].includes('The tag push runs ci.yml, which runs on every push. deploy.yml runs only for pushes to main, so the page stays as it is'));
  assert.deepEqual(story.t7AfterStep(2).pages, story.t7AfterStep(1).pages);
  // Step 4.
  assert.ok(lede(4).includes('sets STEPS = 250, so training stops early. Its check passed: mean miss 6.93, below 7.5'));
  assert.ok(s[4].includes('the page now says 6.93, worse than 5.65'));
  assert.ok(s[4].includes('revert that merge, 0f28634'));
  assert.ok(s[4].includes('Press the other buttons in order: pull, make a branch, revert (commit 414ed69), push, open #6, merge #6'));
  assert.deepEqual(S.ACTIONS[3].slice(1, 2).concat(S.ACTIONS[3].slice(-1)), ['pull', 'pr-merge-6']);
  assert.ok(s[4].includes('The deploy for 82ef59f publishes 5.65 again'));
  // Step 5.
  assert.ok(s[5].includes('Press "git show main:model.py": STEPS = 2000. Press "git show 0f28634:model.py": STEPS = 250'));
  assert.ok(s[5].includes('${{ secrets.NAME }}'));
  assert.ok(!/secrets\./.test(KIT['.github/workflows/deploy.yml'] + KIT['.github/workflows/ci.yml']), 'the project needs no secret');
  // Step 6.
  assert.ok(lede(6).includes('The kit: 7 files and a 14-step walkthrough to rebuild the project'));
  assert.ok(s[6].includes('If the clipboard is out of reach, it selects the file: then press Ctrl+C, or ⌘C on a Mac'));
  assert.ok(s[6].includes('not a copy of this page\'s history'));
  assert.notEqual(story.t7Final().mine.files['model.py'], KIT['model.py']);
  assert.ok(WALKTHROUGH.some((w) => w.commands.some((c) => c.includes('--public'))));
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
  assert.doesNotMatch(html + src, /\b(GitLab|Bitbucket|VS ?Code|Jenkins|CircleCI|Travis|Netlify|Vercel|Cloudflare Pages)\b/);
  assert.doesNotMatch(body, /\$\d|\bfree minutes\b|\bper month\b/i);
  assert.doesNotMatch(body + src, /\bred\b/i);
});
