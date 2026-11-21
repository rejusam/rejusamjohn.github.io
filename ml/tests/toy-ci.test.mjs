import {test} from 'node:test';
import assert from 'node:assert/strict';
import {lessonData} from '../what-is-a-model/stage.js';
import {olsFit} from '../assets/maths.js';
import * as G from '../assets/git.js';
import {ROUNDED_DATA, SETTINGS_GOOD, SETTINGS_FAST, SETTINGS_SHORT, SETTINGS_WORSE, THRESHOLD,
  parseSettings, fit, meanMiss, runTests, runWorkflow, canMerge, deployPage} from '../assets/toy-ci.js';
import {kitFiles} from '../assets/git-kit.js';

const miss2 = s => meanMiss(fit(s)).toFixed(2);
const files = s => kitFiles(s);

test('rounded data equals lessonData rounded', () => {
  const d = lessonData();
  assert.equal(ROUNDED_DATA.xs.length, 20);
  assert.deepEqual([...ROUNDED_DATA.xs], d.xs.map(v => Math.round(v * 10) / 10));
  assert.deepEqual([...ROUNDED_DATA.ys], d.ys.map(v => Math.round(v * 10) / 10));
});

test('good settings pass, five steps fail, with computed misses', () => {
  const g = files(SETTINGS_GOOD), s = files(SETTINGS_SHORT);
  assert.equal(runTests(g['model.py'], g['test_model.py']).pass, true);
  assert.equal(runTests(s['model.py'], s['test_model.py']).pass, false);
  assert.equal(miss2(SETTINGS_GOOD), '5.65');
  assert.equal(miss2(SETTINGS_FAST), '5.66');
  assert.equal(miss2(SETTINGS_SHORT), '10.70');
  assert.equal(miss2(SETTINGS_WORSE), '6.93');
  assert.equal(THRESHOLD, 7.5);
  assert.ok(THRESHOLD - meanMiss(fit(SETTINGS_GOOD)) >= 0.5);
  assert.ok(meanMiss(fit(SETTINGS_SHORT)) - meanMiss(fit(SETTINGS_GOOD)) >= 5);
});

test('worse settings pass the test but fit clearly worse', () => {
  const w = files(SETTINGS_WORSE);
  assert.equal(runTests(w['model.py'], w['test_model.py']).pass, true);
  assert.ok(meanMiss(fit(SETTINGS_WORSE)) - meanMiss(fit(SETTINGS_GOOD)) >= 1);
});

test('fit is stable for every offered rate and approaches least squares', () => {
  for (const s of [SETTINGS_GOOD, SETTINGS_FAST, SETTINGS_SHORT, SETTINGS_WORSE]) {
    const f = fit(s);
    assert.ok(Number.isFinite(f.a) && Number.isFinite(f.b));
  }
  const o = olsFit(ROUNDED_DATA.xs, ROUNDED_DATA.ys);
  for (const s of [SETTINGS_GOOD, SETTINGS_FAST]) {
    const f = fit(s);
    assert.ok(Math.abs(f.a - o.intercept) < 0.1 && Math.abs(f.b - o.slope) < 0.1);
  }
});

test('loosened threshold passes the short model', () => {
  const s = files(SETTINGS_SHORT);
  const loose = s['test_model.py'].replace(`THRESHOLD = ${THRESHOLD}`, 'THRESHOLD = 12');
  assert.notEqual(loose, s['test_model.py']);
  assert.equal(runTests(s['model.py'], loose).pass, true);
});

test('parseSettings reads the lines, null when missing, last assignment wins', () => {
  assert.deepEqual(parseSettings(files(SETTINGS_FAST)['model.py']), {learningRate: 0.02, steps: 2000});
  assert.equal(parseSettings('STEPS = 5\n'), null);
  assert.equal(parseSettings('LEARNING_RATE = 0.01\n'), null);
  assert.deepEqual(parseSettings('LEARNING_RATE = 0.01\nSTEPS = 5\nSTEPS = 2000\nLEARNING_RATE = 0.02\n'),
    {learningRate: 0.02, steps: 2000});
  assert.equal(parseSettings('<<<<<<< main\nLEARNING_RATE = 0.01\n=======\nLEARNING_RATE = 0.02\n>>>>>>> x\nSTEPS = 5\n').learningRate, 0.02);
});

function repo(settingsMain, settingsBranch) {
  let s = G.init(files(settingsMain)).state;
  s = G.add(s, Object.keys(files(settingsMain))).state;
  s = G.commit(s, 'First').state;
  s = G.switchTo(s, 'fewer-steps', {create: true}).state;
  s = G.edit(s, 'model.py', files(settingsBranch)['model.py']).state;
  s = G.add(s, ['model.py']).state;
  s = G.commit(s, 'Try fewer steps').state;
  return s;
}

test('workflow fails on short, succeeds on good, and deploys only from main', () => {
  const s = repo(SETTINGS_GOOD, SETTINGS_SHORT);
  const bad = runWorkflow(s, 'pull_request', 'fewer-steps');
  assert.equal(bad.status, 'failure');
  assert.equal(bad.jobs.length, 1);
  assert.equal(bad.jobs[0].steps.at(-1).status, 'failure');
  const good = runWorkflow(s, 'pull_request', 'main');
  assert.equal(good.status, 'success');
  assert.equal(good.jobs.length, 1);
  const push = runWorkflow(s, 'push', 'main');
  assert.deepEqual(push.jobs.map(j => j.name), ['test', 'build', 'deploy']);
  assert.equal(push.status, 'success');
  assert.equal(runWorkflow(s, 'push', 'fewer-steps').jobs.length, 1);
  assert.equal(runWorkflow(s, 'push', 'nope').status, 'failure');
});

test('deploy is skipped when the tests fail on main', () => {
  const s = repo(SETTINGS_SHORT, SETTINGS_SHORT);
  const r = runWorkflow(s, 'push', 'main');
  assert.equal(r.status, 'failure');
  assert.deepEqual(r.jobs.map(j => j.status), ['failure', 'skipped', 'skipped']);
});

test('protected main blocks a failing PR, unprotected allows it', () => {
  const s = repo(SETTINGS_GOOD, SETTINGS_SHORT);
  const bad = runWorkflow(s, 'pull_request', 'fewer-steps');
  const good = runWorkflow(s, 'pull_request', 'main');
  assert.deepEqual(canMerge(bad, true), {ok: false, reason: 'Merging is blocked: the required check "test" has not passed.'});
  assert.deepEqual(canMerge(bad, false), {ok: true, reason: 'main is not protected, so the merge is allowed even though the check failed.'});
  assert.deepEqual(canMerge(good, true), {ok: true, reason: 'The required check passed.'});
  assert.equal(canMerge(null, true).ok, false);
  assert.equal(canMerge(null, false).ok, true);
});

test('deploy page shows the computed score and has no script', () => {
  const p = deployPage(files(SETTINGS_GOOD)['model.py']);
  assert.equal(p.score, 5.65);
  assert.ok(p.html.includes('Mean miss: 5.65 marks'));
  assert.ok(p.html.includes('mark = 34.17 + 5.52 x hours'));
  assert.ok(!/<script/i.test(p.html));
});
