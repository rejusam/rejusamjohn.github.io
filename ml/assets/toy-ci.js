// The exam-mark project and a stand-in for automatic checks, for the Toolkit: Git lessons.
// Pure: no DOM, no network. Everything here is computed from the L0 students (rounded to one
// decimal place, as in the take-home kit) and from the text of the project's files, so the page
// and the kit's Python agree. On GitHub a check runs on a fresh machine and takes seconds to
// minutes; here it is computed instantly.

import { lessonData } from '../what-is-a-model/stage.js';
import { resolveRef } from './git.js';

const round1 = (v) => Math.round(v * 10) / 10;

// The L0 students, rounded to one decimal place (hours studied, exam mark).
const raw = lessonData();
export const ROUNDED_DATA = Object.freeze({
  xs: Object.freeze(raw.xs.map(round1)),
  ys: Object.freeze(raw.ys.map(round1)),
});

// Settings the lessons offer. Gradient descent is stable for all of them (it blows up above about
// 0.027). Mean misses on ROUNDED_DATA, to 2 dp: GOOD 5.65, FAST 5.66, SHORT 10.70, WORSE 6.93.
export const SETTINGS_GOOD = Object.freeze({ learningRate: 0.01, steps: 2000 });
export const SETTINGS_FAST = Object.freeze({ learningRate: 0.02, steps: 2000 });
export const SETTINGS_SHORT = Object.freeze({ learningRate: 0.01, steps: 5 });
// Passes the test, but fits clearly worse than SETTINGS_GOOD (stopped early): a "bad release".
export const SETTINGS_WORSE = Object.freeze({ learningRate: 0.01, steps: 250 });

// The test passes when the mean miss is below this many marks (the same number as in test_model.py).
export const THRESHOLD = 7.5;

// Python takes the last assignment of a name, so does this.
export function parseSettings(modelPyText) {
  let lr = null, steps = null;
  for (const line of String(modelPyText).split('\n')) {
    let m = /^LEARNING_RATE\s*=\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(?:#.*)?$/.exec(line);
    if (m) lr = Number(m[1]);
    m = /^STEPS\s*=\s*([0-9]+)\s*(?:#.*)?$/.exec(line);
    if (m) steps = Number(m[1]);
  }
  return lr === null || steps === null ? null : { learningRate: lr, steps };
}

// Batch gradient descent on the mean squared miss, from a = 0, b = 0. The order of the
// arithmetic matches model.py, so the numbers agree to the last digit.
export function fit({ learningRate, steps }) {
  const { xs, ys } = ROUNDED_DATA;
  const n = xs.length;
  let a = 0, b = 0;
  for (let s = 0; s < steps; s++) {
    let ga = 0, gb = 0;
    for (let i = 0; i < n; i++) {
      const e = a + b * xs[i] - ys[i];
      ga += e;
      gb += e * xs[i];
    }
    a -= learningRate * 2 * ga / n;
    b -= learningRate * 2 * gb / n;
  }
  return { a, b };
}

// Mean absolute miss, in marks.
export function meanMiss({ a, b }) {
  const { xs, ys } = ROUNDED_DATA;
  let t = 0;
  for (let i = 0; i < xs.length; i++) t += Math.abs(ys[i] - (a + b * xs[i]));
  return t / xs.length;
}

function parseThreshold(testPyText) {
  const m = /^THRESHOLD\s*=\s*([0-9]*\.?[0-9]+)\s*(?:#.*)?$/m.exec(String(testPyText));
  return m ? Number(m[1]) : null;
}

// Runs what test_model.py runs. The threshold is read from the test's own text, so loosening it
// there changes the result.
export function runTests(modelPyText, testPyText) {
  const settings = parseSettings(modelPyText);
  const threshold = parseThreshold(testPyText);
  const checks = [];
  if (!settings || threshold === null) {
    const detail = !settings ? 'model.py has no LEARNING_RATE and STEPS lines' : 'test_model.py has no THRESHOLD line';
    checks.push({ name: 'the tests can run', pass: false, detail });
    return { pass: false, checks };
  }
  const rule = fit(settings);
  const miss = meanMiss(rule);
  const finite = Number.isFinite(miss);
  checks.push({
    name: 'mean miss is below the threshold',
    pass: finite && miss < threshold,
    detail: finite ? `mean miss ${miss.toFixed(2)}, threshold ${threshold}` : 'the fit did not settle on numbers',
  });
  checks.push({
    name: 'slope is positive',
    pass: Number.isFinite(rule.b) && rule.b > 0,
    detail: Number.isFinite(rule.b) ? `slope ${rule.b.toFixed(2)}` : 'the fit did not settle on numbers',
  });
  return { pass: checks.every((c) => c.pass), checks };
}

const filesAt = (state, ref) => {
  const id = resolveRef(state, ref);
  return id ? state.commits[id].tree : null;
};
const worst = (steps) => (steps.some((s) => s.status === 'failure') ? 'failure'
  : steps.every((s) => s.status === 'skipped') ? 'skipped' : 'success');

// What the workflows do for a push or pull request at `ref` (a branch, tag or commit id), read from
// the files in that commit: job "test" (check out, set up Python, run the tests), and, for a push to
// main, "build" and "deploy" after it. A job that follows a failed one is skipped.
// Statuses: 'success' | 'failure' | 'skipped'.
export function runWorkflow(state, event, ref) {
  const tree = filesAt(state, ref);
  const failed = (msg) => ({ jobs: [{ name: 'test', status: 'failure', steps: [{ name: msg, status: 'failure' }] }], status: 'failure' });
  if (!tree) return failed('Check out the code');
  const model = tree['model.py'], tests = tree['test_model.py'];
  if (model === undefined || tests === undefined) return failed('Run the tests');

  const t = runTests(model, tests);
  const test = {
    name: 'test',
    steps: [
      { name: 'Check out the code', status: 'success' },
      { name: 'Set up Python', status: 'success' },
      { name: 'Run the tests', status: t.pass ? 'success' : 'failure' },
    ],
  };
  test.status = worst(test.steps);
  const jobs = [test];
  const onMain = event === 'push' && Object.hasOwn(state.branches, ref) && ref === 'main';
  if (onMain) {
    const next = (name, names, prev) => {
      const st = prev.status === 'success' ? 'success' : 'skipped';
      const steps = names.map((n) => ({ name: n, status: st }));
      return { name, steps, status: worst(steps) };
    };
    const build = next('build', ['Check out the code', 'Set up Python', 'Build the page', 'Set up Pages', 'Upload the page'], test);
    const deploy = next('deploy', ['Publish the page'], build);
    jobs.push(build, deploy);
  }
  return { jobs, status: jobs.every((j) => j.status === 'success') ? 'success' : 'failure' };
}

// Can the pull request merge? `prChecks` is a runWorkflow result (or null if no check has run).
export function canMerge(prChecks, protectedBranch) {
  const status = prChecks ? prChecks.status : null;
  if (status === 'success') return { ok: true, reason: 'The required check passed.' };
  if (!protectedBranch) {
    return { ok: true, reason: status === null
      ? 'main is not protected, so nothing waits for the check.'
      : 'main is not protected, so the merge is allowed even though the check failed.' };
  }
  return { ok: false, reason: status === null
    ? 'Merging is blocked: the required check has not run yet.'
    : 'Merging is blocked: the required check "test" has not passed.' };
}

// The page the deploy job publishes: plain text, no scripts. build_page.py writes the same HTML.
export function deployPage(modelPyText) {
  const settings = parseSettings(modelPyText);
  const { a, b } = settings ? fit(settings) : { a: NaN, b: NaN };
  const miss = meanMiss({ a, b });
  const html = [
    '<!doctype html>',
    '<html lang="en">',
    '<head><meta charset="utf-8"><title>Exam marks model</title></head>',
    '<body>',
    '<h1>Exam marks model</h1>',
    `<p>Mean miss: ${miss.toFixed(2)} marks</p>`,
    `<p>Fitted line: mark = ${a.toFixed(2)} + ${b.toFixed(2)} x hours</p>`,
    '</body>',
    '</html>',
    '',
  ].join('\n');
  return { score: Number(miss.toFixed(2)), a, b, html };
}
