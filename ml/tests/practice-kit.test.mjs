import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  PROJECT_SEED, PROJECT_SEEDS, PROJECT_SETTINGS, LATER_SHIFT, CAL_BINS,
  projectData, projectReport, projectRun, formatOutput, kitFiles, parseCsv, EXPECTED_OUTPUT, WALKTHROUGH,
} from '../assets/practice-kit.js';
import {
  FEATURES, students, splitRows, fitLogistic, predict, auc, bootstrapCI, reliabilityBins,
  permutationImportance, psi, PSI_ALARM,
} from '../assets/practice.js';

const NAMES = ['students.csv', 'later.csv', 'project.py', 'test_project.py', 'README.md'];
const S = PROJECT_SETTINGS;
const RUN = projectRun();
const round2 = x => Number(x.toFixed(2));
// Hosting words, whole words, any case (the service's name is built from its parts so this file does not spell it).
const HOSTING = new RegExp(`\\b(${['git', 'hub'].join('')}|pages|actions)\\b`, 'i');

test('kit has the five files', () => {
  const f = kitFiles();
  assert.deepEqual(Object.keys(f).sort(), [...NAMES].sort());
  for (const [n, t] of Object.entries(f)) {
    assert.equal(typeof t, 'string', n);
    assert.ok(!t.includes('\r') && !t.includes('\t'), n);
    assert.ok(t.endsWith('\n') && !t.endsWith('\n\n'), `${n} ends with one newline`);
  }
});

test('kit uses only the standard library', () => {
  const allowed = ['csv', 'math', 'os', 'pathlib', 'unittest'];
  for (const [n, t] of Object.entries(kitFiles())) {
    if (!n.endsWith('.py')) continue;
    const mods = [...t.matchAll(/^\s*(?:import|from)\s+([A-Za-z_][\w.]*)/gm)].map(m => m[1]);
    assert.ok(mods.length > 0, n);
    // The test file may also import the kit's own project.py.
    const ok = n === 'test_project.py' ? [...allowed, 'project'] : allowed;
    for (const m of mods) assert.ok(ok.includes(m), `${n} imports ${m}`);
  }
});

test('kit has no unsafe calls', () => {
  for (const [n, t] of Object.entries(kitFiles())) {
    if (!n.endsWith('.py')) continue;
    for (const bad of ['eval(', 'exec(', 'subprocess', 'socket', 'urllib', 'os.system', 'shutil', '__import__', 'input(']) {
      assert.ok(!t.includes(bad), `${n} has ${bad}`);
    }
    for (const m of t.matchAll(/\bopen\(([^)]*)\)/g)) {
      const args = m[1].split(',').map(a => a.trim());
      assert.match(args[0], /^HERE \/ \w+$/, `${n}: ${m[0]} reads from the script's own folder`);
      for (const a of args.slice(1)) {
        if (/^(newline|encoding)=/.test(a)) continue;
        assert.ok(/^(mode=)?["']r["']$/.test(a), `${n}: ${m[0]} opens for reading only`);
      }
    }
  }
  const src = kitFiles()['project.py'];
  assert.ok(src.includes('HERE = Path(__file__).resolve().parent'));
  assert.equal([...src.matchAll(/\bopen\(/g)].length, 1);
  assert.ok(!kitFiles()['test_project.py'].includes('open('));
});

test('CSV rows equal the rounded generator rows', () => {
  const f = kitFiles();
  const lines = f['students.csv'].trimEnd().split('\n');
  assert.equal(lines[0], 'hours,attendance,quiz,fail');
  assert.equal(f['later.csv'].split('\n')[0], 'hours,attendance,quiz');
  const raw = students({n: S.nTrain + S.nTest, seed: PROJECT_SEEDS.data});
  const rawLater = students({n: S.nLater, seed: PROJECT_SEEDS.later, shift: LATER_SHIFT});
  const rows = parseCsv(f['students.csv']), later = parseCsv(f['later.csv']);
  assert.equal(rows.length, S.nTrain + S.nTest);
  assert.equal(later.length, S.nLater);
  rows.forEach((r, i) => {
    for (const k of FEATURES) {
      assert.equal(r[k], round2(raw[i][k]));
      assert.ok(Math.abs(r[k] - raw[i][k]) <= 0.005 + 1e-9);
    }
    assert.equal(r.fail, raw[i].fail);
  });
  later.forEach((r, i) => {
    for (const k of FEATURES) assert.equal(r[k], round2(rawLater[i][k]));
    assert.ok(!('fail' in r));
  });
  // Every value is written with exactly two decimals.
  for (const line of [...lines.slice(1), ...f['later.csv'].trimEnd().split('\n').slice(1)]) {
    for (const v of line.split(',').slice(0, 3)) assert.match(v, /^\d+\.\d\d$/);
  }
  // The page works from the very rows in the files.
  const d = projectData();
  assert.deepEqual(d.rows, rows);
  assert.deepEqual(d.later, later);
});

test('projectRun uses the shared functions on the rounded rows', () => {
  const {rows, later} = projectData();
  const {train, test: tst} = splitRows(rows, S.nTest / rows.length, PROJECT_SEEDS.split);
  assert.equal(tst.length, S.nTest);
  assert.equal(train.length, S.nTrain);
  const model = fitLogistic(train, {eta: S.eta, steps: S.steps});
  const y = tst.map(r => r.fail), p = predict(model, tst);
  assert.equal(RUN.auc, auc(y, p));
  const ci = bootstrapCI(y, p, {B: S.B, seed: PROJECT_SEEDS.boot});
  assert.deepEqual(RUN.ci, [ci.lo, ci.hi]);
  assert.deepEqual(RUN.calibration, reliabilityBins(y, p, CAL_BINS));
  const imp = permutationImportance(model, tst, {repeats: S.repeats, seed: PROJECT_SEEDS.perm});
  assert.deepEqual(RUN.importance.map(o => [o.feature, o.mean]), imp.map(o => [o.feature, o.mean]));
  for (const f of FEATURES) assert.equal(RUN.psi[f], psi(train.map(r => r[f]), later.map(r => r[f])));
  assert.equal(RUN.alarm, FEATURES.some(f => RUN.psi[f] >= PSI_ALARM));
  const acc = y.filter((v, i) => (p[i] >= 0.5 ? 1 : 0) === v).length / y.length;
  assert.equal(RUN.acc, acc);
  const fails = train.filter(r => r.fail === 1).length;
  assert.equal(RUN.baseline, 2 * fails > train.length ? 'fail' : 'pass');
  assert.equal(RUN.baselineAcc, y.filter(v => v === (RUN.baseline === 'fail' ? 1 : 0)).length / y.length);
  assert.ok(RUN.ci[0] <= RUN.auc && RUN.auc <= RUN.ci[1]);
});

test('the default project: model beats the baseline, and the later rows raise the alarm', () => {
  assert.equal(PROJECT_SEEDS.data, PROJECT_SEED);
  assert.equal(new Set(Object.values(PROJECT_SEEDS)).size, 5);
  assert.equal(RUN.auc.toFixed(3), '0.832');
  assert.equal(RUN.baseline, 'pass');
  assert.ok(RUN.acc > RUN.baselineAcc);
  assert.ok(RUN.alarm);
  assert.ok(FEATURES.some(f => RUN.psi[f] >= PSI_ALARM));
  // Without the shift, the same draw raises no alarm: the alarm comes from the shift.
  const calm = students({n: S.nLater, seed: PROJECT_SEEDS.later});
  const {rows} = projectData();
  const {train} = splitRows(rows, S.nTest / rows.length, PROJECT_SEEDS.split);
  for (const f of FEATURES) assert.ok(psi(train.map(r => r[f]), calm.map(r => round2(r[f]))) < PSI_ALARM, f);
});

test('EXPECTED_OUTPUT is built from projectRun at three decimals', () => {
  const out = EXPECTED_OUTPUT(S);
  assert.equal(out, formatOutput(RUN, S));
  assert.ok(out.endsWith('\n') && !out.endsWith('\n\n'));
  const lines = out.split('\n');
  assert.equal(lines[0], `Rows: ${S.nTrain} to train, ${S.nTest} to test, ${S.nLater} later`);
  assert.equal(lines[1], `Baseline (always "pass"): accuracy ${RUN.baselineAcc.toFixed(3)}`);
  assert.equal(lines[2], `Model: accuracy ${RUN.acc.toFixed(3)}, AUC ${RUN.auc.toFixed(3)}`);
  assert.equal(lines[3], `AUC 95% interval (${S.B} bootstrap resamples): ${RUN.ci[0].toFixed(3)} to ${RUN.ci[1].toFixed(3)}`);
  for (const b of RUN.calibration.filter(c => c.n > 0)) {
    assert.ok(out.includes(` ${b.meanP.toFixed(3)} `) || out.includes(` ${b.meanP.toFixed(3)}\n`));
  }
  for (const o of RUN.importance) assert.match(out, new RegExp(`\\n  ${o.feature} +${o.mean.toFixed(3).replace('.', '\\.')}\\n`));
  for (const f of FEATURES) assert.ok(out.includes(`  ${f.padEnd(11)} ${RUN.psi[f].toFixed(3)}\n`));
  const flagged = FEATURES.filter(f => RUN.psi[f] >= PSI_ALARM);
  assert.ok(out.endsWith(`Alarm: PSI of ${PSI_ALARM} or more on ${flagged.join(', ')}\n`));
  // Every printed number with three decimals comes from the run.
  const printed = [...out.matchAll(/-?\d+\.\d{3}\b/g)].length;
  const nBins = RUN.calibration.filter(c => c.n > 0).length;
  assert.equal(printed, 2 + 1 + 2 + 2 * nBins + FEATURES.length * 2);
});

test('the printed numbers do not move when the model is nudged (browser-stable)', () => {
  const {rows, later} = projectData();
  const {train, test: tst} = splitRows(rows, S.nTest / rows.length, PROJECT_SEEDS.split);
  const model = fitLogistic(train, {eta: S.eta, steps: S.steps});
  const want = formatOutput(projectReport({train, test: tst, later, model}, S), S);
  assert.equal(want, EXPECTED_OUTPUT(S));
  for (const sgn of [1, -1]) {
    const nudged = {...model, w0: model.w0 * (1 + sgn * 1e-12),
      w: model.w.map((v, j) => v * (1 + sgn * [1e-12, -2e-12, 3e-12][j]))};
    assert.equal(formatOutput(projectReport({train, test: tst, later, model: nudged}, S), S), want, `sign ${sgn}`);
  }
  // Each number from a log or exp sits clear of a rounding edge at three decimals. (Accuracies are
  // counts over the test rows, exact in any browser once the counts agree, and the nudge above covers the counts.)
  const values = [RUN.auc, ...RUN.ci, ...RUN.importance.map(o => o.mean), ...FEATURES.map(f => RUN.psi[f]),
    ...RUN.calibration.filter(c => c.n > 0).map(c => c.meanP)];
  for (const v of values) {
    for (const k of [1 + 1e-12, 1 - 1e-12]) assert.equal((v * k).toFixed(3), v.toFixed(3), String(v));
  }
  for (const f of FEATURES) assert.ok(Math.abs(RUN.psi[f] - PSI_ALARM) > 1e-9);
});

// Tiny test sets (found by search): nTest 1 holds one class only; nTest 2 with B 1 resamples one class only.
const TINY_ONE_CLASS = {...S, nTest: 1, B: 1, steps: 5, repeats: 1};
const TINY_NO_INTERVAL = {...S, nTest: 2, B: 1, steps: 5, repeats: 1};

test('tiny test sets print a plain message instead of failing', () => {
  const one = EXPECTED_OUTPUT(TINY_ONE_CLASS).split('\n');
  assert.equal(one[2], 'The test rows need students who failed and students who passed: make N_TEST larger.');
  assert.equal(one.length, 4);
  const few = EXPECTED_OUTPUT(TINY_NO_INTERVAL);
  assert.ok(few.includes('\nAUC 95% interval: too few test rows for an interval (all 1 resamples held one class only)\n'));
  assert.ok(few.includes('\nAlarm: '));
});

test('changing one setting changes the output', () => {
  const fewer = {...S, steps: 50};
  assert.notEqual(EXPECTED_OUTPUT(fewer), EXPECTED_OUTPUT(S));
  const f = kitFiles(fewer)['project.py'];
  assert.match(f, /^STEPS = 50\b/m);
  assert.match(kitFiles()['project.py'], new RegExp(`^STEPS = ${S.steps}\\b`, 'm'));
});

test('project.py carries the settings and seeds', () => {
  const src = kitFiles()['project.py'];
  for (const [name, v] of [['N_TEST', S.nTest], ['ETA', S.eta], ['STEPS', S.steps], ['B', S.B], ['REPEATS', S.repeats],
    ['CAL_BINS', CAL_BINS], ['PSI_ALARM', PSI_ALARM], ['SPLIT_SEED', PROJECT_SEEDS.split],
    ['BOOT_SEED', PROJECT_SEEDS.boot], ['PERM_SEED', PROJECT_SEEDS.perm]]) {
    assert.match(src, new RegExp(`^${name} = ${String(v).replace('.', '\\.')}\\b`, 'm'), name);
  }
  assert.ok(src.includes('if __name__ == "__main__":'));
});

test('README says how to run it, what each line means, and states the shift', () => {
  const r = kitFiles()['README.md'];
  for (const s of ['python3 project.py', 'python3 -m unittest', 'Baseline', 'AUC', 'Calibration', 'Permutation importance',
    'PSI', 'Alarm', String(LATER_SHIFT), String(PROJECT_SEEDS.data), String(PROJECT_SEEDS.later)]) {
    assert.ok(r.includes(s), s);
  }
  const all = Object.values(kitFiles()).filter(t => !/^hours,/.test(t)).join('\n');
  assert.ok(!/\b(behavior|color|optimiz\w*|center|normaliz\w*|standardiz\w*|analyz\w*)\b/i.test(all), 'British spelling');
  assert.ok(!/\bcauses?\b/i.test(all), 'importance says relies on, never causes');
  assert.ok(!HOSTING.test(all), 'the kit names no hosting service');
});

test('walkthrough names no hosting service', () => {
  assert.ok(WALKTHROUGH.length >= 7);
  for (const s of WALKTHROUGH) {
    assert.ok(typeof s.title === 'string' && s.title && Array.isArray(s.commands) && typeof s.note === 'string');
    for (const field of [s.title, s.note, ...s.commands]) {
      assert.ok(!HOSTING.test(field), field);
      assert.ok(!/(^|\s)gh\s/.test(field), field);
    }
  }
  const all = WALKTHROUGH.flatMap(s => s.commands);
  for (const c of ['python3 --version', 'python3 project.py', 'python3 -m unittest']) assert.ok(all.includes(c), c);
  assert.ok(all.indexOf('python3 project.py') < all.indexOf('python3 -m unittest'));
  const files = WALKTHROUGH.find(s => /five files/i.test(s.title));
  for (const n of NAMES) assert.ok(files.note.includes(n), n);
  const last = WALKTHROUGH[WALKTHROUGH.length - 1];
  assert.match(last.title, /optional/i);
  assert.ok(last.note.includes('/ml/git-save-points/'));
  assert.ok(WALKTHROUGH.some(s => /STEPS = 50/.test(s.note)));
  assert.ok(!all.some(c => c === 'git add .' || c === 'git add -A'), 'adds the five files by name');
});
