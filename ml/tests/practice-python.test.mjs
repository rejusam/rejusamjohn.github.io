import {test} from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {mulberry32} from '../assets/maths.js';
import {kitFiles, EXPECTED_OUTPUT, PROJECT_SETTINGS, PROJECT_SEEDS} from '../assets/practice-kit.js';

const has = !spawnSync('python3', ['--version']).error;
const opts = {skip: has ? false : 'python3 is not installed'};
const ENV = {...process.env, PYTHONIOENCODING: 'utf-8', PYTHONDONTWRITEBYTECODE: '1'};
const PY_FILES = ['project.py', 'test_project.py'];

function project(settings) {
  const dir = mkdtempSync(join(tmpdir(), 'practice-kit-'));
  for (const [n, t] of Object.entries(kitFiles(settings))) writeFileSync(join(dir, n), t);
  return dir;
}
const py = (dir, args, input) => spawnSync('python3', args, {cwd: dir, encoding: 'utf8', env: ENV, input, timeout: 120000});
const within = (settings, fn) => {
  const dir = project(settings);
  try { fn(dir); } finally { rmSync(dir, {recursive: true, force: true}); }
};

test('every .py compiles', opts, () => within(PROJECT_SETTINGS, dir => {
  for (const f of PY_FILES) {
    const r = py(dir, ['-m', 'py_compile', f]);
    assert.equal(r.status, 0, r.stderr);
  }
}));

test('kit compiles with feature_version (3, 8)', opts, () => {
  for (const f of PY_FILES) {
    const r = py(process.cwd(), ['-c', 'import ast, sys; ast.parse(sys.stdin.read(), feature_version=(3, 8))'], kitFiles()[f]);
    assert.equal(r.status, 0, `${f}: ${r.stderr}`);
  }
});

test('python3 project.py prints EXPECTED_OUTPUT exactly', opts, () => {
  for (const s of [PROJECT_SETTINGS, {...PROJECT_SETTINGS, steps: 50, B: 200, repeats: 3},
    // tiny test sets: the plain messages instead of an error
    {...PROJECT_SETTINGS, nTest: 1, B: 1, steps: 5, repeats: 1}, {...PROJECT_SETTINGS, nTest: 2, B: 1, steps: 5, repeats: 1}]) {
    within(s, dir => {
      const r = py(dir, ['project.py']);
      assert.equal(r.status, 0, r.stderr);
      assert.equal(r.stdout, EXPECTED_OUTPUT(s));
    });
  }
});

test('python3 -m unittest passes', opts, () => within(PROJECT_SETTINGS, dir => {
  const r = py(dir, ['-m', 'unittest']);
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stderr, /Ran 3 tests[\s\S]*\nOK\n/);
}));

test('the mulberry32 port matches the JS stream for 1000 draws at three seeds', opts, () => within(PROJECT_SETTINGS, dir => {
  for (const seed of [1, PROJECT_SEEDS.split, 4294967295]) {
    const r = py(dir, ['-c', `from project import mulberry32\nr = mulberry32(${seed})\nfor _ in range(1000):\n    print(repr(r()))`]);
    assert.equal(r.status, 0, r.stderr);
    const got = r.stdout.trimEnd().split('\n').map(Number);
    const rng = mulberry32(seed);
    const want = Array.from({length: 1000}, () => rng());
    assert.deepEqual(got, want, `seed ${seed}`);
  }
}));
