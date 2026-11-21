import {test} from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, dirname} from 'node:path';
import {kitFiles} from '../assets/git-kit.js';
import {SETTINGS_GOOD, SETTINGS_FAST, SETTINGS_SHORT, SETTINGS_WORSE, fit, meanMiss, deployPage} from '../assets/toy-ci.js';

const has = !spawnSync('python3', ['--version']).error;
const opts = {skip: has ? false : 'python3 is not installed'};
const ENV = {...process.env, PYTHONIOENCODING: 'utf-8', PYTHONDONTWRITEBYTECODE: '1'};

function project(settings) {
  const dir = mkdtempSync(join(tmpdir(), 'kit-'));
  for (const [n, t] of Object.entries(kitFiles(settings))) {
    mkdirSync(dirname(join(dir, n)), {recursive: true});
    writeFileSync(join(dir, n), t);
  }
  return dir;
}
const py = (dir, args) => spawnSync('python3', args, {cwd: dir, encoding: 'utf8', env: ENV});

test('every .py file compiles', opts, () => {
  const dir = project(SETTINGS_GOOD);
  try {
    for (const f of ['model.py', 'test_model.py', 'build_page.py']) {
      const r = py(dir, ['-m', 'py_compile', f]);
      assert.equal(r.status, 0, r.stderr);
    }
  } finally { rmSync(dir, {recursive: true, force: true}); }
});

test('python3 model.py prints what the JS computes, exactly', opts, () => {
  for (const s of [SETTINGS_GOOD, SETTINGS_FAST, SETTINGS_SHORT, SETTINGS_WORSE]) {
    const dir = project(s);
    try {
      const r = py(dir, ['model.py']);
      assert.equal(r.status, 0, r.stderr);
      const f = fit(s);
      assert.equal(r.stdout, `slope ${f.b.toFixed(2)}\nintercept ${f.a.toFixed(2)}\nmean miss ${meanMiss(f).toFixed(2)}\n`);
    } finally { rmSync(dir, {recursive: true, force: true}); }
  }
});

test('python -m unittest passes for good settings and fails for five steps', opts, () => {
  for (const [s, want] of [[SETTINGS_GOOD, true], [SETTINGS_FAST, true], [SETTINGS_WORSE, true], [SETTINGS_SHORT, false]]) {
    const dir = project(s);
    try {
      const r = py(dir, ['-m', 'unittest']);
      assert.equal(r.status === 0, want, r.stderr);
    } finally { rmSync(dir, {recursive: true, force: true}); }
  }
});

test('build_page.py writes the same page as deployPage', opts, () => {
  const dir = project(SETTINGS_GOOD);
  try {
    const r = py(dir, ['build_page.py']);
    assert.equal(r.status, 0, r.stderr);
    const html = readFileSync(join(dir, 'site', 'index.html'), 'utf8');
    assert.equal(html, deployPage(kitFiles()['model.py']).html);
    assert.ok(html.includes(`Mean miss: ${meanMiss(fit(SETTINGS_GOOD)).toFixed(2)} marks`));
  } finally { rmSync(dir, {recursive: true, force: true}); }
});
