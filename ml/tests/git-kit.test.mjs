import {test} from 'node:test';
import assert from 'node:assert/strict';
import {kitFiles, WALKTHROUGH} from '../assets/git-kit.js';
import {ROUNDED_DATA, SETTINGS_GOOD, SETTINGS_SHORT} from '../assets/toy-ci.js';

const NAMES = ['model.py', 'test_model.py', 'build_page.py', 'README.md', '.gitignore',
  '.github/workflows/ci.yml', '.github/workflows/deploy.yml'];

test('kit has exactly the seven files', () => {
  assert.deepEqual(Object.keys(kitFiles()).sort(), [...NAMES].sort());
});

test('kit files are clean text', () => {
  for (const s of [SETTINGS_GOOD, SETTINGS_SHORT]) for (const [n, t] of Object.entries(kitFiles(s))) {
    assert.equal(typeof t, 'string', n);
    assert.ok(!t.includes('\r'), n);
    assert.ok(t.endsWith('\n') && !t.endsWith('\n\n'), `${n} ends with one newline`);
    if (n.endsWith('.yml')) assert.ok(!t.includes('\t'), n);
  }
});

test('kit Python is standard library only', () => {
  for (const [n, t] of Object.entries(kitFiles())) {
    if (!n.endsWith('.py')) continue;
    for (const bad of ['eval(', 'exec(', 'subprocess', 'socket', 'urllib', 'os.system', 'open(']) assert.ok(!t.includes(bad), `${n} has ${bad}`);
    const mods = [...t.matchAll(/^\s*(?:import|from)\s+([A-Za-z_][\w]*)/gm)].map(m => m[1]);
    for (const m of mods) assert.ok(['unittest', 'pathlib', 'html', 'model'].includes(m), `${n} imports ${m}`);
  }
});

test('workflows use only actions/* and minimal permissions', () => {
  const f = kitFiles();
  for (const n of ['.github/workflows/ci.yml', '.github/workflows/deploy.yml']) {
    for (const m of f[n].matchAll(/uses:\s*(\S+)/g)) assert.match(m[1], /^actions\/[\w-]+@v\d+$/, m[1]);
  }
  const ci = f['.github/workflows/ci.yml'];
  assert.match(ci, /^permissions:\n  contents: read\n/m);
  assert.ok(!/pages: write|id-token|contents: write/.test(ci));
  const dep = f['.github/workflows/deploy.yml'];
  assert.match(dep, /^permissions:\n  contents: read\n/m);
  assert.equal([...dep.matchAll(/pages: write/g)].length, 1);
  assert.equal([...dep.matchAll(/id-token: write/g)].length, 1);
  assert.ok(!/contents: write/.test(dep));
  assert.match(dep, /deploy:\n[\s\S]*permissions:\n      contents: read\n      pages: write\n      id-token: write\n    environment:\n      name: github-pages/);
  assert.match(dep, /branches:\n      - main/);
  assert.ok(ci.includes('on: [push, pull_request]'));
});

test('walkthrough renames the branch to main', () => {
  const all = WALKTHROUGH.flatMap(s => s.commands);
  assert.ok(all.includes('git branch -M main'));
  assert.ok(WALKTHROUGH.every(s => s.title && Array.isArray(s.commands)));
  assert.ok(WALKTHROUGH.some(s => s.note && s.note.includes('differ')), 'says ids will differ');
});

test('walkthrough reaches main through pull requests once main is protected', () => {
  const titles = WALKTHROUGH.map(s => s.title);
  const prot = titles.findIndex(t => /Protect main/.test(t));
  assert.ok(prot > 0);
  for (const st of WALKTHROUGH.slice(prot + 1)) {
    const c = st.commands;
    if (!c.some(x => x.startsWith('git commit'))) continue;
    // Either on a new branch, or continuing the failing pull request's branch.
    assert.ok(c.some(x => x.startsWith('git switch -c')) || st.title === 'Fix it and merge', `${st.title} commits on main`);
    assert.ok(c.some(x => x.startsWith('gh pr merge')) || c.some(x => x.startsWith('gh pr create')), st.title);
  }
  assert.ok(WALKTHROUGH.some(s => s.commands.includes('git add .github/workflows/deploy.yml')));
  assert.ok(WALKTHROUGH.some(s => /STEPS = 250/.test(s.note)));
  assert.ok(WALKTHROUGH.some(s => s.commands.some(c => c.startsWith('git revert --no-edit -m 1'))));
  // Branch protection applies to the owner too, and gh is installed and signed in before first use.
  const protStep = WALKTHROUGH.find(s => /Protect main/.test(s.title));
  assert.ok(protStep.note.includes('"Do not allow bypassing the above settings"'));
  const all = WALKTHROUGH.flatMap(s => s.commands);
  assert.ok(all.indexOf('gh auth login') >= 0 && all.indexOf('gh auth login') < all.findIndex(c => c.startsWith('gh ') && c !== 'gh --version' && c !== 'gh auth login'));
  assert.match(kitFiles()['.github/workflows/deploy.yml'], /configure-pages@v6[\s\S]*upload-pages-artifact@v5[\s\S]*deploy-pages@v5/);
});

test('model.py data is ROUNDED_DATA', () => {
  const t = kitFiles()['model.py'];
  const get = name => JSON.parse(new RegExp(`^${name} = (\\[.*\\])$`, 'm').exec(t)[1]);
  assert.deepEqual(get('HOURS'), [...ROUNDED_DATA.xs]);
  assert.deepEqual(get('MARKS'), [...ROUNDED_DATA.ys]);
});

test('kit text uses only the allowed product names', () => {
  const all = Object.values(kitFiles()).join('\n') + JSON.stringify(WALKTHROUGH);
  assert.ok(!/gitlab|bitbucket|jenkins|circleci|travis|netlify|vercel/i.test(all));
});

test('walkthrough branch names match the T7 story where they describe the same change', async () => {
  const story = await import('../assets/toolkit-story.js');
  const all = WALKTHROUGH.flatMap((s) => s.commands);
  assert.ok(all.includes(`git switch -c ${story.T7_WORSE_BRANCH}`));
  assert.ok(all.includes(`git commit -m "${story.T7.worse}"`));
  assert.ok(all.includes(`git switch -c ${story.T7_UNDO_BRANCH}`));
  assert.ok(all.includes('git switch -c five-steps'));
  assert.equal(all.some((c) => /fewer-steps-2|undo-250/.test(c)), false);
});
