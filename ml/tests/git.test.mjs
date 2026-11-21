import {test} from 'node:test';
import assert from 'node:assert/strict';
import {init, add, commit, log, status, diff, restore, checkout, switchTo, branch, deleteBranch, revert, tag, edit, shortId, merge3, resolveRef} from '../assets/git.js';

const must = r => { assert.equal(r.error, undefined, r.error); return r.state; };
const run = (s, ...steps) => steps.reduce((st, f) => must(f(st)), s);
const MODEL = 'a = 1\nb = 2\nc = 3\n';
const start = () => must(init({'model.py': MODEL}));
const first = () => run(start(), s => add(s, 'model.py'), s => commit(s, 'Add model'));
const head = s => s.branches[s.head.branch];

test('commit chain', () => {
  let s = first();
  assert.equal(Object.keys(s.commits).length, 1);
  const c1 = head(s);
  assert.match(c1, /^[0-9a-f]{7}$/);
  assert.deepEqual(s.commits[c1].parents, []);
  assert.equal(s.branches.main, c1);
  s = run(s, x => edit(x, 'model.py', 'a = 9\nb = 2\nc = 3\n'), x => add(x, 'model.py'), x => commit(x, 'Change a'));
  const c2 = head(s);
  assert.notEqual(c2, c1);
  assert.deepEqual(s.commits[c2].parents, [c1]);
  assert.deepEqual(log(s).map(c => c.id), [c2, c1]);
});

test('ids are deterministic and content-addressed', () => {
  assert.equal(head(first()), head(first()));
  const other = run(must(init({'model.py': 'a = 1\nb = 2\nc = 4\n'})), s => add(s, 'model.py'), s => commit(s, 'Add model'));
  assert.notEqual(head(other), head(first()));
  assert.equal(shortId([], 'm', {x: 'y'}), shortId([], 'm', {x: 'y'}));
  assert.notEqual(shortId([], 'm', {x: 'y'}), shortId([], 'm2', {x: 'y'}));
});

test('nothing to commit is refused', () => {
  const s = start();
  const r = commit(s, 'Empty');
  assert.equal(r.error, 'nothing to commit');
  assert.equal(r.state, s);
  const s2 = first();
  assert.equal(commit(s2, 'Again').error, 'nothing to commit');
});

test('staging picks what goes in', () => {
  let s = run(must(init({'a.py': '1\n', 'b.py': '1\n'})), x => add(x, ['a.py', 'b.py']), x => commit(x, 'Start'));
  s = run(s, x => edit(x, 'a.py', '2\n'), x => edit(x, 'b.py', '2\n'), x => add(x, 'a.py'));
  assert.deepEqual(status(s), {staged: ['a.py'], changed: ['b.py'], untracked: []});
  s = must(commit(s, 'Change a'));
  assert.deepEqual(s.commits[head(s)].tree, {'a.py': '2\n', 'b.py': '1\n'});
  assert.deepEqual(status(s), {staged: [], changed: ['b.py'], untracked: []});
});

test('gitignore hides exact names and folders', () => {
  const s = must(init({
    '.gitignore': 'marks-export.csv\n__pycache__/\n', 'model.py': MODEL,
    'marks-export.csv': 'x', '__pycache__/m.pyc': 'x', 'data/marks-export.csv': 'x',
  }));
  assert.deepEqual(status(s).untracked, ['.gitignore', 'model.py']);
  for (const p of ['marks-export.csv', '__pycache__/m.pyc']) {
    const r = add(s, p);
    assert.equal(r.error, 'ignored by .gitignore');
    assert.equal(r.state, s);
  }
  const all = must(add(s, '.'));
  assert.deepEqual(Object.keys(all.index).sort(), ['.gitignore', 'model.py']);
});

test('diff marks removed and added lines', () => {
  const d = diff('a\nb\nc\n', 'a\nB\nc\nd\n');
  assert.deepEqual(d.map(x => x.kind), ['same', 'del', 'add', 'same', 'add']);
  assert.deepEqual(d.map(x => x.text), ['a', 'b', 'B', 'c', 'd']);
  assert.deepEqual(d[1], {kind: 'del', text: 'b', aLine: 2});
  assert.deepEqual(d[2], {kind: 'add', text: 'B', bLine: 2});
  assert.deepEqual(d[3], {kind: 'same', text: 'c', aLine: 3, bLine: 3});
  assert.deepEqual(diff('', 'x\ny\n').map(x => x.kind), ['add', 'add']);
  assert.deepEqual(diff('x\ny\n', '').map(x => x.kind), ['del', 'del']);
  assert.deepEqual(diff('x\ny\n', 'x\ny\n').map(x => x.kind), ['same', 'same']);
  assert.deepEqual(diff('', ''), []);
});

test('restore discards an unsaved edit', () => {
  let s = run(first(), x => edit(x, 'model.py', 'oops\n'));
  assert.deepEqual(status(s).changed, ['model.py']);
  const r = restore(s, 'model.py');
  assert.equal(r.command, 'git restore model.py');
  assert.equal(r.state.files['model.py'], MODEL);
  assert.deepEqual(status(r.state).changed, []);
  assert.ok(restore(s, 'nope.py').error);
  // unstage
  s = run(first(), x => edit(x, 'model.py', 'new\n'), x => add(x, 'model.py'));
  s = must(restore(s, 'model.py', {staged: true}));
  assert.deepEqual(status(s), {staged: [], changed: ['model.py'], untracked: []});
});

function threeCommits() {
  let s = first();
  const ids = [head(s)];
  s = run(s, x => edit(x, 'model.py', 'A = 1\nb = 2\nc = 3\n'), x => add(x, 'model.py'), x => commit(x, 'Rename a'));
  ids.push(head(s));
  s = run(s, x => edit(x, 'model.py', 'A = 1\nb = 2\nC = 3\n'), x => add(x, 'model.py'), x => commit(x, 'Rename c'));
  ids.push(head(s));
  return {s, ids};
}

test('checkout an old id is detached and changes files', () => {
  const {s, ids} = threeCommits();
  const r = checkout(s, ids[0]);
  assert.equal(r.command, `git checkout ${ids[0]}`);
  assert.deepEqual(r.state.head, {detached: ids[0]});
  assert.equal(r.state.files['model.py'], MODEL);
  assert.equal(r.state.branches.main, ids[2]);
});

test('switch back restores', () => {
  const {s, ids} = threeCommits();
  const old = must(checkout(s, ids[0]));
  const back = must(switchTo(old, 'main'));
  assert.deepEqual(back.head, {branch: 'main'});
  assert.equal(back.files['model.py'], 'A = 1\nb = 2\nC = 3\n');
  assert.equal(must(checkout(old, 'main')).files['model.py'], back.files['model.py']);
});

test('switch refuses to overwrite unsaved changes', () => {
  let {s} = threeCommits();
  s = run(s, x => switchTo(x, 'try', {create: true}), x => edit(x, 'model.py', 'try\n'), x => add(x, 'model.py'), x => commit(x, 'Try'));
  s = run(s, x => switchTo(x, 'main'), x => edit(x, 'model.py', 'unsaved\n'));
  const r = switchTo(s, 'try');
  assert.equal(r.error, 'your changes would be lost: commit or restore them first');
  assert.equal(r.state, s);
  const c = checkout(s, 'try');
  assert.equal(c.error, 'your changes would be lost: commit or restore them first');
  assert.equal(c.state, s);
  // an edit to a file the two sides agree on carries across
  s = run(s, x => restore(x, 'model.py'), x => edit(x, 'notes.txt', 'n\n'));
  assert.equal(switchTo(s, 'try').error, undefined);
  assert.equal(switchTo(s, 'missing').error, 'invalid reference: missing');
});

test('revert adds a commit', () => {
  const {s, ids} = threeCommits();
  const r = revert(s, ids[1]);
  assert.equal(r.error, undefined);
  assert.equal(r.command, `git revert ${ids[1]}`);
  assert.equal(log(r.state).length, 4);
  assert.equal(log(r.state)[0].message, 'Revert "Rename a"');
  assert.equal(r.state.files['model.py'], 'a = 1\nb = 2\nC = 3\n');
  assert.equal(r.state.index['model.py'], r.state.files['model.py']);
  assert.deepEqual(log(r.state)[0].parents, [ids[2]]);
  // dirty tree refuses, state unchanged
  const dirty = must(edit(s, 'model.py', 'x\n'));
  const d = revert(dirty, ids[1]);
  assert.ok(d.error);
  assert.equal(d.state, dirty);
  assert.ok(revert(s, 'zzzzzzz').error);
});

test('revert of a change that later work built on conflicts', () => {
  let s = first();
  const c1 = head(s);
  s = run(s, x => edit(x, 'model.py', 'a = 5\nb = 2\nc = 3\n'), x => add(x, 'model.py'), x => commit(x, 'a to 5'));
  const c2 = head(s);
  s = run(s, x => edit(x, 'model.py', 'a = 7\nb = 2\nc = 3\n'), x => add(x, 'model.py'), x => commit(x, 'a to 7'));
  const r = revert(s, c2);
  assert.match(r.error, /conflict in model.py/);
  assert.equal(r.state, s);
  assert.ok(c1);
});

test('branches are labels', () => {
  let s = first();
  const c1 = head(s);
  s = must(branch(s, 'try-more-steps'));
  assert.equal(s.branches['try-more-steps'], c1);
  assert.deepEqual(s.head, {branch: 'main'});
  s = run(s, x => switchTo(x, 'try-more-steps'), x => edit(x, 'model.py', 'z\n'), x => add(x, 'model.py'), x => commit(x, 'Try'));
  assert.equal(s.branches.main, c1);
  assert.notEqual(s.branches['try-more-steps'], c1);
  assert.equal(branch(s, 'main').error, "a branch named 'main' already exists");
  // delete: refuses unmerged and checked-out
  assert.match(deleteBranch(s, 'try-more-steps').error, /checked out/);
  s = must(switchTo(s, 'main'));
  assert.match(deleteBranch(s, 'try-more-steps').error, /not fully merged/);
  assert.equal(must(deleteBranch(s, 'try-more-steps', {force: true})).branches['try-more-steps'], undefined);
  const b = must(branch(s, 'spare'));
  const d = deleteBranch(b, 'spare');
  assert.equal(d.command, 'git branch -d spare');
  assert.equal(d.state.branches.spare, undefined);
  assert.equal(deleteBranch(s, 'nope').error, "branch 'nope' not found");
});

test('tag names a commit', () => {
  const s = first();
  const r = tag(s, 'v1.0');
  assert.equal(r.state.tags['v1.0'], head(s));
  assert.equal(tag(r.state, 'v1.0').error, "tag 'v1.0' already exists");
  assert.equal(resolveRef(r.state, 'v1.0'), head(s));
  assert.equal(log(r.state, 'v1.0').length, 1);
});

test('commands are real git', () => {
  const s0 = start();
  assert.equal(init({}).command, 'git init');
  const a = add(s0, 'model.py');
  assert.equal(a.command, 'git add model.py');
  const c = commit(a.state, 'Add model');
  assert.equal(c.command, 'git commit -m "Add model"');
  assert.equal(switchTo(c.state, 'try-more-steps', {create: true}).command, 'git switch -c try-more-steps');
  assert.equal(switchTo(switchTo(c.state, 'x', {create: true}).state, 'main').command, 'git switch main');
  assert.equal(restore(c.state, 'model.py').command, 'git restore model.py');
  assert.equal(checkout(c.state, '1a2b3c4').command, 'git checkout 1a2b3c4');
  assert.equal(tag(c.state, 'v1.0').command, 'git tag v1.0');
  assert.equal(branch(c.state, 'x').command, 'git branch x');
});

test('refusals leave state unchanged', () => {
  const s = first();
  for (const r of [add(s, 'nope.py'), commit(s, 'x'), checkout(s, 'nope'), tag(start(), 't'), branch(start(), 'b')]) {
    assert.ok(r.error);
  }
  assert.equal(add(s, 'nope.py').state, s);
  assert.equal(checkout(s, 'nope').state, s);
});

test('states are frozen and never mutated', () => {
  const s = first();
  assert.ok(Object.isFrozen(s) && Object.isFrozen(s.files) && Object.isFrozen(s.commits[head(s)].tree));
  const before = JSON.stringify(s);
  edit(s, 'model.py', 'x'); switchTo(s, 'q', {create: true}); tag(s, 'v');
  assert.equal(JSON.stringify(s), before);
});

test('merge3 combines separate changes and flags clashes', () => {
  const base = 'a\nb\nc\nd\ne\n';
  let m = merge3(base, 'A\nb\nc\nd\ne\n', 'a\nb\nc\nd\nE\n');
  assert.equal(m.text, 'A\nb\nc\nd\nE\n');
  assert.equal(m.clean, true);
  m = merge3(base, 'a\nX\nc\nd\ne\n', 'a\nY\nc\nd\ne\n', {ours: 'main', theirs: 'try'});
  assert.equal(m.clean, false);
  assert.equal(m.conflicts, 1);
  assert.equal(m.text, 'a\n<<<<<<< main\nX\n=======\nY\n>>>>>>> try\nc\nd\ne\n');
  // both sides make the identical change
  assert.equal(merge3(base, 'a\nS\nc\nd\ne\n', 'a\nS\nc\nd\ne\n').text, 'a\nS\nc\nd\ne\n');
  // one side deletes a line, other edits elsewhere
  assert.equal(merge3(base, 'a\nc\nd\ne\n', 'a\nb\nc\nd\nE\n').text, 'a\nc\nd\nE\n');
  // adjacent line changes conflict, as in git
  assert.equal(merge3(base, 'A\nb\nc\nd\ne\n', 'a\nB\nc\nd\ne\n').conflicts, 1);
});
