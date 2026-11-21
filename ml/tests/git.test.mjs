import {test} from 'node:test';
import assert from 'node:assert/strict';
import {merge, resolve, clone, push, fetch, pull, remoteCommit, init, add, commit, log, status, diff, restore, checkout, switchTo, branch, deleteBranch, revert, tag, edit, shortId, merge3, resolveRef} from '../assets/git.js';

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
  assert.deepEqual(status(s), {staged: ['a.py'], changed: ['b.py'], untracked: [], conflicted: []});
  s = must(commit(s, 'Change a'));
  assert.deepEqual(s.commits[head(s)].tree, {'a.py': '2\n', 'b.py': '1\n'});
  assert.deepEqual(status(s), {staged: [], changed: ['b.py'], untracked: [], conflicted: []});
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
  assert.deepEqual(status(s), {staged: [], changed: ['model.py'], untracked: [], conflicted: []});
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

// ---- part 2: merges, conflicts, remotes --------------------------------------------------------
const CFG = 'LEARNING_RATE = 0.01\nprint(1)\nSTEPS = 100\n';
const cfgRepo = () => run(must(init({'model.py': CFG})), s => add(s, 'model.py'), s => commit(s, 'Add model'));
const saveAs = (s, text, msg) => run(s, x => edit(x, 'model.py', text), x => add(x, 'model.py'), x => commit(x, msg));
// main has 0.02, try-faster has 0.05, we are on main
function clashing() {
  let s = must(branch(cfgRepo(), 'try-faster'));
  s = saveAs(s, 'LEARNING_RATE = 0.02\nprint(1)\nSTEPS = 100\n', 'Slower');
  s = run(s, x => switchTo(x, 'try-faster'));
  s = saveAs(s, 'LEARNING_RATE = 0.05\nprint(1)\nSTEPS = 100\n', 'Faster');
  return must(switchTo(s, 'main'));
}

test('fast-forward when main has not moved', () => {
  let s = must(switchTo(cfgRepo(), 'feat', {create: true}));
  s = saveAs(s, 'LEARNING_RATE = 0.02\nprint(1)\nSTEPS = 100\n', 'Faster');
  const tip = s.branches.feat;
  s = must(switchTo(s, 'main'));
  const r = merge(s, 'feat');
  assert.equal(r.kind, 'fast-forward');
  assert.equal(r.command, 'git merge feat');
  assert.equal(r.state.branches.main, tip);
  assert.equal(r.state.files['model.py'], 'LEARNING_RATE = 0.02\nprint(1)\nSTEPS = 100\n');
  assert.equal(merge(r.state, 'feat').kind, 'up to date');
  assert.equal(merge(r.state, 'feat').state, r.state);
});

test('different lines merge cleanly into a two-parent commit', () => {
  let s = must(branch(cfgRepo(), 'try-faster'));
  s = saveAs(s, 'LEARNING_RATE = 0.01\nprint(1)\nSTEPS = 200\n', 'More steps');
  const mainTip = s.branches.main;
  s = must(switchTo(s, 'try-faster'));
  s = saveAs(s, 'LEARNING_RATE = 0.05\nprint(1)\nSTEPS = 100\n', 'Faster');
  const featTip = s.branches['try-faster'];
  s = must(switchTo(s, 'main'));
  const r = merge(s, 'try-faster');
  assert.equal(r.kind, 'merge');
  const c = r.state.commits[r.state.branches.main];
  assert.deepEqual(c.parents, [mainTip, featTip]);
  assert.equal(c.message, "Merge branch 'try-faster'");
  assert.equal(r.state.files['model.py'], 'LEARNING_RATE = 0.05\nprint(1)\nSTEPS = 200\n');
  assert.equal(r.state.index['model.py'], r.state.files['model.py']);
  assert.equal(log(r.state).length, 4);
});

test('conflict when both change the same line', () => {
  const s = clashing();
  const r = merge(s, 'try-faster');
  assert.equal(r.kind, 'conflict');
  assert.equal(r.state.files['model.py'],
    '<<<<<<< HEAD\nLEARNING_RATE = 0.02\n=======\nLEARNING_RATE = 0.05\n>>>>>>> try-faster\nprint(1)\nSTEPS = 100\n');
  const c = r.state.conflict;
  assert.equal(c.branch, 'try-faster');
  assert.deepEqual(c.paths, ['model.py']);
  assert.deepEqual(c.hunks['model.py'], [{base: 'LEARNING_RATE = 0.01\n', ours: 'LEARNING_RATE = 0.02\n', theirs: 'LEARNING_RATE = 0.05\n'}]);
  assert.deepEqual(status(r.state).conflicted, ['model.py']);
  assert.deepEqual(status(r.state).changed, []);
  assert.equal(r.state.branches.main, s.branches.main);
});

test('an open conflict refuses everything that would move on', () => {
  const s = merge(clashing(), 'try-faster').state;
  const refusals = [merge(s, 'try-faster'), pull(s), checkout(s, 'try-faster'), switchTo(s, 'try-faster'),
    switchTo(s, 'x', {create: true}), revert(s, s.branches.main), commit(s, 'x')];
  for (const r of refusals) { assert.ok(r.error, r.command); assert.equal(r.state, s); }
  assert.equal(merge(s, 'try-faster').error, 'fix the conflict and commit first');
  assert.match(commit(s, 'x').error, /unresolved conflicts in model.py/);
});

test('resolve ours, theirs and both, then commit', () => {
  const s = merge(clashing(), 'try-faster').state;
  const want = {
    ours: 'LEARNING_RATE = 0.02\nprint(1)\nSTEPS = 100\n',
    theirs: 'LEARNING_RATE = 0.05\nprint(1)\nSTEPS = 100\n',
    both: 'LEARNING_RATE = 0.02\nLEARNING_RATE = 0.05\nprint(1)\nSTEPS = 100\n',
  };
  for (const [choice, text] of Object.entries(want)) {
    const r = resolve(s, 'model.py', choice);
    assert.equal(r.command, 'git add model.py');
    assert.equal(r.state.files['model.py'], text);
    assert.equal(r.state.index['model.py'], text);
    assert.deepEqual(r.state.conflict.paths, []);
    const done = commit(r.state, 'ignored');
    assert.equal(done.error, undefined);
    const c = done.state.commits[done.state.branches.main];
    assert.equal(c.message, "Merge branch 'try-faster'");
    assert.deepEqual(c.parents, [s.branches.main, s.branches['try-faster']]);
    assert.equal(c.tree['model.py'], text);
    assert.equal(done.state.conflict, null);
    assert.deepEqual(status(done.state), {staged: [], changed: [], untracked: [], conflicted: []});
  }
  assert.ok(resolve(s, 'other.py', 'ours').error);
  assert.equal(resolve(s, 'other.py', 'ours').state, s);
  assert.ok(resolve(clashing(), 'model.py', 'ours').error);
  // hand-edited and staged with `git add` also counts
  const hand = run(s, x => edit(x, 'model.py', 'LEARNING_RATE = 0.03\n'), x => add(x, 'model.py'));
  assert.deepEqual(hand.conflict.paths, []);
  assert.equal(must(commit(hand, 'x')).commits[must(commit(hand, 'x')).branches.main].tree['model.py'], 'LEARNING_RATE = 0.03\n');
});

test('merge refuses unknown branches and unsaved work in the way', () => {
  const s = clashing();
  assert.equal(merge(s, 'nope').error, 'nope - not something we can merge');
  assert.equal(merge(s, 'nope').state, s);
  const dirty = must(edit(s, 'model.py', 'unsaved\n'));
  const r = merge(dirty, 'try-faster');
  assert.ok(r.error);
  assert.equal(r.state, dirty);
  const staged = run(s, x => edit(x, 'notes.txt', 'n\n'), x => add(x, 'notes.txt'));
  assert.ok(merge(staged, 'try-faster').error);
});

const remoteRepo = () => {
  return must(clone(cfgRepo(), 'https://example.test/x.git'));
};

test('clone sets up the remote and origin/main', () => {
  const r = clone(cfgRepo());
  assert.match(r.command, /^git clone /);
  assert.equal(r.state.tracking.main, r.state.branches.main);
  assert.equal(r.state.remote.branches.main, r.state.branches.main);
  assert.equal(r.state.files['model.py'], CFG);
  assert.deepEqual(status(r.state), {staged: [], changed: [], untracked: [], conflicted: []});
});

test('push rejected when behind; fetch moves origin/main only; pull merges; push then works', () => {
  let s = remoteRepo();
  s = saveAs(s, 'LEARNING_RATE = 0.02\nprint(1)\nSTEPS = 100\n', 'Local change');
  s = must(remoteCommit(s, {'notes.txt': 'hi\n'}, 'Remote change'));
  const rej = push(s);
  assert.equal(rej.error, 'rejected: the remote has commits you do not have. Pull first.');
  assert.equal(rej.state, s);
  const f = fetch(s);
  assert.equal(f.command, 'git fetch');
  assert.equal(f.state.branches.main, s.branches.main);
  assert.equal(f.state.tracking.main, s.remote.branches.main);
  assert.equal(f.state.files['notes.txt'], undefined);
  assert.equal(push(f.state).error, 'rejected: the remote has commits you do not have. Pull first.');
  const p = pull(s);
  assert.equal(p.error, undefined);
  assert.equal(p.command, 'git pull');
  assert.equal(p.kind, 'merge');
  assert.equal(p.state.files['notes.txt'], 'hi\n');
  assert.equal(p.state.files['model.py'], 'LEARNING_RATE = 0.02\nprint(1)\nSTEPS = 100\n');
  const pushed = push(p.state);
  assert.equal(pushed.error, undefined);
  assert.equal(pushed.state.remote.branches.main, pushed.state.branches.main);
  assert.equal(pushed.state.tracking.main, pushed.state.branches.main);
  assert.ok(pushed.state.remote.commits[pushed.state.branches.main]);
  assert.equal(push(pushed.state).state, pushed.state);
});

test('pull fast-forwards, conflicts, and remotes refuse when absent', () => {
  let s = remoteRepo();
  s = must(remoteCommit(s, {'model.py': 'LEARNING_RATE = 0.09\nprint(1)\nSTEPS = 100\n'}, 'Remote faster'));
  const ff = pull(s);
  assert.equal(ff.kind, 'fast-forward');
  assert.equal(ff.state.files['model.py'], 'LEARNING_RATE = 0.09\nprint(1)\nSTEPS = 100\n');
  const local = saveAs(s, 'LEARNING_RATE = 0.02\nprint(1)\nSTEPS = 100\n', 'Local');
  const c = pull(local);
  assert.equal(c.kind, 'conflict');
  assert.match(c.state.files['model.py'], />>>>>>> origin\/main/);
  assert.equal(c.state.conflict.branch, 'origin/main');
  const done = must(commit(must(resolve(c.state, 'model.py', 'theirs')), 'x'));
  assert.equal(done.commits[done.branches.main].message, "Merge remote-tracking branch 'origin/main'");
  const lone = cfgRepo();
  for (const r of [push(lone), fetch(lone), pull(lone)]) { assert.ok(r.error); assert.equal(r.state, lone); }
});

test('revert of a merge needs -m 1', () => {
  let s = must(branch(cfgRepo(), 'try-faster'));
  s = saveAs(s, 'LEARNING_RATE = 0.01\nprint(1)\nSTEPS = 200\n', 'More steps');
  s = must(switchTo(s, 'try-faster'));
  s = saveAs(s, 'LEARNING_RATE = 0.05\nprint(1)\nSTEPS = 100\n', 'Faster');
  s = must(switchTo(s, 'main'));
  s = must(merge(s, 'try-faster'));
  const m = s.branches.main;
  const bare = revert(s, m);
  assert.match(bare.error, /is a merge but no -m option was given/);
  assert.equal(bare.state, s);
  const r = revert(s, m, {mainline: 1});
  assert.equal(r.error, undefined);
  assert.equal(r.command, `git revert -m 1 ${m}`);
  assert.equal(r.state.files['model.py'], 'LEARNING_RATE = 0.01\nprint(1)\nSTEPS = 200\n');
  assert.equal(log(r.state)[0].message, 'Revert "Merge branch \'try-faster\'"');
  assert.deepEqual(r.state.commits[r.state.branches.main].parents, [m]);
  assert.ok(revert(s, m, {mainline: 3}).error);
});

test('revert: nothing to commit, untracked file in the way, quotes in commit commands', () => {
  // reverting a commit whose change is already undone later has an empty result
  let s = first();
  s = saveAs2(s, 'a = 9\nb = 2\nc = 3\n', 'Nine');
  const nine = head(s);
  s = saveAs2(s, MODEL, 'Back again');
  const r = revert(s, nine);
  assert.equal(r.error, 'nothing to commit');
  assert.equal(r.state, s);
  // an untracked file sits where the revert would write a file
  let t = run(must(init({'a.txt': 'a\n'})), x => add(x, 'a.txt'), x => commit(x, 'A'));
  t = run(t, x => edit(x, 'b.txt', 'b\n'), x => add(x, 'b.txt'), x => commit(x, 'Add b'));
  t = run(t, x => edit(x, 'a.txt', 'a2\n'), x => add(x, 'a.txt'), x => commit(x, 'Change a'));
  const del = run(t, x => edit(x, 'b.txt', null), x => add(x, 'b.txt'), x => commit(x, 'Remove b'));
  const removeB = head(del);
  assert.equal(revert(del, removeB).error, undefined);
  const blocked = run(del, x => edit(x, 'b.txt', 'mine\n'));
  const rb = revert(blocked, removeB);
  assert.match(rb.error, /would be overwritten by revert/);
  assert.equal(rb.state, blocked);
  // commit command escapes quotes
  const q = run(must(init({'a.txt': 'a\n'})), x => add(x, 'a.txt'));
  assert.equal(commit(q, 'Fix "x" bug').command, 'git commit -m "Fix \\"x\\" bug"');
});
function saveAs2(s, text, msg) { return run(s, x => edit(x, 'model.py', text), x => add(x, 'model.py'), x => commit(x, msg)); }

test('part 2 operations never mutate their input', () => {
  const s = remoteRepo();
  const m = merge(clashing(), 'try-faster').state;
  const before = JSON.stringify([s, m]);
  fetch(s); push(s); pull(s); remoteCommit(s, {'x': 'y'}, 'm'); resolve(m, 'model.py', 'both');
  assert.equal(JSON.stringify([s, m]), before);
  assert.ok(Object.isFrozen(m.conflict) && Object.isFrozen(m.conflict.hunks['model.py']) && Object.isFrozen(s.remote.commits));
});
