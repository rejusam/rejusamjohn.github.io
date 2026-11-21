import {test} from 'node:test';
import assert from 'node:assert/strict';
import {init, add, commit, branch, switchTo, edit, merge, tag, clone, remoteCommit, push, status, diff} from '../assets/git.js';
import {runWorkflow} from '../assets/toy-ci.js';
import {layoutGraph, fileColumns, diffRowsView, pipelineView, pipelineSize, markFor, GEO} from '../assets/graph-view.js';

const must = (r) => { assert.equal(r.error, undefined, r.error); return r.state; };
const run = (s, ...fs) => fs.reduce((st, f) => must(f(st)), s);
const save = (s, text, msg, file = 'model.py') => run(s, (x) => edit(x, file, text), (x) => add(x, file), (x) => commit(x, msg));
const base = () => save(run(must(init({'model.py': 'a = 1\n', 'notes.md': 'x\n'})), (x) => add(x, 'notes.md')), 'a = 2\n', 'one');

test('layout lanes: main lane 0, a branch lane 1, the merge node joins both', () => {
  let s = base();
  s = run(s, (x) => branch(x, 'try'), (x) => switchTo(x, 'try'));
  s = save(s, 'y\n', 'on try', 'notes.md');
  s = run(s, (x) => switchTo(x, 'main'));
  s = save(s, 'a = 2\nb = 1\n', 'on main');
  s = run(s, (x) => merge(x, 'try'));
  const L = layoutGraph(s);
  const lane = Object.fromEntries(L.nodes.map((n) => [n.id, n.lane]));
  const mergeId = s.branches.main;
  const [p1, p2] = s.commits[mergeId].parents;
  assert.equal(lane[mergeId], 0);
  assert.equal(lane[p1], 0);
  assert.equal(lane[p2], 1);
  assert.ok(L.edges.some((e) => e.from === p1 && e.to === mergeId));
  assert.ok(L.edges.some((e) => e.from === p2 && e.to === mergeId));
  assert.equal(L.lanes, 2);
  const xs = L.nodes.map((n) => n.x);
  assert.deepEqual(xs, [...xs].sort((a, b) => a - b), 'oldest left');
  assert.ok(L.nodes.find((n) => n.id === mergeId).head);
  assert.ok(L.nodes.find((n) => n.id === mergeId).labels.includes('HEAD → main'));
});

test('a fast-forwarded branch shares its node with main, labels stacked not overlapping', () => {
  let s = base();
  s = run(s, (x) => branch(x, 'try-faster'), (x) => tag(x, 'v1'));
  const L = layoutGraph(s);
  assert.equal(L.lanes, 1);
  const n = L.nodes[L.nodes.length - 1];
  assert.equal(n.labels.length, 3);
  assert.equal(new Set(n.rows).size, 3);
  assert.equal(new Set(n.labelY).size, 3);
});

test('graph layout width bound: three lanes, 12 commits fit 328 px (stage content at 390 px) or scroll', () => {
  let s = base();
  for (let i = 0; i < 3; i++) s = save(s, `a = ${10 + i}\n`, `m${i}`);
  s = run(s, (x) => branch(x, 'try-more-steps'), (x) => switchTo(x, 'try-more-steps'));
  for (let i = 0; i < 4; i++) s = save(s, `a = ${20 + i}\n`, `t${i}`);
  s = run(s, (x) => switchTo(x, 'main'), (x) => branch(x, 'try-faster'), (x) => switchTo(x, 'try-faster'));
  for (let i = 0; i < 4; i++) s = save(s, `a = ${30 + i}\n`, `f${i}`);
  const L = layoutGraph(s);
  assert.equal(L.nodes.length, 12);
  assert.equal(L.lanes, 3);
  assert.equal(L.scroll, L.width > 328);
  assert.equal(layoutGraph(s, {maxWidth: 10000}).scroll, false);
  assert.equal(layoutGraph(s, {maxWidth: 100}).scroll, true);
  assert.ok(L.nodes.every((n) => n.x + GEO.R <= L.width));
  // no two labels overlap: same lane, same row, overlapping x ranges
  const boxes = [];
  for (const n of L.nodes) n.labels.forEach((t, i) => boxes.push({lane: n.lane, row: n.rows[i], l: n.x - 6, r: n.x - 6 + Math.ceil(t.length * GEO.CHAR_W + GEO.LABEL_PAD)}));
  for (const a of boxes) for (const b of boxes) {
    if (a !== b && a.lane === b.lane && a.row === b.row) assert.ok(a.r <= b.l || b.r <= a.l, 'labels overlap');
  }
  assert.ok(L.nodes.every((n) => n.labels.every((t, i) => n.x - 6 + Math.ceil(t.length * GEO.CHAR_W + GEO.LABEL_PAD) <= L.width)));
});

test('graph shows origin/main and tags', () => {
  let remote = save(must(init({'model.py': 'a = 1\n'})), 'a = 2\n', 'r1');
  let s = must(clone(remote));
  s = save(s, 'a = 5\n', 'local');
  s = run(s, (x) => tag(x, 'v1.0'));
  const L = layoutGraph(s);
  const all = L.nodes.flatMap((n) => n.labels);
  assert.ok(all.includes('origin/main'));
  assert.ok(all.includes('tag v1.0'));
  assert.ok(all.includes('HEAD → main'));
});

test('empty repository lays out as nothing', () => {
  const L = layoutGraph(must(init({'model.py': 'a\n'})));
  assert.deepEqual([L.nodes, L.edges, L.width, L.scroll], [[], [], 0, false]);
});

test('diff rows carry signs', () => {
  const rows = diffRowsView(diff('a\nb\nc\n', 'a\nB\nc\nd\n'));
  assert.ok(rows.some((r) => r.kind === 'del') && rows.some((r) => r.kind === 'add'));
  for (const r of rows) {
    if (r.kind === 'del') assert.equal(r.sign, '−');
    else if (r.kind === 'add') assert.equal(r.sign, '+');
    else assert.equal(r.sign.trim(), '');
    assert.ok(r.word.length > 0);
  }
});

test('file columns use status words', () => {
  let s = base();
  s = run(s, (x) => edit(x, 'model.py', 'a = 9\n'), (x) => edit(x, 'new.py', 'z\n'), (x) => edit(x, 'marks-export.csv', '1,2\n'));
  const c = fileColumns(s, status(s));
  const w = Object.fromEntries(c.working.map((r) => [r.path, r.word]));
  assert.equal(w['model.py'], 'changed');
  assert.equal(w['new.py'], 'untracked');
  assert.equal(w['notes.md'], 'unchanged');
  assert.deepEqual(c.staged, []);
  assert.deepEqual(c.committed.map((r) => r.path), ['model.py', 'notes.md']);
  s = run(s, (x) => add(x, 'model.py'), (x) => add(x, 'new.py'));
  const c2 = fileColumns(s, status(s));
  assert.deepEqual(c2.staged.map((r) => [r.path, r.word]), [['model.py', 'modified'], ['new.py', 'new']]);
});

test('pipeline carries a mark and a word on every step, not colour alone', () => {
  const files = {'model.py': 'LEARNING_RATE = 0.01\nSTEPS = 2000\n', 'test_model.py': 'THRESHOLD = 7.5\n'};
  const s = run(must(init(files)), (x) => add(x, 'model.py'), (x) => add(x, 'test_model.py'), (x) => commit(x, 'two'));
  const r = runWorkflow(s, 'push', 'main');
  const v = pipelineView(r);
  assert.equal(pipelineSize(r), v.reduce((n, j) => n + j.steps.length, 0));
  for (const j of v) for (const st of [j, ...j.steps]) {
    assert.ok(['✓', '✗', '–', '…'].includes(st.mark));
    assert.ok(st.word);
  }
  assert.equal(markFor('success').mark, '✓');
  assert.equal(markFor('failure').mark, '✗');
  assert.equal(markFor('skipped').mark, '–');
  const half = pipelineView(r, 1);
  assert.equal(half[0].steps[0].status, r.jobs[0].steps[0].status);
  assert.equal(half[0].steps[1].word, 'running');
  assert.equal(half[0].steps[2].word, 'waiting');
});
