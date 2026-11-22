import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {ACTIONS, GRID, makeGrid, valueIteration, greedyPolicy} from '../assets/rl.js';
import {cellRect, valueFill, arrowFor, scheduleRun, inSlices, MAX_FILL} from '../assets/grid-view.js';

test('cellRect places row 0 at the top', () => {
  assert.deepEqual(cellRect(0, 0, 56), {x: 0, y: 0, w: 56, h: 56});
  assert.deepEqual(cellRect(4, 2, 56), {x: 112, y: 224, w: 56, h: 56});
  assert.ok(cellRect(0, 3, 40).y < cellRect(1, 3, 40).y);
});

test('valueFill is symmetric about 0 and monotone', () => {
  for (const v of [0.5, 2, 7.3, 10]) {
    const p = valueFill(v, -10, 10);
    const n = valueFill(-v, -10, 10);
    assert.equal(p.cls, 'gw-pos');
    assert.equal(n.cls, 'gw-neg');
    assert.equal(p.opacity, n.opacity);
  }
  let last = -1;
  for (const v of [0, 1, 3, 6, 10]) {
    const o = valueFill(v, -10, 10).opacity;
    assert.ok(o >= last);
    last = o;
  }
  assert.equal(valueFill(0, -10, 10).opacity, 0);
  // an unbalanced range uses the larger magnitude on both sides
  assert.equal(valueFill(-5, -5, 10).opacity, valueFill(5, -5, 10).opacity);
  assert.equal(valueFill(3, 0, 0).opacity, 0);
});

test('every non-terminal gets one arrow', () => {
  const world = makeGrid(GRID);
  const {V} = valueIteration(world, 0.9);
  const pi = greedyPolicy(world, V, 0.9);
  const open = world.states.filter((s) => !world.isTerminal(s));
  assert.equal(Object.keys(pi).length, open.length);
  for (const s of open) {
    const a = arrowFor(pi[s]);
    assert.ok(a.points.length === 3 && a.glyph && a.label);
  }
  assert.equal(new Set(ACTIONS.map((x) => arrowFor(x).glyph)).size, 4);
  assert.equal(arrowFor('sideways'), null);
});

test('grid view drops a stale run', () => {
  const run = scheduleRun(5, 300, false);
  assert.equal(run.next(), 0);
  assert.equal(run.next(), 1);
  run.cancel();
  assert.equal(run.next(), null);
  assert.equal(run.next(), null);
  const full = scheduleRun(3, 300, false);
  assert.deepEqual([full.next(), full.next(), full.next(), full.next()], [0, 1, 2, null]);
  assert.equal(scheduleRun(0, 300, false).next(), null);
});

test('inSlices runs the pieces in order, a time budget per task, and can be cancelled', () => {
  // A fake clock: each piece takes 3 ms, so an 8 ms budget fits three pieces per task.
  let t = 0;
  const queue = [];
  const opts = {budgetMs: 8, now: () => t, later: (f) => queue.push(f)};
  const seen = [];
  let finished = 0;
  inSlices(() => { seen.push(seen.length); t += 3; return seen.length === 10; }, () => finished++, opts);
  let tasks = 0;
  while (queue.length) { queue.shift()(); tasks++; }
  assert.deepEqual(seen, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  assert.equal(tasks, 4); // 3 + 3 + 3 + 1, and the first task is deferred: nothing runs at the call
  assert.equal(finished, 1);
  // cancelled before its first task: no piece runs, onDone never fires
  const job = inSlices(() => { throw new Error('ran'); }, () => finished++, opts);
  job.cancel();
  while (queue.length) queue.shift()();
  assert.equal(finished, 1);
});

test('reduced motion jumps to the end', () => {
  const run = scheduleRun(7, 300, true);
  assert.equal(run.next(), 6);
  assert.equal(run.next(), null);
});

test('text is set with textContent', () => {
  const src = readFileSync(new URL('../assets/grid-view.js', import.meta.url), 'utf8');
  assert.ok(!/innerHTML/.test(src));
  assert.ok(/textContent|text:/.test(src));
});

test('the strongest fill stays dark enough for the printed value (4.5:1)', () => {
  const lum = (rgb) => {
    const [r, g, b] = rgb.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const bg = [15, 23, 42];
  const strong = [241, 245, 249];
  assert.ok(MAX_FILL <= 0.4);
  assert.equal(valueFill(10, -10, 10).opacity, MAX_FILL);
  for (const hue of [[34, 211, 238], [167, 139, 250]]) {
    const fill = hue.map((v, i) => v * MAX_FILL + bg[i] * (1 - MAX_FILL));
    const ratio = (lum(strong) + 0.05) / (lum(fill) + 0.05);
    assert.ok(ratio >= 4.5, String(ratio));
  }
});
