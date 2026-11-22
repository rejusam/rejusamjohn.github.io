import test from 'node:test';
import assert from 'node:assert/strict';
import { PATH, TOTAL_LIVE, TOOLKIT, mainDoneCount, findLesson, nextLesson, firstNotDone, startLink } from '../assets/path.js';
import { lessonIndex, searchLessons } from '../assets/search.js';
import { createProgress } from '../assets/progress.js';

const BRAND = /github|actions|pages|\bgh\b/i;

const TABLE = [
  ['git-save-points', 'Save points: commits', 'Save points'],
  ['git-undo', 'See changes and undo them', 'See and undo changes'],
  ['git-branches', 'Branches: try ideas safely', 'Branches'],
  ['git-conflicts', 'Merge conflicts', 'Merge conflicts'],
  ['git-remotes', 'GitHub and pull requests', 'Remotes and pull requests'],
  ['git-ci', 'Automatic checks with GitHub Actions', 'Automatic checks'],
  ['git-deploy', 'Deploy and release', 'Deploy and release'],
];

function memory() {
  const m = new Map();
  return { getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, v) };
}

test('main path unchanged', () => {
  assert.deepEqual(PATH.map((l) => l.level), ['L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'L8']);
  assert.equal(TOTAL_LIVE, 55);
  assert.equal(PATH.flatMap((l) => l.lessons).length, TOTAL_LIVE);
  assert.equal(PATH.flatMap((l) => l.lessons).some((l) => l.slug.startsWith('git-')), false);
});

test('toolkit has seven lessons with the table\'s slugs and titles', () => {
  assert.equal(TOOLKIT.track, 'T');
  assert.equal(TOOLKIT.name, 'Toolkit: Git');
  assert.deepEqual(TOOLKIT.lessons.map((l) => [l.slug, l.title, l.navTitle]), TABLE);
  const f = findLesson('git-ci');
  assert.equal(f.level, TOOLKIT);
  assert.equal(f.lesson.navTitle, 'Automatic checks');
  assert.equal(findLesson('slopes').level.level, 'L1');
  // Toolkit lessons carry a level too, so no caller shows 'undefined'.
  for (const l of TOOLKIT.lessons) assert.equal(findLesson(l.slug).level.level, TOOLKIT.track);
});

test('nextLesson stays inside the track', () => {
  for (let i = 0; i < TABLE.length - 1; i++) assert.equal(nextLesson(TABLE[i][0]).slug, TABLE[i + 1][0]);
  assert.equal(nextLesson('git-deploy'), null);
  assert.equal(nextLesson('build-an-agent').slug, 'rl-basics');
  assert.equal(nextLesson('rl-language-models').slug, 'evaluation');
  assert.equal(nextLesson('ml-project'), null);
});

test('firstNotDone and startLink ignore the track', () => {
  const toolkitOnly = (s) => s.startsWith('git-');
  assert.equal(firstNotDone(toolkitOnly).slug, 'what-is-a-model');
  assert.equal(firstNotDone(() => true), null);
  assert.equal(startLink(toolkitOnly).href, '/ml/what-is-a-model/');
});

test('search lists toolkit lessons under Toolkit with nav titles', () => {
  const idx = lessonIndex();
  assert.equal(idx.length, TOTAL_LIVE + TOOLKIT.lessons.length);
  const tk = idx.filter((i) => i.levelName === TOOLKIT.name);
  assert.deepEqual(tk.map((i) => i.slug), TABLE.map((t) => t[0]));
  assert.deepEqual(tk.map((i) => i.title), TABLE.map((t) => t[2]));
  assert.deepEqual(tk.map((i) => i.level), TOOLKIT.lessons.map((_, i) => `${TOOLKIT.track}${i + 1}`));
  assert.equal(idx.slice(0, TOTAL_LIVE).some((i) => i.levelName === TOOLKIT.name), false);
  assert.equal(searchLessons('branches')[0].slug, 'git-branches');
  assert.equal(searchLessons('toolkit').length, TOOLKIT.lessons.length);
  assert.equal(searchLessons('undo')[0].slug, 'git-undo');
});

test('progress keeps toolkit slugs; the main count ignores them', () => {
  const p = createProgress(memory());
  p.set('git-undo', { done: true });
  p.set('not-a-lesson', { done: true });
  assert.equal(p.doneCount(), 1);
  for (const l of TOOLKIT.lessons) p.set(l.slug, { done: true });
  const isDone = (s) => p.get(s).done;
  assert.equal(mainDoneCount(isDone), 0);
  p.set('slopes', { done: true });
  assert.equal(mainDoneCount(isDone), 1);
});

test('nav titles are brand-free', () => {
  assert.doesNotMatch(TOOLKIT.name, BRAND);
  for (const l of TOOLKIT.lessons) assert.doesNotMatch(l.navTitle, BRAND);
  for (const i of lessonIndex()) {
    assert.doesNotMatch(`${i.title} ${i.level} ${i.levelName}`, BRAND);
  }
});
