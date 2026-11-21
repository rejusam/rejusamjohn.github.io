// The scripted history of the Toolkit: Git lessons: one exam-mark repository that grows lesson by
// lesson. Pure: no DOM. This module is the one source of every lesson's starting states, so a step
// looks the same however the reader arrives (direct link, Back, or after clicking around).
//
// Each lesson has its own section below. A section starts from the previous section's final state
// (T2 starts from t1Final(), and so on) and exports tN…StepState(i) and tNFinal().
// The project's files come from git-kit.js and the data from toy-ci.js; no number is typed here.

import { init, add, commit, edit, log, restore, revert, checkout, switchTo, merge, deleteBranch, resolve, clone, push, fetch, pull, diff, shortId, resolveRef, tag } from './git.js';
import { kitFiles } from './git-kit.js';
import { ROUNDED_DATA, SETTINGS_GOOD, SETTINGS_FAST, SETTINGS_SHORT, SETTINGS_WORSE, THRESHOLD, fit, meanMiss, runWorkflow, runTests, canMerge, deployPage } from './toy-ci.js';

const KIT = kitFiles();
const must = (r) => {
  if (r.error) throw new Error(`story step failed: ${r.command}: ${r.error}`);
  return r.state;
};

// ==== T1 Save points: commits =================================================================
// Steps: 1 a folder with three files (then git init), 2 the first commit, 3 two edits with clear
// messages, 4 .gitignore keeps marks-export.csv out, 5 the history of four commits.

const STUDENTS = ROUNDED_DATA.xs.length;

// The README is the story's own (the kit's README describes files that arrive in later lessons).
export const README_V1 = `# Exam marks model

Fits a straight line to ${STUDENTS} made-up students (hours studied and exam mark) by gradient descent.

Run it with: python3 model.py
`;
export const README_V2 = `${README_V1}Run the tests with: python3 -m unittest
`;

// The first model.py prints only the mean miss; the second edit adds the slope and intercept
// lines, which makes it the kit's model.py exactly.
const PRINT_LINE = '    print(f"slope {b:.2f}")\n    print(f"intercept {a:.2f}")\n';
if (!KIT['model.py'].includes(PRINT_LINE)) throw new Error('kit model.py has changed: update the T1 story');
export const MODEL_V1 = KIT['model.py'].replace(PRINT_LINE, '');
export const MODEL_V2 = KIT['model.py'];

// A copy of the data saved to look at: the kind of file that does not belong in the repository.
export const EXPORT_PATH = 'marks-export.csv';
export const EXPORT_TEXT = `hours,mark\n${ROUNDED_DATA.xs.map((x, i) => `${x.toFixed(1)},${ROUNDED_DATA.ys[i].toFixed(1)}`).join('\n')}\n`;

export const T1 = Object.freeze({
  firstMessage: 'First version of the exam-mark model',
  // The two edits of step 3, each with a vague and a clear message (fixed choices).
  edits: Object.freeze([
    Object.freeze({ path: 'README.md', text: README_V2, vague: 'update', clear: 'Say how to run the tests in the README' }),
    Object.freeze({ path: 'model.py', text: MODEL_V2, vague: 'fix stuff', clear: 'Print slope and intercept to show the fitted line' }),
  ]),
  gitignore: KIT['.gitignore'],
  ignoreMessage: 'Keep data exports out of the repository',
  // Used only if the reader stages the export before .gitignore exists: the message says what it holds.
  junkMessage: 'Add the marks export',
});

// The folder before git init.
export function t1Folder() {
  return { 'model.py': MODEL_V1, 'test_model.py': KIT['test_model.py'], 'README.md': README_V1 };
}

// The history up to the end of step 3, with the given message style ('clear' or 'vague').
function t1Edited(style) {
  let s = must(init(t1Folder()));
  s = must(add(s, '.'));
  s = must(commit(s, T1.firstMessage));
  for (const e of T1.edits) {
    s = must(edit(s, e.path, e.text));
    s = must(add(s, e.path));
    s = must(commit(s, e[style]));
  }
  return s;
}

let t1Cache = null;
function t1Build() {
  if (t1Cache) return t1Cache;
  const inited = must(init(t1Folder()));
  const first = must(commit(must(add(inited, '.')), T1.firstMessage));
  let edited = first;
  for (const e of T1.edits) edited = must(edit(edited, e.path, e.text));
  const clear = t1Edited('clear');
  const withExport = must(edit(clear, EXPORT_PATH, EXPORT_TEXT));
  let fin = must(edit(withExport, '.gitignore', T1.gitignore));
  fin = must(commit(must(add(fin, '.')), T1.ignoreMessage));
  t1Cache = Object.freeze({
    steps: Object.freeze([inited, inited, edited, withExport, fin]),
    vague: t1Edited('vague'),
    clear,
    final: fin,
  });
  return t1Cache;
}

// The state each T1 step starts from (i = 0…4). Step 1 starts in a plain folder: the lesson shows
// it as "not a repository yet" until git init, and this is the state git init gives.
export const t1StepState = (i) => t1Build().steps[i];
// The history after step 3 with the vague messages, and with the clear ones (the story's own).
export const t1VagueHistory = () => t1Build().vague;
export const t1ClearHistory = () => t1Build().clear;
// Where T1 ends and T2 starts: four commits on main, marks-export.csv still in the folder (ignored).
export const t1Final = () => t1Build().final;
// git log of the final state, newest first.
export const t1Log = () => log(t1Final());

// ==== T2 See changes and undo them ==============================================================
// Steps: 1 two unsaved edits and their diffs, 2 stage one edit (README.md) and commit it, 3 restore
// the other (model.py), 4 a bad commit (STEPS = 5) and a look back at an older commit, 5 revert the
// bad commit, 6 which undo when (the final state).

// Change the line `NAME = from` to `NAME = to`. A trailing comment (`  # …`) on the line is kept.
export const setLine = (text, name, from, to) => {
  const esc = (v) => String(v).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(`^${esc(name)} = ${esc(from)}([ \\t]*#.*)?$`, 'm');
  if (!re.test(text)) throw new Error(`model.py has no line ${name} = ${from}: update the story`);
  return text.replace(re, (_, note = '') => `${name} = ${to}${note}`);
};

export const README_V3 = `${README_V2}
The tests check that the mean miss is below ${THRESHOLD} marks and that the slope is positive.
`;
// The unsaved experiment of step 1: a bigger learning rate (discarded in step 3).
export const MODEL_FAST = setLine(MODEL_V2, 'LEARNING_RATE', SETTINGS_GOOD.learningRate, SETTINGS_FAST.learningRate);
// The bad commit of step 4: far fewer steps.
export const MODEL_SHORT = setLine(MODEL_V2, 'STEPS', SETTINGS_GOOD.steps, SETTINGS_SHORT.steps);

export const T2 = Object.freeze({
  // The two edits waiting at the start, in the order the lesson shows them.
  edits: Object.freeze([
    Object.freeze({ path: 'model.py', text: MODEL_FAST }),
    Object.freeze({ path: 'README.md', text: README_V3 }),
  ]),
  // Step 2's commit message, by what is staged (the story stages README.md only).
  messages: Object.freeze({
    'README.md': 'Say in the README what the tests check',
    'model.py': `Try a learning rate of ${SETTINGS_FAST.learningRate}`,
    both: 'Explain the tests and try a faster learning rate',
  }),
  badMessage: `Train for ${SETTINGS_SHORT.steps} steps so the tests run faster`,
});

let t2Cache = null;
function t2Build() {
  if (t2Cache) return t2Cache;
  let edited = t1Final();
  for (const e of T2.edits) edited = must(edit(edited, e.path, e.text));
  const committed = must(commit(must(add(edited, 'README.md')), T2.messages['README.md']));
  const restored = must(restore(committed, 'model.py'));
  const bad = must(commit(must(add(must(edit(restored, 'model.py', MODEL_SHORT)), 'model.py')), T2.badMessage));
  const badId = log(bad)[0].id;
  const fin = must(revert(bad, badId));
  t2Cache = Object.freeze({
    steps: Object.freeze([edited, edited, committed, bad, bad, fin]),
    badId,
    final: fin,
  });
  return t2Cache;
}

// The state each T2 step starts from (i = 0…5).
export const t2StepState = (i) => t2Build().steps[i];
// The id of the bad commit (STEPS = 5) that step 5 reverts.
export const t2BadId = () => t2Build().badId;
// A look back: HEAD detached at `id`, then back on main (both from the step 4 state).
export const t2LookBack = (id) => must(checkout(t2StepState(3), id));
export const t2BackOnMain = (id) => must(switchTo(t2LookBack(id), 'main'));
// Where T2 ends and T3 starts: seven commits on main, the last one a revert; model.py is the kit's.
export const t2Final = () => t2Build().final;

// ==== T3 Branches: try ideas safely =============================================================
// Steps: 1 a branch is a label (git branch), 2 git switch -c try-more-steps and a commit that raises
// STEPS, 3 switch back: main's files return, 4 merge into main (a fast-forward; a variant where main
// moved on gives a merge commit), 5 delete the merged branch.

export const T3_BRANCH = 'try-more-steps';
// The experiment: twice the training steps.
export const STEPS_MORE = 2 * SETTINGS_GOOD.steps;
export const MODEL_MORE = setLine(MODEL_V2, 'STEPS', SETTINGS_GOOD.steps, STEPS_MORE);
// The branch's second commit puts STEPS back and records the result in the README.
export const README_V4 = `${README_V3}
Tried ${STEPS_MORE} training steps: the mean miss did not improve, so STEPS stays at ${SETTINGS_GOOD.steps}.
`;
// The variant's commit on main while the branch is out: one more line in .gitignore.
export const GITIGNORE_VENV = `${KIT['.gitignore']}.venv/\n`;

export const T3 = Object.freeze({
  branch: T3_BRANCH,
  more: `Try ${STEPS_MORE} training steps`,
  keep: `Keep ${SETTINGS_GOOD.steps} steps: ${STEPS_MORE} did not improve the fit`,
  venv: 'Keep the virtual environment out of the repository',
});

let t3Cache = null;
function t3Build() {
  if (t3Cache) return t3Cache;
  const start = t2Final();
  const onBranch = must(switchTo(start, T3_BRANCH, { create: true }));
  const more = must(commit(must(add(must(edit(onBranch, 'model.py', MODEL_MORE)), 'model.py')), T3.more));
  const keepEdited = must(edit(must(edit(more, 'model.py', MODEL_V2)), 'README.md', README_V4));
  const keep = must(commit(must(add(keepEdited, ['model.py', 'README.md'])), T3.keep));
  // Fast-forward story: back on main, which has not moved, then merge.
  const ffBefore = must(switchTo(keep, 'main'));
  const ffMerged = must(merge(ffBefore, T3_BRANCH));
  const fin = must(deleteBranch(ffMerged, T3_BRANCH));
  // Replayed variant from the same start: the same two branch commits, and main gets a commit of
  // its own (.venv/ in .gitignore) before the merge, so the merge makes a merge commit.
  const backOnMain = must(switchTo(keep, 'main'));
  const movedBefore = must(commit(must(add(must(edit(backOnMain, '.gitignore', GITIGNORE_VENV)), '.gitignore')), T3.venv));
  const movedMerged = must(merge(movedBefore, T3_BRANCH));
  t3Cache = Object.freeze({
    steps: Object.freeze([start, start, more, ffBefore, ffMerged]),
    movedBefore,
    movedMerged,
    final: fin,
  });
  return t3Cache;
}

// The state each T3 step starts from (i = 0…4).
export const t3StepState = (i) => t3Build().steps[i];
// Step 4's variant: main moved on (one commit of its own) before the merge, and after it.
export const t3MovedBefore = () => t3Build().movedBefore;
export const t3MovedMerged = () => t3Build().movedMerged;
// Where T3 ends and T4 starts: the branch merged (fast-forward) and deleted; model.py is the kit's.
export const t3Final = () => t3Build().final;

// ==== T4 Merge conflicts ========================================================================
// Steps: 1 two sides change different lines (STEPS in model.py on note-steps, README.md on main):
// git merges them by itself; 2 two sides change the same LEARNING_RATE line: a conflict, with git's
// markers; 3 choose main's line, the branch's line or both, and git add; 4 commit the merge (two
// parents); 5 delete the merged branch, and habits that make conflicts rarer.

export const T4_SIDE = 'note-steps';
export const T4_BRANCH = 'try-faster-rate';
// Comments on the settings lines. A comment changes the line for git but not the setting for Python.
export const STEPS_NOTE = '  # how many times the fit nudges a and b';
export const RATE_NOTE = '  # how big each nudge is';
const GOOD_LR = SETTINGS_GOOD.learningRate, FAST_LR = SETTINGS_FAST.learningRate, GOOD_STEPS = SETTINGS_GOOD.steps;
// note-steps: a comment on the STEPS line. main meanwhile: a README line.
export const MODEL_STEPS_NOTE = setLine(MODEL_V2, 'STEPS', GOOD_STEPS, `${GOOD_STEPS}${STEPS_NOTE}`);
export const README_V5 = `${README_V4}
The settings LEARNING_RATE and STEPS are near the top of model.py.
`;
// try-faster-rate: a bigger learning rate. main meanwhile: a comment on the same line.
export const MODEL_FASTER = setLine(MODEL_STEPS_NOTE, 'LEARNING_RATE', GOOD_LR, FAST_LR);
export const MODEL_RATE_NOTE = setLine(MODEL_STEPS_NOTE, 'LEARNING_RATE', GOOD_LR, `${GOOD_LR}${RATE_NOTE}`);

export const T4 = Object.freeze({
  side: T4_SIDE,
  branch: T4_BRANCH,
  steps: 'Say what STEPS counts',
  readme: 'Say in the README where the settings are',
  faster: `Try a learning rate of ${FAST_LR}`,
  rate: 'Say what LEARNING_RATE does',
  // The story keeps main's line: it scores better and keeps the comment.
  choice: 'ours',
});
export const T4_CHOICES = Object.freeze(['ours', 'theirs', 'both']);

let t4Cache = null;
function t4Build() {
  if (t4Cache) return t4Cache;
  const start = t3Final();
  const commitEdit = (s, path, text, message) => must(commit(must(add(must(edit(s, path, text)), path)), message));
  // Step 1: note-steps changes the STEPS line; main changes the README.
  const side = commitEdit(must(switchTo(start, T4_SIDE, { create: true })), 'model.py', MODEL_STEPS_NOTE, T4.steps);
  const before1 = commitEdit(must(switchTo(side, 'main')), 'README.md', README_V5, T4.readme);
  const merged1 = must(merge(before1, T4_SIDE));
  // Step 2: from the merged main, try-faster-rate changes LEARNING_RATE; main comments the same line.
  const tidy = must(deleteBranch(merged1, T4_SIDE));
  const fast = commitEdit(must(switchTo(tidy, T4_BRANCH, { create: true })), 'model.py', MODEL_FASTER, T4.faster);
  const before2 = commitEdit(must(switchTo(fast, 'main')), 'model.py', MODEL_RATE_NOTE, T4.rate);
  const conflicted = must(merge(before2, T4_BRANCH));
  // Settling it: edit model.py in the folder (the conflict stays open), then git add stages it.
  const edited = Object.fromEntries(T4_CHOICES.map((c) => [c, must(edit(conflicted, 'model.py', must(resolve(conflicted, 'model.py', c)).files['model.py']))]));
  const resolved = Object.fromEntries(T4_CHOICES.map((c) => [c, must(add(edited[c], 'model.py'))]));
  const done = must(commit(resolved[T4.choice]));
  const fin = must(deleteBranch(done, T4_BRANCH));
  t4Cache = Object.freeze({
    steps: Object.freeze([before1, before2, conflicted, resolved[T4.choice], done]),
    merged1,
    edited: Object.freeze(edited),
    resolved: Object.freeze(resolved),
    final: fin,
  });
  return t4Cache;
}

// The state each T4 step starts from (i = 0…4): 0 on main before the clean merge, 1 on main before
// the conflicting merge, 2 in the conflict, 3 resolved with main's line and staged, 4 merged.
export const t4StepState = (i) => t4Build().steps[i];
// Step 1 after its merge (a merge commit made by git with no conflict).
export const t4CleanMerged = () => t4Build().merged1;
// The conflict settled with 'ours', 'theirs' or 'both' in the folder, not yet staged: still unmerged.
export const t4Edited = (choice) => t4Build().edited[choice];
// The conflict settled with 'ours', 'theirs' or 'both' and staged (git add model.py).
export const t4Resolved = (choice) => t4Build().resolved[choice];
// Where T4 ends and T5 starts: the conflict merged with main's line, try-faster-rate deleted; only
// main, clean. model.py is the kit's with two comments (LEARNING_RATE 0.01, STEPS 2000 unchanged).
export const t4Final = () => t4Build().final;

// ==== T5 GitHub and pull requests ===============================================================
// Three repositories: yours, GitHub's copy (the remote, "origin") and a teammate's clone. git.js keeps
// a remote inside each repository (state.remote); here GitHub's copy is held once, in `github`, and
// handed to a repository before each command that talks to it (withGitHub), so every repository sees
// the same remote. Pull requests live on GitHub, not in git: they are plain records in `prs`.
// Steps: 1 git remote add, push -u, and the teammate's clone; 2 a commit and git push (origin/main
// lags until then); 3 the teammate pushed first: push rejected, fetch, merge origin/main, push;
// 4 a branch, its pull request, a review comment, approval and the merge on GitHub; 5 an agent's pull
// request that loosens the test's THRESHOLD, and a review that requests changes; 6 back on main,
// git pull and git branch -d.

export const T5_URL = 'https://github.com/you/exam-marks.git';
export const T5_OWNER = 'you';
export const T5_BRANCH = 'show-students';
export const T5_AGENT_BRANCH = 'faster-tests';
// The README lines of steps 2 and 3, the teammate's .gitignore line (step 3), the new print line of
// step 4 and the loosened threshold of step 5: the smallest whole number the short run passes under.
export const README_V6 = `${README_V5}
Get a copy with: git clone ${T5_URL}
`;
export const README_V7 = `${README_V6}
Changes go through pull requests on GitHub.
`;
const STUDENTS_LINE = '    print(f"students {len(HOURS)}")\n';
const SLOPE_LINE = '    print(f"slope {b:.2f}")\n';
export const MODEL_STUDENTS = (() => {
  const m = t4Final().files['model.py'];
  if (!m.includes(SLOPE_LINE)) throw new Error('model.py has no slope line: update the T5 story');
  return m.replace(SLOPE_LINE, STUDENTS_LINE + SLOPE_LINE);
})();
export const SHORT_MISS = meanMiss(fit(SETTINGS_SHORT));
export const THRESHOLD_LOOSE = Math.ceil(SHORT_MISS);
export const MODEL_AGENT = setLine(MODEL_STUDENTS, 'STEPS', SETTINGS_GOOD.steps, SETTINGS_SHORT.steps);
export const TEST_AGENT = setLine(KIT['test_model.py'], 'THRESHOLD', THRESHOLD, THRESHOLD_LOOSE);

export const T5 = Object.freeze({
  url: T5_URL,
  branch: T5_BRANCH,
  agentBranch: T5_AGENT_BRANCH,
  readme: 'Say in the README how to get a copy',
  team: 'Keep the virtual environment out of the repository',
  prsLine: 'Say in the README that changes go through pull requests',
  students: 'Print how many students the fit uses',
  agent: 'Make the tests faster',
  pr1: Object.freeze({
    number: 1, branch: T5_BRANCH, author: 'you',
    title: 'Print how many students the fit uses',
    body: `model.py now prints the number of students before the slope and intercept, so the output says how much data the line was fitted to. Only the output changes: the fit and the tests are the same. I ran python3 -m unittest on this branch and the tests pass.`,
    comment: `Read the diff and ran the tests on this branch: they pass, and the output gains one line, students ${STUDENTS}.`,
    approve: 'Looks good to me.',
  }),
  pr2: Object.freeze({
    number: 2, branch: T5_AGENT_BRANCH, author: 'an agent',
    title: 'Make the tests faster',
    body: `Training now takes ${SETTINGS_SHORT.steps} steps instead of ${SETTINGS_GOOD.steps}, so the tests finish sooner. THRESHOLD is now ${THRESHOLD_LOOSE}. All tests pass.`,
    review: `Please keep THRESHOLD = ${THRESHOLD}. With ${SETTINGS_SHORT.steps} steps the mean miss is ${SHORT_MISS.toFixed(2)}, so the model fits worse, and raising the threshold hides that. Faster tests should not change what they check.`,
  }),
});

const freezeDeep = (o) => {
  if (o && typeof o === 'object' && !Object.isFrozen(o)) {
    Object.freeze(o);
    for (const k of Object.keys(o)) freezeDeep(o[k]);
  }
  return o;
};
const okR = (state, command) => Object.freeze({ state, command });
const failR = (state, command, error) => Object.freeze({ state, command, error });

// `git remote add origin <url>`: an empty repository on GitHub, named origin. (git.js has no such
// command; the remote starts empty, as a new GitHub repository does when created with no files.)
export function remoteAdd(s, url = T5_URL) {
  const command = `git remote add origin ${url}`;
  if (s.remote) return failR(s, command, 'remote origin already exists');
  const empty = init({}).state;
  return okR(freezeDeep({ ...s, remote: empty, tracking: {} }), command);
}

// The repository `s` with GitHub's copy as its remote.
export const withGitHub = (s, github) => (s.remote === github ? s : freezeDeep({ ...s, remote: github }));

// A world: {mine, team, agent, github, prs}. Run op on one repository against GitHub's copy; on success
// GitHub's copy becomes whatever the op left as that repository's remote (push changes it).
export function onRepo(world, who, op, ...args) {
  const repo = world.github ? withGitHub(world[who], world.github) : world[who];
  const r = op(repo, ...args);
  if (r.error) return Object.freeze({ world, command: r.command, error: r.error, kind: r.kind });
  const next = freezeDeep({ ...world, [who]: r.state, github: r.state.remote ?? world.github });
  const out = { world: next, command: r.command };
  if (r.kind) out.kind = r.kind;
  return Object.freeze(out);
}

// The teammate's (or the agent's) clone of GitHub's copy.
export function cloneInto(world, who) {
  const command = `git clone ${T5_URL}`;
  if (world[who]) return Object.freeze({ world, command, error: "destination path 'exam-marks' already exists and is not an empty directory" });
  if (!world.github || !world.github.branches.main) return Object.freeze({ world, command, error: 'GitHub\'s copy is empty: push to it first' });
  const r = clone(world.github, T5_URL);
  return Object.freeze({ world: freezeDeep({ ...world, [who]: r.state }), command });
}

// Pull requests (GitHub's, not git's). A record: {number, branch, title, body, author, base (main's
// commit when it was opened), events [{who, kind: 'opened'|'comment'|'approve'|'changes', text}],
// state 'open'|'merged', merge (the merge commit's id)}.
export function prOpen(world, spec) {
  const command = `gh pr create --base main --head ${spec.branch} --title "${spec.title}" --body "${spec.body}"`;
  const gh = world.github;
  if (!gh || !Object.hasOwn(gh.branches, spec.branch)) return Object.freeze({ world, command, error: `the branch ${spec.branch} is not on GitHub: push it first` });
  if (world.prs.some((p) => p.branch === spec.branch && p.state === 'open')) return Object.freeze({ world, command, error: `a pull request for ${spec.branch} is already open` });
  const pr = { number: spec.number, branch: spec.branch, title: spec.title, body: spec.body, author: spec.author,
    base: gh.branches.main, events: [{ who: spec.author, kind: 'opened', text: spec.body }], state: 'open', merge: null };
  return Object.freeze({ world: freezeDeep({ ...world, prs: [...world.prs, pr] }), command });
}

const REVIEW_FLAG = { comment: '--comment', approve: '--approve', changes: '--request-changes' };
export const reviewCommand = (n, kind, text) => `gh pr review ${n} ${REVIEW_FLAG[kind]}${text ? ` --body "${text}"` : ''}`;

export function prReview(world, n, who, kind, text = '') {
  const command = reviewCommand(n, kind, text);
  const pr = world.prs.find((p) => p.number === n);
  if (!pr) return Object.freeze({ world, command, error: `no pull request #${n}` });
  if (pr.state !== 'open') return Object.freeze({ world, command, error: `pull request #${n} is already merged` });
  if (kind !== 'comment' && who === pr.author) return Object.freeze({ world, command, error: 'pull request authors cannot approve their own pull requests or request changes on them' });
  const prs = world.prs.map((p) => (p.number === n ? { ...p, events: [...p.events, { who, kind, text }] } : p));
  return Object.freeze({ world: freezeDeep({ ...world, prs }), command });
}

// Merge a pull request on GitHub with a merge commit (GitHub merges with --no-ff, so it makes a merge
// commit even when main has not moved). The message is in the style of GitHub's default, which names
// the pull request's number and branch.
export const prMergeMessage = (pr) => `Merge pull request #${pr.number} from ${T5_OWNER}/${pr.branch}`;
export function prMerge(world, n) {
  const command = `gh pr merge ${n} --merge`;
  const pr = world.prs.find((p) => p.number === n);
  if (!pr) return Object.freeze({ world, command, error: `no pull request #${n}` });
  if (pr.state !== 'open') return Object.freeze({ world, command, error: `pull request #${n} is already merged` });
  const gh = world.github;
  const main = gh.branches.main, tip = gh.branches[pr.branch];
  const r = merge(gh, pr.branch);
  if (r.error || r.kind === 'conflict') return Object.freeze({ world, command, error: r.error || 'this branch has conflicts with main: resolve them first' });
  if (r.kind === 'up to date') return Object.freeze({ world, command, error: 'nothing to merge' });
  // The tree git's merge gives, recorded as a merge commit with GitHub's message.
  const tree = r.state.commits[r.state.branches.main].tree;
  const message = prMergeMessage(pr);
  const parents = [main, tip];
  const id = shortId(parents, message, tree);
  const github = freezeDeep({ ...gh, commits: { ...gh.commits, [id]: { id, parents, message, tree } },
    branches: { ...gh.branches, main: id }, files: { ...tree }, index: { ...tree } });
  const prs = world.prs.map((p) => (p.number === n ? { ...p, state: 'merged', merge: id } : p));
  return Object.freeze({ world: freezeDeep({ ...world, github, prs }), command });
}

// The files a pull request changes: base (main when it was opened) against the branch's newest commit.
export function prFiles(world, n) {
  const pr = world.prs.find((p) => p.number === n);
  const gh = world.github;
  const tipId = gh.branches[pr.branch];
  const a = gh.commits[pr.base].tree, b = gh.commits[tipId].tree;
  return [...new Set([...Object.keys(a), ...Object.keys(b)])].sort()
    .filter((p) => a[p] !== b[p])
    .map((p) => Object.freeze({ path: p, rows: diff(a[p] ?? '', b[p] ?? '') }));
}

const T5_START = Object.freeze({ mine: null, team: null, agent: null, github: null, prs: Object.freeze([]) });
const mustW = (r) => {
  if (r.error) throw new Error(`story step failed: ${r.command}: ${r.error}`);
  return r.world;
};
const commitIn = (world, who, path, text, message) => {
  let w = mustW(onRepo(world, who, edit, path, text));
  w = mustW(onRepo(w, who, add, path));
  return mustW(onRepo(w, who, commit, message));
};

let t5Cache = null;
function t5Build() {
  if (t5Cache) return t5Cache;
  const s0 = freezeDeep({ ...T5_START, mine: t4Final() });
  // Step 1: remote add, push -u, the teammate's clone.
  const addedMine = must(remoteAdd(s0.mine));
  const added = freezeDeep({ ...s0, mine: addedMine, github: addedMine.remote });
  const pushed1 = mustW(onRepo(added, 'mine', push));
  const cloned = mustW(cloneInto(pushed1, 'team'));
  // Step 2: a README commit, then push.
  const s1 = commitIn(cloned, 'mine', 'README.md', README_V6, T5.readme);
  const pushed2 = mustW(onRepo(s1, 'mine', push));
  // Step 3: the teammate pulls (a fast-forward), commits .gitignore and pushes; you commit README.
  let s2 = mustW(onRepo(pushed2, 'team', pull));
  s2 = commitIn(s2, 'team', '.gitignore', GITIGNORE_VENV, T5.team);
  s2 = mustW(onRepo(s2, 'team', push));
  s2 = commitIn(s2, 'mine', 'README.md', README_V7, T5.prsLine);
  const rejected = onRepo(s2, 'mine', push);
  if (!rejected.error) throw new Error('T5 story: the push should be rejected');
  const fetched = mustW(onRepo(s2, 'mine', fetch));
  const mergedO = mustW(onRepo(fetched, 'mine', merge, 'origin/main'));
  const synced = mustW(onRepo(mergedO, 'mine', push));
  // Step 4: a branch with one commit, pushed; the pull request, a comment, approval, the merge.
  let s3 = mustW(onRepo(synced, 'mine', switchTo, T5_BRANCH, { create: true }));
  s3 = commitIn(s3, 'mine', 'model.py', MODEL_STUDENTS, T5.students);
  const branchPushed = mustW(onRepo(s3, 'mine', push));
  const opened = mustW(prOpen(branchPushed, T5.pr1));
  const commented = mustW(prReview(opened, 1, 'teammate', 'comment', T5.pr1.comment));
  const approved = mustW(prReview(commented, 1, 'teammate', 'approve', T5.pr1.approve));
  const merged1 = mustW(prMerge(approved, 1));
  // Step 5: an agent clones, branches, sets STEPS to the short run and loosens THRESHOLD, pushes and
  // opens pull request #2. You request changes.
  let s4 = mustW(cloneInto(merged1, 'agent'));
  s4 = mustW(onRepo(s4, 'agent', switchTo, T5_AGENT_BRANCH, { create: true }));
  s4 = mustW(onRepo(s4, 'agent', edit, 'model.py', MODEL_AGENT));
  s4 = mustW(onRepo(s4, 'agent', edit, 'test_model.py', TEST_AGENT));
  s4 = mustW(onRepo(s4, 'agent', add, ['model.py', 'test_model.py']));
  s4 = mustW(onRepo(s4, 'agent', commit, T5.agent));
  s4 = mustW(onRepo(s4, 'agent', push));
  s4 = mustW(prOpen(s4, T5.pr2));
  const changes = mustW(prReview(s4, 2, 'you', 'changes', T5.pr2.review));
  // Step 6: back on main, git pull (a fast-forward to the pull request's merge), delete the branch.
  let fin = mustW(onRepo(changes, 'mine', switchTo, 'main'));
  fin = mustW(onRepo(fin, 'mine', pull));
  fin = mustW(onRepo(fin, 'mine', deleteBranch, T5_BRANCH));
  t5Cache = Object.freeze({
    steps: Object.freeze([s0, s1, s2, s3, s4, changes]),
    added,
    afterStep: Object.freeze([cloned, pushed2, synced, merged1, changes, fin]),
    fetched,
    final: fin,
  });
  return t5Cache;
}

// The world each T5 step starts from (i = 0…5): {mine, team, agent, github, prs}. Step 1 starts with
// your copy alone (no remote); later steps start part-way, as the lesson text says.
export const t5StepState = (i) => t5Build().steps[i];
// The world after the story's commands in step i (i = 0…5).
export const t5AfterStep = (i) => t5Build().afterStep[i];
// Step 3 after git fetch, before git merge origin/main.
export const t5Fetched = () => t5Build().fetched;
// Step 1 after git remote add origin (GitHub's copy empty).
export const t5Added = () => t5Build().added;
// Where T5 ends and T6 starts: your main equals GitHub's main (pull request #1 merged); pull request
// #2 (STEPS = 5, THRESHOLD loosened) is still open with changes requested; show-students is deleted in
// your copy but still on GitHub.
export const t5Final = () => t5Build().final;

// ==== T6 Automatic checks with GitHub Actions ===================================================
// The world gains `runs` (the workflow runs GitHub has made, oldest first) and `protected` (whether
// main requires the check to pass before a pull request can merge). GitHub runs a workflow only when
// the commit it is given holds the workflow file. Before T6 starts, the agent's pull request #2 is
// closed without merging (gh pr close 2).
// Steps: 1 ci.yml in the folder: git add, git commit; 2 git push: a run for the push to main, which
// passes; 3 on the branch readme-checks a README line was committed with git add ., and with it a
// leftover experiment in model.py (STEPS = 5): push the branch and open pull request #3: both runs
// fail; 4 protect main: with the required check on, merging is refused; 5 put STEPS back, commit, push:
// the runs pass, and the merge goes through (a run for the push to main follows).

export const CI_PATH = '.github/workflows/ci.yml';
export const CI_YML = KIT[CI_PATH];
export const T6_BRANCH = 'readme-checks';
export const README_V8 = `${README_V7}
GitHub runs the tests on every push and pull request.
`;
// The leftover experiment: the short run, on the story's own model.py (its comment kept).
export const MODEL_SLIP = setLine(MODEL_STUDENTS, 'STEPS', SETTINGS_GOOD.steps, SETTINGS_SHORT.steps);

export const T6 = Object.freeze({
  branch: T6_BRANCH,
  ci: 'Run the tests on every push and pull request',
  readme: 'Say in the README that GitHub runs the tests',
  fix: `Put STEPS back to ${SETTINGS_GOOD.steps}`,
  pr3: Object.freeze({
    number: 3, branch: T6_BRANCH, author: 'you',
    title: 'Say in the README that GitHub runs the tests',
    body: 'Adds one line to the README: GitHub runs the tests on every push and pull request.',
  }),
});

// `gh pr close <n>`: closes a pull request without merging it.
export function prClose(world, n) {
  const command = `gh pr close ${n}`;
  const pr = world.prs.find((p) => p.number === n);
  if (!pr) return Object.freeze({ world, command, error: `no pull request #${n}` });
  if (pr.state !== 'open') return Object.freeze({ world, command, error: `pull request #${n} is not open` });
  const prs = world.prs.map((p) => (p.number === n ? { ...p, state: 'closed' } : p));
  return Object.freeze({ world: freezeDeep({ ...world, prs }), command });
}

// One run of ci.yml on GitHub's copy, or null when the commit has no ci.yml. A push runs on the
// pushed commit. A pull request runs on the merge of its branch into main, as GitHub tests it.
// runWorkflow is given a commit id, not a branch name, so only ci.yml's job "test" runs (the deploy
// workflow arrives in T7). The record keeps the test's own lines (runTests) for the detail.
export function ciRun(github, event, branch, pr = null) {
  let state = github, id = github.branches[branch];
  if (event === 'pull_request') {
    const r = merge(github, branch);
    if (r.error || r.kind === 'conflict') return null;
    state = r.state;
    id = r.state.branches.main;
  }
  const tree = state.commits[id].tree;
  if (tree[CI_PATH] === undefined) return null;
  const result = runWorkflow(state, event, id);
  const tests = runTests(tree['model.py'], tree['test_model.py']);
  return freezeDeep({ event, branch, sha: github.branches[branch], pr, status: result.status, jobs: result.jobs, checks: tests.checks });
}
const addRun = (world, run) => (run ? freezeDeep({ ...world, runs: [...world.runs, run] }) : world);

// The newest pull_request run of pull request n (null if none).
export function prRun(world, n) {
  const runs = world.runs.filter((r) => r.event === 'pull_request' && r.pr === n);
  return runs.length ? runs[runs.length - 1] : null;
}

// git push from your copy: when a branch on GitHub moves, GitHub runs ci.yml for the push, and for an
// open pull request from that branch it runs again (the "synchronize" activity).
export function ciPush(world) {
  const r = onRepo(world, 'mine', push);
  if (r.error) return r;
  const name = world.mine.head.branch;
  if (r.world.github.branches[name] === world.github.branches[name]) return r;
  let w = addRun(r.world, ciRun(r.world.github, 'push', name));
  for (const p of w.prs) if (p.state === 'open' && p.branch === name) w = addRun(w, ciRun(w.github, 'pull_request', name, p.number));
  return Object.freeze({ world: w, command: r.command });
}

// gh pr create: the pull request opens and GitHub runs ci.yml on it (the "opened" activity).
export function ciPrOpen(world, spec) {
  const r = prOpen(world, spec);
  if (r.error) return r;
  return Object.freeze({ world: addRun(r.world, ciRun(r.world.github, 'pull_request', spec.branch, spec.number)), command: r.command });
}

// gh pr merge: refused while main is protected and the pull request's check has not passed
// (canMerge); otherwise the merge commit lands on main, a push to main, so ci.yml runs on it.
export function ciPrMerge(world, n) {
  const command = `gh pr merge ${n} --merge`;
  const gate = canMerge(prRun(world, n), world.protected);
  if (!gate.ok) return Object.freeze({ world, command, error: gate.reason });
  const r = prMerge(world, n);
  if (r.error) return r;
  return Object.freeze({ world: addRun(r.world, ciRun(r.world.github, 'push', 'main')), command });
}

// The settings "Require status checks to pass before merging" for main, with the check from job test, and
// "Do not allow bypassing the above settings" (without it the rule does not apply to admins, such as the owner).
export const setProtected = (world, on) => freezeDeep({ ...world, protected: Boolean(on) });

let t6Cache = null;
function t6Build() {
  if (t6Cache) return t6Cache;
  const t5 = t5Final();
  const closed = mustW(prClose(t5, 2));
  const w0 = freezeDeep({ ...closed, runs: [], protected: false });
  // Step 1: ci.yml in the folder, then git add and git commit.
  const s0 = mustW(onRepo(w0, 'mine', edit, CI_PATH, CI_YML));
  let a0 = mustW(onRepo(s0, 'mine', add, CI_PATH));
  a0 = mustW(onRepo(a0, 'mine', commit, T6.ci));
  // Step 2: git push; ci.yml runs for the push to main.
  const a1 = mustW(ciPush(a0));
  // Step 3 starts on readme-checks with one commit: the README line and the leftover STEPS = 5.
  let s2 = mustW(onRepo(a1, 'mine', switchTo, T6_BRANCH, { create: true }));
  s2 = mustW(onRepo(s2, 'mine', edit, 'README.md', README_V8));
  s2 = mustW(onRepo(s2, 'mine', edit, 'model.py', MODEL_SLIP));
  s2 = mustW(onRepo(s2, 'mine', add, '.'));
  s2 = mustW(onRepo(s2, 'mine', commit, T6.readme));
  const pushed = mustW(ciPush(s2));
  const a2 = mustW(ciPrOpen(pushed, T6.pr3));
  // Step 4: protect main; the merge is refused.
  const a3 = setProtected(a2, true);
  if (!ciPrMerge(a3, 3).error) throw new Error('T6 story: the merge should be refused');
  // Step 5 starts with STEPS put back in the folder: git add, git commit, git push, then the merge.
  const s4 = mustW(onRepo(a3, 'mine', edit, 'model.py', MODEL_STUDENTS));
  let a4 = mustW(onRepo(s4, 'mine', add, 'model.py'));
  a4 = mustW(onRepo(a4, 'mine', commit, T6.fix));
  a4 = mustW(ciPush(a4));
  a4 = mustW(ciPrMerge(a4, 3));
  // After the lesson: back on main, git pull, and the merged branch's label deleted in your copy.
  let fin = mustW(onRepo(a4, 'mine', switchTo, 'main'));
  fin = mustW(onRepo(fin, 'mine', pull));
  fin = mustW(onRepo(fin, 'mine', deleteBranch, T6_BRANCH));
  t6Cache = Object.freeze({
    steps: Object.freeze([s0, a0, s2, a2, s4]),
    afterStep: Object.freeze([a0, a1, a2, a3, a4]),
    pushed,
    final: fin,
  });
  return t6Cache;
}

// The world each T6 step starts from (i = 0…4): {mine, team, agent, github, prs, runs, protected}.
export const t6StepState = (i) => t6Build().steps[i];
// The world after the story's actions in step i (i = 0…4).
export const t6AfterStep = (i) => t6Build().afterStep[i];
// Step 3 after git push -u, before the pull request is opened.
export const t6Pushed = () => t6Build().pushed;
// Where T6 ends and T7 starts: pull request #3 merged on GitHub (its net change: one README line),
// main protected, every run listed; your copy back on main, pulled, readme-checks deleted there.
export const t6Final = () => t6Build().final;

// ==== T7 Deploy and release =====================================================================
// The world gains `pages`: what GitHub Pages serves (null until the first deploy), as
// {sha, score, a, b, html} from deployPage on the deployed commit's model.py. Runs now carry
// `workflow` ('CI' for ci.yml, 'Deploy' for deploy.yml); the T6 runs before them are all ci.yml's.
// Main stays protected with the required check, so every change to main goes through a pull request.
// Before step 1: on the branch add-deploy, build_page.py and deploy.yml are committed and pushed, and
// pull request #4 is open with its check passed; in the repository's settings, the Pages source is set
// to GitHub Actions.
// Steps: 1 merge pull request #4: main moves, ci.yml runs, and deploy.yml runs test, build, deploy,
// which publishes the page; 2 (your copy back on main and pulled) the published page, and
// python3 build_page.py, whose site/ folder .gitignore keeps out; 3 git tag -a v1.0, git push origin
// v1.0 (ci.yml runs for the tag push, deploy.yml does not); 4 pull request #5 (STEPS = 250) passes
// its check; merging it publishes a worse page; git pull, a branch, git revert -m 1 of the merge, push,
// pull request #6, merge: the earlier page is published again; 5 (back on main, pulled, the merged
// branches deleted) git show
// reads model.py at main and at the bad merge: the 250 version is still in the history; 6 the kit.

export const DEPLOY_PATH = '.github/workflows/deploy.yml';
export const DEPLOY_YML = KIT[DEPLOY_PATH];
export const BUILD_PATH = 'build_page.py';
export const SITE_PATH = 'site/index.html';
export const T7_BRANCH = 'add-deploy';
export const T7_WORSE_BRANCH = 'fewer-steps';
export const T7_UNDO_BRANCH = 'undo-fewer-steps';
export const T7_TAG = 'v1.0';
// The branches deleted in your copy before step 5 (git branch -d), all merged by then.
export const T7_DONE_BRANCHES = Object.freeze([T7_BRANCH, T7_WORSE_BRANCH, T7_UNDO_BRANCH]);
export const PAGES_URL = `https://${T5_OWNER}.github.io/exam-marks/`;
// The release that passes the tests but fits worse: STEPS from SETTINGS_WORSE (its comment kept).
export const MODEL_WORSE = setLine(MODEL_STUDENTS, 'STEPS', SETTINGS_GOOD.steps, SETTINGS_WORSE.steps);

export const T7 = Object.freeze({
  deploy: 'Publish the results page with GitHub Pages',
  tagMessage: 'First release',
  worse: `Train for ${SETTINGS_WORSE.steps} steps so runs finish sooner`,
  pr4: Object.freeze({
    number: 4, branch: T7_BRANCH, author: 'you',
    title: 'Publish the results page with GitHub Pages',
    body: 'Adds build_page.py, which writes the score and the fitted line to site/index.html, and deploy.yml, which runs the tests, builds the page and publishes it on every push to main.',
  }),
  pr5: Object.freeze({
    number: 5, branch: T7_WORSE_BRANCH, author: 'you',
    title: `Train for ${SETTINGS_WORSE.steps} steps so runs finish sooner`,
    body: `STEPS goes from ${SETTINGS_GOOD.steps} to ${SETTINGS_WORSE.steps}, so the fit takes less time. The tests pass.`,
  }),
  pr6: Object.freeze({
    number: 6, branch: T7_UNDO_BRANCH, author: 'you',
    title: 'Roll back pull request #5',
    body: `Reverts the merge of pull request #5: STEPS goes back to ${SETTINGS_GOOD.steps}. The tests passed with ${SETTINGS_WORSE.steps}, but the published mean miss got worse.`,
  }),
});

const ciRec = (github, event, branch, pr = null) => {
  const r = ciRun(github, event, branch, pr);
  return r ? freezeDeep({ ...r, workflow: 'CI' }) : null;
};

// One run of deploy.yml, or null: it runs only for a push to main, and only when that commit holds
// deploy.yml. Its jobs (test, then build, then deploy) come from runWorkflow; a job after a failed one
// is skipped. When it succeeds, `page` is what it published.
export function deployRun(github, branch) {
  if (branch !== 'main') return null;
  const id = github.branches.main;
  const tree = github.commits[id].tree;
  if (tree[DEPLOY_PATH] === undefined) return null;
  const result = runWorkflow(github, 'push', 'main');
  const tests = runTests(tree['model.py'], tree['test_model.py']);
  const p = result.status === 'success' ? deployPage(tree['model.py']) : null;
  return freezeDeep({ workflow: 'Deploy', event: 'push', branch: 'main', sha: id, pr: null, status: result.status, jobs: result.jobs,
    checks: tests.checks, page: p && { sha: id, score: p.score, a: p.a, b: p.b, html: p.html } });
}

// Main moved on GitHub (a merge is a push to main): ci.yml runs, then deploy.yml, which publishes.
function mainMoved(world) {
  let w = addRun(world, ciRec(world.github, 'push', 'main'));
  const d = deployRun(w.github, 'main');
  w = addRun(w, d);
  if (d && d.page) w = freezeDeep({ ...w, pages: d.page });
  return w;
}

// git push from your copy, as ciPush, with each run marked as ci.yml's. Main is protected, so the
// lesson never pushes to it directly.
export function cdPush(world) {
  const r = onRepo(world, 'mine', push);
  if (r.error) return r;
  const name = world.mine.head.branch;
  if (r.world.github.branches[name] === world.github.branches[name]) return r;
  let w = addRun(r.world, ciRec(r.world.github, 'push', name));
  for (const p of w.prs) if (p.state === 'open' && p.branch === name) w = addRun(w, ciRec(w.github, 'pull_request', name, p.number));
  return Object.freeze({ world: w, command: r.command });
}

export function cdPrOpen(world, spec) {
  const r = prOpen(world, spec);
  if (r.error) return r;
  return Object.freeze({ world: addRun(r.world, ciRec(r.world.github, 'pull_request', spec.branch, spec.number)), command: r.command });
}

// gh pr merge with main protected: refused until the pull request's check passes; then main moves.
export function cdPrMerge(world, n) {
  const command = `gh pr merge ${n} --merge`;
  const gate = canMerge(prRun(world, n), world.protected);
  if (!gate.ok) return Object.freeze({ world, command, error: gate.reason });
  const r = prMerge(world, n);
  if (r.error) return r;
  return Object.freeze({ world: mainMoved(r.world), command });
}

// git tag -a <name> -m <message>: the page keeps a tag as a name for a commit (here HEAD); git also
// stores an annotated tag's message, tagger and date.
export const tagCommand = (name, message) => `git tag -a ${name} -m "${message}"`;
export function tagAnnotated(world, name, message) {
  const r = onRepo(world, 'mine', tag, name);
  const command = tagCommand(name, message);
  return r.error ? Object.freeze({ world, command, error: r.error }) : Object.freeze({ world: r.world, command });
}

// git push origin <tag>: sends one tag (git push sends no tags by default). ci.yml's `on: push` has no
// filter, so it runs for the tag push; deploy.yml's push filter names only main, so it does not.
export function tagPush(world, name) {
  const command = `git push origin ${name}`;
  const mine = world.mine, gh = world.github;
  if (!Object.hasOwn(mine.tags, name)) return Object.freeze({ world, command, error: `src refspec ${name} does not match any` });
  const id = mine.tags[name];
  if (gh.tags[name] === id) return Object.freeze({ world, command, same: true });
  if (Object.hasOwn(gh.tags, name)) return Object.freeze({ world, command, error: `rejected: tag ${name} already exists on GitHub` });
  const github = freezeDeep({ ...gh, tags: { ...gh.tags, [name]: id } });
  const result = runWorkflow(github, 'push', name);
  const tree = github.commits[id].tree;
  const run = freezeDeep({ workflow: 'CI', event: 'push', branch: null, tag: name, sha: id, pr: null, status: result.status,
    jobs: result.jobs, checks: runTests(tree['model.py'], tree['test_model.py']).checks });
  const w = freezeDeep({ ...world, github, mine: withGitHub(mine, github) });
  return Object.freeze({ world: addRun(w, run), command });
}

// git show <rev>:<path>: the file as it was in that commit. Changes nothing.
export function showAt(s, ref, path) {
  const command = `git show ${ref}:${path}`;
  const id = resolveRef(s, ref);
  if (!id) return Object.freeze({ command, error: `invalid object name '${ref}'` });
  const text = s.commits[id].tree[path];
  if (text === undefined) return Object.freeze({ command, error: `path '${path}' does not exist in '${ref}'` });
  return Object.freeze({ command, id, text });
}

// python3 build_page.py in your folder: writes site/index.html (deployPage's HTML, which equals what
// build_page.py writes). .gitignore lists site/, so git status stays clean.
export function buildLocal(world) {
  const command = 'python3 build_page.py';
  const s = world.mine;
  if (s.files[BUILD_PATH] === undefined) return Object.freeze({ world, command, error: `can't open file '${BUILD_PATH}': No such file or directory` });
  const r = onRepo(world, 'mine', edit, SITE_PATH, deployPage(s.files['model.py']).html);
  return Object.freeze({ world: r.world, command });
}

let t7Cache = null;
function t7Build() {
  if (t7Cache) return t7Cache;
  const w0 = freezeDeep({ ...t6Final(), pages: null });
  // Before step 1: the branch, its commit, the push and pull request #4.
  let s0 = mustW(onRepo(w0, 'mine', switchTo, T7_BRANCH, { create: true }));
  s0 = mustW(onRepo(s0, 'mine', edit, BUILD_PATH, KIT[BUILD_PATH]));
  s0 = mustW(onRepo(s0, 'mine', edit, DEPLOY_PATH, DEPLOY_YML));
  s0 = mustW(onRepo(s0, 'mine', add, [BUILD_PATH, DEPLOY_PATH]));
  s0 = mustW(onRepo(s0, 'mine', commit, T7.deploy));
  s0 = mustW(cdPush(s0));
  s0 = mustW(cdPrOpen(s0, T7.pr4));
  // Step 1: the merge; ci.yml and deploy.yml run on main; the page is published.
  const a0 = mustW(cdPrMerge(s0, 4));
  // Step 2 starts back on main, pulled; python3 build_page.py writes site/index.html.
  let s1 = mustW(onRepo(a0, 'mine', switchTo, 'main'));
  s1 = mustW(onRepo(s1, 'mine', pull));
  const a1 = mustW(buildLocal(s1));
  // Step 3: tag the release and push the tag.
  const tagged = mustW(tagAnnotated(a1, T7_TAG, T7.tagMessage));
  const a2 = mustW(tagPush(tagged, T7_TAG));
  // Step 4 starts with pull request #5 open (its check passed) and your copy back on main.
  let s3 = mustW(onRepo(a2, 'mine', switchTo, T7_WORSE_BRANCH, { create: true }));
  s3 = mustW(onRepo(s3, 'mine', edit, 'model.py', MODEL_WORSE));
  s3 = mustW(onRepo(s3, 'mine', add, 'model.py'));
  s3 = mustW(onRepo(s3, 'mine', commit, T7.worse));
  s3 = mustW(cdPush(s3));
  s3 = mustW(cdPrOpen(s3, T7.pr5));
  s3 = mustW(onRepo(s3, 'mine', switchTo, 'main'));
  // Step 4: merge #5 (a worse page goes out), then roll back through pull request #6.
  const bad = mustW(cdPrMerge(s3, 5));
  const badId = bad.github.branches.main;
  let a3 = mustW(onRepo(bad, 'mine', pull));
  a3 = mustW(onRepo(a3, 'mine', switchTo, T7_UNDO_BRANCH, { create: true }));
  a3 = mustW(onRepo(a3, 'mine', revert, badId, { mainline: 1 }));
  a3 = mustW(cdPush(a3));
  a3 = mustW(cdPrOpen(a3, T7.pr6));
  a3 = mustW(cdPrMerge(a3, 6));
  // Step 5 (and 6) start back on main, pulled, with the three merged branches deleted in your copy.
  let s4 = mustW(onRepo(a3, 'mine', switchTo, 'main'));
  s4 = mustW(onRepo(s4, 'mine', pull));
  for (const b of T7_DONE_BRANCHES) s4 = mustW(onRepo(s4, 'mine', deleteBranch, b));
  t7Cache = Object.freeze({
    steps: Object.freeze([s0, s1, a1, s3, s4, s4]),
    afterStep: Object.freeze([a0, a1, a2, a3, s4, s4]),
    bad,
    badId,
    runsBefore: w0.runs.length,
    final: s4,
  });
  return t7Cache;
}

// The world each T7 step starts from (i = 0…5): {mine, team, agent, github, prs, runs, protected, pages}.
export const t7StepState = (i) => t7Build().steps[i];
// The world after the story's actions in step i (i = 0…5).
export const t7AfterStep = (i) => t7Build().afterStep[i];
// Step 4 right after pull request #5 is merged (the worse page published), and that merge's id.
export const t7Bad = () => t7Build().bad;
export const t7BadId = () => t7Build().badId;
// How many runs the world holds from earlier lessons (the page lists only T7's).
export const t7RunsBefore = () => t7Build().runsBefore;
// Where the Toolkit ends: main protected and published from the rollback's merge, tag v1.0 on GitHub.
export const t7Final = () => t7Build().final;
