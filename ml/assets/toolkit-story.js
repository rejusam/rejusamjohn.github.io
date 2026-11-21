// The scripted history of the Toolkit: Git lessons: one exam-mark repository that grows lesson by
// lesson. Pure: no DOM. This module is the one source of every lesson's starting states, so a step
// looks the same however the reader arrives (direct link, Back, or after clicking around).
//
// Each lesson has its own section below. A section starts from the previous section's final state
// (T2 starts from t1Final(), and so on) and exports tN…StepState(i) and tNFinal().
// The project's files come from git-kit.js and the data from toy-ci.js; no number is typed here.

import { init, add, commit, edit, log, restore, revert, checkout, switchTo, merge, deleteBranch } from './git.js';
import { kitFiles } from './git-kit.js';
import { ROUNDED_DATA, SETTINGS_GOOD, SETTINGS_FAST, SETTINGS_SHORT, THRESHOLD } from './toy-ci.js';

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

const setLine = (text, name, from, to) => {
  const a = `${name} = ${from}\n`, b = `${name} = ${to}\n`;
  if (!text.includes(a)) throw new Error(`model.py has no line ${a.trim()}: update the T2 story`);
  return text.replace(a, b);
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
