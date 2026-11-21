// The scripted history of the Toolkit: Git lessons: one exam-mark repository that grows lesson by
// lesson. Pure: no DOM. This module is the one source of every lesson's starting states, so a step
// looks the same however the reader arrives (direct link, Back, or after clicking around).
//
// Each lesson has its own section below. A section starts from the previous section's final state
// (T2 starts from t1Final(), and so on) and exports tN…StepState(i) and tNFinal().
// The project's files come from git-kit.js and the data from toy-ci.js; no number is typed here.

import { init, add, commit, edit, log } from './git.js';
import { kitFiles } from './git-kit.js';
import { ROUNDED_DATA } from './toy-ci.js';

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
