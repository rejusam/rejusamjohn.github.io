// The take-home kit for the Toolkit: Git lessons: the exam-mark project as plain text files, and
// the walkthrough to put it on GitHub. Pure: strings only. The Python uses the standard library and
// its own local `model` module; nothing needs installing.

import { ROUNDED_DATA, SETTINGS_GOOD, THRESHOLD } from './toy-ci.js';

const list = (xs) => `[${xs.map((v) => v.toFixed(1)).join(', ')}]`;

function modelPy({ learningRate, steps }) {
  return `# Predicts an exam mark from hours studied: mark = a + b x hours.
# The numbers are 20 made-up students (hours studied, exam mark).
# Run it with: python3 model.py

HOURS = ${list(ROUNDED_DATA.xs)}
MARKS = ${list(ROUNDED_DATA.ys)}

LEARNING_RATE = ${learningRate}
STEPS = ${steps}


def fit(learning_rate=LEARNING_RATE, steps=STEPS):
    """Gradient descent on the mean squared miss, starting from a = 0, b = 0."""
    a = 0.0
    b = 0.0
    n = len(HOURS)
    for _ in range(steps):
        grad_a = 0.0
        grad_b = 0.0
        for x, y in zip(HOURS, MARKS):
            miss = a + b * x - y
            grad_a += miss
            grad_b += miss * x
        a -= learning_rate * 2 * grad_a / n
        b -= learning_rate * 2 * grad_b / n
    return a, b


def mean_miss(a, b):
    """Average distance, in marks, between the line and the 20 students."""
    total = 0.0
    for x, y in zip(HOURS, MARKS):
        total += abs(y - (a + b * x))
    return total / len(HOURS)


if __name__ == "__main__":
    a, b = fit()
    print(f"slope {b:.2f}")
    print(f"intercept {a:.2f}")
    print(f"mean miss {mean_miss(a, b):.2f}")
`;
}

const TEST_PY = `# These tests check the code and the fit on the 20 students in model.py.
# They do not show how the model would do on new students.
# Run them with: python3 -m unittest

import unittest

from model import fit, mean_miss

THRESHOLD = ${THRESHOLD}


class TestModel(unittest.TestCase):
    def test_mean_miss_is_below_threshold(self):
        a, b = fit()
        self.assertLess(mean_miss(a, b), THRESHOLD)

    def test_slope_is_positive(self):
        a, b = fit()
        self.assertGreater(b, 0)


if __name__ == "__main__":
    unittest.main()
`;

const BUILD_PY = `# Writes site/index.html: the score and the fitted line as plain HTML, no scripts.
# Run it with: python3 build_page.py

import html
from pathlib import Path

from model import fit, mean_miss

a, b = fit()
lines = [
    "<!doctype html>",
    '<html lang="en">',
    '<head><meta charset="utf-8"><title>Exam marks model</title></head>',
    "<body>",
    "<h1>Exam marks model</h1>",
    "<p>" + html.escape(f"Mean miss: {mean_miss(a, b):.2f} marks") + "</p>",
    "<p>" + html.escape(f"Fitted line: mark = {a:.2f} + {b:.2f} × hours") + "</p>",
    "</body>",
    "</html>",
]
out = Path("site")
out.mkdir(exist_ok=True)
(out / "index.html").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
`;

const README = `# Exam marks model

A small project for practising Git and GitHub. It fits a straight line to 20 made-up students (hours studied and exam mark) by gradient descent, tests the fit, and builds a one-page report.

- \`model.py\`: the data, the settings (\`LEARNING_RATE\`, \`STEPS\`) and the fit. Run \`python3 model.py\`.
- \`test_model.py\`: the tests. Run \`python3 -m unittest\`.
- \`build_page.py\`: writes \`site/index.html\`. Run \`python3 build_page.py\`.
- \`.github/workflows/ci.yml\`: runs the tests on every push and pull request.
- \`.github/workflows/deploy.yml\`: on a push to \`main\`, runs the tests, builds the page and publishes it with GitHub Pages.

You need Git and Python 3. Nothing else is installed.

The tests check the code and the fit on these 20 students. They do not show how the model would do on new students.

Never commit a password or token. If a workflow needs one, store it as a repository secret in the repository's settings and read it in the workflow from the secrets context.
`;

const GITIGNORE = `marks-export.csv
__pycache__/
site/
`;

const CI_YML = `name: CI

on: [push, pull_request]

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - name: Check out the code
        uses: actions/checkout@v7
      - name: Set up Python
        uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - name: Run the tests
        run: python -m unittest
`;

const DEPLOY_YML = `name: Deploy

on:
  push:
    branches:
      - main

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - name: Check out the code
        uses: actions/checkout@v7
      - name: Set up Python
        uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - name: Run the tests
        run: python -m unittest

  build:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - name: Check out the code
        uses: actions/checkout@v7
      - name: Set up Python
        uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - name: Build the page
        run: python build_page.py
      - name: Set up Pages
        uses: actions/configure-pages@v6
      - name: Upload the page
        uses: actions/upload-pages-artifact@v5
        with:
          path: site

  deploy:
    needs: build
    runs-on: ubuntu-latest
    permissions:
      contents: read
      pages: write
      id-token: write
    environment:
      name: github-pages
      url: \${{ steps.deployment.outputs.page_url }}
    steps:
      - name: Publish the page
        id: deployment
        uses: actions/deploy-pages@v5
`;

export function kitFiles(settings = SETTINGS_GOOD) {
  return {
    'model.py': modelPy(settings),
    'test_model.py': TEST_PY,
    'build_page.py': BUILD_PY,
    'README.md': README,
    '.gitignore': GITIGNORE,
    '.github/workflows/ci.yml': CI_YML,
    '.github/workflows/deploy.yml': DEPLOY_YML,
  };
}

// Commands are examples to type; the notes say what to look for. Setting names are the ones in
// GitHub's documentation; where each setting sits on the page can change.
export const WALKTHROUGH = [
  { title: 'Install Git and tell it who you are',
    commands: ['git --version', 'git config --global user.name "Your Name"', 'git config --global user.email "you@example.com"'],
    note: 'If git --version prints nothing useful, install Git first (git-scm.com/downloads). You also need Python 3.' },
  { title: 'Make the folder and the files',
    commands: ['mkdir exam-marks', 'cd exam-marks'],
    note: 'Create the files from this kit in that folder: model.py, test_model.py, build_page.py, README.md and .gitignore. Run python3 model.py and python3 -m unittest to check they work.' },
  { title: 'Make the first commit',
    commands: ['git init', 'git add .', 'git commit -m "First version of the exam-mark model"', 'git branch -M main'],
    note: 'git branch -M main renames your branch to main, whatever name git started with. Your commit ids will differ from the ones in the lessons: real ids are longer, and they also depend on your name and the time.' },
  { title: 'Install the GitHub CLI and sign in',
    commands: ['gh --version', 'gh auth login'],
    note: 'If gh --version prints nothing useful, install the GitHub CLI first (cli.github.com). gh auth login signs you in to GitHub; answer its questions.' },
  { title: 'Create the repository on GitHub and push',
    commands: ['gh repo create exam-marks --public --source=. --remote=origin --push'],
    note: 'Or create an empty public repository on the GitHub website, then run: git remote add origin <the address GitHub shows>, then git push -u origin main. Make it public: on a free personal account, GitHub Pages and protected branches work in public repositories, and need a paid plan in private ones.' },
  { title: 'Add the automatic check',
    commands: ['mkdir -p .github/workflows', 'git add .github', 'git commit -m "Run the tests on every push"', 'git push'],
    note: 'After the first command, put ci.yml in .github/workflows. Open the Actions tab of the repository to see the run.' },
  { title: 'Protect main with a required check',
    commands: [],
    note: 'In the repository settings, add a branch protection rule (or a ruleset) for main and turn on "Require status checks to pass before merging", choosing the test check. Also turn on "Do not allow bypassing the above settings": by default the rule does not apply to people with admin permissions, which includes you as the owner (for a ruleset, leave the bypass list empty instead). From now on changes reach main through pull requests. Some protection options depend on your plan and on whether the repository is public or private; GitHub\'s documentation says which.' },
  { title: 'Open a pull request that fails',
    commands: ['git switch -c five-steps', 'git add model.py', 'git commit -m "Train for 5 steps so the tests run faster"', 'git push -u origin five-steps', 'gh pr create --fill', 'gh pr checks --watch'],
    note: 'Before committing, change the STEPS line in model.py to STEPS = 5. gh pr checks --watch waits until the check finishes (if it says there are no checks yet, wait a few seconds and run it again): it fails, and with main protected the pull request cannot merge.' },
  { title: 'Fix it and merge',
    commands: ['git add model.py', 'git commit -m "Put the steps back"', 'git push', 'gh pr checks --watch', 'gh pr merge --merge'],
    note: 'Restore the original STEPS line before the first command. Merge only once gh pr checks shows the check passed.' },
  { title: 'Set GitHub Pages to publish from GitHub Actions',
    commands: [],
    note: 'In the repository settings, open Pages and, under "Build and deployment", set "Source" to "GitHub Actions". Do this before the deploy workflow reaches main, so its first run can publish.' },
  { title: 'Add the deploy workflow through a pull request',
    commands: ['git switch main', 'git pull', 'git switch -c add-deploy', 'git add .github/workflows/deploy.yml', 'git commit -m "Publish the page with GitHub Pages"', 'git push -u origin add-deploy', 'gh pr create --fill', 'gh pr checks --watch', 'gh pr merge --merge', 'git switch main', 'git pull'],
    note: 'Put deploy.yml in .github/workflows after the third command. Main is protected, so a direct push is refused. Merge once the check is green. The merge is a push to main, so the deploy workflow runs the tests, builds the page and publishes it; the Actions tab shows the address.' },
  { title: 'Tag a release',
    commands: ['git tag -a v1.0 -m "First release"', 'git push origin v1.0'],
    note: 'A tag is a fixed name for one commit; -a makes an annotated tag, which also keeps a message, your name and the date, as git\'s manual suggests for releases. git push sends no tags unless you ask, here by name.' },
  { title: 'Ship a release that passes the tests but is worse',
    commands: ['git switch -c fewer-steps', 'git add model.py', 'git commit -m "Train for 250 steps so runs finish sooner"', 'git push -u origin fewer-steps', 'gh pr create --fill', 'gh pr checks --watch', 'gh pr merge --merge', 'git switch main', 'git pull', 'git log --oneline'],
    note: 'Before committing, change the STEPS line in model.py to STEPS = 250. The tests still pass, so the merge is allowed, and the published page now shows a larger mean miss. Note the id of the merge commit at the top of the log.' },
  { title: 'Roll back by reverting the merge',
    commands: ['git switch -c undo-fewer-steps', 'git revert --no-edit -m 1 <id of the merge commit>', 'git push -u origin undo-fewer-steps', 'gh pr create --fill', 'gh pr checks --watch', 'gh pr merge --merge', 'git switch main', 'git pull'],
    note: 'Revert adds a new commit that undoes the merge; -m 1 means: undo what the merge brought in, keeping main\'s side (parent 1). --no-edit keeps git\'s message instead of opening an editor. Merging it to main deploys the earlier page again.' },
];
