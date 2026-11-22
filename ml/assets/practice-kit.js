// The take-home kit for Level 8 (the last lesson, "A project, start to finish"): the invented
// students as CSV, a standard-library Python project that works through the level's decisions,
// its unittest checks, a README, and the walkthrough to run it. Pure: strings and numbers only.
//
// The page and the kit must print the same numbers. So the CSV files hold every input rounded
// to two decimals, and projectRun works from the rows read back from that very text, with the
// shared functions in practice.js. project.py ports mulberry32 with 32-bit whole-number
// arithmetic and draws its random numbers in the same order as the page (split, bootstrap,
// shuffles); its fit follows the same gradient descent update as logisticGD.

import {
  FEATURES, students, splitRows, fitLogistic, fitLogisticSteps, predict, auc, bootstrapCI,
  bootstrapCISteps, reliabilityBins, permutationImportance, psi, PSI_ALARM,
} from './practice.js';

export const PROJECT_SEED = 12;
// One seed per random step, all from PROJECT_SEED (stated in the README).
export const PROJECT_SEEDS = {
  data: PROJECT_SEED,       // students.csv
  later: PROJECT_SEED + 1,  // later.csv
  split: PROJECT_SEED + 2,  // which rows are held back for testing
  boot: PROJECT_SEED + 3,   // bootstrap resamples
  perm: PROJECT_SEED + 4,   // permutation shuffles
};
// The later batch: every input's centre moves up by this many of its spreads (who fails is
// drawn first, so it does not change). Large enough that the drift check raises its alarm.
export const LATER_SHIFT = 0.5;
export const CAL_BINS = 10;
export const PSI_BINS = 10;
export const THRESHOLD = 0.5; // predict "fail" when the chance of failing is at least this

export const PROJECT_SETTINGS = {nTrain: 600, nTest: 400, nLater: 400, eta: 0.5, steps: 500, B: 1000, repeats: 10};

// ---- The data ----

const csvText = (rows, withFail) => {
  const head = withFail ? [...FEATURES, 'fail'] : FEATURES;
  const lines = rows.map(r => [...FEATURES.map(f => r[f].toFixed(2)), ...(withFail ? [String(r.fail)] : [])].join(','));
  return [head.join(','), ...lines].join('\n') + '\n';
};

function csvFiles(settings) {
  const {nTrain, nTest, nLater} = settings;
  return {
    students: csvText(students({n: nTrain + nTest, seed: PROJECT_SEEDS.data}), true),
    later: csvText(students({n: nLater, seed: PROJECT_SEEDS.later, shift: LATER_SHIFT}), false),
  };
}

// Rows back from CSV text: numbers as read, fail as 0 or 1 when the file has it.
export function parseCsv(text) {
  const [head, ...lines] = text.trimEnd().split('\n');
  const cols = head.split(',');
  return lines.map(line => {
    const vals = line.split(',');
    const row = {};
    cols.forEach((c, k) => { row[c] = Number(vals[k]); });
    return row;
  });
}

// The rows exactly as the kit's files hold them.
export function projectData(settings = PROJECT_SETTINGS) {
  const f = csvFiles(settings);
  return {rows: parseCsv(f.students), later: parseCsv(f.later)};
}

// ---- The run ----

const share = (xs, keep) => xs.filter(keep).length / xs.length;

// Everything the project prints, for a model already fitted on train. `given` is the bootstrap
// result when it has already been worked out (projectRunSteps); it is the same as computing it.
export function projectReport({train, test, later, model}, settings = PROJECT_SETTINGS, given = null) {
  const y = test.map(r => r.fail);
  const p = predict(model, test);
  const fails = train.filter(r => r.fail === 1).length;
  const baseline = 2 * fails > train.length ? 'fail' : 'pass';
  const baseY = baseline === 'fail' ? 1 : 0;
  const ci = given || bootstrapCI(y, p, {B: settings.B, seed: PROJECT_SEEDS.boot});
  const ps = {};
  for (const f of FEATURES) ps[f] = psi(train.map(r => r[f]), later.map(r => r[f]), PSI_BINS);
  return {
    rows: {train: train.length, test: test.length, later: later.length},
    baseline,
    baselineAcc: share(y, v => v === baseY),
    acc: share(p.map((v, i) => (v >= THRESHOLD ? 1 : 0) === y[i]), right => right),
    auc: auc(y, p),
    ci: [ci.lo, ci.hi],
    skipped: ci.skipped,
    calibration: reliabilityBins(y, p, CAL_BINS),
    importance: permutationImportance(model, test, {repeats: settings.repeats, seed: PROJECT_SEEDS.perm})
      .map(({feature, mean}) => ({feature, mean})),
    psi: ps,
    alarm: FEATURES.some(f => ps[f] >= PSI_ALARM),
  };
}

export function projectRun(settings = PROJECT_SETTINGS) {
  const {rows, later} = projectData(settings);
  const {train, test} = splitRows(rows, settings.nTest / rows.length, PROJECT_SEEDS.split);
  const model = fitLogistic(train, {eta: settings.eta, steps: settings.steps});
  return projectReport({train, test, later, model}, settings);
}

// projectRun in pieces, for the lesson page: the same rows, fit and resamples, yielding after
// the data, after every chunk of gradient steps and after every chunk of resamples. Returns the
// run (equal to projectRun's) with the rows and the fitted model it scored.
export function* projectRunSteps(settings = PROJECT_SETTINGS) {
  const {rows, later} = projectData(settings);
  const {train, test} = splitRows(rows, settings.nTest / rows.length, PROJECT_SEEDS.split);
  yield;
  const model = yield* fitLogisticSteps(train, {eta: settings.eta, steps: settings.steps});
  const ci = yield* bootstrapCISteps(test.map(r => r.fail), predict(model, test), {B: settings.B, seed: PROJECT_SEEDS.boot});
  yield;
  return {run: projectReport({train, test, later, model}, settings, ci), train, test, later, model};
}

// ---- The printed text ----

const n3 = x => x.toFixed(3);
const NEED_BOTH = 'The test rows need students who failed and students who passed: make N_TEST larger.';

// The exact text python3 project.py prints for a run.
export function formatOutput(run, settings = PROJECT_SETTINGS) {
  const out = [];
  out.push(`Rows: ${run.rows.train} to train, ${run.rows.test} to test, ${run.rows.later} later`);
  out.push(`Baseline (always "${run.baseline}"): accuracy ${n3(run.baselineAcc)}`);
  if (run.auc === null) {
    out.push(NEED_BOTH);
    return out.join('\n') + '\n';
  }
  out.push(`Model: accuracy ${n3(run.acc)}, AUC ${n3(run.auc)}`);
  if (run.ci[0] === null) {
    out.push(`AUC 95% interval: too few test rows for an interval (all ${settings.B} resamples held one class only)`);
  } else {
    const note = run.skipped ? `, ${run.skipped} skipped` : '';
    out.push(`AUC 95% interval (${settings.B} bootstrap resamples${note}): ${n3(run.ci[0])} to ${n3(run.ci[1])}`);
  }
  out.push('Calibration on the test rows (bins of the predicted chance of failing):');
  out.push(`  ${'bin'.padEnd(10)}${'rows'.padStart(6)}${'predicted'.padStart(11)}${'observed'.padStart(10)}`);
  for (const b of run.calibration) {
    if (b.n === 0) continue;
    const bin = `${b.lo.toFixed(1)}-${b.hi.toFixed(1)}`;
    out.push(`  ${bin.padEnd(10)}${String(b.n).padStart(6)}${n3(b.meanP).padStart(11)}${n3(b.observed).padStart(10)}`);
  }
  out.push(`Permutation importance (mean drop in AUC over ${settings.repeats} shuffles):`);
  for (const o of run.importance) out.push(`  ${o.feature.padEnd(11)} ${n3(o.mean)}`);
  out.push('Drift on later.csv (PSI against the training rows):');
  for (const f of FEATURES) out.push(`  ${f.padEnd(11)} ${n3(run.psi[f])}`);
  const flagged = FEATURES.filter(f => run.psi[f] >= PSI_ALARM);
  out.push(flagged.length ? `Alarm: PSI of ${PSI_ALARM} or more on ${flagged.join(', ')}`
    : `No alarm: every PSI is below ${PSI_ALARM}`);
  return out.join('\n') + '\n';
}

export const EXPECTED_OUTPUT = (settings = PROJECT_SETTINGS) => formatOutput(projectRun(settings), settings);

// ---- The files ----

function projectPy(settings) {
  return `"""A project, start to finish: which students are likely to fail?

The students are invented. This file reads students.csv and later.csv from its own
folder, then: holds back test rows, sets a baseline, fits a logistic regression by
gradient descent, scores it (accuracy, AUC and a bootstrap interval), checks
calibration, measures permutation importance, and checks the later rows for drift.
The positive class is "fails". Standard library only; nothing needs installing.

Run it with: python3 project.py
"""

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEATURES = ["hours", "attendance", "quiz"]

# Settings. Change one, run again and compare.
N_TEST = ${settings.nTest}  # rows held back for testing; the rest train the model
ETA = ${settings.eta}  # gradient descent step size
STEPS = ${settings.steps}  # gradient descent steps
B = ${settings.B}  # bootstrap resamples
REPEATS = ${settings.repeats}  # shuffles per input for permutation importance
THRESHOLD = ${THRESHOLD}  # predict "fail" when the chance of failing is at least this
CAL_BINS = ${CAL_BINS}  # calibration bins
PSI_BINS = ${PSI_BINS}  # bins for the drift check
PSI_ALARM = ${PSI_ALARM}  # a common rule of thumb, not a law

# Seeds, so every run draws the same random numbers as the lesson page.
SPLIT_SEED = ${PROJECT_SEEDS.split}
BOOT_SEED = ${PROJECT_SEEDS.boot}
PERM_SEED = ${PROJECT_SEEDS.perm}

MASK = 0xFFFFFFFF


def mulberry32(seed):
    """A small seeded random number generator. Each call returns a number in [0, 1).

    It works on 32-bit whole numbers (the & MASK keeps the last 32 bits), so it
    gives exactly the numbers the lesson page draws.
    """
    state = seed & MASK

    def imul(a, b):
        return (a * b) & MASK

    def next_number():
        nonlocal state
        state = (state + 0x6D2B79F5) & MASK
        t = state
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & MASK
        return ((t ^ (t >> 14)) & MASK) / 4294967296

    return next_number


def shuffle(xs, rng):
    """Shuffles a list in place: each position swaps with a random earlier one."""
    for i in range(len(xs) - 1, 0, -1):
        j = math.floor(rng() * (i + 1))
        xs[i], xs[j] = xs[j], xs[i]


def mean(xs):
    """Adds the numbers one by one, in order, as the lesson page does."""
    total = 0.0
    for x in xs:
        total += x
    return total / len(xs)


def fixed(x, digits=3):
    """x with a fixed number of decimals, halves rounded away from zero.

    Python's own formatting rounds an exact half to even; the lesson page rounds it
    up, so this keeps the two printouts identical.
    """
    num, den = x.as_integer_ratio()
    scale = 10 ** digits
    n = (2 * abs(num) * scale + den) // (2 * den)
    whole, part = divmod(n, scale)
    sign = "-" if num < 0 else ""
    return sign + str(whole) + "." + str(part).zfill(digits)


def load(name):
    """Reads one of the CSV files next to this script into a list of dicts."""
    rows = []
    with open(HERE / name, newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            row = {k: float(record[k]) for k in FEATURES}
            if "fail" in record:
                row["fail"] = int(record["fail"])
            rows.append(row)
    return rows


def split(rows, n_test, seed):
    """Shuffles the row numbers with a fixed seed; the first n_test rows are the test rows."""
    order = list(range(len(rows)))
    shuffle(order, mulberry32(seed))
    test = [rows[k] for k in order[:n_test]]
    train = [rows[k] for k in order[n_test:]]
    return train, test


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def fit(train, eta=ETA, steps=STEPS):
    """Logistic regression by batch gradient descent on the mean log-loss.

    Each input is first standardised with the training rows' mean and spread.
    The weights start at zero.
    """
    centre = [mean([r[f] for r in train]) for f in FEATURES]
    spread = []
    for j, f in enumerate(FEATURES):
        s = math.sqrt(mean([(r[f] - centre[j]) ** 2 for r in train]))
        spread.append(s if s != 0 else 1.0)
    X = [[(r[f] - centre[j]) / spread[j] for j, f in enumerate(FEATURES)] for r in train]
    y = [r["fail"] for r in train]
    n = len(X)
    w0 = 0.0
    w = [0.0] * len(FEATURES)
    for _ in range(steps):
        g0 = 0.0
        g = [0.0] * len(FEATURES)
        for xs, target in zip(X, y):
            z = 0.0
            for v, wj in zip(xs, w):
                z += v * wj
            e = sigmoid(w0 + z) - target
            g0 += e
            for j in range(len(g)):
                g[j] += e * xs[j]
        w0 -= eta * g0 / n
        w = [wj - eta * gj / n for wj, gj in zip(w, g)]
    return w0, w, centre, spread


def predict(model, rows):
    """The chance of failing for each row."""
    w0, w, centre, spread = model
    out = []
    for r in rows:
        z = w0
        for j, f in enumerate(FEATURES):
            z += w[j] * (r[f] - centre[j]) / spread[j]
        out.append(sigmoid(z))
    return out


def auc(y, p):
    """The share of (fail, pass) pairs where the student who failed has the higher
    chance of failing. Ties count a half. Sorting makes it quick."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    pos = neg = 0
    wins = 0.0
    k = 0
    while k < len(order):
        t = p[order[k]]
        gp = gn = 0
        while k < len(order) and p[order[k]] == t:
            if y[order[k]] == 1:
                gp += 1
            else:
                gn += 1
            k += 1
        wins += gp * neg + 0.5 * gp * gn
        pos += gp
        neg += gn
    if pos == 0 or neg == 0:
        return None
    return wins / (pos * neg)


def quantile(ordered, q):
    """Straight-line interpolation between the sorted values."""
    h = (len(ordered) - 1) * q
    lo = math.floor(h)
    hi = math.ceil(h)
    return ordered[lo] + (h - lo) * (ordered[hi] - ordered[lo])


def bootstrap(y, p, resamples, seed):
    """A 95% interval for the AUC: score the model on resamples of the test rows."""
    rng = mulberry32(seed)
    n = len(y)
    scores = []
    skipped = 0
    for _ in range(resamples):
        yb = []
        pb = []
        for _ in range(n):
            j = math.floor(rng() * n)
            yb.append(y[j])
            pb.append(p[j])
        if sum(yb) in (0, n):
            skipped += 1  # one class only: no AUC
            continue
        scores.append(auc(yb, pb))
    if not scores:
        return None, None, skipped  # every resample held one class only
    scores.sort()
    return quantile(scores, 0.025), quantile(scores, 0.975), skipped


def calibration(y, p, bins=CAL_BINS):
    """For each bin of predicted chance: rows, mean predicted chance, share that failed."""
    table = [[0, 0.0, 0] for _ in range(bins)]
    for target, chance in zip(y, p):
        b = min(bins - 1, max(0, math.floor(chance * bins)))
        table[b][0] += 1
        table[b][1] += chance
        table[b][2] += target
    out = []
    for k, (n, total, fails) in enumerate(table):
        if n > 0:
            out.append((k / bins, (k + 1) / bins, n, total / n, fails / n))
    return out


def permutation_importance(model, rows, repeats, seed):
    """How much the AUC drops when one input's column is shuffled: what the model relies on."""
    rng = mulberry32(seed)
    y = [r["fail"] for r in rows]
    base = auc(y, predict(model, rows))
    out = []
    for f in FEATURES:
        drops = []
        for _ in range(repeats):
            column = [r[f] for r in rows]
            shuffle(column, rng)
            mixed = []
            for r, v in zip(rows, column):
                m = dict(r)
                m[f] = v
                mixed.append(m)
            drops.append(base - auc(y, predict(model, mixed)))
        out.append((f, mean(drops)))
    return out


def psi(expected, actual, bins=PSI_BINS):
    """Population stability index: cut points from the expected values' quantiles,
    then the sum of (a - e) x ln(a / e) over the bins' shares."""
    ordered = sorted(expected)
    cuts = [quantile(ordered, (k + 1) / bins) for k in range(bins - 1)]

    def shares(xs):
        counts = [0] * bins
        for x in xs:
            b = 0
            while b < len(cuts) and x > cuts[b]:
                b += 1
            counts[b] += 1
        # An empty bin would make ln(a / e) infinite, so each share is at least 0.0001.
        return [max(c / len(xs), 1e-4) for c in counts]

    e = shares(expected)
    a = shares(actual)
    total = 0.0
    for ek, ak in zip(e, a):
        total += (ak - ek) * math.log(ak / ek)
    return total


def main():
    rows = load("students.csv")
    later = load("later.csv")
    train, test = split(rows, N_TEST, SPLIT_SEED)
    print(f"Rows: {len(train)} to train, {len(test)} to test, {len(later)} later")

    fails = sum(r["fail"] for r in train)
    label = "fail" if 2 * fails > len(train) else "pass"
    guess = 1 if label == "fail" else 0
    y = [r["fail"] for r in test]
    print(f'Baseline (always "{label}"): accuracy {fixed(sum(1 for v in y if v == guess) / len(y))}')

    model = fit(train)
    p = predict(model, test)
    right = sum(1 for v, chance in zip(y, p) if (1 if chance >= THRESHOLD else 0) == v)
    if auc(y, p) is None:
        print("${NEED_BOTH}")
        return
    print(f"Model: accuracy {fixed(right / len(y))}, AUC {fixed(auc(y, p))}")

    lo, hi, skipped = bootstrap(y, p, B, BOOT_SEED)
    if lo is None:
        print(f"AUC 95% interval: too few test rows for an interval (all {B} resamples held one class only)")
    else:
        note = f", {skipped} skipped" if skipped else ""
        print(f"AUC 95% interval ({B} bootstrap resamples{note}): {fixed(lo)} to {fixed(hi)}")

    print("Calibration on the test rows (bins of the predicted chance of failing):")
    print(f"  {'bin':<10}{'rows':>6}{'predicted':>11}{'observed':>10}")
    for b_lo, b_hi, n, predicted, observed in calibration(y, p):
        name = fixed(b_lo, 1) + "-" + fixed(b_hi, 1)
        print(f"  {name:<10}{n:>6}{fixed(predicted):>11}{fixed(observed):>10}")

    print(f"Permutation importance (mean drop in AUC over {REPEATS} shuffles):")
    for f, drop in permutation_importance(model, test, REPEATS, PERM_SEED):
        print(f"  {f:<11} {fixed(drop)}")

    print("Drift on later.csv (PSI against the training rows):")
    flagged = []
    for f in FEATURES:
        value = psi([r[f] for r in train], [r[f] for r in later])
        print(f"  {f:<11} {fixed(value)}")
        if value >= PSI_ALARM:
            flagged.append(f)
    if flagged:
        print(f"Alarm: PSI of {PSI_ALARM} or more on {', '.join(flagged)}")
    else:
        print(f"No alarm: every PSI is below {PSI_ALARM}")


if __name__ == "__main__":
    main()
`;
}

const TEST_PY = `"""Checks for project.py. Run them with: python3 -m unittest"""

import unittest

import project


class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = project.load("students.csv")
        cls.train, cls.test = project.split(rows, project.N_TEST, project.SPLIT_SEED)
        cls.model = project.fit(cls.train)
        cls.y = [r["fail"] for r in cls.test]
        cls.p = project.predict(cls.model, cls.test)

    def test_auc_equals_the_pairwise_count(self):
        wins = 0.0
        pairs = 0
        for y_fail, p_fail in zip(self.y, self.p):
            if y_fail != 1:
                continue
            for y_pass, p_pass in zip(self.y, self.p):
                if y_pass != 0:
                    continue
                pairs += 1
                if p_fail > p_pass:
                    wins += 1
                elif p_fail == p_pass:
                    wins += 0.5
        self.assertAlmostEqual(project.auc(self.y, self.p), wins / pairs, places=12)

    def test_probabilities_are_between_0_and_1(self):
        for chance in self.p:
            self.assertGreaterEqual(chance, 0)
            self.assertLessEqual(chance, 1)

    def test_the_split_is_the_same_every_run(self):
        rows = project.load("students.csv")
        first = project.split(rows, project.N_TEST, project.SPLIT_SEED)
        second = project.split(rows, project.N_TEST, project.SPLIT_SEED)
        self.assertEqual(first, second)
        self.assertEqual(len(first[1]), project.N_TEST)
        self.assertEqual(len(first[0]) + len(first[1]), len(rows))


if __name__ == "__main__":
    unittest.main()
`;

function readme(settings) {
  const {nTrain, nTest, nLater} = settings;
  return `# A project, start to finish

A small machine learning project on invented students: which of them are likely to fail? It walks through the decisions from Level 8 of the ML Explorer in order: hold back test rows, set a baseline, fit a model, score it, check calibration, see what the model relies on, and check later data for drift.

You need Python 3.8 or later. It uses the standard library only, so nothing needs installing, and it never connects to the internet.

## The files

- \`students.csv\`: ${nTrain + nTest} invented students, one row each: hours studied, attendance (per cent), practice-quiz score (out of 10), and \`fail\` (1 if the student failed, 0 if they passed). About 3 in 10 fail. They were drawn with seed ${PROJECT_SEEDS.data}.
- \`later.csv\`: ${nLater} more invented students who arrive after the model is built (seed ${PROJECT_SEEDS.later}), without the outcome column, because outcomes come later. Each input has been moved up by about half its spread (${LATER_SHIFT} of a spread before values are capped at the top of their range), so the drift check has something to find. Who fails was drawn first, so the move does not change it.
- \`project.py\`: the project. The settings (\`N_TEST\`, \`ETA\`, \`STEPS\`, \`B\`, \`REPEATS\`) are near the top.
- \`test_project.py\`: checks that the AUC equals a direct count over pairs, that every chance lies between 0 and 1, and that the split is the same every run.
- \`README.md\`: this file.

All inputs are rounded to two decimals. Every random step uses its own fixed seed, so the numbers match the lesson page exactly.

## How to run it

In a terminal, in the folder with the five files:

    python3 project.py
    python3 -m unittest

The first takes a few seconds and prints the lines below. The second runs the checks and ends with OK.

## What each line means

The positive class is "fails": a student the model flags is one it predicts will fail.

- **Rows**: ${nTest} rows are held back to test the model and never used to fit it; the other ${nTrain} train it. The later rows are only used for the drift check.
- **Baseline**: the accuracy of always guessing the more common outcome in the training rows. A model has to beat this to be worth anything.
- **Model**: accuracy at a threshold of ${THRESHOLD} (flag a student when their chance of failing is at least ${THRESHOLD}), and the AUC: the chance that a student who failed gets a higher score than one who passed (0.5 is guessing, 1 is perfect).
- **AUC 95% interval**: the test rows are resampled with replacement ${settings.B} times and the AUC recomputed each time; the middle 95% of those values is the interval. It shows how much the AUC could move with a different set of test students.
- **Calibration**: the test rows grouped by their predicted chance of failing. In each group, "predicted" is the average chance and "observed" the share who actually failed. When the two are close, the chances can be read as chances.
- **Permutation importance**: how much the AUC drops when one input is shuffled, averaged over ${settings.repeats} shuffles. A big drop means the model relies on that input. It says nothing about what makes a student fail.
- **Drift**: the population stability index (PSI) of each input in \`later.csv\` against the training rows. 0 means the same share of rows in each of the ten bins; larger means more change.
- **Alarm**: printed when any PSI is ${PSI_ALARM} or more, a common rule of thumb, not a law. An alarm means the inputs have moved: check the model on recent students before trusting it.

## Try this

Change one setting in \`project.py\`, run it again and compare. For example, set \`STEPS = 50\` and see how the accuracy, the AUC and the calibration change. Put it back afterwards.
`;
}

export function kitFiles(settings = PROJECT_SETTINGS) {
  const csv = csvFiles(settings);
  return {
    'students.csv': csv.students,
    'later.csv': csv.later,
    'project.py': projectPy(settings),
    'test_project.py': TEST_PY,
    'README.md': readme(settings),
  };
}

// Commands are examples to type; the notes say what to look for.
export const WALKTHROUGH = [
  {title: 'Check that you have Python 3',
    commands: ['python3 --version'],
    note: 'It should print Python 3.8 or later. If the command is not found, install Python 3 first, or try python --version: if that works, type python instead of python3 in the steps below.'},
  {title: 'Make a folder for the project',
    commands: ['mkdir student-project', 'cd student-project'],
    note: 'Any folder works. Every command below runs inside it.'},
  {title: 'Save the five files',
    commands: [],
    note: 'Use the Copy buttons to save students.csv, later.csv, project.py, test_project.py and README.md in that folder, with exactly those names.'},
  {title: 'Run the project',
    commands: ['python3 project.py'],
    note: 'It takes a few seconds. Compare what it prints with the expected output on this page: every line should match.'},
  {title: 'Run the checks',
    commands: ['python3 -m unittest'],
    note: 'It runs the three checks in test_project.py and ends with OK.'},
  {title: 'Change one setting and compare',
    commands: ['python3 project.py'],
    note: 'Open project.py, change STEPS = 500 to STEPS = 50, save, and run it again. Compare the accuracy, the AUC and the calibration table with the first run. Put STEPS back to 500 afterwards.'},
  {title: 'Optional: keep it in version control',
    commands: ['git init', 'git add students.csv later.csv project.py test_project.py README.md', 'git commit -m "First version of the student project"'],
    note: 'This saves a first version you can return to. The Toolkit lessons, starting with /ml/git-save-points/, show what each command does and how to undo, branch and check changes automatically.'},
];
