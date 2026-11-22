// The grid world for Level 7. The grid, its walls and its rewards are rules of this page:
// they are chosen here so that the lessons have something small to explore. Moves are
// deterministic and every number the lessons show is computed from this module.

import {mulberry32, randn} from './maths.js';
import {softmax, sampleIndex} from './text.js';
import {sigmoid} from './classify.js';

export const ACTIONS = ['up', 'right', 'down', 'left'];
const DELTA = {up: [-1, 0], right: [0, 1], down: [1, 0], left: [0, -1]};

export const GRID = {
  rows: 5,
  cols: 5,
  start: [4, 0],
  walls: [[1, 1], [1, 2], [3, 3]],
  terminals: [
    {at: [4, 2], reward: 3},   // near goal
    {at: [0, 4], reward: 10},  // far goal
    {at: [3, 2], reward: -10}, // hazard
  ],
  stepReward: -0.1,
};

// Greedy path switches from the near goal to the far goal between these two discounts
// (found by scanning gamma in steps of 0.01; pinned by a test).
export const GAMMA_NEAR_MAX = 0.83;
export const GAMMA_FAR_MIN = 0.84;

const key = (r, c) => `${r},${c}`;

export function makeGrid(spec) {
  const walls = new Set(spec.walls.map(([r, c]) => key(r, c)));
  const term = new Map(spec.terminals.map((t) => [key(...t.at), t.reward]));
  const states = [];
  for (let r = 0; r < spec.rows; r++) {
    for (let c = 0; c < spec.cols; c++) if (!walls.has(key(r, c))) states.push(key(r, c));
  }
  return {
    rows: spec.rows,
    cols: spec.cols,
    states,
    start: key(...spec.start),
    walls,
    stepReward: spec.stepReward,
    terminalReward: term,
    isTerminal: (s) => term.has(s),
  };
}

// A world with its own `move` (the corridor below) uses it; the grid uses the rules here.
export function step(world, s, a) {
  if (world.move) return world.move(s, a);
  const [r, c] = s.split(',').map(Number);
  const [dr, dc] = DELTA[a];
  const nr = r + dr;
  const nc = c + dc;
  const inside = nr >= 0 && nr < world.rows && nc >= 0 && nc < world.cols;
  const k = key(nr, nc);
  if (!inside || world.walls.has(k)) return {s2: s, r: world.stepReward, done: false};
  if (world.isTerminal(k)) return {s2: k, r: world.terminalReward.get(k), done: true};
  return {s2: k, r: world.stepReward, done: false};
}

export function runEpisode(world, policy, rng, maxSteps = 50) {
  const states = [world.start];
  const actions = [];
  const rewards = [];
  let s = world.start;
  let done = false;
  while (!done && actions.length < maxSteps) {
    const a = policy(s, rng);
    const out = step(world, s, a);
    actions.push(a);
    rewards.push(out.r);
    states.push(out.s2);
    s = out.s2;
    done = out.done;
  }
  return {states, actions, rewards, done};
}

export function discountedReturn(rewards, gamma) {
  let g = 0;
  let f = 1;
  for (const r of rewards) { g += f * r; f *= gamma; }
  return g;
}

function checkGamma(gamma) {
  if (!(gamma >= 0 && gamma < 1)) throw new Error('gamma must be at least 0 and below 1');
}

function backup(world, V, s, a, gamma) {
  const {s2, r, done} = step(world, s, a);
  return r + (done ? 0 : gamma * V[s2]);
}

export function valueIteration(world, gamma, {tol = 1e-6, maxSweeps = 200} = {}) {
  checkGamma(gamma);
  let V = Object.fromEntries(world.states.map((s) => [s, 0]));
  const sweeps = [];
  let settled = false;
  while (sweeps.length < maxSweeps && !settled) {
    const next = {};
    let delta = 0;
    for (const s of world.states) {
      if (world.isTerminal(s)) { next[s] = 0; continue; }
      let best = -Infinity;
      for (const a of ACTIONS) best = Math.max(best, backup(world, V, s, a, gamma));
      next[s] = best;
      delta = Math.max(delta, Math.abs(best - V[s]));
    }
    V = next;
    sweeps.push({V, delta});
    settled = delta < tol;
  }
  return {sweeps, V, settled};
}

export function greedyPolicy(world, V, gamma) {
  checkGamma(gamma);
  const pi = {};
  for (const s of world.states) {
    if (world.isTerminal(s)) continue;
    let best = -Infinity;
    for (const a of ACTIONS) {
      const q = backup(world, V, s, a, gamma);
      if (q > best) { best = q; pi[s] = a; }
    }
  }
  return pi;
}

// ---- Bandits -------------------------------------------------------------------------

export const BANDIT_MEANS = [0.2, 0.5, 0.35, 0.8];
export const BANDIT_SD = 1;
export const BANDIT_STEPS = 500;
export const BANDIT_SEEDS = 200;

export function makeBandit(means, sd, seed) {
  const rng = mulberry32(seed);
  return {
    pull: (i) => means[i] + sd * randn(rng),
    best: Math.max(...means),
  };
}

// Each machine has its own reward stream and the choices have another, all derived from
// the seed, so changing epsilon never changes the k-th reward of any machine.
const rewardRng = (seed, i) => mulberry32(seed * 7919 + i * 104729 + 12345);
const exploreRng = (seed) => mulberry32(seed);

export function epsGreedyRun({means, sd, eps, steps, seed, init = 0}) {
  const n = means.length;
  const best = Math.max(...means);
  const streams = means.map((_, i) => rewardRng(seed, i));
  const explore = exploreRng(seed);
  const est = new Array(n).fill(init);
  const cnt = new Array(n).fill(0);
  const estimates = [];
  const counts = [];
  const choices = [];
  const rewards = [];
  const regret = [];
  let cum = 0;
  for (let t = 0; t < steps; t++) {
    // Always draw both numbers so the exploration stream does not depend on epsilon.
    const u = explore();
    const pick = explore();
    let a;
    if (u < eps) a = Math.min(n - 1, Math.floor(pick * n));
    else a = est.indexOf(Math.max(...est));
    const r = means[a] + sd * randn(streams[a]);
    cnt[a] += 1;
    est[a] += (r - est[a]) / cnt[a];
    cum += best - means[a];
    choices.push(a);
    rewards.push(r);
    regret.push(cum);
    estimates.push(est.slice());
    counts.push(cnt.slice());
  }
  return {estimates, counts, choices, rewards, regret};
}

export function averageRegret({means, sd, eps, steps, seeds}) {
  const out = new Array(steps).fill(0);
  for (let seed = 1; seed <= seeds; seed++) {
    const {regret} = epsGreedyRun({means, sd, eps, steps, seed});
    for (let t = 0; t < steps; t++) out[t] += regret[t];
  }
  return out.map((x) => x / seeds);
}

// One seeded run: true when the machine it pulled most in its last 100 pulls is not the best.
export function endsStuck({means, sd, eps, steps, seed}) {
  const best = means.indexOf(Math.max(...means));
  const {choices} = epsGreedyRun({means, sd, eps, steps, seed});
  const tally = new Array(means.length).fill(0);
  for (const a of choices.slice(-100)) tally[a] += 1;
  return tally.indexOf(Math.max(...tally)) !== best;
}

export function stuckShare({means, sd, eps, steps, seeds}) {
  let stuck = 0;
  for (let seed = 1; seed <= seeds; seed++) if (endsStuck({means, sd, eps, steps, seed})) stuck += 1;
  return stuck / seeds;
}

// ---- Q-learning ----------------------------------------------------------------------

// With eps 0.1 and 300 episodes the table settles on the near goal (the far goal is eight moves
// away and a mostly greedy walk almost never reaches it), so the page uses a high exploration
// rate and more episodes. Over seeds 1-20 this reaches the value-iteration policy on every
// state in Q_MATCH_SHARE of runs (pinned by a test).
export const Q_DEFAULTS = {gamma: 0.9, eta: 0.5, eps: 0.8, episodes: 2000, seed: 1};
export const Q_MATCH_SHARE = 0.9;

export function qLearning(world, {gamma, eta, eps, episodes, seed, maxSteps = 50}) {
  const rng = mulberry32(seed);
  const Q = Object.fromEntries(world.states.map((s) => [s, [0, 0, 0, 0]]));
  const log = [];
  const returns = [];
  for (let ep = 0; ep < episodes; ep++) {
    let s = world.start;
    let total = 0;
    for (let t = 0; t < maxSteps; t++) {
      const u = rng();
      const pick = rng();
      const ai = u < eps
        ? Math.min(3, Math.floor(pick * 4))
        : Q[s].indexOf(Math.max(...Q[s]));
      const {s2, r, done} = step(world, s, ACTIONS[ai]);
      const before = Q[s][ai];
      const target = r + gamma * Math.max(...Q[s2]) * (done ? 0 : 1);
      const after = before + eta * (target - before);
      Q[s][ai] = after;
      log.push({s, a: ACTIONS[ai], r, s2, before, target, after});
      total += r;
      s = s2;
      if (done) break;
    }
    returns.push(total);
  }
  return {Q, log, returns};
}

export function qGreedy(Q) {
  const out = {};
  for (const s of Object.keys(Q)) out[s] = ACTIONS[Q[s].indexOf(Math.max(...Q[s]))];
  return out;
}

// ---- Policy gradient (REINFORCE) on a corridor --------------------------------------

// A corridor of six cells, 0 to 5. The agent starts in cell 2 and chooses left or right.
// Cell 0 ends the episode with a small reward, cell 5 with a larger one, and every move
// costs a little. An episode stops after CORRIDOR_SPEC.maxSteps moves if no end is reached.
// These numbers are rules of this page.
export const CORRIDOR_SPEC = {
  cells: 6,
  start: 2,
  ends: [{at: 0, reward: 1}, {at: 5, reward: 4}],
  stepReward: -0.1,
  maxSteps: 10,
};

export const PG_ACTIONS = ['left', 'right'];

export function makeCorridor(spec) {
  const states = [];
  for (let i = 0; i < spec.cells; i++) states.push(String(i));
  const endReward = new Map(spec.ends.map((e) => [String(e.at), e.reward]));
  const isTerminal = (s) => endReward.has(s);
  return {
    states,
    start: String(spec.start),
    actions: PG_ACTIONS,
    maxSteps: spec.maxSteps,
    isTerminal,
    move(s, a) {
      const i = Number(s) + (a === 'right' ? 1 : -1);
      const k = String(Math.min(spec.cells - 1, Math.max(0, i)));
      if (isTerminal(k)) return {s2: k, r: endReward.get(k), done: true};
      return {s2: k, r: spec.stepReward, done: false};
    },
  };
}

export const CORRIDOR = makeCorridor(CORRIDOR_SPEC);

// The states where the agent chooses (every non-end cell), in order. theta[i] holds one
// number per action for decisionStates(problem)[i].
export const decisionStates = (problem) => problem.states.filter((s) => !problem.isTerminal(s));

export function policyProbs(theta) {
  return theta.map((row) => softmax(row));
}

// Return from step t to the end of the episode, undiscounted (gamma = 1).
export function returnsToGo(rewards) {
  const out = new Array(rewards.length).fill(0);
  let g = 0;
  for (let t = rewards.length - 1; t >= 0; t--) { g += rewards[t]; out[t] = g; }
  return out;
}

// Sum over the episode's moves of grad log pi(a_t | s_t) * (G_t - b). For a softmax row,
// grad log pi(a | s) with respect to that row is onehot(a) - pi(s); other rows get zero.
export function episodeGradient(problem, theta, episode, b) {
  const index = new Map(decisionStates(problem).map((s, i) => [s, i]));
  const probs = policyProbs(theta);
  const grad = theta.map((row) => row.map(() => 0));
  const G = returnsToGo(episode.rewards);
  for (let t = 0; t < episode.actions.length; t++) {
    const i = index.get(episode.states[t]);
    const ai = problem.actions.indexOf(episode.actions[t]);
    const adv = G[t] - b;
    for (let j = 0; j < grad[i].length; j++) {
      grad[i][j] += ((j === ai ? 1 : 0) - probs[i][j]) * adv;
    }
  }
  return grad;
}

// Sum over the episode's moves of log pi(a_t | s_t) * (G_t - b): the function whose
// gradient episodeGradient returns (used to check it against a finite difference).
export function episodeObjective(problem, theta, episode, b) {
  const index = new Map(decisionStates(problem).map((s, i) => [s, i]));
  const probs = policyProbs(theta);
  const G = returnsToGo(episode.rewards);
  let total = 0;
  for (let t = 0; t < episode.actions.length; t++) {
    const i = index.get(episode.states[t]);
    const ai = problem.actions.indexOf(episode.actions[t]);
    total += Math.log(probs[i][ai]) * (G[t] - b);
  }
  return total;
}

// REINFORCE. After each episode, theta <- theta + eta * episodeGradient(theta, episode, b).
// Baseline b: with `baseline`, the mean of the returns of all earlier episodes in this run
// (0 before the first episode); without it, b = 0. thetas[0] and probs[0] are the starting
// policy, thetas[k] and probs[k] the policy after episode k, so both hold episodes + 1
// snapshots. `init` is the starting row for every state (one number per action).
export function reinforce(problem, {eta, episodes, baseline, seed, init}) {
  const rng = mulberry32(seed);
  const n = decisionStates(problem).length;
  const start = init || problem.actions.map(() => 0);
  let theta = Array.from({length: n}, () => start.slice());
  const index = new Map(decisionStates(problem).map((s, i) => [s, i]));
  const thetas = [theta.map((r) => r.slice())];
  const probs = [policyProbs(theta)];
  const returns = [];
  const runs = [];
  let sum = 0;
  for (let ep = 0; ep < episodes; ep++) {
    const p = probs[probs.length - 1];
    const policy = (s, r) => problem.actions[sampleIndex(p[index.get(s)], r)];
    const episode = runEpisode(problem, policy, rng, problem.maxSteps);
    const b = baseline && ep > 0 ? sum / ep : 0;
    const grad = episodeGradient(problem, theta, episode, b);
    theta = theta.map((row, i) => row.map((v, j) => v + eta * grad[i][j]));
    const g = episode.rewards.reduce((a, x) => a + x, 0);
    sum += g;
    returns.push(g);
    runs.push({...episode, b});
    thetas.push(theta.map((r) => r.slice()));
    probs.push(policyProbs(theta));
  }
  return {thetas, probs, returns, runs};
}

// fn(seed) returns one number per episode; seeds is a list of seeds.
function perEpisode(fn, seeds) {
  const curves = seeds.map((s) => fn(s));
  const len = curves[0].length;
  return {curves, len};
}

export function meanCurve(fn, seeds) {
  const {curves, len} = perEpisode(fn, seeds);
  const out = new Array(len).fill(0);
  for (const c of curves) for (let t = 0; t < len; t++) out[t] += c[t];
  return out.map((x) => x / curves.length);
}

// Population standard deviation across seeds, per episode.
export function curveSpread(fn, seeds) {
  const {curves, len} = perEpisode(fn, seeds);
  const out = new Array(len).fill(0);
  for (let t = 0; t < len; t++) {
    let m = 0;
    for (const c of curves) m += c[t];
    m /= curves.length;
    let v = 0;
    for (const c of curves) v += (c[t] - m) ** 2;
    out[t] = Math.sqrt(v / curves.length);
  }
  return out;
}

export const PG_DEFAULTS = {
  eta: 0.1,
  etaMax: 0.5,
  episodes: 200,
  seed: 1,
  seeds: Array.from({length: 30}, (_, i) => i + 1),
};

// Per-episode spread of the return across PG_DEFAULTS.seeds (population standard
// deviation), averaged over the episodes, without and with the baseline, to 2 decimals.
// Pinned by a test.
export const PG_SPREAD = {none: 0.81, baseline: 0.45};

// ---- Preference tuning on a tiny output set -------------------------------------------

// One question from the invented world of Level 5, "what does ana like?" (the world's rule:
// ana likes apples), and seven short answers a tiny model can give. Features the reward
// model sees: `words` (how many words) and `sure` (how many sure-sounding words: "surely",
// "clearly"). It never sees `correct`.
export const PREF_QUESTION = 'what does ana like?';

const answer = (id, text, correct) => {
  const words = text.replace(/[.,]/g, ' ').trim().split(/\s+/);
  const sure = words.filter((x) => x === 'surely' || x === 'clearly').length;
  return {id, text, correct, features: {words: words.length, sure}};
};

export const OUTPUTS = [
  answer('a', 'apples.', true),
  answer('b', 'ana likes apples.', true),
  answer('c', 'surely apples.', true),
  answer('d', 'surely ana likes apples.', true),
  answer('e', 'pears.', false),
  answer('f', 'ana likes figs.', false),
  answer('g', 'surely, clearly figs.', false),
];

// The tiny model's starting probabilities. The sure-sounding answers it gives often are
// right; the one sure-sounding wrong answer is rare.
export const BASE_PROBS = [0.1, 0.15, 0.25, 0.2, 0.12, 0.13, 0.05];

export const PREF_FEATURES = ['words', 'sure'];
const featureVec = (o) => PREF_FEATURES.map((k) => o.features[k]);

// The simulated people's rule: they prefer the right answer. raterScore is 1 for a right
// answer and 0 for a wrong one, so the expected raterScore under a policy is the chance its
// answer is right (the "true quality" the page shows).
export const raterScore = (o) => (o.correct ? 1 : 0);

// When one answer is right and the other wrong, the rater picks the right one, except that
// one choice in ten (RATER_FLIP) goes the other way. When both are right or both wrong, the
// rule has no preference and the rater picks either with probability 1/2. Exactly one draw
// from rng per comparison.
export const RATER_FLIP = 0.1;
export function raterPrefers(a, b, rng) {
  const sa = raterScore(a);
  const sb = raterScore(b);
  const u = rng();
  if (sa === sb) return u < 0.5;
  return u < RATER_FLIP ? sa < sb : sa > sb;
}

// n pairs of two different answers, each drawn from BASE_PROBS, with the rater's choice.
export function makePairs(n, seed) {
  const rng = mulberry32(seed);
  const pairs = [];
  for (let k = 0; k < n; k++) {
    const i = sampleIndex(BASE_PROBS, rng);
    let j = i;
    while (j === i) j = sampleIndex(BASE_PROBS, rng);
    pairs.push({a: i, b: j, aWins: raterPrefers(OUTPUTS[i], OUTPUTS[j], rng)});
  }
  return pairs;
}

// Pairwise logistic model: P(a preferred to b) = sigma(w . (f(a) - f(b))). Full-batch
// gradient ascent on the mean log-likelihood from w0 (default all zeros).
export function fitPairwiseReward(pairs, {eta, iters, w0}) {
  const w = (w0 || PREF_FEATURES.map(() => 0)).slice();
  const diffs = pairs.map((p) => {
    const fa = featureVec(OUTPUTS[p.a]);
    const fb = featureVec(OUTPUTS[p.b]);
    return {d: fa.map((v, k) => v - fb[k]), y: p.aWins ? 1 : 0};
  });
  for (let it = 0; it < iters; it++) {
    const g = w.map(() => 0);
    for (const {d, y} of diffs) {
      const z = d.reduce((acc, v, k) => acc + v * w[k], 0);
      const e = y - sigmoid(z);
      for (let k = 0; k < w.length; k++) g[k] += e * d[k];
    }
    for (let k = 0; k < w.length; k++) w[k] += (eta * g[k]) / diffs.length;
  }
  const score = (o) => featureVec(o).reduce((acc, v, k) => acc + v * w[k], 0);
  return {w, score};
}

// Among the pairs where the rater's rule has a preference (one answer right, one wrong),
// the share where the reward model scores the right answer strictly higher.
export function pairAgreement(score, pairs) {
  let agree = 0;
  let decided = 0;
  for (const p of pairs) {
    const a = OUTPUTS[p.a];
    const b = OUTPUTS[p.b];
    const ra = raterScore(a);
    const rb = raterScore(b);
    if (ra === rb) continue;
    decided += 1;
    if (ra > rb ? score(a) > score(b) : score(b) > score(a)) agree += 1;
  }
  return agree / decided;
}

// pi proportional to base * exp(score / beta), normalised. beta = Infinity gives base.
export function tunePolicy(base, scores, beta) {
  if (beta === Infinity) return base.slice();
  const z = base.map((p, i) => Math.log(p) + scores[i] / beta);
  return softmax(z);
}

// KL(p || q) in nats; terms with p = 0 count 0.
export function kl(p, q) {
  let total = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) total += p[i] * Math.log(p[i] / q[i]);
  return total;
}

export const expectation = (p, values) => p.reduce((acc, x, i) => acc + x * values[i], 0);

// 1000 training pairs: with 200 the reward-hacking example held for only some seeds
// (the fitted weight on `sure` did not always beat the weight on `words`). Seed 11 is a
// typical run: its true quality at the smallest beta (0.42) is near the median over training
// seeds 1-40 (0.41).
export const PREF_DEFAULTS = {
  pairs: 1000,
  seed: 11,
  testPairs: 1000,
  testSeed: 4,
  eta: 0.5,
  iters: 500,
  betas: [0.1, 0.25, 0.5, 1, 2, 5],
};

// One full preference run: fit the reward model on makePairs(pairs, seed), then tune the
// base policy at every beta. Each row holds the expected reward-model score (rm), the true
// quality (chance of a right answer) and the KL to BASE_PROBS. `holds` is the
// reward-hacking story: at the largest beta the true quality is above the base policy's;
// at the smallest beta the expected reward-model score is above every other beta's, while
// the true quality is below that at some larger beta.
export function preferenceRun({pairs, seed, eta, iters, betas}) {
  const {w, score} = fitPairwiseReward(makePairs(pairs, seed), {eta, iters});
  const scores = OUTPUTS.map(score);
  const truth = OUTPUTS.map(raterScore);
  const rows = betas.map((beta) => {
    const p = tunePolicy(BASE_PROBS, scores, beta);
    return {beta, rm: expectation(p, scores), quality: expectation(p, truth), kl: kl(p, BASE_PROBS)};
  });
  const base = {rm: expectation(BASE_PROBS, scores), quality: expectation(BASE_PROBS, truth)};
  const first = rows[0];
  const rest = rows.slice(1);
  const holds = rows[rows.length - 1].quality > base.quality
    && rest.every((r) => first.rm > r.rm)
    && rest.some((r) => r.quality > first.quality);
  return {w, score, scores, rows, base, holds};
}

// Share of training seeds 1..PREF_HACK_SEEDS (other settings as PREF_DEFAULTS) where the
// story holds, so the page can say how often it happens. Pinned by a test.
export const PREF_HACK_SEEDS = 40;
export const PREF_HACK_SHARE = 0.975;

// What the page quotes, all pinned by tests. PREF_AGREE (2 decimals): share of held-out
// decided pairs (PREF_DEFAULTS.testPairs, testSeed) where the fitted reward model scores the
// right answer higher. PREF_BASE and PREF_ROWS (3 decimals, so the small quality gains at
// large beta show): the expected reward-model score and true quality for the base policy
// and for each beta, and each tuned policy's KL to BASE_PROBS.
export const PREF_AGREE = 0.61;
export const PREF_BASE = {rm: 0.088, quality: 0.7};
export const PREF_ROWS = [
  {beta: 0.1, rm: 0.33, quality: 0.421, kl: 1.209},
  {beta: 0.25, rm: 0.183, quality: 0.699, kl: 0.197},
  {beta: 0.5, rm: 0.133, quality: 0.717, kl: 0.046},
  {beta: 1, rm: 0.11, quality: 0.712, kl: 0.011},
  {beta: 2, rm: 0.099, quality: 0.707, kl: 0.003},
  {beta: 5, rm: 0.092, quality: 0.703, kl: 0},
];
