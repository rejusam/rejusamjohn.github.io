// The grid world for Level 7. The grid, its walls and its rewards are rules of this page:
// they are chosen here so that the lessons have something small to explore. Moves are
// deterministic and every number the lessons show is computed from this module.

import {mulberry32, randn} from './maths.js';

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

export function step(world, s, a) {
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

export function stuckShare({means, sd, eps, steps, seeds}) {
  const best = means.indexOf(Math.max(...means));
  let stuck = 0;
  for (let seed = 1; seed <= seeds; seed++) {
    const {choices} = epsGreedyRun({means, sd, eps, steps, seed});
    const tally = new Array(means.length).fill(0);
    for (const a of choices.slice(-100)) tally[a] += 1;
    if (tally.indexOf(Math.max(...tally)) !== best) stuck += 1;
  }
  return stuck / seeds;
}

// ---- Q-learning ----------------------------------------------------------------------

// The plan's eps 0.1 and 300 episodes settle on the near goal (the far goal is eight moves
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
