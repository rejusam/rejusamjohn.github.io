// The grid world for Level 7. The grid, its walls and its rewards are rules of this page:
// they are chosen here so that the lessons have something small to explore. Moves are
// deterministic and every number the lessons show is computed from this module.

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
