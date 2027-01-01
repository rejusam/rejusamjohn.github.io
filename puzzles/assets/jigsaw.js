// The shape of a jigsaw: a grid of interlocking pieces, and how the total is shared between them.
// The payday board is 10 by 7. Other shapes are passed in as { cols, rows }.

export const COLS = 10;
export const ROWS = 7;
export const CELL = 100;
export const WIDTH = COLS * CELL;
export const HEIGHT = ROWS * CELL;
export const COUNT = COLS * ROWS;
export const BOARD = { cols: COLS, rows: ROWS };

export const rowOf = (slot) => Math.floor(slot / COLS);
export const colOf = (slot) => slot % COLS;
export const isEdge = (slot) => rowOf(slot) === 0 || rowOf(slot) === ROWS - 1 || colOf(slot) === 0 || colOf(slot) === COLS - 1;

export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffled(list, random) {
  const out = [...list];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

// Small, medium and large pieces in even numbers, so there is something for a tight week and a good one.
const SIZES = [0.45, 0.7, 1, 1.25, 1.6];

function share(total, slots, random, out) {
  const weights = shuffled(slots.map((_, i) => SIZES[i % SIZES.length]), random);
  const sum = weights.reduce((a, b) => a + b, 0);
  const spare = total - slots.length; // every piece costs at least $1
  const exact = weights.map((w) => (spare * w) / sum);
  const whole = exact.map(Math.floor);
  let left = spare - whole.reduce((a, b) => a + b, 0);
  const order = exact.map((v, i) => [v - whole[i], i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  for (const [, i] of order) {
    if (left <= 0) break;
    whole[i] += 1;
    left -= 1;
  }
  slots.forEach((slot, i) => { out[slot] = whole[i] + 1; });
}

export function priceList({ edge, middle, seed }) {
  const all = Array.from({ length: COUNT }, (_, i) => i);
  const random = rng(seed);
  const prices = new Array(COUNT);
  if (edge > 0 && middle > 0) {
    share(edge, all.filter(isEdge), random, prices);
    share(middle, all.filter((s) => !isEdge(s)), random, prices);
  } else {
    share(edge + middle, all, random, prices);
  }
  return prices;
}

// Tab direction for every inner seam: 1 points right or down, -1 points left or up.
function seams(seed, count) {
  const random = rng(seed ^ 0x5bd1e995);
  const seam = () => ({ dir: random() < 0.5 ? -1 : 1, at: 0.44 + random() * 0.12, size: 0.9 + random() * 0.2 });
  return {
    down: Array.from({ length: count }, seam), // between a piece and the one to its right
    across: Array.from({ length: count }, seam), // between a piece and the one below it
  };
}

const r = (v) => Math.round(v * 100) / 100;

// One side from a to b with a knob standing out by `dir` along the normal (nx, ny).
function side(a, b, nx, ny, seam, flip) {
  const ux = (b[0] - a[0]) / CELL;
  const uy = (b[1] - a[1]) / CELL;
  const at = flip ? 1 - seam.at : seam.at;
  const s = seam.size;
  const p = (along, out) => `${r(a[0] + ux * along + nx * out * seam.dir)} ${r(a[1] + uy * along + ny * out * seam.dir)}`;
  const m = at * CELL;
  return [
    `C${p(m * 0.5, 0)} ${p(m - 4 * s, -5 * s)} ${p(m - 8 * s, 4 * s)}`,
    `C${p(m - 11 * s, 10 * s)} ${p(m - 16 * s, 22 * s)} ${p(m, 23 * s)}`,
    `C${p(m + 16 * s, 22 * s)} ${p(m + 11 * s, 10 * s)} ${p(m + 8 * s, 4 * s)}`,
    `C${p(m + 4 * s, -5 * s)} ${p(m + (CELL - m) * 0.5, 0)} ${p(CELL, 0)}`,
  ].join('');
}

export function piecePaths(seed, { cols, rows } = BOARD) {
  const { down, across } = seams(seed, cols * rows);
  return Array.from({ length: cols * rows }, (_, slot) => {
    const row = Math.floor(slot / cols);
    const col = slot % cols;
    const [x0, y0, x1, y1] = [col * CELL, row * CELL, (col + 1) * CELL, (row + 1) * CELL];
    const top = row === 0 ? `L${x1} ${y0}` : side([x0, y0], [x1, y0], 0, 1, across[slot - cols], false);
    const right = col === cols - 1 ? `L${x1} ${y1}` : side([x1, y0], [x1, y1], 1, 0, down[slot], false);
    const bottom = row === rows - 1 ? `L${x0} ${y1}` : side([x1, y1], [x0, y1], 0, 1, across[slot], true);
    const left = col === 0 ? `L${x0} ${y0}` : side([x0, y1], [x0, y0], 1, 0, down[slot - 1], true);
    return `M${x0} ${y0}${top}${right}${bottom}${left}Z`;
  });
}

// What the piece's outline says about where it belongs, for a gentle hint after a wrong try.
export function flatSides(slot, { cols, rows } = BOARD) {
  const row = Math.floor(slot / cols);
  const col = slot % cols;
  const sides = [];
  if (row === 0) sides.push('top');
  if (row === rows - 1) sides.push('bottom');
  if (col === 0) sides.push('left');
  if (col === cols - 1) sides.push('right');
  return sides;
}
