// Draws the jigsaw: the board, one loose piece, and the sheet for printing.

import { BOARD, CELL, COLS, HEIGHT, ROWS, WIDTH, colOf, isEdge, piecePaths, rowOf } from './jigsaw.js';
import { WEEKS, layout, pictures } from './year.js';

const SVG = 'http://www.w3.org/2000/svg';
const KNOB = 26; // how far a knob can reach past its square

export function el(name, attrs = {}, ...children) {
  const node = name.startsWith('svg:') ? document.createElementNS(SVG, name.slice(4)) : document.createElement(name);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === false || value == null) continue;
    node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...children);
  return node;
}

export const pictureUrl = (name) => `/puzzles/pictures/${name}.webp`;
export const smallUrl = (name) => `/puzzles/pictures/small/${name}.webp`;
export const PICTURE_NAMES = {
  bach: 'Bach by the sea', vineyard: 'Grapes ready to pick', lighthouse: 'Lighthouse', poplars: 'Autumn poplars', market: 'Night market', stars: 'Camping under the stars',
  hut: 'Hut in the snow', harbour: 'Ferry on the harbour', lambs: 'Spring lambs', balloons: 'Balloon morning', garden: 'Vegetable garden', lake: 'Lake at dusk',
};
const picture = (name, { cols, rows } = BOARD) => el('svg:image', { href: pictureUrl(name), width: cols * CELL, height: rows * CELL, preserveAspectRatio: 'xMidYMid slice' });

let serial = 0;

// The board as a picture. `update` shows which pieces are in.
export function drawBoard({ seed, name, shape = BOARD }) {
  const paths = piecePaths(seed, shape);
  const edge = (slot) => shape === BOARD && isEdge(slot);
  const key = `b${serial++}`;
  const defs = el('svg:defs');
  const holes = el('svg:g', { class: 'holes' });
  const pieces = el('svg:g', { class: 'pieces' });
  const nodes = paths.map((d, slot) => {
    defs.append(el('svg:clipPath', { id: `${key}-${slot}` }, el('svg:path', { d })));
    holes.append(el('svg:path', { d, class: edge(slot) ? 'hole is-edge' : 'hole' }));
    return el('svg:g', { class: 'piece' }, el('svg:g', { 'clip-path': `url(#${key}-${slot})` }, picture(name, shape)), el('svg:path', { d, class: 'cut' }));
  });
  const svg = el('svg:svg', { viewBox: `0 0 ${shape.cols * CELL} ${shape.rows * CELL}`, class: 'board-art', 'aria-hidden': 'true', focusable: 'false' },
    defs, el('svg:g', { class: 'ghost' }, picture(name, shape)), holes, pieces);
  const shown = new Set();
  return {
    svg,
    update(isIn, { animate = false } = {}) {
      for (let slot = 0; slot < paths.length; slot++) {
        const want = isIn(slot);
        if (want && !shown.has(slot)) {
          nodes[slot].classList.toggle('just-in', animate);
          pieces.append(nodes[slot]);
          shown.add(slot);
        } else if (!want && shown.has(slot)) {
          nodes[slot].remove();
          shown.delete(slot);
        }
      }
    },
  };
}

export function drawPiece({ path, slot, name, shape = BOARD }) {
  const id = `p${serial++}`;
  const x = (slot % shape.cols) * CELL - KNOB;
  const y = Math.floor(slot / shape.cols) * CELL - KNOB;
  const size = CELL + KNOB * 2;
  return el('svg:svg', { viewBox: `${x} ${y} ${size} ${size}`, class: 'piece-art', 'aria-hidden': 'true', focusable: 'false' },
    el('svg:defs', {}, el('svg:clipPath', { id }, el('svg:path', { d: path }))),
    el('svg:g', { 'clip-path': `url(#${id})` }, picture(name, shape)),
    el('svg:path', { d: path, class: 'cut' }));
}

// Outlines with a price in each piece, to colour in by hand.
export function drawSheet({ seed, prices, money }) {
  const svg = el('svg:svg', { viewBox: `-4 -4 ${WIDTH + 8} ${HEIGHT + 8}`, class: 'sheet-art', role: 'img', 'aria-label': `A jigsaw of ${COLS} by ${ROWS} pieces, each with its price` });
  piecePaths(seed).forEach((d, slot) => {
    svg.append(
      el('svg:path', { d, class: isEdge(slot) ? 'sheet-piece is-edge' : 'sheet-piece' }),
      el('svg:text', { x: (colOf(slot) + 0.5) * CELL, y: (rowOf(slot) + 0.5) * CELL + 7, class: 'sheet-price' }, money(prices[slot])),
    );
  });
  return svg;
}

// The whole year on one page: twelve small jigsaws, each piece with its day of the month and its price.
export function drawYearSheet({ seed, prices, startDate, money, title, dayOf }) {
  return el('div', { class: 'sheet-year' }, ...pictures(startDate).map((p) => {
    const svg = el('svg:svg', { viewBox: `-4 -4 ${WEEKS.cols * CELL + 8} ${WEEKS.rows * CELL + 8}`, class: 'sheet-month', 'aria-hidden': 'true' });
    const days = layout(seed, p);
    piecePaths(seed + p.k, WEEKS).forEach((d, place) => {
      const day = days[place];
      const x = (place % WEEKS.cols + 0.5) * CELL;
      const y = (Math.floor(place / WEEKS.cols) + 0.5) * CELL;
      svg.append(el('svg:path', { d, class: day === null ? 'sheet-piece is-given' : 'sheet-piece' }));
      if (day !== null) svg.append(el('svg:text', { x, y: y - 8, class: 'sheet-day' }, String(dayOf(day))), el('svg:text', { x, y: y + 22, class: 'sheet-cost' }, money(prices[day])));
    });
    return el('div', {}, el('h2', {}, title(p)), svg);
  }));
}
