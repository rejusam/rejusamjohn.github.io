// Draws the jigsaw: the board, one loose piece, and the sheet for printing.

import { CELL, COLS, COUNT, HEIGHT, ROWS, WIDTH, colOf, isEdge, piecePaths, rowOf } from './jigsaw.js';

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
export const PICTURE_NAMES = { lake: 'Lake at dusk', bach: 'Bach by the sea', market: 'Night market' };
const picture = (name) => el('svg:image', { href: pictureUrl(name), width: WIDTH, height: HEIGHT, preserveAspectRatio: 'none' });

let serial = 0;

// The board as a picture. `update` shows which pieces are in.
export function drawBoard({ seed, name }) {
  const paths = piecePaths(seed);
  const key = `b${serial++}`;
  const defs = el('svg:defs');
  const holes = el('svg:g', { class: 'holes' });
  const pieces = el('svg:g', { class: 'pieces' });
  const nodes = paths.map((d, slot) => {
    defs.append(el('svg:clipPath', { id: `${key}-${slot}` }, el('svg:path', { d })));
    holes.append(el('svg:path', { d, class: isEdge(slot) ? 'hole is-edge' : 'hole' }));
    return el('svg:g', { class: 'piece' }, el('svg:g', { 'clip-path': `url(#${key}-${slot})` }, picture(name)), el('svg:path', { d, class: 'cut' }));
  });
  const svg = el('svg:svg', { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, class: 'board-art', 'aria-hidden': 'true', focusable: 'false' },
    defs, el('svg:g', { class: 'ghost' }, picture(name)), holes, pieces);
  const shown = new Set();
  return {
    svg,
    update(isIn, { animate = false } = {}) {
      for (let slot = 0; slot < COUNT; slot++) {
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

export function drawPiece({ path, slot, name }) {
  const id = `p${serial++}`;
  const x = colOf(slot) * CELL - KNOB;
  const y = rowOf(slot) * CELL - KNOB;
  const size = CELL + KNOB * 2;
  return el('svg:svg', { viewBox: `${x} ${y} ${size} ${size}`, class: 'piece-art', 'aria-hidden': 'true', focusable: 'false' },
    el('svg:defs', {}, el('svg:clipPath', { id }, el('svg:path', { d: path }))),
    el('svg:g', { 'clip-path': `url(#${id})` }, picture(name)),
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
