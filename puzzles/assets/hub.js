import { initNav } from './nav.js';
import { isEdge } from './jigsaw.js';
import { drawBoard } from './view.js';

initNav();

// The picture at the top: every edge piece in, and the middle under way.
const holder = document.getElementById('sample');
if (holder) {
  const middle = new Set([11, 12, 13, 21, 22, 31, 41, 51, 52, 17, 18, 28, 38, 55, 56, 57, 47, 46]);
  const art = drawBoard({ seed: 2027, name: 'bach' });
  art.update((slot) => isEdge(slot) || middle.has(slot));
  holder.replaceChildren(art.svg);
}
