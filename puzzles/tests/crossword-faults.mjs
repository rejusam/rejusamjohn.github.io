import { SIZE, WORDS, plain, squaresOf } from '../assets/words.js';

// What is wrong with a puzzle, in words. An empty list means it can be used.
export function faults(puzzle) {
  const out = [];
  const { words } = puzzle;
  const grid = new Map();
  const starts = new Set();
  const seen = new Set();
  if (words.length !== WORDS) out.push(`${words.length} words, not ${WORDS}`);
  words.forEach((word, i) => {
    const text = plain(word.answer);
    const squares = squaresOf(word);
    if (text.length < 3 || text.length > 11) out.push(`${word.answer}: length`);
    if (!word.clue || word.clue.length > 60) out.push(`${word.answer}: clue length`);
    if (plain(word.clue).includes(text)) out.push(`${word.answer}: answer is in its clue`);
    if (seen.has(text)) out.push(`${word.answer}: used twice`);
    seen.add(text);
    if (starts.has(squares[0])) out.push(`${word.answer}: shares its first square`);
    starts.add(squares[0]);
    if (squares.some((s) => s.split(',').some((n) => n < 0 || n >= SIZE))) out.push(`${word.answer}: outside the grid`);
    const known = squares.filter((s) => grid.has(s)).length;
    if (i > 0 && known === 0) out.push(`${word.answer}: crosses nothing before it`);
    if (known === squares.length) out.push(`${word.answer}: already filled by earlier words`);
    squares.forEach((s, k) => {
      if (grid.has(s) && grid.get(s) !== text[k]) out.push(`${word.answer}: does not agree at ${s}`);
      grid.set(s, text[k]);
    });
  });
  // Read every line of the grid. Each run of two or more letters must be one of the words.
  const wanted = new Set(words.map((w) => `${squaresOf(w)[0]} ${w.down} ${plain(w.answer)}`));
  for (const down of [false, true]) {
    for (let line = 0; line < SIZE; line++) {
      let run = '';
      for (let i = 0; i <= SIZE; i++) {
        const letter = grid.get(down ? `${i},${line}` : `${line},${i}`);
        if (letter) {
          run += letter;
          continue;
        }
        const from = i - run.length;
        if (run.length > 1 && !wanted.has(`${down ? `${from},${line}` : `${line},${from}`} ${down} ${run}`)) out.push(`stray letters ${run}`);
        run = '';
      }
    }
  }
  return out;
}
