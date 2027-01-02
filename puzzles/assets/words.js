// The rules of a crossword. No page code and no storage.
//
// A puzzle is { words: [{ answer, clue, row, col, down }] } in day order. A square is named "row,col".
// `letters` is what the player has in the grid: { square: 'A' }. `open` is the set of words that may be solved.
// Words are counted from 0.

export const SIZE = 15;
export const WORDS = 31;

// Capital letters without macrons: what is typed and what is compared.
export const plain = (text) => text.normalize('NFD').replace(/\p{M}/gu, '').toUpperCase().replace(/[^A-Z]/g, '');

export const squaresOf = ({ answer, row, col, down }) =>
  Array.from(plain(answer), (_, i) => `${down ? row + i : row},${down ? col : col + i}`);

// Every square with its letter and the words that use it.
export function build(puzzle) {
  const grid = new Map();
  puzzle.words.forEach((word, i) => {
    squaresOf(word).forEach((square, k) => {
      const cell = grid.get(square) ?? { letter: plain(word.answer)[k], words: [] };
      cell.words.push(i);
      grid.set(square, cell);
    });
  });
  return grid;
}

export const isFull = (puzzle, letters, i) => squaresOf(puzzle.words[i]).every((s) => letters[s]);
export const isSolved = (puzzle, letters, i) =>
  squaresOf(puzzle.words[i]).every((s, k) => letters[s] === plain(puzzle.words[i].answer)[k]);

const squaresIn = (puzzle, list) => new Set(list.flatMap((i) => squaresOf(puzzle.words[i])));

// Squares whose letter is settled, because an open word through them is solved.
export const locked = (puzzle, letters, open) => squaresIn(puzzle, [...open].filter((i) => isSolved(puzzle, letters, i)));

// Squares whose letters may be seen. A word that is not paid for shows only its crossings with open words.
export const visible = (puzzle, open) => squaresIn(puzzle, [...open]);

// The next letter to show in a word: the first square that is empty or wrong.
export const reveal = (puzzle, letters, i) =>
  squaresOf(puzzle.words[i]).find((s, k) => letters[s] !== plain(puzzle.words[i].answer)[k]) ?? null;

// The word as it should be written once solved, macrons and all.
export const spelling = (word) => Array.from(word.answer.normalize('NFC').toUpperCase());

// A crossword has 31 words and a month of a board has up to 31 days. The words left over come first and are free.
export const freeWords = (picture) => WORDS - picture.count;
export const dayOfWord = (picture, i) => (i < freeWords(picture) ? null : picture.first + i - freeWords(picture));
export const wordOfDay = (picture, day) => day - picture.first + freeWords(picture);

export function openWords(board, picture) {
  const all = Array.from({ length: WORDS }, (_, i) => i);
  return new Set(all.filter((i) => dayOfWord(picture, i) === null || board.pieces[dayOfWord(picture, i)].placed));
}
