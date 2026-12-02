// Nonogram solver for make.fun's nonogram-solver-01 (2 December 2026).
//
// One program answers a whole set of 10 nonograms in a single run:
//   node /bot/main.ts            (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt)
// Local run on the practice set:
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
//
// Method (written from scratch for this entry):
//   1. Exact line solving: a forward/backward dynamic program over each row and
//      column finds every cell that all placements of the line's blocks agree on.
//   2. Propagation to a fixed point over dirty rows and columns.
//   3. Depth-first search that branches on a whole line at a time: it picks the
//      row or column with the fewest consistent placements of its blocks and
//      tries each placement in turn, propagating after every step.
//   4. Every budget is counted in line solves, never in wall-clock time, so two
//      executions of the program on the same set answer byte for byte alike.
//      A puzzle that exhausts its share of the budget is answered with the
//      best partial grid found (unknown cells written empty), so the entry
//      still answers every instance in the stated format.
//
// No network, no files outside /bot, /input, /output and /tmp, no clock reads.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Total work for the whole set, in line solves. A line solve on a 70-cell
// line costs a few thousand elementary steps, so this keeps a whole set of
// ten puzzles comfortably inside the 60 s wall budget on one CPU.
const TOTAL_WORK = 480000;
// A line is branched on by placement only while it has at most this many
// placements; beyond that the search branches on one of its cells instead.
const MAX_PLACEMENTS = 64;
// Work a probe may spend on one puzzle (probing is what cracks the
// mid-size puzzles, so it gets a generous but capped share).
const PROBE_WORK = 120000;

// Work spent so far (line solves). Reset per puzzle only through the shared
// budget below; the count itself is what makes the search deterministic.
let work = 0;

/**
 * One line solved exactly: `line` holds UNKNOWN/FILLED/EMPTY cells and
 * `clue` its block lengths. Writes every cell all consistent placements
 * agree on into `out` (leaving the rest UNKNOWN) and answers true, or
 * answers false when no placement of the blocks fits the line at all.
 */
function solveLine(line, clue, out) {
  work++;
  const L = line.length;
  const k = clue.length;
  // Prefix counts of EMPTY / FILLED cells, for O(1) range tests.
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j * (L + 1) + i]: the first j blocks fit inside cells [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * (L + 2) + i]: blocks j..k-1 fit inside cells [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out, and a
  // block placement covers a cell when its prefix and suffix both fit.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const covered = new Uint8Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let c = s; c < e; c++) covered[c] = 1;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      if (covered[c] !== 1) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (canEmpty[c] !== 1) return false;
      out[c] = EMPTY;
    } else if (canEmpty[c] !== 1 && covered[c] !== 1) {
      return false;
    } else if (canEmpty[c] !== 1) {
      out[c] = FILLED;
    } else if (covered[c] !== 1) {
      out[c] = EMPTY;
    } else {
      out[c] = UNKNOWN;
    }
  }
  return true;
}

/** A puzzle: {width, height, rows, cols} with rows/cols the block clues. */
function makePuzzle(width, height, rows, cols) {
  return { width, height, rows, cols };
}

/** Whether a fully known grid satisfies every row and column clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). Answers
 * 'solved' | 'stuck' | 'contradiction'; it stops with 'stuck' when the
 * work budget is spent. Only the lines in `dirtyRows` / `dirtyCols` are
 * solved at first (all of them by default); a line whose cells change
 * marks the crossing lines dirty, so a trial that changed one cell only
 * re-solves the lines that change can reach.
 */
function propagate(puzzle, grid, budget, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (work > budget) return 'stuck';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (work > budget) return 'stuck';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown
 * cell tried filled and empty on a copy. A value that contradicts is ruled
 * out (the other value is set, with everything its trial settled); the
 * cells both trials agree on are set; it goes on until a full pass moves
 * nothing. Answers 'solved' | 'stuck' | 'contradiction'.
 */
function probe(puzzle, grid, budget) {
  const { width: W, height: H } = puzzle;
  let status = propagate(puzzle, grid, budget);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work > budget) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const trial = (value) => {
        const g = grid.slice();
        g[cell] = value;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        return { grid: g, status: propagate(puzzle, g, budget, dr, dc) };
      };
      const a = trial(FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(EMPTY);
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(puzzle, grid, budget);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
      if (work > budget) return 'stuck';
    }
  }
  return 'stuck';
}

/**
 * How many placements of `clue` fit `line`, capped at cap + 1 (so a caller
 * that only needs "few" gets its answer fast). Counts with the same prefix
 * dynamic program solveLine uses.
 */
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const cnt = new Int32Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let n = line[i - 1] !== FILLED ? cnt[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += cnt[(j - 1) * W1 + s - 1];
      }
      cnt[j * W1 + i] = n > cap ? cap + 1 : n;
    }
  }
  return cnt[k * W1 + L];
}

/**
 * Every placement of `clue` that fits `line`, as a list of block starts.
 * Only called when countPlacements said there are few of them.
 */
function enumPlacements(line, clue) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const starts = new Array(k);
  const rec = (j, from) => {
    if (j === k) {
      // The tail after the last block must hold no filled cell.
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const len = clue[j];
    // Latest start that still leaves room for the blocks after this one.
    let minTail = 0;
    for (let t = j + 1; t < k; t++) minTail += clue[t] + 1;
    for (let s = from; s + len + minTail <= L; s++) {
      if (s > from && line[s - 1] === FILLED) break;
      let bad = false;
      for (let i = 0; i < s; i++) if (i >= from && line[i] === FILLED) bad = true;
      if (bad) continue;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) bad = true;
      if (bad) continue;
      if (s + len < L && j < k - 1 && line[s + len] === FILLED) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
    }
  };
  rec(0, 0);
  return out;
}

/** Write one placement (block starts) onto a line of `grid`. */
function applyPlacement(grid, W, isRow, index, clue, starts) {
  const L = isRow ? W : grid.length / W;
  for (let i = 0; i < L; i++) {
    const cell = isRow ? index * W + i : i * W + index;
    grid[cell] = EMPTY;
  }
  for (let j = 0; j < clue.length; j++) {
    for (let i = starts[j]; i < starts[j] + clue[j]; i++) {
      const cell = isRow ? index * W + i : i * W + index;
      grid[cell] = FILLED;
    }
  }
}

/**
 * The line to branch on: the row or column with the fewest consistent
 * placements (at least 2), with its placements enumerated when there are
 * few; otherwise the search branches on a single cell of that line.
 * Answers null when the grid is already fully known.
 */
function pickBranch(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  let best = null;
  const consider = (isRow, index, line, clue) => {
    let unknown = 0;
    for (const c of line) if (c === UNKNOWN) unknown++;
    if (unknown === 0) return;
    const count = countPlacements(line, clue, MAX_PLACEMENTS);
    if (count < 2) return;
    if (!best || count < best.count) {
      best = { isRow, index, clue, count, line: line.slice() };
      if (count === 2) return 'done';
    }
    return undefined;
  };
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    if (consider(true, y, rowBuf, rows[y]) === 'done') break;
  }
  if (!best || best.count > 2) {
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (consider(false, x, colBuf, cols[x]) === 'done') break;
    }
  }
  if (!best) return null;
  if (best.count <= MAX_PLACEMENTS) {
    best.placements = enumPlacements(best.line, best.clue);
  }
  return best;
}

/**
 * Depth-first search for one solution of `puzzle`, within the work budget.
 * Probing runs first (it is what settles the mid-size puzzles); then the
 * search branches on whole line placements where a line has few, and on a
 * single cell otherwise. Answers the solved grid, or null when the budget
 * ran out (the caller then answers with the best partial grid it kept).
 */
function search(puzzle, budget, best) {
  const start = new Int8Array(puzzle.width * puzzle.height);
  const probeBudget = Math.min(budget, work + PROBE_WORK);
  const probed = probe(puzzle, start, probeBudget);
  if (probed === 'solved') return start;
  if (probed === 'contradiction') return null;
  const { width: W, height: H } = puzzle;
  const visit = (grid, dirtyRows, dirtyCols) => {
    if (work > budget) return null;
    const status = propagate(puzzle, grid, budget, dirtyRows, dirtyCols);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || work > budget) return null;
    // Keep the most-filled partial grid, so a budget cut still answers.
    let known = 0;
    for (const c of grid) if (c !== UNKNOWN) known++;
    if (known > best.known) {
      best.known = known;
      best.grid.set(grid);
    }
    const branch = pickBranch(puzzle, grid);
    if (!branch) return null;
    if (branch.placements) {
      for (const starts of branch.placements) {
        const g = grid.slice();
        applyPlacement(g, W, branch.isRow, branch.index, branch.clue, starts);
        // The placed line is settled; only the crossing lines can move.
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (branch.isRow) {
          dr[branch.index] = 1;
          dc.fill(1);
        } else {
          dc[branch.index] = 1;
          dr.fill(1);
        }
        const sol = visit(g, dr, dc);
        if (sol) return sol;
        if (work > budget) return null;
      }
      return null;
    }
    // Too many placements to list: branch on the first unknown cell of the
    // line instead, filled first (the planted grids run about half full).
    let cell = -1;
    if (branch.isRow) {
      for (let x = 0; x < W; x++) {
        if (grid[branch.index * W + x] === UNKNOWN) {
          cell = branch.index * W + x;
          break;
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + branch.index] === UNKNOWN) {
          cell = y * W + branch.index;
          break;
        }
      }
    }
    if (cell < 0) return null;
    const y = (cell / W) | 0;
    const x = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[y] = 1;
      dc[x] = 1;
      const sol = visit(g, dr, dc);
      if (sol) return sol;
      if (work > budget) return null;
    }
    return null;
  };
  return visit(start, null, null);
}

/** Parse puzzle.txt: "<W> <H>", then H row clues, then W column clues. */
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s === '0' ? [] : s.split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y].trim()));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x].trim()));
  return makePuzzle(width, height, rows, cols);
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  let budgetLeft = TOTAL_WORK;
  for (const { id, puzzle } of puzzles) {
    const cells = puzzle.width * puzzle.height;
    // This puzzle's share of the remaining budget: small puzzles need
    // almost nothing, mid-size ones need room to probe and search, and
    // the largest ones get a capped attempt each. Whatever a puzzle does
    // not spend rolls over to the puzzles after it.
    const tierCap = cells <= 900 ? 5000 : cells <= 2600 ? 150000 : 40000;
    const budget = work + Math.min(tierCap, budgetLeft);
    const best = { known: -1, grid: new Int8Array(cells) };
    const solved = search(puzzle, budget, best);
    const grid = solved ?? best.grid;
    const rows = [];
    for (let y = 0; y < puzzle.height; y++) {
      let line = '';
      for (let x = 0; x < puzzle.width; x++) {
        line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      rows.push(line);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
    budgetLeft = TOTAL_WORK - work;
  }
}

main();
