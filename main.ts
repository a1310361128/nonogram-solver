// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
//
// Own implementation, written from first principles:
//   - a dynamic-programming line solver (forward/backward tables over a padded
//     line) that finds every forced cell of a row or column,
//   - propagation of forced cells to a fixed point over all rows and columns,
//   - depth-first search that branches on the placements of the most
//     constrained line (falling back to a single-cell branch when a line has
//     too many placements to enumerate), with full backtracking.
//
// Deterministic by construction: no randomness, no wall-clock decisions, no
// Date/Math.random anywhere; every budget is a node count, so two runs write
// the same bytes. A puzzle that exhausts its node budget is answered with
// its partial grid (unknown cells empty): a valid answer worth no points,
// the same behaviour as the house baseline.
//
// Usage (as the competition runs it): node /bot/main.ts, with
// MAKEFUN_INPUT_DIR (default /input) holding i001..i010/puzzle.txt and
// MAKEFUN_OUTPUT_DIR (default /output) receiving i001..i010/solution.txt.
// Local test: MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(' ').map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Line analysis.
//
// A line has length n, clues c[0..k-1] and known cells (UNKNOWN/FILLED/EMPTY).
// We analyse it on a padded line of length n+1 whose last cell is forced
// EMPTY, so every valid completion ends on a clean boundary.
//
//   P[i][j]: the prefix [0,i) can be completed with the first j blocks
//            (no constraint on cell i-1: the last block may end at i-1).
//   Q[i][j]: the prefix [0,i) can be completed with the first j blocks and
//            ends on a clean boundary (cell i-1 empty, or i == 0).
//   S[i][j]: the suffix [i,n+1) can be completed with blocks j..k-1.
//   C[i][j]: the number of ways to complete the suffix [i,n+1) with blocks
//            j..k-1 (capped at BIG).
//
// From these, a cell can be EMPTY iff some j has P[i][j] and S[i+1][j] (and
// it is not already known filled); it can be FILLED iff some block placed
// over it is feasible, with the prefix before the block on a clean boundary
// (Q), so the separator before the block is empty. A cell that can be only
// one of the two is forced. The line is solvable iff P[n+1][k].
// ---------------------------------------------------------------------------

const BIG = 1_000_000_000;
const MAXN = 72; // padded line length, max
const MAXK = 40; // blocks per line, max, plus one
const STRIDE = MAXK + 1;
const scratchP = new Uint8Array((MAXN + 1) * STRIDE);
const scratchQ = new Uint8Array((MAXN + 1) * STRIDE);
const scratchS = new Uint8Array((MAXN + 1) * STRIDE);
const scratchC = new Float64Array((MAXN + 1) * STRIDE);
const scratchPC = new Float64Array((MAXN + 1) * STRIDE);
const scratchQC = new Float64Array((MAXN + 1) * STRIDE);
const scratchSC = new Float64Array((MAXN + 1) * STRIDE);

interface LineInfo {
  solvable: boolean;
  forced: Int8Array; // 0 unknown, 1 filled, 2 empty (meaningful only if solvable)
  count: number; // number of completions, capped at BIG
}

// Fills the scratch tables for a line. wantForced builds P/Q/S (for forced
// cells); wantCount builds C (for the number of completions). At least one
// of the two must be true.
function lineTables(
  n: number,
  clues: number[],
  cells: Int8Array,
  wantForced: boolean,
  wantCount: boolean,
): void {
  const k = clues.length;
  const N = n + 1; // padded length; virtual cell n is EMPTY
  const cell = (i: number): number => (i < n ? cells[i]! : EMPTY);

  const preF = new Int32Array(N + 1);
  const preE = new Int32Array(N + 1);
  for (let i = 0; i < N; i++) {
    preF[i + 1] = preF[i]! + (cell(i) === FILLED ? 1 : 0);
    preE[i + 1] = preE[i]! + (cell(i) === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => preF[b]! - preF[a]! === 0;
  const noEmpty = (a: number, b: number): boolean => preE[b]! - preE[a]! === 0;
  void noFilled;

  if (wantForced) {
    const P = scratchP;
    const Q = scratchQ;
    const S = scratchS;
    const at = (i: number, j: number): number => i * STRIDE + j;
    for (let i = 0; i <= N; i++) {
      for (let j = 0; j <= k; j++) {
        P[at(i, j)] = 0;
        Q[at(i, j)] = 0;
        S[at(i, j)] = 0;
      }
    }
    P[at(0, 0)] = 1;
    Q[at(0, 0)] = 1;
    for (let i = 1; i <= N; i++) {
      P[at(i, 0)] = P[at(i - 1, 0)]! === 1 && cell(i - 1) !== FILLED ? 1 : 0;
      Q[at(i, 0)] = Q[at(i - 1, 0)]! === 1 && cell(i - 1) !== FILLED ? 1 : 0;
      for (let j = 1; j <= k; j++) {
        let okP = P[at(i - 1, j)]! === 1 && cell(i - 1) !== FILLED;
        if (!okP) {
          const s = i - clues[j - 1]!;
          if (
            s >= 0 &&
            noEmpty(s, i) &&
            (s === 0 ? j === 1 : cell(s - 1) !== FILLED && P[at(s - 1, j - 1)]! === 1)
          ) {
            okP = true;
          }
        }
        P[at(i, j)] = okP ? 1 : 0;
        let okQ = Q[at(i - 1, j)]! === 1 && cell(i - 1) !== FILLED;
        if (!okQ) {
          const s = i - 1 - clues[j - 1]!;
          if (
            s >= 0 &&
            Q[at(s, j - 1)]! === 1 &&
            noEmpty(s, i - 1) &&
            cell(i - 1) !== FILLED
          ) {
            okQ = true;
          }
        }
        Q[at(i, j)] = okQ ? 1 : 0;
      }
    }
    S[at(N, k)] = 1;
    for (let i = N - 1; i >= 0; i--) {
      S[at(i, k)] = S[at(i + 1, k)]! === 1 && cell(i) !== FILLED ? 1 : 0;
      for (let j = k - 1; j >= 0; j--) {
        let ok = S[at(i + 1, j)]! === 1 && cell(i) !== FILLED;
        if (!ok) {
          const e = i + clues[j]!;
          if (e <= n && noEmpty(i, e)) {
            if (e === n) ok = S[at(N, j + 1)]! === 1;
            else ok = cell(e) !== FILLED && S[at(e + 1, j + 1)]! === 1;
          }
        }
        S[at(i, j)] = ok ? 1 : 0;
      }
    }
  }

  if (wantCount) {
    const C = scratchC;
    const at = (i: number, j: number): number => i * STRIDE + j;
    for (let i = 0; i <= N; i++) {
      for (let j = 0; j <= k; j++) C[at(i, j)] = 0;
    }
    C[at(N, k)] = 1;
    for (let i = N - 1; i >= 0; i--) {
      C[at(i, k)] = cell(i) !== FILLED ? C[at(i + 1, k)]! : 0;
      for (let j = k - 1; j >= 0; j--) {
        let c = cell(i) !== FILLED ? C[at(i + 1, j)]! : 0;
        const e = i + clues[j]!;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) c += C[at(N, j + 1)]!;
          else if (cell(e) !== FILLED) c += C[at(e + 1, j + 1)]!;
        }
        C[at(i, j)] = Math.min(c, BIG);
      }
    }
  }
}

// Forced cells of a line (and whether it is solvable). Builds P/Q/S only.
function analyzeLine(n: number, clues: number[], cells: Int8Array): LineInfo {
  const k = clues.length;
  const N = n + 1;
  const cell = (i: number): number => (i < n ? cells[i]! : EMPTY);
  lineTables(n, clues, cells, true, false);
  const at = (i: number, j: number): number => i * STRIDE + j;
  const P = scratchP;
  const Q = scratchQ;
  const S = scratchS;

  const preE = new Int32Array(N + 1);
  for (let i = 0; i < N; i++) preE[i + 1] = preE[i]! + (cell(i) === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => preE[b]! - preE[a]! === 0;

  const solvable = P[at(N, k)]! === 1;
  const forced = new Int8Array(n);
  if (solvable) {
    for (let i = 0; i < n; i++) {
      // Empty is possible iff the prefix before i and the suffix after i
      // can both be completed with the same number of blocks, and the cell
      // itself is not already known filled. (P, not Q: the block before i
      // may end exactly at i-1.)
      let emptyPossible = cell(i) !== FILLED;
      if (emptyPossible) {
        emptyPossible = false;
        for (let j = 0; j <= k; j++) {
          if (P[at(i, j)]! === 1 && S[at(i + 1, j)]! === 1) {
            emptyPossible = true;
            break;
          }
        }
      }
      if (!emptyPossible) {
        forced[i] = FILLED;
        continue;
      }
      // Filled is possible iff some block placed over i is feasible: the
      // prefix before it must end on a clean boundary (Q), so the
      // separator before the block is empty.
      let fillPossible = false;
      for (let b = 0; b < k && !fillPossible; b++) {
        const len = clues[b]!;
        for (let s = Math.max(0, i - len + 1); s <= i; s++) {
          const e = s + len;
          if (e > n || Q[at(s, b)]! !== 1 || !noEmpty(s, e)) continue;
          if (e === n) {
            if (S[at(N, b + 1)]! === 1) fillPossible = true;
          } else if (cell(e) !== FILLED && S[at(e + 1, b + 1)]! === 1) {
            fillPossible = true;
          }
          if (fillPossible) break;
        }
      }
      if (!fillPossible) forced[i] = EMPTY;
    }
  }
  return { solvable, forced, count: 0 };
}

// Number of completions of a line, capped at BIG. Builds C only.
function countLine(n: number, clues: number[], cells: Int8Array): number {
  lineTables(n, clues, cells, false, true);
  return scratchC[0 * STRIDE + 0]!;
}

// For every cell of a line, how many completions have it FILLED and how many
// have it EMPTY (capped at BIG), from exact counting DP tables:
//   PC[i][j]: ways to complete the prefix [0,i) with the first j blocks.
//   QC[i][j]: ways to complete the prefix [0,i) with the first j blocks,
//             ending on a clean boundary (cell i-1 empty, or i == 0).
//   SC[i][j]: ways to complete the suffix [i,n+1) with blocks j..k-1.
// fill[i] + empty[i] equals the line's completion count for every cell.
function splitCounts(
  n: number,
  clues: number[],
  cells: Int8Array,
): { fill: Float64Array; empty: Float64Array; total: number } {
  const k = clues.length;
  const N = n + 1;
  const cell = (i: number): number => (i < n ? cells[i]! : EMPTY);
  const preE = new Int32Array(N + 1);
  for (let i = 0; i < N; i++) preE[i + 1] = preE[i]! + (cell(i) === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => preE[b]! - preE[a]! === 0;
  const at = (i: number, j: number): number => i * STRIDE + j;
  const PC = scratchPC;
  const QC = scratchQC;
  const SC = scratchSC;
  for (let i = 0; i <= N; i++) {
    for (let j = 0; j <= k; j++) {
      PC[at(i, j)] = 0;
      QC[at(i, j)] = 0;
      SC[at(i, j)] = 0;
    }
  }
  PC[at(0, 0)] = 1;
  QC[at(0, 0)] = 1;
  for (let i = 1; i <= N; i++) {
    PC[at(i, 0)] = cell(i - 1) !== FILLED ? PC[at(i - 1, 0)]! : 0;
    QC[at(i, 0)] = cell(i - 1) !== FILLED ? QC[at(i - 1, 0)]! : 0;
    for (let j = 1; j <= k; j++) {
      let pc = cell(i - 1) !== FILLED ? PC[at(i - 1, j)]! : 0;
      const s = i - clues[j - 1]!;
      if (s >= 0 && noEmpty(s, i)) {
        pc += s === 0 ? (j === 1 ? 1 : 0) : cell(s - 1) !== FILLED ? PC[at(s - 1, j - 1)]! : 0;
      }
      PC[at(i, j)] = Math.min(pc, BIG);
      let qc = cell(i - 1) !== FILLED ? QC[at(i - 1, j)]! : 0;
      const sq = i - 1 - clues[j - 1]!;
      if (sq >= 0 && QC[at(sq, j - 1)]! > 0 && noEmpty(sq, i - 1) && cell(i - 1) !== FILLED) {
        qc += QC[at(sq, j - 1)]!;
      }
      QC[at(i, j)] = Math.min(qc, BIG);
    }
  }
  SC[at(N, k)] = 1;
  for (let i = N - 1; i >= 0; i--) {
    SC[at(i, k)] = cell(i) !== FILLED ? SC[at(i + 1, k)]! : 0;
    for (let j = k - 1; j >= 0; j--) {
      let sc = cell(i) !== FILLED ? SC[at(i + 1, j)]! : 0;
      const e = i + clues[j]!;
      if (e <= n && noEmpty(i, e)) {
        if (e === n) sc += SC[at(N, j + 1)]!;
        else if (cell(e) !== FILLED) sc += SC[at(e + 1, j + 1)]!;
      }
      SC[at(i, j)] = Math.min(sc, BIG);
    }
  }
  const total = SC[at(0, 0)]!;
  const fill = new Float64Array(n);
  const empty = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let e = 0;
    for (let j = 0; j <= k; j++) e += PC[at(i, j)]! * SC[at(i + 1, j)]!;
    empty[i] = Math.min(e, BIG);
    let f = 0;
    for (let b = 0; b < k; b++) {
      const len = clues[b]!;
      for (let s = Math.max(0, i - len + 1); s <= i; s++) {
        const ee = s + len;
        if (ee > n || QC[at(s, b)]! === 0 || !noEmpty(s, ee)) continue;
        if (ee === n) f += QC[at(s, b)]! * SC[at(N, b + 1)]!;
        else if (cell(ee) !== FILLED) f += QC[at(s, b)]! * SC[at(ee + 1, b + 1)]!;
        if (f >= BIG) break;
      }
      if (f >= BIG) break;
    }
    fill[i] = Math.min(f, BIG);
  }
  return { fill, empty, total };
}

// Enumerate every completion of a line (as full cell assignments), up to
// `limit` of them. Returns the placements and whether enumeration was cut
// short. Placements come out in a fixed order: empty cell first, then a
// block, scanning left to right.
function enumeratePlacements(
  n: number,
  clues: number[],
  cells: Int8Array,
  limit: number,
): { placements: Int8Array[]; truncated: boolean } {
  const k = clues.length;
  const placements: Int8Array[] = [];
  let truncated = false;
  const cur = new Int8Array(n);
  const noEmpty = (a: number, b: number): boolean => {
    for (let i = a; i < b; i++) if (cells[i] === EMPTY) return false;
    return true;
  };
  const gen = (pos: number, b: number): void => {
    if (placements.length >= limit) {
      truncated = true;
      return;
    }
    if (b === k) {
      for (let i = pos; i < n; i++) if (cells[i] === FILLED) return;
      for (let i = pos; i < n; i++) cur[i] = EMPTY;
      placements.push(cur.slice());
      return;
    }
    if (pos >= n) return;
    // Option A: cell pos empty.
    if (cells[pos] !== FILLED) {
      cur[pos] = EMPTY;
      gen(pos + 1, b);
      if (truncated) return;
    }
    // Option B: block b starts at pos.
    const e = pos + clues[b]!;
    if (e <= n && noEmpty(pos, e)) {
      for (let i = pos; i < e; i++) cur[i] = FILLED;
      if (e === n) {
        if (b + 1 === k) placements.push(cur.slice());
      } else if (cells[e] !== FILLED) {
        cur[e] = EMPTY;
        gen(e + 1, b + 1);
      }
    }
  };
  gen(0, 0);
  return { placements, truncated };
}

// ---------------------------------------------------------------------------
// Propagation over the whole grid.
// ---------------------------------------------------------------------------

type PropResult = 'solved' | 'stuck' | 'contradiction';

function lineCells(
  puzzle: Puzzle,
  grid: Int8Array,
  isRow: boolean,
  idx: number,
  out: Int8Array,
): void {
  if (isRow) {
    const base = idx * puzzle.width;
    for (let x = 0; x < puzzle.width; x++) out[x] = grid[base + x]!;
  } else {
    for (let y = 0; y < puzzle.height; y++) out[y] = grid[y * puzzle.width + idx]!;
  }
}

function applyLine(
  puzzle: Puzzle,
  grid: Int8Array,
  isRow: boolean,
  idx: number,
  vals: Int8Array,
): number[] {
  // Writes vals into the grid where the grid is UNKNOWN; returns the cells
  // that changed, as flat indices.
  const changed: number[] = [];
  if (isRow) {
    const base = idx * puzzle.width;
    for (let x = 0; x < puzzle.width; x++) {
      if (vals[x] !== UNKNOWN && grid[base + x] === UNKNOWN) {
        grid[base + x] = vals[x]!;
        changed.push(base + x);
      }
    }
  } else {
    for (let y = 0; y < puzzle.height; y++) {
      const at = y * puzzle.width + idx;
      if (vals[y] !== UNKNOWN && grid[at] === UNKNOWN) {
        grid[at] = vals[y]!;
        changed.push(at);
      }
    }
  }
  return changed;
}

function propagate(puzzle: Puzzle, grid: Int8Array): PropResult {
  const W = puzzle.width;
  const H = puzzle.height;
  const totalLines = H + W;
  const inQueue = new Uint8Array(totalLines);
  const queue: number[] = [];
  for (let l = 0; l < totalLines; l++) {
    queue.push(l);
    inQueue[l] = 1;
  }
  const buf = new Int8Array(Math.max(W, H));
  let head = 0;
  while (head < queue.length) {
    const line = queue[head++]!;
    inQueue[line] = 0;
    const isRow = line < H;
    const idx = isRow ? line : line - H;
    const n = isRow ? W : H;
    const clues = isRow ? puzzle.rows[idx]! : puzzle.cols[idx]!;
    lineCells(puzzle, grid, isRow, idx, buf);
    const info = analyzeLine(n, clues, buf.subarray(0, n));
    if (!info.solvable) return 'contradiction';
    const changed = applyLine(puzzle, grid, isRow, idx, info.forced);
    for (const at of changed) {
      const y = Math.floor(at / W);
      const x = at % W;
      const cross = isRow ? H + x : y;
      if (!inQueue[cross]) {
        queue.push(cross);
        inQueue[cross] = 1;
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// ---------------------------------------------------------------------------
// Search: propagation + branching on the most constrained line.
// ---------------------------------------------------------------------------

const PLACEMENT_BRANCH_LIMIT = 64;

interface SearchState {
  nodes: number; // search nodes spent on the current puzzle
  budget: number; // node budget for the current puzzle
}

function search(puzzle: Puzzle, grid: Int8Array, st: SearchState): boolean {
  const r = propagate(puzzle, grid);
  if (r === 'solved') return true;
  if (r === 'contradiction') return false;
  if (st.nodes >= st.budget) return false;
  st.nodes++;

  const W = puzzle.width;
  const H = puzzle.height;
  const buf = new Int8Array(Math.max(W, H));

  // Find the undetermined line with the fewest completions (count only).
  let bestIsRow = true;
  let bestIdx = 0;
  let bestCount = Number.POSITIVE_INFINITY;
  let bestN = 0;
  for (let y = 0; y < H; y++) {
    lineCells(puzzle, grid, true, y, buf);
    let unknown = false;
    for (let x = 0; x < W; x++) if (buf[x] === UNKNOWN) { unknown = true; break; }
    if (!unknown) continue;
    const c = countLine(W, puzzle.rows[y]!, buf.subarray(0, W));
    if (c < bestCount) {
      bestCount = c;
      bestIsRow = true;
      bestIdx = y;
      bestN = W;
    }
  }
  for (let x = 0; x < W; x++) {
    lineCells(puzzle, grid, false, x, buf);
    let unknown = false;
    for (let y = 0; y < H; y++) if (buf[y] === UNKNOWN) { unknown = true; break; }
    if (!unknown) continue;
    const c = countLine(H, puzzle.cols[x]!, buf.subarray(0, H));
    if (c < bestCount) {
      bestCount = c;
      bestIsRow = false;
      bestIdx = x;
      bestN = H;
    }
  }
  if (bestCount === Number.POSITIVE_INFINITY) return false; // should not happen

  const clues = bestIsRow ? puzzle.rows[bestIdx]! : puzzle.cols[bestIdx]!;
  lineCells(puzzle, grid, bestIsRow, bestIdx, buf);
  const line = buf.subarray(0, bestN).slice();

  if (bestCount <= PLACEMENT_BRANCH_LIMIT) {
    const { placements } = enumeratePlacements(bestN, clues, line, PLACEMENT_BRANCH_LIMIT);
    for (const p of placements) {
      const saved = grid.slice();
      applyLine(puzzle, grid, bestIsRow, bestIdx, p);
      if (search(puzzle, grid, st)) return true;
      grid.set(saved);
      if (st.nodes >= st.budget) return false;
    }
    return false;
  }

  // Too many placements to enumerate: branch on the most balanced unknown
  // cell of the line (the one whose filled/empty split is closest to even,
  // so either value prunes about half the line's completions), trying the
  // majority value first.
  const split = splitCounts(bestN, clues, line);
  let cellAt = -1;
  let bestBal = -1;
  let bestFirst = FILLED;
  for (let i = 0; i < bestN; i++) {
    if (line[i] !== UNKNOWN) continue;
    const f = split.fill[i]!;
    const e = split.empty[i]!;
    const bal = Math.min(f, e);
    if (bal > bestBal) {
      bestBal = bal;
      cellAt = i;
      bestFirst = f >= e ? FILLED : EMPTY;
    }
  }
  if (cellAt < 0) return false;
  const at = bestIsRow ? bestIdx * W + cellAt : cellAt * W + bestIdx;
  const order = bestFirst === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const saved = grid.slice();
    grid[at] = v;
    if (search(puzzle, grid, st)) return true;
    grid.set(saved);
    if (st.nodes >= st.budget) return false;
  }
  return false;
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

// Node budget per puzzle, by size. Count-based, never time, so two runs
// write the same bytes. The small tiers (<=30 a side) are solved by a few
// nodes of search, so they get a generous cap as a safety net; the big
// tiers are random dense grids that exact search cannot crack in the wall
// budget, so they get a small cap and fail fast (a partial grid, 0 points,
// same as the house baseline's answer there). Overridable for calibration:
// MAKEFUN_NODE_BUDGET multiplies every cap.
const NODE_BUDGET_SCALE = Number(process.env.MAKEFUN_NODE_BUDGET ?? 1);
function nodeCap(puzzle: Puzzle): number {
  const side = Math.max(puzzle.width, puzzle.height);
  const base = side <= 30 ? 5000 : side <= 50 ? 100 : 50;
  return Math.floor(base * NODE_BUDGET_SCALE);
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

const ids = readdirSync(I).sort();
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const cap = nodeCap(puzzle);
  const st: SearchState = { nodes: 0, budget: cap };
  const t0 = DEBUG ? Date.now() : 0;
  const solved = search(puzzle, grid, st);
  if (DEBUG) {
    console.error(
      `${id}: ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${st.nodes} ` +
        `ms=${Date.now() - t0} cap=${cap}`,
    );
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
