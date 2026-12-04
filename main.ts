// Nonogram solver: exact DP line solving + queue propagation +
// failed-literal (consensus) probing + placement DFS.
//
// Deterministic by construction: every search is budgeted by counted work
// units, never by wall clock. No Date, no randomness, no environment reads
// beyond the input/output directory paths (fixed per run). Two executions
// on the same set therefore write byte-identical outputs.
//
// Method
// ------
// A line (one row or column) is solved exactly with forward/backward
// placement reachability: F[i][b] says the first b blocks fit inside cells
// [0, i) ending in a gap; the reversed table gives the same from the right.
// A cell is forced filled iff some valid block placement covers it and no
// valid placement leaves it empty (and vice versa). Propagation queues
// lines whose cells changed until fixpoint. When propagation stalls,
// probing tries each unknown cell both ways (most-constrained lines
// first): a value that contradicts propagation is ruled out for real.
// Whatever probing cannot finish falls to DFS on the most-constrained
// line, branching filled-first. All phases share one per-puzzle step
// budget, so a hard puzzle can never eat the 60 s wall for the set.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell values: -1 unknown, 0 empty, 1 filled.
type Grid = Int8Array;

interface Puzzle {
  w: number;
  h: number;
  rowClues: number[][];
  colClues: number[][];
  grid: Grid;
}

// ---------------------------------------------------------------------------
// Step budgets. One step unit is charged per line-solve as
// (line length + 1) * (block count + 1), i.e. the size of its DP tables, so
// budgets track real work and stay machine-independent.
// ---------------------------------------------------------------------------
let puzzleSteps = 0;
let puzzleBudget = 0;
function overBudget(): boolean {
  return puzzleSteps >= puzzleBudget;
}
function charge(n: number, k: number): void {
  puzzleSteps += (n + 1) * (k + 1);
}

// ---------------------------------------------------------------------------
// Exact line solver.
// ---------------------------------------------------------------------------

// Forward reachability table for one line. cells[i] is -1/0/1; cell n is a
// virtual always-empty cell, so a block ending at the line's end still gets
// its mandatory separator. F[i * (k+1) + b] = 1 iff the first b blocks can
// be placed inside cells [0, i) with cell i-1 empty (or i == 0).
function forwardTable(cells: Int8Array, clues: number[]): Uint8Array {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const F = new Uint8Array((n + 2) * W);
  // bad[i] = number of known-empty cells among cells[0..i).
  const bad = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (cells[i] === 0 ? 1 : 0);
  const emptyable = (i: number): boolean => i >= n || cells[i] !== 1;
  F[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      if (!F[i * W + b]) continue;
      // Extend the trailing gap by one empty cell.
      if (emptyable(i)) F[(i + 1) * W + b] = 1;
      // Place block b starting at i, followed by its separator cell.
      if (b < k) {
        const L = clues[b];
        const j = i + L;
        if (j <= n && bad[j] - bad[i] === 0 && emptyable(j)) {
          F[(j + 1) * W + (b + 1)] = 1;
        }
      }
    }
  }
  return F;
}

// Solve one line exactly. Returns the forced values (-1 unknown, 0, 1) for
// every position, or null when no placement is consistent with the known
// cells. A cell is forced filled iff a valid placement covers it and none
// leaves it empty; forced empty iff the reverse holds.
function solveLine(clues: number[], cells: Int8Array): Int8Array | null {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const F = forwardTable(cells, clues);
  if (!F[(n + 1) * W + k]) return null;
  // Suffix reachability via the reversed line: B(i, b) = F_rev[n+1-i][k-b]
  // says blocks b..k-1 fit inside cells [i, n) with cell i-1 empty.
  const rcells = new Int8Array(n);
  for (let i = 0; i < n; i++) rcells[i] = cells[n - 1 - i];
  const R = forwardTable(rcells, clues.slice().reverse());
  const B = (i: number, b: number): number => R[(n + 1 - i) * W + (k - b)];
  const bad = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (cells[i] === 0 ? 1 : 0);
  const emptyable = (i: number): boolean => i >= n || cells[i] !== 1;

  // filledPossible[p]: some valid placement covers p. Mark every valid
  // block placement's range with a difference array.
  const diff = new Int16Array(n + 1);
  for (let b = 0; b < k; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      if (!F[s * W + b]) continue;
      const j = s + L;
      if (bad[j] - bad[s] !== 0) continue;
      if (!emptyable(j)) continue;
      if (!B(j + 1, b + 1)) continue;
      diff[s]++;
      diff[j]--;
    }
  }
  const fillPoss = new Uint8Array(n);
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    fillPoss[p] = run > 0 ? 1 : 0;
  }
  // emptyPossible[p]: some valid placement leaves p empty, i.e. b blocks
  // fit before p (the prefix state F[p+1][b] already asserts p itself is
  // an empty cell) and the rest fit after p.
  const out = new Int8Array(n).fill(-1);
  for (let p = 0; p < n; p++) {
    let emptyPoss = 0;
    for (let b = 0; b <= k; b++) {
      if (F[(p + 1) * W + b] && B(p + 1, b)) {
        emptyPoss = 1;
        break;
      }
    }
    if (fillPoss[p] && !emptyPoss) out[p] = 1;
    else if (emptyPoss && !fillPoss[p]) out[p] = 0;
    else if (!fillPoss[p] && !emptyPoss) return null;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Propagation. Lines are numbered 0..h-1 (rows) then h..h+w-1 (columns).
// Returns 0 fixpoint, 1 contradiction, 2 budget exhausted.
// When seedAll is false, only the given line ids start in the queue (used
// after a single cell assignment, so probes stay cheap).
// ---------------------------------------------------------------------------
function propagate(puz: Puzzle, seedAll: boolean, seeds?: number[]): number {
  const { w, h, grid } = puz;
  const q: number[] = [];
  const inQ = new Uint8Array(h + w);
  const push = (id: number): void => {
    if (!inQ[id]) {
      inQ[id] = 1;
      q.push(id);
    }
  };
  if (seedAll) {
    for (let i = 0; i < h + w; i++) push(i);
  } else if (seeds) {
    for (const s of seeds) push(s);
  }
  let head = 0;
  const line = new Int8Array(Math.max(w, h));
  while (head < q.length) {
    if (overBudget()) return 2;
    const id = q[head++];
    inQ[id] = 0;
    const isRow = id < h;
    const idx = isRow ? id : id - h;
    const clues = isRow ? puz.rowClues[idx] : puz.colClues[idx];
    const n = isRow ? w : h;
    if (isRow) {
      for (let c = 0; c < w; c++) line[c] = grid[idx * w + c];
    } else {
      for (let r = 0; r < h; r++) line[r] = grid[r * w + idx];
    }
    charge(n, clues.length);
    const forced = solveLine(clues, line.subarray(0, n));
    if (forced === null) return 1;
    for (let p = 0; p < n; p++) {
      const v = forced[p];
      if (v === -1) continue;
      const gi = isRow ? idx * w + p : p * w + idx;
      const cur = grid[gi];
      if (cur === -1) {
        grid[gi] = v;
        push(isRow ? h + p : p);
      } else if (cur !== v) {
        return 1;
      }
    }
  }
  return 0;
}

function isSolved(puz: Puzzle): boolean {
  const g = puz.grid;
  for (let i = 0; i < g.length; i++) if (g[i] === -1) return false;
  return true;
}

// Try assigning value v to cell gi on a scratch copy; propagate from that
// cell's row and column. Returns 0 consistent, 1 contradiction,
// 2 budget exhausted.
function tryValue(puz: Puzzle, gi: number, v: number): number {
  const { w, h } = puz;
  const saved = puz.grid;
  const scratch = saved.slice();
  scratch[gi] = v;
  puz.grid = scratch;
  const r = (gi / w) | 0;
  const c = gi % w;
  const st = propagate(puz, false, [r, h + c]);
  puz.grid = saved;
  return st;
}

// One full probing pass: every unknown cell is tried both ways, visiting
// the most-constrained lines first (fewest unknowns in the tighter of the
// cell's row/column). A value that contradicts propagation is ruled out
// for real. Returns 0 no change, 1 changed, 2 budget exhausted,
// 3 contradiction in the main grid (cannot happen: it was consistent).
function probePass(puz: Puzzle): number {
  const { w, h, grid } = puz;
  const rowUnk = new Int16Array(h);
  const colUnk = new Int16Array(w);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] === -1) {
        rowUnk[r]++;
        colUnk[c]++;
      }
    }
  }
  const cells: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) cells.push(i);
  cells.sort((a, b) => {
    const ar = (a / w) | 0;
    const ac = a % w;
    const br = (b / w) | 0;
    const bc = b % w;
    const sa = Math.min(rowUnk[ar], colUnk[ac]);
    const sb = Math.min(rowUnk[br], colUnk[bc]);
    return sa - sb || a - b;
  });
  let changed = false;
  for (const gi of cells) {
    if (overBudget()) return 2;
    if (grid[gi] !== -1) continue;
    const r = (gi / w) | 0;
    const c = gi % w;
    const t1 = tryValue(puz, gi, 1);
    if (t1 === 1) {
      grid[gi] = 0;
      changed = true;
      const s = propagate(puz, false, [r, h + c]);
      if (s === 1) return 3;
      if (s === 2) return 2;
      continue;
    }
    if (t1 === 2) return 2;
    const t0 = tryValue(puz, gi, 0);
    if (t0 === 1) {
      grid[gi] = 1;
      changed = true;
      const s = propagate(puz, false, [r, h + c]);
      if (s === 1) return 3;
      if (s === 2) return 2;
      continue;
    }
    if (t0 === 2) return 2;
  }
  return changed ? 1 : 0;
}

// Pick the branching cell: the first unknown cell of the line (row or
// column) with the fewest unknowns. Returns -1 when the grid is solved.
function pickBranch(puz: Puzzle): number {
  const { w, h, grid } = puz;
  let bestLine = -1;
  let bestUnk = 1 << 30;
  for (let r = 0; r < h; r++) {
    let u = 0;
    for (let c = 0; c < w; c++) if (grid[r * w + c] === -1) u++;
    if (u > 0 && u < bestUnk) {
      bestUnk = u;
      bestLine = r;
    }
  }
  for (let c = 0; c < w; c++) {
    let u = 0;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === -1) u++;
    if (u > 0 && u < bestUnk) {
      bestUnk = u;
      bestLine = h + c;
    }
  }
  if (bestLine === -1) return -1;
  if (bestLine < h) {
    const r = bestLine;
    for (let c = 0; c < w; c++) if (grid[r * w + c] === -1) return r * w + c;
  } else {
    const c = bestLine - h;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === -1) return r * w + c;
  }
  return -1;
}

// Depth-first search with propagation at each node. Branch filled first:
// planted grids are dense, so a filled guess is the likelier one.
// Returns 0 solved, 1 unsatisfiable under this branch, 2 budget exhausted.
function dfs(puz: Puzzle, depth: number): number {
  if (overBudget() || depth > 600) return 2;
  const cell = pickBranch(puz);
  if (cell === -1) return 0;
  const { w, h } = puz;
  const r = (cell / w) | 0;
  const c = cell % w;
  for (const v of [1, 0]) {
    if (overBudget()) return 2;
    const saved = puz.grid.slice();
    puz.grid[cell] = v;
    const s = propagate(puz, false, [r, h + c]);
    if (s === 1) {
      puz.grid = saved;
      continue;
    }
    if (s === 2) {
      puz.grid = saved;
      return 2;
    }
    const d = dfs(puz, depth + 1);
    if (d === 0) return 0;
    if (d === 2) {
      puz.grid = saved;
      return 2;
    }
    puz.grid = saved;
  }
  return 1;
}

// Per-puzzle step budget by area: small puzzles are cheap and must finish,
// the 40-50 tier gets the biggest allowance because probing there is what
// turns 500k into 600k (measured: i005 needs ~31M units / ~3 s, with
// probing passes 2-3 doing the bulk of the work and DFS finishing 26
// unknowns), and the 60-70 tier is capped: single-cell probing resolves
// almost nothing there (i007: 4024 -> 4023 unknowns per full pass), so a
// bigger allowance would only burn the set's wall.
function budgetFor(puz: Puzzle): number {
  const area = puz.w * puz.h;
  if (area <= 900) return 3000000;
  if (area <= 2200) return 100000000;
  return 6000000;
}

function solvePuzzle(puz: Puzzle): void {
  puzzleSteps = 0;
  puzzleBudget = budgetFor(puz);
  const st = propagate(puz, true);
  if (st !== 0) return;
  for (let pass = 0; pass < 10; pass++) {
    if (overBudget() || isSolved(puz)) break;
    const pr = probePass(puz);
    if (pr !== 1) break;
  }
  if (!isSolved(puz) && !overBudget()) dfs(puz, 0);
}

// ---------------------------------------------------------------------------
// Parsing and driver.
// ---------------------------------------------------------------------------

function parseClue(line: string | undefined): number[] {
  if (line === undefined) return [];
  const t = line.trim();
  if (t === '' || t === '0') return [];
  const out: number[] = [];
  for (const tok of t.split(/\s+/)) {
    const v = Number(tok);
    if (Number.isFinite(v) && v > 0) out.push(v);
  }
  return out;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const rowClues: number[][] = [];
  for (let r = 0; r < h; r++) rowClues.push(parseClue(lines[1 + r]));
  const colClues: number[][] = [];
  for (let c = 0; c < w; c++) colClues.push(parseClue(lines[1 + h + c]));
  return { w, h, rowClues, colClues, grid: new Int8Array(w * h).fill(-1) };
}

for (const id of readdirSync(INPUT).sort()) {
  let puz: Puzzle;
  try {
    puz = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue;
  }
  solvePuzzle(puz);
  const outLines: string[] = [];
  for (let r = 0; r < puz.h; r++) {
    let s = '';
    for (let c = 0; c < puz.w; c++) s += puz.grid[r * puz.w + c] === 1 ? '#' : '.';
    outLines.push(s);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), outLines.join('\n') + '\n');
}
