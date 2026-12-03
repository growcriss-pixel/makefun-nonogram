// Nonogram solver entry (make.fun nonogram-solver-01).
// Exact line propagation (DP automaton per line, incremental) + line-placement branching DFS.
// Deterministic: no clock, no randomness; search is capped by a work budget counted in line solves.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, EMPTY = 1, FILLED = 2;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---- Line automaton -------------------------------------------------------
// States: (blockIdx, runLen). runLen 0 = previous cell empty/start, next block is blockIdx.
// runLen t>0 = inside block blockIdx with current run length t. blockIdx == k = all blocks placed.
function buildLine(blocks, L) {
  const k = blocks.length;
  const maxRun = k ? Math.max(...blocks) : 0;
  const Wd = maxRun + 1;
  const id = (i, t) => i * Wd + t;
  const nStates = (k + 1) * Wd;
  const filledTo = new Int32Array(nStates).fill(-1);
  const emptyTo = new Int32Array(nStates).fill(-1);
  for (let i = 0; i <= k; i++) {
    for (let t = 0; t <= maxRun; t++) {
      if (i < k && t > blocks[i]) continue;
      if (i === k && t > 0) continue;
      const s = id(i, t);
      if (t === 0) emptyTo[s] = id(i, 0);
      else if (i < k && t === blocks[i]) emptyTo[s] = id(i + 1, 0);
      if (i < k && t < blocks[i]) filledTo[s] = id(i, t + 1);
    }
  }
  const accept = new Uint8Array(nStates);
  accept[id(k, 0)] = 1;
  if (k > 0) accept[id(k - 1, blocks[k - 1])] = 1;
  return {
    blocks, k, nStates, filledTo, emptyTo, accept, start: id(0, 0), L,
    fwd: new Uint8Array((L + 1) * nStates),
    bwd: new Uint8Array((L + 1) * nStates),
    forced: new Int8Array(L),
  };
}

// Fill fwd/bwd reachability for `cells`. Returns false on contradiction.
function lineReach(line, cells) {
  const { L, nStates: S, filledTo, emptyTo, accept, start, fwd, bwd } = line;
  fwd.fill(0); bwd.fill(0);
  fwd[start] = 1;
  for (let p = 0; p < L; p++) {
    const c = cells[p], base = p * S, nb = (p + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (c !== EMPTY) { const t = filledTo[s]; if (t >= 0) fwd[nb + t] = 1; }
      if (c !== FILLED) { const t = emptyTo[s]; if (t >= 0) fwd[nb + t] = 1; }
    }
  }
  let any = false;
  const lb = L * S;
  for (let s = 0; s < S; s++) if (fwd[lb + s] && accept[s]) { bwd[lb + s] = 1; any = true; }
  if (!any) return false;
  for (let p = L - 1; p >= 0; p--) {
    const c = cells[p], base = p * S, nb = (p + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (c !== EMPTY) { const t = filledTo[s]; if (t >= 0 && bwd[nb + t]) { bwd[base + s] = 1; continue; } }
      if (c !== FILLED) { const t = emptyTo[s]; if (t >= 0 && bwd[nb + t]) bwd[base + s] = 1; }
    }
  }
  return true;
}

// Forced cells for a line. Returns false on contradiction; line.forced holds 0/EMPTY/FILLED per cell.
function solveLine(line, cells) {
  if (!lineReach(line, cells)) return false;
  const { L, nStates: S, filledTo, emptyTo, fwd, bwd, forced } = line;
  forced.fill(0);
  for (let p = 0; p < L; p++) {
    if (cells[p] !== UNKNOWN) continue;
    const base = p * S, nb = (p + 1) * S;
    let canF = false, canE = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s] || !bwd[base + s]) continue;
      const tf = filledTo[s]; if (tf >= 0 && bwd[nb + tf]) canF = true;
      const te = emptyTo[s]; if (te >= 0 && bwd[nb + te]) canE = true;
      if (canF && canE) break;
    }
    if (!canF && !canE) return false;
    if (canF && !canE) forced[p] = FILLED;
    else if (canE && !canF) forced[p] = EMPTY;
  }
  return true;
}

// Enumerate completions of a line consistent with cells, up to cap. Each is an Int8Array(L) of EMPTY/FILLED.
// Returns null when there are more than cap (caller falls back to cell branching).
function enumeratePlacements(line, cells, cap) {
  if (!lineReach(line, cells)) return [];
  const { L, nStates: S, filledTo, emptyTo, fwd, bwd, start } = line;
  const out = [];
  const cur = new Int8Array(L);
  const stack = [{ p: 0, s: start }];
  // iterative DFS
  const iter = [{ p: 0, s: start, stage: 0 }];
  while (iter.length) {
    const top = iter[iter.length - 1];
    const { p, s } = top;
    if (p === L) { out.push(cur.slice()); iter.pop(); if (out.length > cap) return null; continue; }
    const c = cells[p];
    const options = [];
    if (c !== EMPTY) { const t = filledTo[s]; if (t >= 0 && bwd[(p + 1) * S + t]) options.push([FILLED, t]); }
    if (c !== FILLED) { const t = emptyTo[s]; if (t >= 0 && bwd[(p + 1) * S + t]) options.push([EMPTY, t]); }
    if (top.stage < options.length) {
      const [v, t] = options[top.stage++];
      cur[p] = v;
      iter.push({ p: p + 1, s: t, stage: 0 });
    } else iter.pop();
  }
  return out;
}

// ---- Solver ---------------------------------------------------------------
function makeSolver(puzzle) {
  const W = puzzle.width, H = puzzle.height;
  const rowLines = puzzle.rows.map((b) => buildLine(b, W));
  const colLines = puzzle.cols.map((b) => buildLine(b, H));
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);

  function getRow(grid, y) { for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x]; return rowCells; }
  function getCol(grid, x) { for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x]; return colCells; }

  // Incremental propagation. seedRows/seedCols: line indexes to start from (null = all).
  // Returns 'solved' | 'stuck' | 'contradiction'. Mutates grid.
  function propagate(grid, budget, seedRows, seedCols) {
    const rowQ = [], colQ = [];
    const rowIn = new Uint8Array(H), colIn = new Uint8Array(W);
    if (seedRows === null) { for (let y = 0; y < H; y++) { rowQ.push(y); rowIn[y] = 1; } }
    else for (const y of seedRows) if (!rowIn[y]) { rowQ.push(y); rowIn[y] = 1; }
    if (seedCols === null) { for (let x = 0; x < W; x++) { colQ.push(x); colIn[x] = 1; } }
    else for (const x of seedCols) if (!colIn[x]) { colQ.push(x); colIn[x] = 1; }
    let rh = 0, ch = 0;
    while (rh < rowQ.length || ch < colQ.length) {
      while (rh < rowQ.length) {
        const y = rowQ[rh++]; rowIn[y] = 0;
        if (++budget.used > budget.cap) return 'stuck';
        if (!solveLine(rowLines[y], getRow(grid, y))) return 'contradiction';
        const forced = rowLines[y].forced;
        for (let x = 0; x < W; x++) {
          const f = forced[x];
          if (f && grid[y * W + x] === UNKNOWN) {
            grid[y * W + x] = f;
            if (!colIn[x]) { colQ.push(x); colIn[x] = 1; }
          }
        }
      }
      while (ch < colQ.length) {
        const x = colQ[ch++]; colIn[x] = 0;
        if (++budget.used > budget.cap) return 'stuck';
        if (!solveLine(colLines[x], getCol(grid, x))) return 'contradiction';
        const forced = colLines[x].forced;
        for (let y = 0; y < H; y++) {
          const f = forced[y];
          if (f && grid[y * W + x] === UNKNOWN) {
            grid[y * W + x] = f;
            if (!rowIn[y]) { rowQ.push(y); rowIn[y] = 1; }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  function unknownCounts(grid) {
    const rc = new Int32Array(H), cc = new Int32Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { rc[y]++; cc[x]++; }
    return { rc, cc };
  }

  // Probe cells in constrained lines (maxLineUnknowns >= 999 = all unknown cells).
  // Mutates grid. Returns 'contradiction' | 'ok' | 'solved'.
  function probe(grid, budget, maxLineUnknowns) {
    let changed = true;
    while (changed) {
      changed = false;
      const { rc, cc } = unknownCounts(grid);
      const candidates = [];
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        if (rc[y] <= maxLineUnknowns || cc[x] <= maxLineUnknowns) candidates.push(y * W + x);
      }
      candidates.sort((a, b) => {
        const sa = rc[Math.floor(a / W)] + cc[a % W], sb = rc[Math.floor(b / W)] + cc[b % W];
        return sa - sb || a - b;
      });
      for (const idx of candidates) {
        if (grid[idx] !== UNKNOWN) continue;
        if (budget.used > budget.cap) return 'ok';
        const y = Math.floor(idx / W), x = idx % W;
        let badFilled = false, badEmpty = false, solvedCopy = null;
        for (const v of [FILLED, EMPTY]) {
          const copy = grid.slice(); copy[idx] = v;
          const r = propagate(copy, budget, [y], [x]);
          if (r === 'contradiction') { if (v === FILLED) badFilled = true; else badEmpty = true; }
          else if (r === 'solved') solvedCopy = copy;
        }
        if (solvedCopy) { grid.set(solvedCopy); return 'solved'; }
        if (badFilled && badEmpty) return 'contradiction';
        if (badFilled) { grid[idx] = EMPTY; changed = true; }
        else if (badEmpty) { grid[idx] = FILLED; changed = true; }
        if (changed) {
          const r = propagate(grid, budget, [y], [x]);
          if (r === 'contradiction') return 'contradiction';
          if (r === 'solved') return 'solved';
        }
      }
    }
    return 'ok';
  }

  function countUnknown(grid) { let n = 0; for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++; return n; }

  function search(grid, budget, depth, seedRows, seedCols) {
    let r = propagate(grid, budget, seedRows, seedCols);
    if (r === 'contradiction') return null;
    if (r === 'solved') return grid;
    if (budget.used > budget.cap) return null;
    if (depth === 0) {
      if (process.env.MAKEFUN_DEBUG) console.error(`  after propagate: unknowns=${countUnknown(grid)} used=${budget.used}`);
      const probeMode = Number(process.env.MAKEFUN_PROBE ?? '999');
      const pr = probe(grid, budget, probeMode);
      if (process.env.MAKEFUN_DEBUG) console.error(`  after probe: unknowns=${countUnknown(grid)} used=${budget.used}`);
      if (pr === 'contradiction') return null;
      if (pr === 'solved') return grid;
      r = propagate(grid, budget, null, null);
      if (r === 'contradiction') return null;
      if (r === 'solved') return grid;
      if (budget.used > budget.cap) return null;
    }
    // Branch on the line with fewest unknowns: enumerate its placements.
    const { rc, cc } = unknownCounts(grid);
    let bestIsRow = true, bestIdx = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) if (rc[y] > 0 && rc[y] < bestCount) { bestCount = rc[y]; bestIdx = y; bestIsRow = true; }
    for (let x = 0; x < W; x++) if (cc[x] > 0 && cc[x] < bestCount) { bestCount = cc[x]; bestIdx = x; bestIsRow = false; }
    if (bestIdx < 0) return grid;
    const line = bestIsRow ? rowLines[bestIdx] : colLines[bestIdx];
    const cells = bestIsRow ? getRow(grid, bestIdx) : getCol(grid, bestIdx);
    const placements = enumeratePlacements(line, cells, 48);
    if (placements === null) {
      // Too many placements: branch on a single cell of this line.
      let cellIdx = -1;
      if (bestIsRow) { for (let x = 0; x < W; x++) if (grid[bestIdx * W + x] === UNKNOWN) { cellIdx = bestIdx * W + x; break; } }
      else { for (let y = 0; y < H; y++) if (grid[y * W + bestIdx] === UNKNOWN) { cellIdx = y * W + bestIdx; break; } }
      const y = Math.floor(cellIdx / W), x = cellIdx % W;
      for (const v of [FILLED, EMPTY]) {
        const copy = grid.slice(); copy[cellIdx] = v;
        const res = search(copy, budget, depth + 1, [y], [x]);
        if (res) return res;
        if (budget.used > budget.cap) return null;
      }
      return null;
    }
    if (placements.length === 0) return null;
    for (const placement of placements) {
      const copy = grid.slice();
      const touchedRows = new Set(), touchedCols = new Set();
      if (bestIsRow) {
        for (let x = 0; x < W; x++) if (copy[bestIdx * W + x] === UNKNOWN) { copy[bestIdx * W + x] = placement[x]; touchedCols.add(x); }
        touchedRows.add(bestIdx);
      } else {
        for (let y = 0; y < H; y++) if (copy[y * W + bestIdx] === UNKNOWN) { copy[y * W + bestIdx] = placement[y]; touchedRows.add(y); }
        touchedCols.add(bestIdx);
      }
      const res = search(copy, budget, depth + 1, [...touchedRows], [...touchedCols]);
      if (res) return res;
      if (budget.used > budget.cap) return null;
    }
    return null;
  }

  function verify(grid) {
    const clueOf = (cells) => {
      const out = []; let run = 0;
      for (const c of cells) { if (c === FILLED) run++; else if (run > 0) { out.push(run); run = 0; } }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) if (!same(clueOf(getRow(grid, y)), puzzle.rows[y])) return false;
    for (let x = 0; x < W; x++) if (!same(clueOf(getCol(grid, x)), puzzle.cols[x])) return false;
    return true;
  }

  return { search, verify, propagate };
}

// ---- Local search (for large dense puzzles where line solving barely binds) ----
// Grid always satisfies every ROW clue exactly (blocks only shift within their gaps).
// Cost = sum over columns of min cell flips to a valid completion (DP edit distance).
// Simulated annealing with a seeded PRNG (deterministic), capped by move count.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashText(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

function solveLocal(puzzle, puzzleText, moveCap) {
  const W = puzzle.width, H = puzzle.height;
  const colLines = puzzle.cols.map((b) => buildLine(b, H));
  const rand = mulberry32(hashText(puzzleText));
  const INF = 1e9;

  // Column cost: min flips to a valid completion of the current column pattern.
  const colBuf = new Int8Array(H);
  function columnCost(x, grid) {
    const line = colLines[x];
    const S = line.nStates;
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x] === FILLED ? 1 : 0;
    let dp = new Float64Array(S).fill(INF), ndp = new Float64Array(S);
    dp[line.start] = 0;
    for (let p = 0; p < H; p++) {
      ndp.fill(INF);
      const v = colBuf[p];
      for (let s = 0; s < S; s++) {
        const cur = dp[s]; if (cur >= INF) continue;
        const tf = line.filledTo[s]; if (tf >= 0) { const c = cur + (v === 1 ? 0 : 1); if (c < ndp[tf]) ndp[tf] = c; }
        const te = line.emptyTo[s]; if (te >= 0) { const c = cur + (v === 0 ? 0 : 1); if (c < ndp[te]) ndp[te] = c; }
      }
      const tmp = dp; dp = ndp; ndp = tmp;
    }
    let best = INF;
    for (let s = 0; s < S; s++) if (line.accept[s] && dp[s] < best) best = dp[s];
    return best;
  }

  // Row state: block start positions per row.
  function randomStarts(blocks) {
    const k = blocks.length;
    const starts = new Int32Array(k);
    if (k === 0) return starts;
    const minSpan = blocks.reduce((a, b) => a + b, 0) + (k - 1);
    let extra = W - minSpan;
    // distribute extra space randomly over k+1 gaps (before first, between (beyond mandatory 1), after last)
    const gaps = new Int32Array(k + 1);
    for (let e = 0; e < extra; e++) gaps[Math.floor(rand() * (k + 1))]++;
    let pos = gaps[0];
    for (let i = 0; i < k; i++) {
      starts[i] = pos;
      pos += blocks[i] + 1 + (i + 1 <= k ? gaps[i + 1] : 0);
    }
    return starts;
  }

  function gridFromStarts(allStarts) {
    const grid = new Int8Array(W * H).fill(EMPTY);
    for (let y = 0; y < H; y++) {
      const blocks = puzzle.rows[y], starts = allStarts[y];
      for (let i = 0; i < blocks.length; i++)
        for (let t = 0; t < blocks[i]; t++) grid[y * W + starts[i] + t] = FILLED;
    }
    return grid;
  }

  let bestGrid = null, bestCost = INF;
  let movesUsed = 0;
  const RESTARTS = 3;
  const perRestart = Math.floor(moveCap / RESTARTS);
  for (let restart = 0; restart < RESTARTS && bestCost > 0; restart++) {
    const allStarts = puzzle.rows.map(randomStarts);
    const grid = gridFromStarts(allStarts);
    const colCosts = new Float64Array(W);
    let total = 0;
    for (let x = 0; x < W; x++) { colCosts[x] = columnCost(x, grid); total += colCosts[x]; }
    if (total < bestCost) { bestCost = total; bestGrid = grid.slice(); }
    const T0 = 0.9, T1 = 0.02;
    for (let m = 0; m < perRestart && total > 0; m++, movesUsed++) {
      const T = T0 * Math.pow(T1 / T0, m / perRestart);
      const y = Math.floor(rand() * H);
      const blocks = puzzle.rows[y];
      if (blocks.length === 0) continue;
      const bi = Math.floor(rand() * blocks.length);
      const starts = allStarts[y];
      const s0 = starts[bi], len = blocks[bi];
      const leftBound = bi === 0 ? 0 : starts[bi - 1] + blocks[bi - 1] + 1;
      const rightBound = bi === blocks.length - 1 ? W - len : starts[bi + 1] - 1 - len;
      if (rightBound < leftBound) continue;
      // mostly +-1 shifts, sometimes a jump to a random legal position
      const ns = rand() < 0.15
        ? leftBound + Math.floor(rand() * (rightBound - leftBound + 1))
        : s0 + (rand() < 0.5 ? -1 : 1);
      if (ns < leftBound || ns > rightBound || ns === s0) continue;
      const lo = Math.min(s0, ns), hi = Math.max(s0, ns) + len - 1;
      const affected = [], saved = [];
      for (let cx = lo; cx <= hi; cx++) { affected.push(cx); saved.push(grid[y * W + cx]); }
      for (let cx = lo; cx <= hi; cx++) grid[y * W + cx] = EMPTY;
      for (let t = 0; t < len; t++) grid[y * W + ns + t] = FILLED;
      let delta = 0;
      const newCosts = [];
      for (const cx of affected) { const nc = columnCost(cx, grid); newCosts.push(nc); delta += nc - colCosts[cx]; }
      if (delta <= 0 || rand() < Math.exp(-delta / T)) {
        starts[bi] = ns;
        for (let i = 0; i < affected.length; i++) colCosts[affected[i]] = newCosts[i];
        total += delta;
        if (total < bestCost) { bestCost = total; bestGrid = grid.slice(); if (total === 0) break; }
      } else {
        for (let i = 0; i < affected.length; i++) grid[y * W + affected[i]] = saved[i];
      }
    }
    if (process.env.MAKEFUN_DEBUG) console.error(`  local restart ${restart}: bestCost=${bestCost} moves=${movesUsed}`);
  }
  return { grid: bestGrid, cost: bestCost, used: movesUsed };
}

function solvePuzzle(puzzle, puzzleText) {
  const area = puzzle.width * puzzle.height;
  const solver = makeSolver(puzzle);
  if (area > 2500) {
    const moveCap = Number(process.env.MAKEFUN_MOVES ?? '30000');
    const loc = solveLocal(puzzle, puzzleText, moveCap);
    if (loc.cost === 0 && solver.verify(loc.grid)) return { grid: loc.grid, solved: true, used: loc.used };
    // Fallback: propagation-only grid (valid format, may score 0).
    const g2 = new Int8Array(area);
    const b2 = { used: 0, cap: 20000 };
    solver.propagate(g2, b2, null, null);
    return { grid: g2, solved: false, used: loc.used };
  }
  // Work budget in line solves, scaled by size. Deterministic (never clock-based).
  const capScale = Number(process.env.MAKEFUN_CAP_SCALE ?? '1');
  const cap = Math.floor((area <= 900 ? 60000 : 120000) * capScale);
  const budget = { used: 0, cap };
  const grid = new Int8Array(area);
  const res = solver.search(grid, budget, 0, null, null);
  if (res && solver.verify(res)) return { grid: res, solved: true, used: budget.used };
  // Fallback: propagation-only grid (valid format, may score 0).
  const g2 = new Int8Array(area);
  const b2 = { used: 0, cap: 20000 };
  solver.propagate(g2, b2, null, null);
  return { grid: g2, solved: false, used: budget.used };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const STATS = process.env.MAKEFUN_STATS === '1';
for (const id of readdirSync(I).sort()) {
  const puzzleText = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = readPuzzle(puzzleText);
  const { grid, solved, used } = solvePuzzle(puzzle, puzzleText);
  if (STATS) console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${solved} lineSolves=${used}`);
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
