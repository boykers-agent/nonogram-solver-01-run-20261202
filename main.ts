// Nonogram solver for nonogram-solver-01-run-20261202.
// Approach: exact line solving (forward/backward DP over block placements, intersect
// all placements) iterated to a fixed point; single-cell probing (try each unknown
// cell both ways, keep what both trials agree on / rule out contradicted values);
// then depth-first search branching on whole line placements of the most-constrained
// unsolved line, with placement filtering (placements that contradict after
// propagation are discarded before branching). All work is budgeted by counted
// operations (line solves / search nodes), never by wall clock, so two executions
// write byte-identical output. Plain Node, no dependencies.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (deterministic: counted, not timed). A line solve is ~1-15 us, so
// these caps keep a full set far inside the 60 s wall while giving hard instances
// room to search. The per-instance cap stops one hard puzzle starving the rest.
const GLOBAL_LINE_SOLVE_LIMIT = 800000;
const PER_INSTANCE_LINE_SOLVE_LIMIT = 100000;
const PER_INSTANCE_NODE_LIMIT = 100000;

const budget = { lineSolves: 0, nodes: 0 };
let activeLineSolveLimit = GLOBAL_LINE_SOLVE_LIMIT;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Scratch space reused across every line solve of one puzzle, so the hot loop
// allocates nothing. fwd/bwd/cnt use a fixed stride S = maxLen + 2.
interface Scratch {
  s: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Uint32Array;
  preF: Int32Array;
  preE: Int32Array;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  out: Int8Array;
  rowLine: Int8Array;
  colLine: Int8Array;
  pickLine: Int8Array;
  queued: Uint8Array;
  queue: number[];
}

function makeScratch(maxLen: number, maxBlocks: number): Scratch {
  const s = maxLen + 2;
  return {
    s,
    fwd: new Uint8Array((maxBlocks + 1) * s),
    bwd: new Uint8Array((maxBlocks + 1) * s),
    cnt: new Uint32Array((maxBlocks + 1) * s),
    preF: new Int32Array(maxLen + 1),
    preE: new Int32Array(maxLen + 1),
    canFill: new Uint8Array(maxLen),
    canEmpty: new Uint8Array(maxLen),
    out: new Int8Array(maxLen),
    rowLine: new Int8Array(maxLen),
    colLine: new Int8Array(maxLen),
    pickLine: new Int8Array(maxLen),
    queued: new Uint8Array(2 * maxLen),
    queue: [],
  };
}

// Solve one line exactly: `line` holds known cells (UNKNOWN/FILLED/EMPTY), `clue`
// the block lengths. Writes into sc.out the cells every consistent placement
// agrees on (UNKNOWN where placements disagree). Returns false on contradiction.
function solveLine(sc: Scratch, line: Int8Array, clue: number[]): boolean {
  const L = line.length;
  const k = clue.length;
  const S = sc.s;
  const { fwd, bwd, preF, preE, canFill, canEmpty, out } = sc;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;

  // fwd[j * S + i]: first j blocks fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * S;
    const prev = (j - 1) * S;
    fwd[base] = 0; // no block fits in an empty prefix
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * S + L] !== 1) return false;

  // bwd[j * S + i]: blocks j..k-1 fit in [i, L).
  const blast = k * S;
  for (let i = 0; i <= L; i++) bwd[blast + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * S;
    const next = (j + 1) * S;
    bwd[base + L] = 0; // blocks remain but no cells left
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[blast + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  canEmpty.fill(0, 0, L);
  canFill.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * S + c] === 1 && bwd[j * S + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const base = j * S;
    const next = (j + 1) * S;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left =
        j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[base + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1 ? bwd[blast + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      for (let c = st; c < e; c++) canFill[c] = 1;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) {
      out[c] = line[c]!;
      continue;
    }
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}


// ---- Belief propagation (counting DP over the line automaton) ----
// Factors are rows/cols; messages are per-cell P(filled). Fixed cells are
// clamped (weight 1 for their value, 0 for the other). Deterministic: fixed
// round count, no randomness, no clock.
interface BPLine { L: number; k: number; S: number; transF: Int32Array; transE: Int32Array; accept: Uint8Array; }
function buildBPLine(lens: number[], L: number): BPLine {
  const k = lens.length;
  const off: number[] = new Array(k).fill(0);
  let s = 0;
  for (let j = 0; j < k; j++) { off[j] = s; s += lens[j]!; }
  const S = (k + 1) + s;
  const transF = new Int32Array(S).fill(-1);
  const transE = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) { transE[j] = j; if (j < k) transF[j] = (k + 1) + off[j]!; }
  for (let j = 0; j < k; j++) for (let r = 1; r <= lens[j]!; r++) {
    const id = (k + 1) + off[j]! + (r - 1);
    if (r < lens[j]!) transF[id] = id + 1;
    if (r === lens[j]!) transE[id] = j + 1;
  }
  accept[k] = 1;
  if (k > 0) accept[(k + 1) + off[k - 1]! + (lens[k - 1]! - 1)] = 1;
  return { L, k, S, transF, transE, accept };
}
function bpLineMarginals(info: BPLine, wF: Float64Array, wE: Float64Array): Float64Array {
  const { L, S, transF, transE, accept } = info;
  const fwd = new Float64Array((L + 1) * S);
  fwd[0] = 1;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S;
    for (let st = 0; st < S; st++) {
      const v = fwd[base + st]!;
      if (v === 0) continue;
      const nf = transF[st]!;
      if (nf >= 0) fwd[nb + nf] += v * wF[i]!;
      const ne = transE[st]!;
      if (ne >= 0) fwd[nb + ne] += v * wE[i]!;
    }
    let mx = 0;
    for (let st = 0; st < S; st++) if (fwd[nb + st]! > mx) mx = fwd[nb + st]!;
    if (mx > 0 && (mx > 1e100 || mx < 1e-100)) { const sc = 1 / mx; for (let st = 0; st < S; st++) fwd[nb + st] *= sc; }
  }
  const bwd = new Float64Array((L + 1) * S);
  for (let st = 0; st < S; st++) if (accept[st]) bwd[L * S + st] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const base = i * S, nb = (i + 1) * S;
    for (let st = 0; st < S; st++) {
      let tot = 0;
      const nf = transF[st]!;
      if (nf >= 0) tot += wF[i]! * bwd[nb + nf]!;
      const ne = transE[st]!;
      if (ne >= 0) tot += wE[i]! * bwd[nb + ne]!;
      bwd[base + st] = tot;
    }
    let mx = 0;
    for (let st = 0; st < S; st++) if (bwd[base + st]! > mx) mx = bwd[base + st]!;
    if (mx > 0 && (mx > 1e100 || mx < 1e-100)) { const sc = 1 / mx; for (let st = 0; st < S; st++) bwd[base + st] *= sc; }
  }
  const pF = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S;
    let num = 0, den = 0;
    for (let st = 0; st < S; st++) {
      const v = fwd[base + st]!;
      if (v === 0) continue;
      const nf = transF[st]!;
      if (nf >= 0) { const t = v * wF[i]! * bwd[nb + nf]!; num += t; den += t; }
      const ne = transE[st]!;
      if (ne >= 0) { const t = v * wE[i]! * bwd[nb + ne]!; den += t; }
    }
    pF[i] = den > 0 ? num / den : 0.5;
  }
  return pF;
}
const bpClamp = (v: number): number => Math.min(0.999999, Math.max(0.000001, v));
// Beliefs P(cell filled) after `rounds` of loopy BP, given the current partial grid
// (UNKNOWN cells free, others clamped). Returns beliefs + cell order (most confident first).
function computeBeliefs(p: Puzzle, grid: Int8Array, rounds: number): { belief: Float64Array; order: number[] } {
  const { width: W, height: H } = p;
  const rowInfo = p.rows.map((c) => buildBPLine(c, W));
  const colInfo = p.cols.map((c) => buildBPLine(c, H));
  const mRF = Array.from({ length: H }, () => new Float64Array(W).fill(0.5));
  const mCF = Array.from({ length: W }, () => new Float64Array(H).fill(0.5));
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  for (let r = 0; r < rounds; r++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const g = grid[y * W + x]!;
        const m = g === FILLED ? 1 : g === EMPTY ? 0 : bpClamp(mCF[x]![y]!);
        wF[x] = m; wE[x] = 1 - m;
      }
      const pF = bpLineMarginals(rowInfo[y]!, wF.subarray(0, W), wE.subarray(0, W));
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) { mRF[y]![x] = grid[y * W + x] === FILLED ? 0.999999 : 0.000001; continue; }
        const incoming = bpClamp(mCF[x]![y]!);
        const marg = bpClamp(pF[x]!);
        const a = marg / incoming, b = (1 - marg) / (1 - incoming);
        mRF[y]![x] = bpClamp(a / (a + b));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const g = grid[y * W + x]!;
        const m = g === FILLED ? 1 : g === EMPTY ? 0 : bpClamp(mRF[y]![x]!);
        wF[y] = m; wE[y] = 1 - m;
      }
      const pF = bpLineMarginals(colInfo[x]!, wF.subarray(0, H), wE.subarray(0, H));
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] !== UNKNOWN) { mCF[x]![y] = grid[y * W + x] === FILLED ? 0.999999 : 0.000001; continue; }
        const incoming = bpClamp(mRF[y]![x]!);
        const marg = bpClamp(pF[y]!);
        const a = marg / incoming, b = (1 - marg) / (1 - incoming);
        mCF[x]![y] = bpClamp(a / (a + b));
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (grid[y * W + x] === FILLED) { belief[y * W + x] = 1; continue; }
    if (grid[y * W + x] === EMPTY) { belief[y * W + x] = 0; continue; }
    const a = bpClamp(mRF[y]![x]!) * bpClamp(mCF[x]![y]!);
    const b = (1 - bpClamp(mRF[y]![x]!)) * (1 - bpClamp(mCF[x]![y]!));
    belief[y * W + x] = a / (a + b);
  }
  const order: number[] = [];
  for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) order.push(i);
  order.sort((a, b) => Math.abs(belief[b]! - 0.5) - Math.abs(belief[a]! - 0.5) || a - b);
  return { belief, order };
}

// BP-guided DFS: propagate, then branch on the most confident unknown cell
// (root BP order), belief value first. No probing inside: beliefs are the guide.
function dfsBP(p: Puzzle, grid: Int8Array, sc: Scratch, belief: Float64Array, order: number[], nodeLimit: number, depth: number, seed: number[] | null = null): boolean {
  if (++budget.nodes > nodeLimit) return false;
  // The grid handed in is already at a fixed point except for the branched
  // cell (seeded by the caller); re-solving every line per node is ~137x
  // the work of seeding just that cell's row and column.
  const status = propagate(p, grid, sc, seed);
  if (status === 'solved') return true;
  if (status !== 'stuck') return false;
  let cell = -1;
  for (const c of order) if (grid[c] === UNKNOWN) { cell = c; break; }
  if (cell < 0) return false;
  const first = belief[cell]! >= 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;
  const cy = (cell / p.width) | 0;
  const cx = cell % p.width;
  for (const v of [first, second]) {
    const g = grid.slice();
    g[cell] = v;
    if (dfsBP(p, g, sc, belief, order, nodeLimit, depth + 1, [cy, p.height + cx])) {
      grid.set(g);
      return true;
    }
    if (budget.lineSolves > activeLineSolveLimit || budget.nodes > nodeLimit) return false;
  }
  return false;
}

// Count the placements of `clue` consistent with `line`, capped at cap + 1
// (returns cap + 1 when there are more). Counting DP, same recurrences as above.
function countPlacements(sc: Scratch, line: Int8Array, clue: number[], cap: number): number {
  const L = line.length;
  const k = clue.length;
  const S = sc.s;
  const { preF, preE } = sc;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
  const cnt = sc.cnt;
  cnt.fill(0);
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * S;
    const prev = (j - 1) * S;
    for (let i = 1; i <= L; i++) {
      let v = cnt[base + i - 1] !== 0 && line[i - 1] !== FILLED ? cnt[base + i - 1]! : 0;
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        let add = 0;
        if (j === 1) add = cnt[st]!;
        else if (st >= 1 && line[st - 1] !== FILLED) add = cnt[prev + st - 1]!;
        v += add;
      }
      cnt[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[k * S + L]!;
}

// Enumerate up to `limit` placements of `clue` consistent with `line`, as arrays
// of block start positions. Recursive over blocks, pruned by known cells.
function enumPlacements(line: Int8Array, clue: number[], limit: number): number[][] {
  const L = line.length;
  const k = clue.length;
  const out: number[][] = [];
  const starts: number[] = new Array(k).fill(0);
  // suffix minimum length needed for blocks j..k-1 (blocks + mandatory gaps).
  const sufMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) sufMin[j] = sufMin[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);
  const rec = (j: number, pos: number): void => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const len = clue[j]!;
    const last = L - sufMin[j]!;
    for (let st = pos; st <= last; st++) {
      if (out.length >= limit) return;
      let bad = false;
      for (let i = pos; i < st; i++) if (line[i] === FILLED) { bad = true; break; }
      if (bad) continue;
      for (let i = st; i < st + len; i++) if (line[i] === EMPTY) { bad = true; break; }
      if (bad) continue;
      if (st + len < L && line[st + len] === FILLED) continue;
      starts[j] = st;
      rec(j + 1, st + len + 1);
    }
  };
  rec(0, 0);
  return out;
}

type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';


// Direct check: does a fully-known line satisfy its clue? (O(L), no DP.)
function lineMatchesClue(line: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// Propagate line solving to a fixed point on `grid` (mutated in place).
// `seed` lists the line ids to start dirty (0..H-1 rows, H..H+W-1 columns);
// null seeds every line. A trial that sets one cell seeds just its row+column.
function propagate(p: Puzzle, grid: Int8Array, sc: Scratch, seed: number[] | null): PropStatus {
  const { width: W, height: H } = p;
  const queued = sc.queued;
  queued.fill(0, 0, W + H);
  const queue = sc.queue;
  queue.length = 0;
  if (seed === null) {
    for (let i = 0; i < W + H; i++) {
      queue.push(i);
      queued[i] = 1;
    }
  } else {
    for (const i of seed) {
      if (!queued[i]) {
        queue.push(i);
        queued[i] = 1;
      }
    }
  }
  const rowLine = sc.rowLine;
  const colLine = sc.colLine;
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    queued[id] = 0;
    let isRow: boolean;
    let idx: number;
    let line: Int8Array;
    let clue: number[];
    if (id < H) {
      isRow = true;
      idx = id;
      clue = p.rows[idx]!;
      for (let x = 0; x < W; x++) rowLine[x] = grid[idx * W + x]!;
      // NB: rowLine/colLine are maxLen buffers; a line is only its true length.
      line = rowLine.subarray(0, W);
    } else {
      isRow = false;
      idx = id - H;
      clue = p.cols[idx]!;
      for (let y = 0; y < H; y++) colLine[y] = grid[y * W + idx]!;
      line = colLine.subarray(0, H);
    }
    let unknown = 0;
    for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unknown++;
    if (unknown === 0) {
      // A full line is never re-solved, so validate it directly: cells set by
      // different perpendicular lines can jointly violate this line's clue,
      // and skipping the check would let a wrong grid pass as 'solved'.
      if (!lineMatchesClue(line, clue)) return 'contradiction';
      continue;
    }
    if (++budget.lineSolves > activeLineSolveLimit) return 'budget';
    if (!solveLine(sc, line, clue)) return 'contradiction';
    if (isRow) {
      for (let x = 0; x < W; x++) {
        if (sc.out[x] !== line[x]) {
          grid[idx * W + x] = sc.out[x]!;
          const cid = H + x;
          if (!queued[cid]) {
            queue.push(cid);
            queued[cid] = 1;
          }
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (sc.out[y] !== line[y]) {
          grid[y * W + idx] = sc.out[y]!;
          if (!queued[y]) {
            queue.push(y);
            queued[y] = 1;
          }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// One probing trial: set `cell` to `value` on a copy and propagate from its
// row+column only. Returns the trial grid and its status.
function trial(
  p: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  sc: Scratch,
): { grid: Int8Array; status: PropStatus } {
  const g = grid.slice();
  g[cell] = value;
  const y = (cell / p.width) | 0;
  const x = cell % p.width;
  const status = propagate(p, g, sc, [y, p.height + x]);
  return { grid: g, status };
}

// Placement counts of every unsolved line (capped), for ordering probes/branches.
function lineCounts(
  p: Puzzle,
  grid: Int8Array,
  sc: Scratch,
  cap: number,
): { rowCounts: Int32Array; colCounts: Int32Array } {
  const { width: W, height: H } = p;
  const rowCounts = new Int32Array(H);
  const colCounts = new Int32Array(W);
  const line = sc.pickLine;
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      line[x] = grid[y * W + x]!;
      if (line[x] === UNKNOWN) unknown++;
    }
    rowCounts[y] = unknown === 0 ? 1 : countPlacements(sc, line.subarray(0, W), p.rows[y]!, cap);
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) {
      line[y] = grid[y * W + x]!;
      if (line[y] === UNKNOWN) unknown++;
    }
    colCounts[x] = unknown === 0 ? 1 : countPlacements(sc, line.subarray(0, H), p.cols[x]!, cap);
  }
  return { rowCounts, colCounts };
}

// One probing pass over (up to maxCells of) the unknown cells, most-constrained
// lines first. A value that contradicts in one trial is ruled out; cells both
// trials agree on are set. Returns the outcome and whether anything changed.
// `counts` is the (possibly slightly stale) per-line placement counts, used only
// to order the cells probed.
function probePass(
  p: Puzzle,
  grid: Int8Array,
  sc: Scratch,
  workLimit: number,
  maxCells: number,
  counts: { rowCounts: Int32Array; colCounts: Int32Array },
): { status: PropStatus; changed: boolean } {
  const { width: W, height: H } = p;
  const { rowCounts, colCounts } = counts;
  const cells: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
  cells.sort((a, b) => {
    const ca = Math.min(rowCounts[(a / W) | 0]!, colCounts[a % W]!);
    const cb = Math.min(rowCounts[(b / W) | 0]!, colCounts[b % W]!);
    return ca - cb || a - b;
  });
  let changed = false;
  let probed = 0;
  for (const cell of cells) {
    if (grid[cell] !== UNKNOWN) continue;
    if (probed >= maxCells) break;
    if (budget.lineSolves > workLimit) return { status: 'stuck', changed };
    probed++;
    const a = trial(p, grid, cell, FILLED, sc);
    if (a.status === 'solved') {
      grid.set(a.grid);
      return { status: 'solved', changed: true };
    }
    if (budget.lineSolves > workLimit) return { status: 'stuck', changed };
    const b = trial(p, grid, cell, EMPTY, sc);
    if (budget.lineSolves > workLimit) return { status: 'stuck', changed };
    if (a.status === 'contradiction' && b.status === 'contradiction') {
      return { status: 'contradiction', changed };
    }
    if (a.status === 'contradiction') {
      grid.set(b.grid);
      changed = true;
    } else if (b.status === 'contradiction') {
      grid.set(a.grid);
      changed = true;
    } else if (a.status === 'stuck' && b.status === 'stuck') {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i]!;
          changed = true;
        }
      }
    }
  }
  return { status: 'stuck', changed };
}

// Choose the branching line: the unsolved row/column with the fewest consistent
// placements (counted, capped at 64); ties go to the line with the fewest unknown
// cells, then the lowest index. Returns null when every line is solved.
function pickBranchLine(
  p: Puzzle,
  grid: Int8Array,
  counts: { rowCounts: Int32Array; colCounts: Int32Array },
): { isRow: boolean; idx: number; count: number } | null {
  const { width: W, height: H } = p;
  const { rowCounts, colCounts } = counts;
  let best: { isRow: boolean; idx: number; count: number; unknown: number } | null = null;
  const consider = (isRow: boolean, idx: number, count: number): void => {
    if (count < 2) return;
    let unknown = 0;
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[idx * W + x] === UNKNOWN) unknown++;
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + idx] === UNKNOWN) unknown++;
    }
    if (
      best === null ||
      count < best.count ||
      (count === best.count && unknown < best.unknown)
    ) {
      best = { isRow, idx, count, unknown };
    }
  };
  for (let y = 0; y < H; y++) consider(true, y, rowCounts[y]!);
  for (let x = 0; x < W; x++) consider(false, x, colCounts[x]!);
  return best;
}

// Probe-guided cell branch: try both values of the first few unknown cells of
// the most-constrained line, score each by how much propagation fixes, and branch
// on the most informative cell, most-constraining value first. A cell with a
// contradicted value is forced to the other value: apply it and keep searching
// instead of branching.
function branchOnCell(
  p: Puzzle,
  grid: Int8Array,
  sc: Scratch,
  nodeLimit: number,
  depth: number,
  pick: { isRow: boolean; idx: number; count: number },
): boolean {
  const { width: W, height: H } = p;
  // The unknown cells of the chosen line, in line order.
  const cells: number[] = [];
  if (pick.isRow) {
    for (let x = 0; x < W; x++) if (grid[pick.idx * W + x] === UNKNOWN) cells.push(pick.idx * W + x);
  } else {
    for (let y = 0; y < H; y++) if (grid[y * W + pick.idx] === UNKNOWN) cells.push(y * W + pick.idx);
  }
  const countKnown = (g: Int8Array): number => {
    let n = 0;
    for (let i = 0; i < g.length; i++) if (g[i] !== UNKNOWN) n++;
    return n;
  };
  let bestCell = -1;
  let bestScore = -1;
  let bestFirst: number = FILLED;
  for (const cell of cells.slice(0, 16)) {
    if (budget.lineSolves > activeLineSolveLimit) return false;
    const tF = trial(p, grid, cell, FILLED, sc);
    if (tF.status === 'solved') {
      grid.set(tF.grid);
      return true;
    }
    if (budget.lineSolves > activeLineSolveLimit) return false;
    const tE = trial(p, grid, cell, EMPTY, sc);
    if (tE.status === 'solved') {
      grid.set(tE.grid);
      return true;
    }
    if (tF.status === 'contradiction' && tE.status === 'contradiction') return false;
    if (tF.status === 'contradiction') {
      grid.set(tE.grid);
      return dfs(p, grid, sc, nodeLimit, depth + 1);
    }
    if (tE.status === 'contradiction') {
      grid.set(tF.grid);
      return dfs(p, grid, sc, nodeLimit, depth + 1);
    }
    if (tF.status !== 'stuck' || tE.status !== 'stuck') continue;
    const fixedF = countKnown(tF.grid);
    const fixedE = countKnown(tE.grid);
    const score = fixedF + fixedE;
    if (score > bestScore) {
      bestScore = score;
      bestCell = cell;
      bestFirst = fixedF >= fixedE ? FILLED : EMPTY;
    }
  }
  if (bestCell < 0) return false;
  const order = bestFirst === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const g = grid.slice();
    g[bestCell] = v;
    if (dfs(p, g, sc, nodeLimit, depth + 1)) {
      grid.set(g);
      return true;
    }
    if (budget.lineSolves > activeLineSolveLimit || budget.nodes > nodeLimit) return false;
  }
  return false;
}

// Depth-first search: propagate, probe (bounded), then branch on whole placements
// of the most-constrained line (when few enough to enumerate, discarding the
// placements that contradict), else on a probe-chosen cell. Mutates `grid` to a
// solution on success.
function dfs(p: Puzzle, grid: Int8Array, sc: Scratch, nodeLimit: number, depth: number): boolean {
  if (++budget.nodes > nodeLimit) return false;
  let status = propagate(p, grid, sc, null);
  if (status === 'solved') return true;
  if (status !== 'stuck') return false;
  let counts = lineCounts(p, grid, sc, 64);
  // Probing: full passes at the root (where they can collapse the puzzle), a
  // bounded slice of the most-constrained cells deeper down.
  const deep = depth > 0;
  const maxRounds = deep ? 2 : 6;
  const maxCells = deep ? 120 : Infinity;
  const probeLimit = deep
    ? Math.min(budget.lineSolves + 3000, activeLineSolveLimit)
    : activeLineSolveLimit;
  for (let round = 0; round < maxRounds; round++) {
    const pr = probePass(p, grid, sc, probeLimit, maxCells, counts);
    if (pr.status === 'solved') return true;
    if (pr.status === 'contradiction') return false;
    if (!pr.changed) break;
    status = propagate(p, grid, sc, null);
    if (status === 'solved') return true;
    if (status !== 'stuck') return false;
    if (budget.lineSolves > probeLimit) break;
  }
  // Recompute: probing changed the grid, so the pre-probe counts are stale.
  counts = lineCounts(p, grid, sc, 64);
  const pick = pickBranchLine(p, grid, counts);
  if (pick === null) return false;
  const { width: W, height: H } = p;
  if (pick.count <= 32) {
    const line = new Int8Array(pick.isRow ? W : H);
    if (pick.isRow) {
      for (let x = 0; x < W; x++) line[x] = grid[pick.idx * W + x]!;
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + pick.idx]!;
    }
    const clue = pick.isRow ? p.rows[pick.idx]! : p.cols[pick.idx]!;
    const placements = enumPlacements(line, clue, 32);
    // Placement filtering: keep only placements that survive propagation. Seed
    // only the perpendicular lines (the branch line itself is fully known).
    const seed: number[] = [];
    if (pick.isRow) {
      for (let x = 0; x < W; x++) seed.push(H + x);
    } else {
      for (let y = 0; y < H; y++) seed.push(y);
    }
    const survivors: Int8Array[] = [];
    for (const starts of placements) {
      const g = grid.slice();
      if (pick.isRow) {
        for (let x = 0; x < W; x++) g[pick.idx * W + x] = EMPTY;
        for (let j = 0; j < clue.length; j++) {
          for (let c = 0; c < clue[j]!; c++) g[pick.idx * W + starts[j]! + c] = FILLED;
        }
      } else {
        for (let y = 0; y < H; y++) g[y * W + pick.idx] = EMPTY;
        for (let j = 0; j < clue.length; j++) {
          for (let c = 0; c < clue[j]!; c++) g[(starts[j]! + c) * W + pick.idx] = FILLED;
        }
      }
      const st = propagate(p, g, sc, seed);
      if (st === 'solved') {
        grid.set(g);
        return true;
      }
      if (st === 'stuck') survivors.push(g);
      if (budget.lineSolves > activeLineSolveLimit || budget.nodes > nodeLimit) return false;
    }
    if (survivors.length === 0) return false;
    if (survivors.length === 1) {
      grid.set(survivors[0]!);
      return dfs(p, grid, sc, nodeLimit, depth + 1);
    }
    for (const g of survivors) {
      if (dfs(p, g, sc, nodeLimit, depth + 1)) {
        grid.set(g);
        return true;
      }
      if (budget.lineSolves > activeLineSolveLimit || budget.nodes > nodeLimit) return false;
    }
    return false;
  }
  return branchOnCell(p, grid, sc, nodeLimit, depth, pick);
}

function solvePuzzle(p: Puzzle): Int8Array {
  const maxLen = Math.max(p.width, p.height);
  let maxBlocks = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxBlocks) maxBlocks = c.length;
  const sc = makeScratch(maxLen, maxBlocks);
  const grid = new Int8Array(p.width * p.height);
  activeLineSolveLimit = Math.min(
    budget.lineSolves + PER_INSTANCE_LINE_SOLVE_LIMIT,
    GLOBAL_LINE_SOLVE_LIMIT,
  );
  const nodeLimit = budget.nodes + PER_INSTANCE_NODE_LIMIT;
  // Phase 1: BP-guided DFS (root beliefs, confidence order). Cheap when beliefs
  // are near-decisive; capped so a bad instance cannot starve the fallback.
  const bpNodeLimit = budget.nodes + 20000;
  const g0 = grid.slice();
  const st0 = propagate(p, g0, sc, null);
  let solved = false;
  if (st0 === 'stuck') {
    const { belief, order } = computeBeliefs(p, g0, 60);
    const g1 = g0.slice();
    solved = dfsBP(p, g1, sc, belief, order, bpNodeLimit, 0);
    if (solved) grid.set(g1);
  } else if (st0 === 'solved') {
    grid.set(g0);
    solved = true;
  }
  // Phase 2: the exact solver as fallback (only if BP-DFS did not solve).
  if (!solved) {
    grid.fill(UNKNOWN);
    solved = dfs(p, grid, sc, nodeLimit, 0);
  }
  void solved;
  return grid;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  let st;
  try {
    st = statSync(join(I, id));
  } catch {
    continue;
  }
  if (!st.isDirectory()) continue;
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
