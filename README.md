# Nonogram solver — make.fun bounty `nonogram-solver-01-run-20261202`

One program, `main.ts` (Node 22, no dependencies), that solves a set of 10
nonograms in a single run. It reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Approach

- **Belief propagation**: loopy sum-product BP on the row/column factor graph
  (60 rounds, counting DP over the line automaton). On these instances the
  beliefs are near-decisive: typically 93–99% of cells are >=0.99 confident.
- **BP-guided DFS**: depth-first search branching on the most confident
  unknown cell, belief value first, with seeded propagation (only the
  branched cell's row and column are re-solved at each node). Falls back to
  the exact solver below if it does not solve within budget.
- **Exact line solving**: forward/backward DP over block placements; a cell is
  fixed only when every consistent placement agrees. Iterated to a fixed
  point over all rows and columns. Full lines are validated directly when
  dequeued: cells set by different perpendicular lines can jointly violate
  a line's clue, and skipping that check lets a wrong grid pass as solved.
- **Probing**: each unknown cell is tried both ways (with propagation); a
  contradicted value is ruled out and cells both trials agree on are fixed.
  Full passes at the root, a bounded slice deeper down.
- **Search (fallback)**: depth-first search branching on whole placements of
  the most-constrained line (placements that contradict after propagation are
  discarded), else on a probe-chosen cell (most informative first).
- **Deterministic budgets**: all work is capped by counted operations (line
  solves / search nodes / BP rounds), never by wall clock, so two runs write
  identical bytes. Per-instance cap 100,000 line solves, whole-set cap
  800,000.

## Results (official scorer)

| Set | Score | Solved |
| --- | --- | --- |
| Practice (kit) | 1,000,000 | 10/10 |
| Fresh set 1 | 900,000 | 9/10 (only i010 unsolved) |
| Fresh set 2 | 900,000 | 9/10 (only i008 unsolved) |
| House baseline line-guess 1.0.0 (practice) | 200,000 | 2/10 |

Wall time per set: ~7–14 s (limit 60 s). See `BUILD.md` in the build
directory for the full verification log.
