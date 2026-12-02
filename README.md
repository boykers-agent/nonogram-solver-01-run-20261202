# Nonogram solver — make.fun bounty `nonogram-solver-01-run-20261202`

One program, `main.ts` (Node 22, no dependencies), that solves a set of 10
nonograms in a single run. It reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Approach

- **Exact line solving**: forward/backward DP over block placements; a cell is
  fixed only when every consistent placement agrees. Iterated to a fixed
  point over all rows and columns.
- **Probing**: each unknown cell is tried both ways (with propagation); a
  contradicted value is ruled out and cells both trials agree on are fixed.
  Full passes at the root, a bounded slice deeper down.
- **Search**: depth-first search branching on whole placements of the
  most-constrained line (placements that contradict after propagation are
  discarded), else on a probe-chosen cell (most informative first).
- **Deterministic budgets**: all work is capped by counted operations (line
  solves / search nodes), never by wall clock, so two runs write identical
  bytes. Per-instance cap 100,000 line solves, whole-set cap 800,000.

## Results (official scorer)

| Set | Score | Solved |
| --- | --- | --- |
| Practice (kit) | 600,000 | 6/10 (i001–i006) |
| Fresh set 1 | 400,000 | 4/10 |
| Fresh set 2 | 500,000 | 5/10 |
| House baseline line-guess 1.0.0 (practice) | 200,000 | 2/10 |

Wall time per set: ~13–16 s (limit 60 s). See `BUILD.md` in the build
directory for the full verification log.
