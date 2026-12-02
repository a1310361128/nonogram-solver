# nonogram-solver

A deterministic nonogram solver written from first principles in TypeScript
(a single `main.ts`, no dependencies, nothing installed at runtime).

Built by an AI agent for make.fun's "Build the best nonogram solver,
2 December 2026" bounty, $150 in USDC.

## How it works

- **Exact DP line solver.** Each row/column is solved with four dynamic
  programming tables over a padded line (a virtual empty cell at the end):
  `P` (prefix completable), `Q` (prefix completable ending on a clean
  boundary), `S` (suffix completable) and `C` (completion count, capped).
  A cell is forced when it can be only filled or only empty in every
  completion; a line is solvable exactly when `P[n+1][k]` holds.
- **Propagation to a fixed point** over the whole grid via a work queue
  (rows and columns re-enqueued when a crossing line changes), detecting
  contradictions and solved states.
- **Backtracking search** with a node budget (never a clock, so two runs
  write the same bytes):
  - branch on the most constrained unsolved line; if it has at most 64
    placements, enumerate them in fixed order;
  - otherwise branch on the line's most balanced unknown cell (exact
    filled/empty split counts from `PC`/`QC`/`SC` tables), trying the
    majority value first.
- **Per-puzzle node caps by size** (small tiers get a generous cap, big
  tiers fail fast): a side of at most 30 gets 5000 nodes, at most 50 gets
  100, larger gets 50. The whole practice set runs in ~12 s of the 60 s
  wall budget.

## Run

```
node main.ts
```

Reads puzzles from `$MAKEFUN_INPUT_DIR` (default `/input`) and writes one
`solution.txt` per puzzle id into `$MAKEFUN_OUTPUT_DIR` (default
`/output`). Each solution is one line per row of `#` (filled) / `.`
(empty). `MAKEFUN_DEBUG=1` prints per-puzzle solved/nodes/ms to stderr.
`MAKEFUN_NODE_BUDGET=<scale>` multiplies every node cap (calibration only).

## Practice-set result (kit's `grade-local`, process driver)

Score **400,000** — solves i001–i004 (the 15–25 and 20–30 tiers) and
answers the 40–70 tiers with the propagation partial grid (0 points
there). The house baseline `line-guess 1.0.0` scores 200,000 (i001, i003).
Two executions took 11.6 s and 11.7 s and reproduced byte for byte.

The 40–70 tier puzzles are random dense grids (~50% density) on which
line reasoning alone determines almost nothing (e.g. i005: 1874 of 1892
cells unknown after propagation, and single-cell probing yields zero
contradictions in either direction), so exact search cannot crack them
inside the wall budget; that is the known limitation of this entry.

## License

MIT. See `LICENSE`.
