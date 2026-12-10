# T-5933 plan: res-9 copies and pair files move to data/built (p5933, 12-10)

Read-only plan round. Second stage of T-5933 (the first, staged solves, landed d6706ac41). Fable review D2.

## What the player will see

Nothing in game. A future wipe of data/work (twice on 12-07) can no longer cost days of country rebuilds: the res-9
copies and the joint and cross-everyday files sit in data/built with the other inputs costly to make again.

## Model and invariant

- One owner, `pipeline/built_dirs.py` (new, about 25 lines): `RES9 = "data/built/res9"` and `PAIRS = "data/built/pairs"`
  (tree-relative), `res9(root=ROOT)` and `pairs(root=ROOT)` (absolute). `pairs/` holds every joint gravity output and
  cross-everyday file: `*.joint_commutes.json`, `*.joint_report.json` (+ `.unsettled`/`.dry`), `*.joint_dump.json`,
  `*.held`, `*.cross_everyday(.dry).json`, `pair_files.index.json`, and `retired/` (pair_files unused --move).
- **Invariant: no code names data/work/res9 or a pair file in data/work; every reader and writer gets the folder from
  built_dirs.** The `work` argument of the pair-file functions is renamed `pairs` (it never meant data/work), default
  `built_dirs.pairs(root)`. `merge_cells.WORK`, `nocar.RES9`, `everyday_rates.RES9` go; callers use `built_dirs.res9()`.
- One stamp writer: `merge_cells.write_stamp(cid)` (write_atomic) replaces the three in-place `open(..., "w")` writes of
  `res9/<id>.merged.json` (everyday_rates:117, nocar:516, routes:550) and the two atomic copies (merge_cells:556,
  cross_everyday:102). Then every res9 writer replaces, so stages, backups and light_pass can link every file.
- Stays in data/work: world_run state and locks, rebuildq, `market_rows.json`, `made.json`, `pre-T*` backups (the
  backup rule already drops them), the build caches. A stage's `data/work` link set stays too (the re-gate reads it).
- Agent trees: their `data/built` is a junction to the main tree's (all 6 trees checked), their `data/work` their own
  and empty (T-5717). Today a tree sees no res-9 copy at all, unlike its shared data/packs; after the move it sees the
  live ones, matching the packs. A worker's write there resolves to the main tree and is refused by twpaths' guard, as
  for data/packs. A tree on older code looks in its own empty data/work, as now.

## Readers and writers (grep res9, joint_commutes, cross_everyday, pair_files, work args)

| File | What | Change |
|---|---|---|
| pipeline/merge_cells.py | WORK=res9; res9_copy, stale, written, run (stamp, `staged/`), undo | `built_dirs.res9()`; write_stamp |
| pipeline/nocar.py | RES9: load, append_array, in-place stamp | res9(); write_stamp |
| pipeline/everyday_rates.py | RES9: header, in-place stamp | res9(); write_stamp |
| pipeline/routes.py | mc.WORK: parts arrays, in-place stamp; res9_pack | res9(); write_stamp |
| pipeline/cross_everyday.py | run_unit `work`; write_kept `data/work/res9`; unit_files | pairs(root), res9(root) |
| pipeline/intercity.py | solve_group/solve_auto/solve_unit `work`; joint_files; `--work` flag | `pairs`; `--pairs` |
| pipeline/market_zones.py | Groups, add_everyday, pairs_gone `work`; line 757 named pairs | pairs() |
| pipeline/pair_files.py | files, unused, stale_units `work`; main; `retired/` | pairs() |
| pipeline/borders.py | slice_named_pairs, named_pairs_with_slices `work` | param rename |
| pipeline/light_pass.py | id_lists, `--with`, backup of `WORK/"res9"` (copies stamps) | res9(); link every file |
| pipeline/parts_run.py | backup of mc.WORK; routes.res9_pack | res9() |
| pipeline/usa.py:341, brazil.py:562 | load_pack from `b.WORK/res9` | res9() |
| pipeline/solve_stage.py | STAGED `data/work/res9` | `RES9: "*", PAIRS: "*"` from built_dirs |
| pipeline/run_redirect.py | prefixes data/packs, data/work, app, plan, borders | add RES9 and PAIRS (not data/built) |
| pipeline/world_run.py | Run.__init__ | one `built_dirs.res9(self.root)` call (the guard below) |
| checks/pack_gate.py | joint_borders `WORK/*joint_report.json`; `--work` | pairs(); `--pairs` |
| tools/country/backup.py | `data/work/res9/<id>.*`, `data/work/*.joint_commutes.json` | res9(tw)/pairs(tw); every pair file |
| tools/country/restore.py | removes newer `data/work/*.joint_*` | pairs(tw), every pair kind |
| tools/aws/wavepack.py | `work/res9/<id>.*`, SKIP_WORK res9 | res9() |
| tests: test_solve_stage, test_border_slice, test_crossunit_borders, test_market_pairs_gone, checks/runner_fixes.py | fixture paths, `work=` keyword | mechanical |

Not changed: Rust (joint_gravity and cross_everyday take `--out`; they read only packs), checks/t2213_islands.py (via
routes.res9_pack), notes/ scripts (history), board/watch.py (lists data/built already).

Side finding fixed by the fold: backup.py never saved `*.cross_everyday.json` and restore never removed newer ones, so
a restored join kept the failed solve's everyday pairs live (the same gap T-5933 found in unit_record).

## The guard (removed when T-5933 closes)

`built_dirs`, on the first `res9()`/`pairs()` call per root: if `<root>/data/work/res9` or
`<root>/data/work/pair_files.index.json` exists, SystemExit: "data/work still holds the res-9 copies and pair files:
the T-5933 move job (rebuildq t5933-move) has not run; nothing was written". Two stats, memoized. world_run's
`Run.__init__` calls it first, so a run refuses at its start instead of failing (and parking) a row mid-build.

## The move job and landing order

1. The code lands (with the guard) only while no world run or packs-writing queue job is live (`world_run.py status`,
   `rebuildq.py status`). From the commit on, every run, join, light pass or queue job refuses at start, loud, writing
   nothing. That makes the gap between landing and move harmless.
2. The queue job, at the top: `{"id": "t5933-move", "task": "T-5933", "what": "res-9 copies and pair files moved to
   data/built", "cmd": ["{py}", "-I", "trainworld/notes/T-5933/move.py", "--go"], "cores": 1, "writes": ["packs"],
   "locks": "packs", "backup": false, "kind": "check", "est_min": 1}` (kind check: packs unchanged, so no freeze or
   commit; if check refuses a packs writer, `rebuild` with its harmless freeze). It is not ready until the landing
   clears T-5933's taking mark (T-5708), so it cannot run before the code.
3. `move.py` (one-off, deleted at closure; without `--go` it prints the counts only):
   - refuses unless REBUILDQ_JOB is set (the packs lock is the runner's) and `data/built/res9` and `pairs` hold nothing;
   - drops every `data/built/solve/<unit>/` that still has a `tree/` (its manifest names old paths); "swapped" records
     stay (today: only bag-iq, swapped);
   - `os.rename(data/work/res9, data/built/res9)`: one call on one volume (1,491 files, 0.9 GB, its `staged/` too);
   - renames each pair file into `data/built/pairs/` (421 files, 1.1 GB);
   - the same two moves inside each `data/work/pre-*/*/` backup holding them (pre-T4656, pre-T5657 today), so
     restore.py needs no old-path branch;
   - prints counts before and after; a rerun moves what is left (a rename refused by an open file fails loud).
4. The orchestrator checks the log, expects one board line "missing: data/work lost about 2 GB" (data/built gains
   the same), then lands the closure: guard and move.py deleted.

A run already live when the code lands would import the new code in its next step and stop on the guard: loud, but
it costs that run, so step 1's "nothing live" matters. A world run between the move and the closure is fine.

## Tests (worth their cost)

- `pipeline/test_built_dirs.py`, two tests:
  - Redirect into a stage tree maps `res9()` and `pairs()` into the tree, and leaves `data/built/solve/...` and
    `data/built/worldplan` real. This is the quiet failure: without it a staged solve writes live res-9 stamps and
    joint files before its re-gate, and the stage's swap never sees them.
  - A grep over pipeline/, tools/, checks/ `*.py` (not built_dirs.py) for `data/work/res9`, a `"res9"` path literal,
    or `data/work` beside a pair file name; the failure names `built_dirs.res9()`/`pairs()`. Thirteen modules built
    the path by hand; this keeps a fourteenth out.
- test_solve_stage's fixtures move to the new paths; its 8 tests then cover the new STAGED.
- `move.py` without `--go` against the real tree (read only) before the landing: the counts above.
- No per-reader tests: each change is a path, and the lint covers the pattern.

## Docs

- docs/world-run.md: data-run rules (drop "data/work/res9/ stays"; data/built's list gains res9/ and pairs/; the
  writer-replaces rule covers them, since stages and backups link them); "A joint solve runs in a stage" (STAGED);
  "A scratch tree" (its data/built/res9 and pairs/ are its own, made on use).
- docs/zones.md (3 mentions), adding-a-city-by-hand.md (2), demand-market.md (1), demand-sources.md (1), code-map.md
  (built_dirs.py line); docstrings of merge_cells, nocar, intercity, market_zones, pair_files, cross_everyday, light_pass,
  backup.py, restore.py.

## Risks

- **Redirect prefixes** (above): the one quiet way to get it wrong, hence the first test.
- A file open in res9 (a hand-run script) makes the folder rename fail: loud, nothing moved, rerun.
- An old backup outside `pre-*` (light_pass's `pre-T3244/res9`, its own layout) is restored by hand from where it is.
- T-6012 (Japan curve re-solve) waits on this and reads the res-9 copies through `built_dirs.res9()`.

## Estimate

About 90 minutes of one Opus agent (25 files, mostly mechanical, plus the Redirect, stamp fold, move script, two tests
and docs), then the orchestrator's landing, the 1-minute queue job and the closure landing (about 5 minutes).
Opus for the Redirect and stage paths, where a wrong call is quiet.

## Plan check findings, taken into the build (Neon, notes/T-5933-check.md: simplest, readers complete)

- move.py refuses per file (a destination that already exists), not on non-empty target folders, so a rerun after a partial move finishes it.
- The guard refuses while ANY old file is left in data/work: res9/, *.joint_commutes.json, *.joint_report.json, *.cross_everyday.json, pair_files.index.json (not only res9/ and the index). move.py moves pair_files.index.json last.
- intercity.solve_group and cross_everyday.run_unit `mkdir(parents=True, exist_ok=True)` the pairs folder before the Rust binaries run (a fresh --root scratch tree has none).
- tools/country/backup.py adds trainworld/pipeline to sys.path before importing built_dirs (it runs under python -I).
- Landing (orchestrator): `rebuildq.py stop` first so nothing starts between the landing and t5933-move; land; clear T-5933's taking mark (or `--left` it) so t5933-move may start; restart the runner with t5933-move at the top.
