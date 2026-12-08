# T-5667 check: the plan against master after T-5661 and T-5695 A (read-only, 2026-12-08)
Master 248f5e5c5. Nothing built or run; trees t5788 (launched 07:27) and t5662 (07:13) not read. Advisor not called.

## 1. Section 6, rg on master
- **[B1] held.** `route_simple`: platforms.rs:426 def, :464 (under `simple && is_loop` :463), crossovers.rs:2363 (under
  `exact_closed` :2362). `settle_on_path`: lines.rs:117 (sort_stops' loop branch), :1236 def, platforms.rs:429. Changed:
  `simple_split` now runs for open lines only (platforms.rs:468 `simple && !is_loop`; crossovers.rs:2369 else branch).
- **[B2] held.** `route_runs`: :369 def, :1008, :471 `CycleInput::route(..).filter(fits).or_else(route_runs(..).filter(fits))` x2.
- **[B3] held.** `settle_routed`: no match. platforms.rs:474 `ld.back = CycleInput::apply_runs(net, id, &mut ld, rs)`. New: a
  loop already falls through to this chain when `route_simple` fails (platforms.rs:463-471, crossovers.rs:2374-2376).
- **[A1] half.** `end_turns` validate.rs:630 (`end_turns_on` :636). Partway = `path_reversals - end_turns`, inline twice:
  turn_count validate.rs:699-700, lap_price cycle.rs:1041-1062. `mid_run_reversals` platforms.rs:437 keeps its rposition
  guess (:440-445), used at :456; notes/T-5695.md defers it to T-5667. No shared helper.
- **[A2] half.** service/build.rs:174-178 (`end_turns_on` -> `run.ends` own), capacity, turn_count :692-701 count a run end
  once. `fn run_ins` runs.rs:459-460 `if exact_closed(&runs[r]) { None }`: balloon laps still none (T-5788; rg again then).
- **[A3] held.** cycle.rs:112 `mode: if self.balloon {Balloon} else {Circle}, no_partway: false`. `ignore = "T-5619`: 20
  (tests.rs 4, stop_pass_tests 6, turn_tests 4, five files 1 each). notes/T-5661.md: 7 already passed there, still off.

## 2. Census rows that moved (was -> master; the other rows re-read, same lines)
cycle.rs route/on_track :132/:138 -> :133/:139. crossovers.rs terminal_alt_ends :2043 -> :2038 (run 1 check :2042).
platforms.rs route_simple :418, branch :457 -> :426, :463-467; commit_line balloon clear :553-558 -> :550-555.
label_new_loop calls 6 -> 4: platforms.rs:574, :619, crossovers.rs:2364, :2376 (lines.rs:59, :106 gone; def lines.rs:28).
build_pending_line closed branch :2368-2384 -> :2361-2368. lines.rs sort_stops :119 (:151-152) -> :88 (:117-118);
turn_end :861 -> :826 (`d.path = t.path` :832, run_line_turnbacks :836); set_line_one_way :894 -> :859 (Op::Line :873);
settle_on_path :1291 -> :1236. cycle_on_track :1886 -> :1881 (:1891). rederive_ops :294-309 -> :262, writer :293-309.
Readers: build.rs back_run :70 -> :357 (build_on resolves the return once), kind :338 -> :342, runs_once :343;
Terminal scissors crossovers.rs:2212-2223 -> :2207-2219. track-rules.md:92 R20 names loops `(target: T-5667)`; :42 says
D1, D2 are "the only planned divergences"; D3, E10, E12 still free.

## 3. Overlap
- **T-5788**: `apply_runs` cycle.rs:119-124, where T-5667 folds `label_new_loop` (same lines); invariants.rs:161 (I2) beside
  T-5667's :181-186; passing.rs:449, same function as its :466; lines.rs:1242 inside `settle_on_path`, which T-5667
  deletes; `run_ins` gains the kind; test g extends `teardrop_tail`, which T-5667's new case uses. After it, as planned.
- **T-5662**: perdir.rs, impact.rs:275, track-and-service.md :385-395. T-5667 changes no impact.rs code and edits that doc's
  "Loops" section. Either order, at most a doc rebase; not a blocker.

## 4. Minutes. Launch to landing: T-5661 63, T-5695 A 50 (planned 70), T-5664 66. Less: fall-through exists, 2 calls gone, 7 tests just
switch on; more: items 1-4. About 105 min, one landing, flagged (90-150): no split. TASKS.md still says 70.

## 5. Now also T-5667's
1. One partway count off `end_turns` (a Network helper turn_count and lap_price share) replaces `mid_run_reversals`, as
   L5's bound and `route_on_track`'s `fits`. Open lines then count with came_in and lent as cycle_cost does (:1006-1009):
   a platform-only edit on a line with a tail turn may now pass. F names any.
2. `simple_split` runs for loops again once `route_simple` goes (platforms.rs:468, crossovers.rs:2369), or loops lose
   their ordering (every_pass, the out-and-back collapse).
3. `apply_runs` sets `d.balloon` before `run_ins`/`settle_auto` (after T-5788 they read the kind). 4. `CycleInput` holds
   no path: `no_partway` from the handed lap needs a flag set in `of`.
5. Switch on the 7 passing T-5619 tests (13 stay the writer's proof); the "until T-5667" comments (platforms.rs:425, :450)
   and R20's target go.
