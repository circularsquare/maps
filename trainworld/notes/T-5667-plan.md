# T-5667 plan: loop lines go through the writer, T-5619 folded in (read-only, 2026-12-08)

Master 9a05ea077 (T-5660, T-5666a, T-5729, T-5772 landed). Nothing built or run. Lines are master's. Stage 72-3c.
Assumes T-5661 (notes/T-5661-plan.md) and T-5695 (balloon-kind tree; its plan file not written yet) land first: each
assumed outcome is tagged [B1]-[B3] (T-5661) or [A1]-[A3] (T-5695), checked in section 6. Advisor not called.

## 1. The rule after this landing
A loop line's laps are written by the one writer, as an open line's runs are: `CycleInput::route` routes them,
`apply_runs` stores lap 0 in `path` and lap 1 in `back`. The search runs in the stored kind (`balloon`, T-5729), or
`LapMode::Either` when the edit closes a new stop list (F11), keeping the handed lap's shape (L5): no more partway
reversals than it has, else its kind alone, else none (broken, R33); a reroute never changes a kept loop's kind. A
balloon has one lap (her 12-07, T-5723) and runs once; a ring set both ways gets lap 1 by L6 or none. A balloon's first
stop is a line end for `line_turns` (L9, D2); a ring has none. Stop to stop is left for loops only as the orderer
(T-5661's `simple_split`: `every_pass`, the out-and-back collapse) and `route_runs`, the fallback that hands the
turnback layer a lap to lay crossovers for.
**Store once:** the lap (path, back) and the kind are stored, nothing re-derives them on edit; `label_new_loop`'s
relabelling folds into `apply_runs` (newly closed lists only), and the stop-to-stop lap with its worked-out wrap goes.
**T-5619 folds in:** its 20 tests are this writer's proof, and new writer tests plus switching those on is the same work
twice. Cut line: tests still failing at 90 minutes only on moved numbers stay ignored naming T-5619 (a 30-minute leftover).
**Rows relied on** (docs/track-rules.md, checked): R9 (I1), R18 with E4, R20, R21, R27, R28, R33, R35, D1, D2. New: D3, E10, E12.

## 2. Census by search (production; rg `route_simple|settle_on_path|label_new_loop|closed(|stops_closed|CycleInput::(of|route|on_track|apply_runs)|line_turns|runs_join|runs_once|line_balloon|turn_end|set_line_one_way`)
| file:line | what it does | change |
|---|---|---|
| net/cycle.rs:49 `CycleInput::of` | mode Balloon if `d.balloon` else Circle; lap 1 = run 0 reversed for a two-way loop | mode: Balloon if `d.balloon`; Circle if the stored line is a loop with the same first stop; else Either. A balloon gets no run 1 (as E4) |
| net/cycle.rs:102 `runs()` | `no_partway: false` | `no_partway` when `d.path` (the handed lap: the stored one, or `turn_end`'s) has no partway reversal [A1] |
| net/cycle.rs:132 `route` | one search | L5: bounded search, then the kind alone. Open lines unchanged |
| net/cycle.rs:118 `apply_runs` | settles stops, path, return | also sets `d.balloon` from `lap_kind` of lap 0 when the list is new or its first stop moved (`label_new_loop`'s body and test) |
| net/cycle.rs:138 `on_track` | None unless both runs routed | a loop's empty lap 1 is an answer (stored None, L7) |
| wasm/turns.rs:287 `write_cycle_runs` (:289) | skips closed stop lists | skip goes |
| wasm/turns.rs:342 `runs_join` | chains run 0 into run 1 (`cycle_gap`) | per lap for loops: the I1 rule moves from invariants.rs:181-186 to one `Network::runs_gap` both call |
| wasm/turns.rs:356 `line_turns` (:359) | nothing for closed lists; needs a return | ring: none; balloon: lap 0's last entry, no return needed (F16) |
| wasm/crossovers.rs:2043 `terminal_alt_ends` | needs a drawn run 1 | a one-lap balloon reads run 0 at both ends |
| wasm/platforms.rs:418 `route_simple`, :457 its branch | loops stop to stop first [B1] | delete; loops take T-5661's open-line chain (cycle, then `route_runs`) |
| wasm/platforms.rs:553-558 `commit_line` | clears `balloon` when the list opens or its first stop moves | clears only when a loop's first stop moves, so `turn_end`'s `balloon = true` reaches the search |
| wasm/platforms.rs:577, :622; crossovers.rs:2377, :2390; lines.rs:59, :106 | `label_new_loop` calls | delete (`apply_runs` labels) |
| wasm/crossovers.rs:2368-2384 `build_pending_line` simple branch | closed lists stop to stop [B1] | delete; the shared cycle code below serves loops |
| wasm/lines.rs:119 `sort_stops` (:151-152) | loop: `settle_on_path` + `run_line_turnbacks` [B1] | `commit_line(.., Add, false, Real)` as open lines |
| wasm/lines.rs:861 `turn_end` | stop-to-stop lap, `run_line_turnbacks` | `d.path = t.path`, `balloon = true`, then `commit_line(.., Add, ..)`: the router keeps the right click's lap by L5 (turn_tests :53, :115) |
| wasm/lines.rs:894 `set_line_one_way` | bare `Op::Line` on a loop | a loop goes through `commit_line`, so a ring's lap 1 is routed or dropped |
| wasm/lines.rs:1291 `settle_on_path` | worked-out wrap for stop-to-stop lines | delete (no caller left) |
| passing.rs:466 | loops routed stop to stop when places move | `on_track` for loops too |
| net/paths.rs:479 `runs_once` | one way, or `back_laps` fails | also true for a balloon (T-5668 replaces the rest) |
| wasm/crossovers.rs:1886 `cycle_on_track`; world/impact.rs:51, :294-309 `rederive_ops` | call the writer | none in code; loops now get L5 and the one-lap balloon |
| docs/track-rules.md | R20 code; Part A "two planned divergences" | R20 names the writer for loops; new D3 (rings both ways: two laps, one line; her 12-07 answer), E10 (exception to R21, L5), E12 (exception to R18: a balloon runs one way around its loop, until T-5723); Part A says three divergences |
Not this task: vias.rs:83, :167, :308 and impact.rs:179 `fallback_route` (T-5670); load.rs:609, saves.rs:76 (T-5662);
route_search.rs:244, :357 turn offers' `lap_kind` (T-5682).
Readers whose answer moves: service/build.rs:70 `back_run` (balloons now run once; rings run the stored lap 1),
:338 kind; capacity and turn counts (T-5695's run-end helper [A2]); turns.rs:405 `line_crossovers`, crossovers.rs:1512,
:2212-:2223 (balloon Terminal scissors now count as the line's); snapshot.rs:404, :474 (`runs_once`); vias.rs:83/:167
reach `write_cycle_runs` through `lay_line`, so a loop's waypoint edit is now rewritten as a lap where its laps don't join.

## 3. Still guessed or patched after this landing
- Turnbacks off and no lap on existing track: `route_runs`' stop-to-stop lap is stored with its jump, because
  `check_line` checks no loop wrap (F2): L11, not in the T-5664 now being built; file it after T-5668 (it needs L8).
- Rings: "runs once" still worked out (`back_laps`), a both-ways ring with no stored lap 1 still runs a worked-out return: T-5668 (L8, L10, E9).
- Loops in saves keep their stop-to-stop laps until edited: T-5662 (fill on load), T-5668 (one-time crossover mend).
- Waypoint edits and `fallback_route` still route stop to stop first: T-5670. Turn offers: T-5682. Built and part-built: T-5665, T-5669.
- End state now? Yes for the writer: every loop edit path in section 2 reaches it. The rest are their own tasks.

## 4. Files, minutes, routes, money, tests
- Files: net/cycle.rs, invariants.rs, net/paths.rs, passing.rs, wasm/turns.rs, wasm/platforms.rs, wasm/crossovers.rs,
  wasm/lines.rs, docs/track-rules.md, docs/track-and-service.md "Loops"; the test files below.
- Minutes: about 110, one landing, flagged: writer 65 (notes/T-5658-balloon-simpler.md's figure after the flag), tests
  45 (T-5619's 50). Launch to landing of like runs: T-5659 writer 66 min (2 runs), T-5660 82, T-5729 111.
  Likeliest fix run: assertions on balloon round trips, train counts and marks (the stub run is now in the lap).
- Moves routes: yes. Edited loops are routed by the router; balloon laps gain their stub run or tail turn; balloon first
  stops get turnbacks and Terminal scissors; a both-ways balloon runs once (master may run it twice: F names any such
  line). At landing: F (her 12-07 bar: no line over 20%, average under 3%) and S (lines stopped or turned one way on NYC
  and Tallinn, listed). No edit_bench: NYC has few loops.
- Money: `TrackApi::run` (edits.rs:43) -> `apply_paid` (history.rs:57), `trains_to_buy` (money.rs:645) buy for the
  final service (a longer balloon lap may need a train more; a balloon now running once, a set fewer). Turnbacks and
  scissors `lay_line` lays are blueprints laid free (`run_free`, edits.rs:264), charged on built host by
  `finalize_line_crossovers` (crossovers.rs:2669), as at any line end. Offer price (`plan_crossovers_for_edit_inner`,
  crossovers.rs:2493) and detour `saved_s` (detour.rs:84, `cycle_cost` lap by lap): same formulas, now on the stored lap.
- Tests: G + S. T-5619's 20 back on (turn_tests 4, stop_pass_tests 6, tests.rs 4, capacity/tests, derived_route_tests,
  transition_tests, loop_way_tests, stop_edit_tests, tests/route_tests 1 each; `station_links_save_and_load` gets
  `w.allow_invariant_breaks()` before its raw writes). Watch turn_tests :53, :115 (L5's bound), route_tests :327 (a long
  closing arc stays a ring), stop_edit_tests :164-184. Try T-5545's 8 once. New: one case on `teardrop_tail`, a
  both-ways balloon stores no lap 1 and runs once.

## 5. Overlap
- T-5661 (plan): platforms.rs, crossovers.rs, lines.rs, detour.rs, track-rules.md, stop_edit_tests.rs: same functions; after it.
- T-5695 (tree balloon-kind, uncommitted): net/cycle.rs, validate.rs, invariants.rs, runs.rs, service.rs, service/build.rs,
  capacity.rs, wasm/platforms.rs, polylines.rs, cycle_tests.rs, tests.rs, derived_route_tests.rs, track-and-service.md.
  Shared: cycle.rs, invariants.rs, platforms.rs, two test files with T-5619 ignores, the doc. Start after it lands.
- T-5664 (tree t5664, uncommitted): validate.rs, paths.rs, perdir.rs, impact.rs, ops.rs, onetrack.rs, lines.rs (:86),
  copy.rs, lanes_parity.rs, tests (route_tests, exact_tests, plats_tests). Shared: paths.rs (another function),
  lines.rs (another function), route_tests.rs; a rebase. All three move routes: one at a time.
- Open trees: her-cases (scenes.rs, her_cases_tests.rs) shares no file; rerun its balloon cases after. platform-seams-2
  (world/, stations): none. planners-walk landed (T-5772, 9a05ea077). The rest touch no sim file.

## 6. Check after T-5661 and T-5695 land (one rg each)
[B1] `route_simple` is called only for closed lists; `build_pending_line` keeps a closed-only stop-to-stop branch;
`sort_stops`' loop branch still calls `settle_on_path`. [B2] `route_runs` stays as the fallback, `fits` filters it.
[B3] `settle_routed` gone, `route_on_track` stores `apply_runs`' return. [A1] a Network helper counts a lap's
partway reversals (`mid_run_reversals` calls it; else use `lap_price(..).1`). [A2] service, capacity and `turn_count`
count a balloon's run end once and `run_ins` gives a balloon lap its own last entry. [A3] `CycleInput::runs` still
takes the stored kind, and how many T-5619 ignores remain (20 today).

## Deletes
symbols: route_simple, settle_on_path, label_new_loop
net lines: <= -40
