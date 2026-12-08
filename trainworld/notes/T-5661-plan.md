# T-5661 plan: open simple lines use the full-loop router (read-only, 2026-12-08)

Master 61c84a714 (T-5659, T-5660 landed; T-5663 folded into T-5664). Nothing built or run. Lines are master's. Stage 72-3b.
Advisor not called (trainworld rule: only when the brief asks).

## 1. The rule after this landing
An open rail line's stop edit is routed by one router, `CycleInput::route` (cheapest cycle on the track there is), and
written by one writer, `CycleInput::apply_runs`, which stores the return it routed in `d.back` whenever that return
closes the cycle with run 0. Stop to stop survives only as (a) the orderer: `edited_stops` still picks the stop order and
splits a leg's station into the run along its leg (autofill with its path as a hint, the path itself thrown away), and
(b) `route_runs`, the per-run fallback that hands the turnback layer (`lay_line` -> `write_cycle_runs`) runs to lay
crossovers for. A per-run return that does not join run 0 is not stored (None): `write_cycle_runs` writes the cycle once
it is laid, and with turnbacks off the edit refuses with NoWayBack and offers crossovers, as today. Storing it would make
the line Broken after T-5664 and turn that offer into a plain refusal. Loops keep today's path until T-5667.
Store-once check: no new derived state. `settle_routed`'s keep test (exact, Pinned return, asymmetric) is gone:
every open line stores its routed return the same way.

## 2. Census by search (production; rg `route_simple|settle_routed|settle_on_path|run_line_or_offer|req_side|routes_simply|route_on_track|edited_stops|apply_runs|on_track(|back_run_with|line_back`)
| file:line | what it does | change |
|---|---|---|
| wasm/platforms.rs:452-473 `route_on_track` | simple line: `route_simple` stop to stop first (:460), then route_runs, then cycle; others: cycle first | open lines: split/order step (new `simple_split`, first 4 lines of `route_simple`), then one chain: cycle -> route_runs -> route_runs(no plats), all filtered by `fits`. Closed stops keep `route_simple` first |
| wasm/platforms.rs:479 `settle_routed` | apply_runs, return kept only if exact/Pinned/asymmetric | delete; inline `d.back = apply_runs(..)` filtered by `net.cycle_gap(&[path, back]).is_none()` |
| wasm/platforms.rs:421 `route_simple` | stop-to-stop route, settle_on_path, back None | loops only; calls `simple_split` |
| wasm/platforms.rs:519 `plan_removal_ops`, :619 `commit_line` (Add + Dry), :976/:981 `other_end_follows` (exact only) | call `route_on_track` | none in code; removals, clicks, markers' dry runs and set_stops/add_stop (lines.rs:75, :1072) now get the router |
| wasm/crossovers.rs:2383-2397 `build_pending_line` Line, simple branch | stop to stop + settle_on_path, back None or `on_track` when `strict` | open: `simple_split` then the shared cycle code below (:2399-2409); `strict` goes. Closed stops keep the branch |
| wasm/crossovers.rs:2514 offer verify, :2596 accept, detour.rs:106 | call `build_pending_line` | none; open lines verified and accepted on the cycle |
| wasm/crossovers.rs:2266-2271 `PendingLineEdit::Line` `pick`, `req_side`, `force` | never read (only declared and passed None) | delete the 3 fields; 5 literals: lines.rs:51, :110, :1042, :1095, platforms.rs:649 |
| wasm/lines.rs:45-60 `set_line_with_trains` | edited_stops, settle_on_path, `run_line_or_offer`; no route -> planner | runs autofilled from edited_stops (or the stops as given), then `commit_line(.., Add, false, Real)`; Err -> `no_route`. Same charge path, offer rule (OneTrackStop/NoWayBack) and detour check |
| wasm/lines.rs:1080-1106 `run_line_or_offer`, `_pre` | turnbacks then planner | delete (one caller) |
| wasm/lines.rs:101-110 `order_stops` | edited_stops(hand), settle_on_path, back None, run_line_turnbacks_inner(allow_dup) | autofill as now, then `commit_line(.., Add, true, Real)`; the planner fallback goes (commit_line has it) |
| wasm/lines.rs:148-152 `sort_stops` | settle_on_path + run_line_turnbacks | open lines (the `!closed` branch): `commit_line(.., Add, false, Real)`; a loop keeps today's two lines until T-5667 |
| wasm/lines.rs:1296 `settle_on_path` | Auto stops settled on the stop-to-stop path + worked-out return | callers left: route_simple and build_pending_line, loops only (T-5667 deletes) |
| wasm/detour.rs:74 `snapshot_line_hops` | run-1 hops from `back_run_with` (worked out) | `net.back_run(id)`: the return that runs, so the detour check compares what changed |
| wasm/turns.rs:287 `write_cycle_runs`, crossovers.rs:1897 `cycle_on_track` | write the cycle when runs don't join / turnbacks off | none (they now mostly find the runs joined) |
| docs/track-rules.md:92 R20 | code column "target T-5472" | names `route_cycle` + `apply_runs` for open lines; loops still T-5667 |
Not this task: lines.rs:871 `turn_end` (loop, T-5667); vias.rs:83, :167 waypoints, platforms.rs:1015 `pick_best_runs` (turnbacks off), load.rs:618, saves.rs:53/:86, links.rs:1328 (T-5670 / T-5662); onetrack.rs:254 (keeps a route that holds, T-5664's `check_route_with`).
Readers whose answer moves because more lines store a return: paths.rs:345 `exact_asymmetric` (a simple line becomes `simple_asymmetric` alone: right), service/build.rs:343, history.rs `back_watch` (back over touched edges, mostly the same edges as run 0), save/encode.rs:126 (one more return per edited open line in the save; format unchanged).

## 3. Still guessed or patched after this landing
- Order and leg split still come from the stop-to-stop search (`edited_stops`): T-5537 37-2b, T-5674.
- `route_runs` per-run fallback, and open lines that run once (CycleInput refuses a run 1 under 2 stops): T-5670, T-5668.
- Waypoints, `turn_end`, loops still stop to stop with back None: T-5670, T-5667. Loaded lines keep None until edited: T-5662.
- Built and part-built read the partner or the worked-out return (paths.rs:365 `back_built`, :423) while the service runs the stored one; a stored return off its partner on blueprint track could count as built. This exists today for lines `lay_line` rewrote; T-5661 widens it. T-5665 should follow T-5664 and this.
- After-edit put-back (impact.rs:275) unchanged: T-5671.
- End state now? No: each remaining piece is its own 65-75 minute landing (scan, waypoints, built). Only the one-line detour snapshot is folded in.

## 4. Files, minutes, routes, money, tests
- Files: wasm/platforms.rs, wasm/crossovers.rs, wasm/lines.rs, wasm/detour.rs, docs/track-rules.md; one test file (below).
- Minutes: about 80, one landing, flagged (plan 75; T-5659's writer landing ran 2 runs). Likeliest fix run: tests that assert a simple line's stop-to-stop path.
- Moves routes: yes. Every edited open simple line's run 0 and return come from the cycle router. F (NYC figure diff) at landing, and E (one NYC `edit_bench`): each simple stop edit gains a cycle search on top of the two `edited_stops` calls.
- Money: `TrackApi::run` (edits.rs:43) -> `apply_paid` (history.rs:57) and `trains_to_buy` (money.rs:645) buy for the final cycle, so a moved line can need a train more or less; `run_free` (edits.rs:264) for laid turnbacks unchanged; offer price (laid singles' `edge_cost`, plan_crossovers_for_edit_inner) and detour `saved_s`/price (detour.rs) same formulas, verified on the cycle route; `set_line_with_trains` charges through the same `run_line_turnbacks_core` commit.
- Tests: G + S (S should show no change: load paths are untouched). New, in wasm/stop_edit_tests.rs on a library scene: a simple open line on double track with a stub end; `add_stop` leaves `line_back` Some, joined to run 0 (`cycle_gap` None) and equal to `CycleInput::route`'s run 1; undo puts back the old record. Second case: a platform click on a leg station of a simple line still puts it in the run along its leg. Try T-5619's (20) and T-5545's switched-off tests once.

## 5. Overlap with open trees
- planners-walk (T-5772 A): shares wasm/crossovers.rs only (its edits :216-:653, :1350, :1638, :2159; ours :2266-:2409); a rebase, no shared function.
- purpose-delete (T-5501): none (validate.rs, corridor.rs, impact.rs untouched here).
- T-5664 (next): shares wasm/lines.rs (its :86, :192; ours :45-152, :1080-1106). Land T-5661 after it: the cycle_gap filter in section 1 is there for T-5664's strict check.

## Deletes
symbols: settle_routed, run_line_or_offer, run_line_or_offer_pre, req_side
net lines: <= -50
