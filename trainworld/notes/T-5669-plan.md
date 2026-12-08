# T-5669 / T-5670 / T-5671 plan: the return read only from the store, whole-line callers on the one router (read-only, 2026-12-08)

Master 773ece2ed (T-5664, T-5661, T-5695 A, T-5777, T-5788 landed). T-5662 is on branch tw/t5662 (e13ae7ba1), not yet on master: its
`runnable_back` and new `keep_backs` are read from that diff [P]. Nothing built or run. Lines are master's. Stages 72-7a, 72-8, 72-7b.
Assumes T-5667 (notes/T-5667-plan.md, [C1]-[C3]) and T-5668 (notes/T-5662-plan.md, [D1]-[D3]); checked in section 6. Advisor not called.

## 1. The rule after the landings, and the simplest model
**Store once:** a rail line's return is `line_back`, written only by the one writer (`CycleInput::apply_runs`) when a line is routed,
and by the load fill for a line loaded without one. Nothing works a return out on read: `back_run(l)` is the store, or None for a line
that runs once (E4; "runs once" read from the store [D1]). A part-built line runs back on the slice of its stored return between its
stretch's end stops; with no stored slice (a loop with one lap) on the part's partner tracks, else the router on built track only, else it
previews (notes/T-5658-design.md "Part-built loops", settled). Waypoint edits, the crossover planner's Via candidate and broken lines are
routed by the router and written by the writer; a broken line with no cycle on existing track stays broken (R33), no stop-to-stop fallback.
The after-edit put-back (impact.rs:275) goes: every writer stores a line and its return together, so it becomes a debug check.
**The load fill after the delete:** the partner lookup (`partner_back`, kept anyway for T-5537's `back_run_memo`) where it passes the
line's check, else the writer (`on_track`, both runs), else none (broken). It serves old saves and the load passes that clear a return
(flip, straighten_legs, stop_every_pass, fold_manual). Lines whose return today is the lookup keep it exactly; lines whose return is routed
today (one-way track, asymmetric exact) get the writer's, once. Keeping the worked-out search for old saves keeps ~130 lines for a nicety.
**Two landings, not three.** L1 = T-5669 (readers on the store, part-built slice), about 75 min. L2 = T-5670 + T-5671 (candidates on the
router, then the delete, the fill and the check), about 110, flagged. T-5671 folds in: once T-5670's callers move it is a plain delete plus
a 15-line fill. Left out of 72-8's row: `route_runs`, `Network::route`, `find_path`, `route_hops_t`, bench.rs, lanes_parity.rs. None
reads a return; they are the stop-to-stop layer the turnback proposer (T-5486, D1) and stop clicks (T-5537) still use.
**Rows relied on** (docs/track-rules.md, checked): R18, E4, R20, R21, R25, E5, R29, R32, R33, invariant I1. From T-5667: D3, E12 [C1];
T-5668: E9, E13 [D3]. No new row: L2 adds waypoint edits and broken lines to R20's code column; part-built lines have no row.

## 2. Census by search (production)
L1, rg `back_run\(|back_run_of|back_path_of|back_run_with|line_stretch|back_only_edges`:
| file:line | what it does | change |
|---|---|---|
| perdir.rs:1165-1206 `back_run` | store, else exact/pinned routed (:1172-1203), else `back_run_with` | `runs_once` -> None [D1], else the store. Both worked-out branches move into `runnable_back` [P], which called `back_run` |
| perdir.rs:847 `back_run_of`, net/paths.rs:504 `back_path_of` | worked out, no picks | delete |
| world/load.rs:616, wasm/saves.rs:84 | flip/load repair: `on_track`, else stop to stop where a return works out | stop to stop only for `once` lines; a two-way line with no cycle stays broken (R33) |
| net/paths.rs:423 `line_stretch` | `back_run_with` per candidate stretch (a search per pair) | new `part_back(l, a, b)` (paths.rs): stored slice, else `partner_back` on the part, else router built-only (new `built` flag on `CycleRuns`, cycle.rs) |
| service/build.rs:354 `build_on` | part: `back_run_with` | `part_back`, so stretch and service agree |
| net/paths.rs:441-450 `back_only_edges` | `partner_return` test, else `back_path` | the stored return's edges off the path |
| wasm/vias.rs:251-262, :337-341 | the line's own return stops and turns by `back_run_with` | `net.back_run(id)` |
| tests: lanes_tests.rs:363, oneleg_tests.rs:1022 | `back_run_of` | `back_run_with` (L2 rewrites) |
Keep their code, now read only the store (moves only for a two-way line storing none, after [P] and [D1] a broken one): `back_run` at
platgoal.rs:489, paths.rs:300, validate.rs:696, vias.rs:181, track/vias.rs:317, passing.rs:415, detour.rs:74, migrate_runs.rs:155,
lines.rs:146, platforms.rs:468, turns.rs:345; `back_path` at invariants.rs:145, :171, passing.rs:449, platgoal.rs:567, paths.rs:375,
impact.rs:47, :232, :247, :269, :277, crossovers.rs:1518, onetrack.rs:261, platforms.rs:233, :1072, route_search.rs:405, snapshot.rs:407, turns.rs:362, :408.
L2, rg `back_run_with|check_route_mendable|fallback_route|back_laps|partner_return|routed_back|runnable_back|back = None`:
| file:line | what it does | change |
|---|---|---|
| wasm/vias.rs:285-308 `via_slot` | per candidate: `Network::route`, `back_run_with`, `check_route_mendable`, `back_laps` | `CycleInput::route` on the candidate (`without_plats`, as crossovers.rs:2485); hit on run 0 or 1 as routed; keeps_back = run 1 routed; cost = `cost_s` |
| wasm/vias.rs:81, :163 `drop_line_via` | path set, back None, `run_line_turnbacks` | written by `apply_runs` first |
| wasm/crossovers.rs:2392-2424 Via branch | `Network::route` + `back_run_with` hit test, back None | relocation stays; routed and written as the Line branch above it |
| world/impact.rs:177-197 `fallback_route`, :301-303 | stop to stop for Broken lines | delete; no cycle: no op, the line stays broken |
| world/impact.rs:275 | `line_back`, else `runnable_back` | `line_back`; debug check that an Edited two-way line stores one |
| net/validate.rs:354 `check_route_mendable`; :427 | mendable; `back` None worked out | delete (one caller); None is NoWayBack unless once |
| perdir.rs `keep_backs`, `runnable_back` [P] | drop stale, fill worked out | the fill of section 1 |
| passing.rs:466-469 | loops stop to stop | [C2] loops already on `on_track`; the `route_hops_t` branch goes |
| wasm/links.rs:1316-1330 | uncuts the return only if kept, else None | uncut both paths always (a removed anchor merges pieces) |
| perdir.rs:852, :935, :1001; net/paths.rs:486; perdir.rs:926 | `back_run_with`, `back_partner_plats`, `routed_back`, `back_laps`, `partner_return` | delete (`partner_return` once T-5665 drops paths.rs:372) |
Untouched: load passes leaving the return to the fill (load.rs:573, :585, saves.rs:53, legs.rs:205, decode.rs:1925); removals writing a
non-running line (platforms.rs:526, :591, :605). Tests: plats_tests.rs:556, lanes_tests.rs:363, oneleg_tests.rs:1006-1023 (t4045: memo vs `partner_back`).

## 3. Still guessed or patched after each landing
- After L1: candidates, `check_line` with nothing stored (validate.rs:427) and writers that send None (vias.rs:81, :163,
  crossovers.rs:2423, links.rs:1329, filled by the put-back in the same edit) still work a return out: L2.
- After L2: per-run stop-to-stop runs for the turnback layer (`route_runs`): T-5486. `partner_back` for stop clicks and markers: T-5537.
  The return's stop names (`routed_back_stops`, `back_way_stops`, views): T-5675. Built and asymmetric (`back_built`, `exact_asymmetric`): T-5665.
- The fill runs on every load (no save level), a lookup per line with none. End state now? Yes for the return.

## 4. Files, minutes, routes, money, tests
- **L1 (T-5669), about 75 min**: perdir.rs, net/paths.rs, net/cycle.rs, service/build.rs, world/load.rs, wasm/saves.rs, wasm/vias.rs,
  docs/track-and-service.md :385-395 ("else worked out" goes); tests lanes_tests.rs, oneleg_tests.rs, tests.rs. Like T-5661 (63 launch to
  landing), T-5664 (66), T-5788 (57), plus one helper. Routes move, a little: part-built lines whose stored return is not the worked-out one;
  flip repairs. F at landing; E (one NYC edit_bench: "construct a line" rebuilds `line_stretch`, whose per-pair searches become slices).
  Money: nothing charged here; `trains_to_buy` (money.rs:645) and capacity read the service, so a part-built line's train count can move.
  Tests: G + S. tests.rs:200-380 pass unchanged (:333 the slice, :295 partner step, :363 built-only router). New: a part-built asymmetric
  exact line runs back on its stored return's slice.
- **L2 (T-5670 + T-5671), about 110 min, flagged**: T-5670 60 (72-8's 75 less what is left out), T-5671 50 (delete 20, fill 15, check and
  links 15). Cut at 90: land T-5670's part, file the delete and fill as T-5671. Files: wasm/vias.rs, wasm/crossovers.rs, world/impact.rs,
  net/validate.rs, perdir.rs, net/paths.rs, passing.rs, wasm/links.rs, track-rules.md (R20), track-and-service.md; tests plats_tests.rs,
  lanes_tests.rs, oneleg_tests.rs, vias_tests.rs, impact_tests.rs. Likeliest fix run: waypoint tests pinning a stop-to-stop path
  (vias_tests.rs:579 `two_way_single_track_via_preserved_on_routed_return`) and impact tests expecting the fallback with turnbacks off.
  Routes move: waypoint edits (cheapest cycle); lines only the fallback kept running stop; old-save lines with no partner lookup take the
  writer's return on load, so F on T-007 (saved before T-5662) names them, over 1% to Anita as for T-5668; S on NYC and Tallinn. No E.
  Money: waypoint edits charge through `run_line_turnbacks` -> `TrackApi::run` (edits.rs:43) -> `apply_paid` (history.rs:57),
  `trains_to_buy` buys for the final cycle; the Via offer's price (laid singles' `edge_cost`, crossovers.rs:2488) is the same formula on
  the routed cycle; a line no longer rescued is broken, so no trains bought (S lists it); the fill charges nothing, as `keep_backs` today.
  Tests: G + S. New: a waypoint on double track leaves `line_back` Some and joined (`cycle_gap` None); a broken line with no cycle stays
  broken with turnbacks off; a line loaded with no return and no partner lookup gets the writer's. No switched-off test names T-5669,
  T-5670 or T-5671 (rg); T-5543's (her_cases_tests.rs:100) waits on L2 but is its own task.

## 5. Overlap
- T-5667 (tree t5667, no sim edit yet): cycle.rs, invariants.rs, paths.rs, passing.rs, turns.rs, platforms.rs, crossovers.rs, lines.rs, both
  docs. L1 shares cycle.rs (a flag beside its LapRules), paths.rs (other functions); L2 passing.rs:466 [C2], crossovers.rs (other branch). After it.
- T-5668 (plan): paths.rs, perdir.rs, load.rs, impact.rs, saves.rs, mend.rs, save level. L1 needs [D1]; L2's fill follows its ring step [D2].
- T-5662 (branch): perdir.rs, impact.rs:275: L1 edits `runnable_back`, L2 replaces it. After it lands.
- T-5773 (tree t5773, uncommitted): world/load.rs, lanes_tests.rs, both docs, station files. L1 shares load.rs (another place) and
  lanes_tests.rs: a rebase. L2: docs only.
- T-5665 (72-6b): paths.rs, build.rs, vias.rs, load.rs; either order, the later drops `partner_return`. Open trees: platform-seams-2
  (world/load.rs, 2 lines) a rebase for L1; the other seven share no sim file.

## 6. Check after T-5662, T-5667 and T-5668 land (one rg each)
[P] `runnable_back` and the new `keep_backs` on master; `back_to_keep` gone. [C1] `route_simple`, `settle_on_path` gone (no
`back_run_with` at lines.rs:1241). [C2] passing.rs:466 routes loops by `on_track`. [C3] no `back = None` at lines.rs:835, :870.
[D1] `runs_once` reads the store (no `back_laps` at paths.rs:480); `back_laps`' only caller is vias.rs:308. [D2] where T-5668's ring
load step sits (L2's fill runs after it). [D3] E9, E13 in track-rules.md.

## Deletes
L1 (T-5669) symbols: back_run_of, back_path_of. Net lines: <= -20
L2 (T-5670 + T-5671) symbols: fallback_route, check_route_mendable, back_run_with, routed_back, back_partner_plats, back_laps. Net lines: <= -150
