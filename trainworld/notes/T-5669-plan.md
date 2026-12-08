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

## 7. Recheck on master 53dfc92e2 (2026-12-08)
Read-only, rg on master, nothing built or run. Advisor not called. [P], [C1], [C2], [D3] hold (orchestrator's rg, mine agrees).

**[C3] holds in meaning; the lines moved.** wasm/lines.rs:826 is `turn_end` (was :835) and :860 is `set_line_one_way` (was :870):
the same two places, 9-10 lines up. Both now go through the one writer: `turn_end` sets `one_way` and hands `commit_line_in(.., keep_kind)`
(-> `route_on_track` -> `apply_runs`; a one-way loop stores no return, E4); `set_line_one_way` on a closed rail loop clears run 1 and
`back`, then `commit_line` (the writer stores lap 1 or none, L7). The `back = None` in both clears the writer's input; neither is a writer of
None. The one None write left is `set_line_one_way`'s fallback, the bare `Op::Line` at :867 when `commit_line` refuses: a both-ways
ring with no lap 1, which by E9 runs once and by E13 is routed again on load and after the next track edit. **For L1: nothing.** Since
T-5668 `back_run` already returns None for every closed line storing no lap 1 (`runs_once_with` reads `has_back`, paths.rs:483), and
L1 only drops the fallback for open lines. L2 lists :867 beside the other None writers (vias.rs:81, :163, crossovers.rs:2418, links.rs:1329).

**[D1] stays for L2.** `back_laps` (paths.rs:490) has three callers: perdir.rs:1115 `runnable_back` (the fill: on load via `keep_backs`,
and after an edit via the put-back at world/impact.rs:286), world/impact.rs:197 `fallback_route`, wasm/vias.rs:308 `via_slot`. `runs_once`
no longer calls it, which is what L1 needed. All three go in L2: the fill turns into partner-then-writer, `fallback_route` is deleted, and
`via_slot` moves to the router. Also done already: the worked-out branches the plan moved out of `back_run` sit in perdir.rs:1154
`worked_back` (exact/pinned routed, else `back_run_with` at :1188), shared by `back_run` (:1150) and `runnable_back` (:1116). L1's
perdir edit shrinks to: `back_run` returns None at :1150 instead of `self.worked_back(l)`, `worked_back` becomes fill-only, `back_run_of`
(:847) goes.

**[D2]** T-5668's ring step is world/load.rs:54-62, in `reload_with`, after `keep_backs` (:50) and `migrate_runs` (:53). Correction to
section 5: the fill runs *before* the ring step, not after it (the step takes the rings the fill left). L2's fill replaces `keep_backs` at :50.
The ring step already does "partner first (via the fill), else the writer" for rings, which is L2's fill rule, so L2 can fold the two into
one loop.

**New: the flip repair's "once" changed meaning.** world/load.rs:617 and wasm/saves.rs:71 take `once = line_runs_once(l)`, which since
T-5668 is also true for a both-ways ring storing no lap 1 (E9). Such a ring skips `on_track` (load.rs:620, saves.rs:74) and is routed
stop to stop with `back = None` (load.rs:627, saves.rs:82), which keeps it "once": nothing ever tries the writer on it again here. So L1's row for
these two places uses `set_once(l, stops, path)` (the setting alone): every line not set once tries `on_track` (which accepts a loop with
no lap 1, L7), stop to stop stays only for loops set once, and the `back_path_of` filter goes (load.rs:625, saves.rs:80).

**net/cycle.rs is not needed for L1.** The plan's `built` flag on `CycleRuns` serves only `part_back`'s third step (the part's way back
when no stored slice exists and the partner lookup fails: the one-way single ring of tests.rs:363). Instead, that step calls the stop-to-stop router
`route_hops_t` on the part's own run-1 stops (`back_own` over the part's stops and path), with `rules.for_run(1)` and the line's tram flag,
and keeps the result only if every entry is `entry_built`. Today the part reads the same way: line_stretch (:423) -> `back_run_with` ->
`routed_back` -> `route_hops_from`/`route_hops_t`, then the all-built filter. So this step moves no part-built line, as the design note
("Part-built loops") promises. A search limited to built track could find a way back that today's code misses, turning a previewing
line into a running one. That is a change players would see, so it gets its own task once t5545 lands, if it is wanted at all.
`route_hops_t` stays after T-5671 (it is part of the stop-to-stop layer that T-5486 and T-5537 keep), so L2 deletes nothing that L1 adds. What is lost
on the part only: `routed_back`'s extras (the T-5181 partner-platform preference on 3+ tracks, the T-5049 Terminus arrival, the
reversed-stops fallback); a part-built line on 3+ tracks could change platform there, and F at landing would name it. For the record, t5545
edits cycle.rs at :91-96 (`CycleInput::of`), :157-165 (`apply_runs`) and :447-449 (`Pass::new`). A flag would have touched
`CycleRuns` (:233-251), `runs()` (:115-127), the edge test at :516 and every `CycleRuns` literal in the tests: probably different hunks, but
nothing to rebase if it is skipped.

**Open trees now:** t5545 touches wasm/exact_tests.rs (11 lines), so put L1's new test at the end of that file. platform-seams-2 still holds
uncommitted world/load.rs (2 lines) and lanes_tests.rs (76 lines), a rebase for L1's one-line change at :363. t5790 touches only
local-splits.json. t5773 is no longer an open tree.

Census again, production (rg `back_run\(|back_run_of|back_path_of|back_run_with|line_stretch|back_only_edges` in sim/src/track):
| file:line now (plan's) | what it does now | L1 |
|---|---|---|
| perdir.rs:1143-1151 `back_run` (:1165-1206) | runs once -> None; store; else `worked_back` (:1150) | **shrank**: None instead of :1150 |
| perdir.rs:1154-1190 `worked_back`, :1188 `back_run_with` (new) | exact/pinned routed, else worked out; for `back_run` and `runnable_back` | fill-only; L2 |
| perdir.rs:847 `back_run_of` (same) | `back_run_with` with no picks | delete |
| perdir.rs:852 `back_run_with` (same) | partner, else `routed_back` | L2 |
| net/paths.rs:384-436 `line_stretch`, :423 (same) | `back_run_with` per candidate stretch | `part_back`: stored slice, else partner, else `route_hops_t` all-built |
| net/paths.rs:442-451 `back_only_edges` (:441-450) | `partner_return` test, else `back_path` | the stored return's edges off the path |
| net/paths.rs:494, in `back_laps` (was `runs_once`'s at :480) | **meaning changed**: `back_laps` only, called by the fill, fallback_route, via_slot | L2 |
| net/paths.rs:519 `back_path_of` (:504) | `back_run_of`'s path | delete |
| service/build.rs:354 (same); :320 `line_stretch` | whole: `back_run`; part: `back_run_with` | part: `part_back` |
| world/load.rs:625 (:616) | flip repair: stop to stop where `back_path_of` finds one; **`once` (:617) now includes E9 rings** | `set_once`, drop the filter |
| wasm/saves.rs:80 (:84) | the same in `reroute_against_ways`; `once` at :71 | the same |
| wasm/vias.rs:255, :262 (:251-262) | `via_slot`: the line's own return stops and reversals | `net.back_run(id)` (`d` is the stored line, at most one via removed) |
| wasm/vias.rs:341 (:337-341) | `via_slot_relaxed`: the same | `net.back_run(id)` |
| wasm/vias.rs:294 (:285-308) | candidate return | L2 |
| net/validate.rs:356, :427 (:354, :427) | `check_route_mendable`; None worked out | L2 |
| world/impact.rs:196 (:177-197) | `fallback_route` | L2 |
| wasm/crossovers.rs:2411, `back = None` :2418 (:2392-2424, :2423) | Via branch | L2 |
| paths.rs:577 `stretch_runs_once`; wasm/lines.rs:725, links.rs:262 (`back_only_edges` callers) | read | unchanged |
Read the store after L1, code kept: `back_run` at platgoal.rs:489, migrate_runs.rs:155, passing.rs:415, track/vias.rs:317, paths.rs:300,
validate.rs:725 (:696), detour.rs:74, lines.rs:136 (:146), wasm/vias.rs:181. Gone since the plan: `back_run` at platforms.rs:468 and
turns.rs:345. `back_path` (22 sites, meanings unchanged): invariants.rs:156, :182; passing.rs:450; platgoal.rs:567; paths.rs:375, :447;
impact.rs:48, :239, :258, :280, :288 (the put-back is :286, was :275); crossovers.rs:1518; onetrack.rs:262; platforms.rs:233, :446, :1040;
route_search.rs:405; snapshot.rs:407; turns.rs:351, :376, :425. Name-only matches, no reader: net.rs:1521, service.rs:129,
route_search.rs:166, oneway.rs:533 (comments), history.rs:619 `put_back_run`, money.rs:460 `line_stretch_speeds`. Tests:
lanes_tests.rs:363, oneleg_tests.rs:1022 (`back_run_of` -> `back_run_with`); plats_tests.rs:556, impact_tests.rs:840 (L2);
tests.rs:195, :326, :358 (`line_stretch`). Docs: track-and-service.md :377-386 (now there, was :385-395) says the load fill stores
"`back_run`: partner, else `back_run_of`": it becomes "`runnable_back`", and reading is the store only; :2279-2283 (part-built) gains
"back on the stored return's slice".

**L1 final production files:** sim/src/track/perdir.rs, sim/src/track/net/paths.rs, sim/src/track/service/build.rs, sim/src/track/world/load.rs, sim/src/track/wasm/saves.rs, sim/src/track/wasm/vias.rs, docs/track-and-service.md

**Brief decisions** (tests: tests.rs, lanes_tests.rs:363, oneleg_tests.rs:1022, one new test at the end of wasm/exact_tests.rs)
- Don't touch net/cycle.rs (t5545 is open), `back_laps`, `runnable_back`, `keep_backs`, `worked_back`'s body, `fallback_route`, `via_slot`'s
  candidate loop (vias.rs:285-310), validate.rs, crossovers.rs or lines.rs:826/:860: they are all L2's or already fine. No new fallback in `back_run`:
  a two-way open line reading None after an edit means a writer sent None; name the writer in the report.
- `part_back(l, a, b)` in paths.rs: (1) the stored return's entries between the part's end stops; (2) else `partner_back` on the part,
  every entry built; (3) else `route_hops_t` over `back_own` of the part, `rules.for_run(1)`, every entry built; (4) else None, and the plan previews.
  `line_stretch` and `build_on` both call it.
- Flip repair (load.rs:617, saves.rs:71): `once = set_once(..)`, not `line_runs_once`.
- New test, `a_part_built_asymmetric_exact_line_runs_back_on_its_stored_slice`: scene `double_line()` (docs/test-scenes.md); by the player's
  tools, draw a double on from `east_end` to (4500, 0) and put station Far at 4200 without constructing either; line L West, Mid, East, Far;
  `set_line_exact(l, true)`; `set_exact_back_stops(.., &[far, east, west])` (the helper at exact_tests.rs:9). **Premise first:**
  `!line_constructed(l)`, `line_stretch(l)` is a part from West to East, `exact_asymmetric(l)`, and the stored `line_back` stops are
  [Far, East, West]. If the premise fails, stop and report; don't reshape the scene. Claim: the service's run 1 stops are [East, West] and its path is the
  stored return's entries from East to West.
- The existing part-built tests in tests.rs (:200-380, own `world()` fixtures) must pass unchanged; :363
  `a_partly_built_one_way_loop_arc_is_watched_for_its_way_back` covers step 3. Don't edit their assertions to make them pass.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` green and `node trainworld/checks/gates.mjs --change refactor`;
  the report lists any line whose part-built return moved.
