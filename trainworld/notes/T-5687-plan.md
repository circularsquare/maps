# T-5687 plan: delete the rest of the stop router

**Second Neon check folded (orchestrator 18, 12-10; notes/T-5687-check2.md, PASS WITH FIXES):** all of its section 5 is part of this plan: upkeep_of_a_ten_km_line_and_its_shares (wasm/tests/ground_tests.rs) updated for l2's built crossover; a_partly_built_line_pays_upkeep_on_the_part_it_runs and the addtrack_tests.rs:742 case restated as Planned until Construct; partly_built_line_stretch_scans_complexes_once goes with its premise; t3952 makes its line with set_line_with_trains; docs/ui-inspectors.md and docs/architecture.md drop the T-3474 rule; service/build.rs joins the production files (its unused `cx` goes); stop_places stays; `stretch_runs_once` becomes `line_runs_once` (bool).

**Her 12-10 call replaced the D5 row** ("it might be simpler and more consistent to just not run the line at all"):
a line runs only when its whole plan is built; otherwise it is Planned, as a line wholly on blueprint track is today.
`part_back`, `part_cycle` and the D5 row are out of this plan. Where a section below still names them, this block wins:
- **Changes, cycle.rs:** no `free_ends`, no `part_cycle`; only `fixture_path` (test only) is new. Where the Neon check
  pointed `t3952` at `part_cycle`, it reads `CycleInput::route` on a two-stop line instead.
- **Changes, paths.rs:** `line_stretch_with_back`, `part_back`, `StoredBack`, `stored_back` go; `stop_places` goes
  if nothing else reads it. `line_stretch` and `stretch_runs_once` become "the whole plan when `line_constructed`,
  else None" (their readers keep compiling; the `part` branches behind them die, see the follow-up).
- **Changes, runs.rs:** none (no alignment needed).
- **service/build.rs `build_line`:** the T-3474 branch (build.rs:328-335) goes: `build_on(net, l, None,
  net.line_constructed(l), net.back_run(l))`. A line not wholly built previews, `running` false.
- **Docs:** no D5 row. track-rules.md gets one rule row instead: "A rail line runs only when all its track,
  stations and platforms are built; until then it is planned." Code `service/build.rs` `build_line`; check the
  restated `a_wholly_planned_line_previews_its_plan_without_running` (tests.rs:401). track-and-service.md :2312 and
  the T-3474 paragraph say the same. SPEC.md's sentence on partly built lines, if any (grep "partly built").
- **Restated tests** (each now shows "not wholly built: Planned, not running; after Construct: running"):
  `t5870_whole_outward_built_blueprint_return_keeps_part_back` (polylines_tests.rs:837),
  `a_built_arc_of_a_planned_loop_runs_both_ways` (tests.rs:373), `a_partly_built_one_way_stretch_never_returns_over_unbuilt_track`
  (tests.rs:411), `t4036_terminus_at_anchor_as_split` and `t4036_reads_of_a_line_ending_at_anchor_as_split`
  (derived_route_tests.rs:60, :97, if their lines are not wholly built), and every other test reading `line_stretch`
  or `ls.part` (7 test files: grep). `upkeep_of_a_ten_km_line_and_its_shares` (tests/ground_tests.rs:230): line 2 is
  on built track with a planned turnback crossover, so it no longer runs until that crossover is built; construct it
  in the test (`construct_all` after line 2) and keep the share figures; if they move, stop and report.
- **Must hold:** t5531's running counts on her real NYC and Tallinn saves. Record before and after; a line that
  goes from running to Planned is reported by id (it was running a built part).
- **What the player will see** (replaces that section's first sentences): a line runs only once everything it uses
  is built. Extending a running line onto planned track stops the whole line (no trains, no riders, "Planned" in
  the Lines tab) until Construct; before, its built part kept running. A line whose turnback crossovers stay planned
  (not enough cash when stop editing ends) does not run. Changelog item, area lines: "A line runs only once all its
  track and stations are built; a partly built line waits for Construct." No new strings (the Planned label and the
  Construct button already show for such lines: LinesTab.tsx:45, LineInspector.tsx:1062).
- **Follow-up, its own task (not this landing):** delete the partly built model behind it: `Stretch`, `LineSvc.part`
  and its readers (service.rs:460, spacing.rs:186, wasm/kept.rs:293, :405, wasm/money.rs:397, wasm/snapshot.rs:369,
  :385, wasm.rs:670), and the app's `planStops` / `stopStart` handling (28 files: LineInspector, GroupInspector,
  exactRows, quotes, stopEdits). Delete, about 100 minutes, Neon. What it gives: no dead branches; a player sees nothing.
- **Estimate:** about **115 minutes** (the router delete about 95 with no part search; the build_line change, row and
  about seven restated tests about 20). Neon, the usual Opus review. One landing.

**Neon check folded (orchestrator 18, 12-10; notes/T-5687-check.md, PASS WITH FIXES):** every gap in its section 5 is part of this plan: the three tests whose `fixture_path` would get `None` (lanes_tests `t3952` -> `part_cycle`; gap_pass_tests and the tests.rs `line_data` callers before `cycle_line` -> `plain_cycle`; oneleg_tests `t3651` builds `first` and `bad` from `l`'s own paths), the comment and string hits `gates.mjs --deletes` would flag (plats_tests, lanes_parity's timing label, exact_tests), `line_stretch_with_back` passing `a..=b` and the sliced `RunStop`s to `part_back`, and free-end steps onto `cycle_starts(n)` setting `rev = false` in `Pass::search`. The D5 row (part-built lines turning back without a crossover) is ask a-2026-12-10-13; build it as written, and the landing waits only on that row's wording if she says otherwise.

Written 12-10 against master e67c905ae, **assuming T-5683 has landed as its plan says** (notes/T-5683-plan.md, tree
t5683): `HopMemo` whole, `route_memo`, `route_hops_memo`, `route_plain_memo`, `back_run_memo`, `PathTree`,
`path_tree`, `search_hop`, the `best_insert` family and `way_others` are gone. If T-5683 kept part of `HopMemo` (its
fallback), that remainder goes here too. Landing 9 of notes/T-5537-reslice.md; closes T-5537. Paths are under
`trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `bin/` (= `sim/src/bin/`). Nothing here was run.

## Simplest model and invariant
- **Invariant:** every path a line runs, a load repairs or a tool prints comes from the one router (`route_cycle`,
  `propose_cycle`, `CycleInput::on_track`). No hop search (`find_hop`, `route_hops*`, `route_exact_hops`,
  `route_legs*`, `take_legs*`) and no metre charge (`order_cost`, `REVERSAL_INSERT_M`) is left to answer anything.
- **After T-5683 the old search has five production readers:** `part_back` step 3 (net/paths.rs:490), the two load
  passes for loops that run once (wasm/saves.rs:83, world/load.rs:670), `bench.rs:199` and `bin/lanes_parity.rs:213,
  :226`. Move those five and everything behind them is dead: about 1,000 lines of source.
- **Load passes:** a loop that runs once goes through `CycleInput::on_track` like every other line. The `once`
  branch and its `route_hops` call go; `CycleInput::of` already routes one-way and balloon loops (`line_runs_once`).
  The `!net.cycle_lenient` guard is always true there (both run after `mend_old_cycles` closes the window), so it goes too.
- **Part-built lines (her 12-10 call, top block).** All three steps of `part_back` gave an open return: trains
  switched track at a built stretch's ends with no crossover. Now a line runs only when `line_constructed` holds, so
  every running line's return is its stored cycle, written by the one router. The part search, the open return and
  `part_back` all go, and so does the fifth reader of the hop search.
- **Why nothing simpler:** this is the simplest form: one test (`line_constructed`) decides whether a line runs.
- **`line_ones` and `line_plats` stay** (the task's Context listed them; checked against the code). They are no
  longer the hop search's caches: `line_plats` is read by the one router's platform lean on every stop arrival
  (`Pass::stops` -> `aimed_platform` -> every line's `line_plats`, platgoal.rs:287), and both feed `match_run`,
  the stand-in code, `partner_back`, saves (`saved_stops`), impact and flips. Deriving them on read would put an
  all-lines scan inside the router's inner loop. They keep their one writer (`write_line_views`). Only their
  stale comments change (net.rs:711-712 "Deleted by T-5687", platgoal.rs:3). No follow-up: a player sees nothing.
- **The insertStop worker query is already gone** (no `insert_stop` export; `insertStop` is the live edit op that
  calls `add_stop`). Nothing to do.

## Changes
- **net/cycle.rs:** `Pass` gets `free_ends`; `next` (at a stop that is a run end, `end` in `search`) adds a step
  onto each `cycle_starts(n)` entry when it is set, at no cost beyond the turnaround already stood. `search_one`
  takes it; `route_cycle_in` passes false. New `Network::part_cycle(c) -> Option<Cycle>`: `search_one` with it true,
  existing track, no candidates. New `#[cfg(test)]` `Network::fixture_path(stops)`: `route_cycle` (never the
  proposer) over the stops out and back (a closed list as one lap), run 0; the tests below read it.
  Comment at :731 drops `find_hop_vias`.
- **net/paths.rs `part_back`:** step 3 builds the part's `CycleRuns`: runs `nodes[0]`, `nodes[1]`, no waypoints,
  `TurnCosts::line`, `line_tram`, `exact` aligned stop by stop (below); calls `part_cycle`; keeps run 1 where every
  entry and stop is built, as now. Doc steps 1-4 say so.
  - **Alignment** (from T-5877's plan): runs.rs `run_nodes_opt_of` returns the matched `RunStop`, the one matcher;
    `run_nodes_of` and `run_nodes_opt` map `.node`. `part_back` slices `a..=b`, run 1 reversed to `nodes[1]`'s
    order, `RunStop::auto(node)` where a run has no stop there. So pinned stops of an exact line hold on its part.
- **wasm/saves.rs `reroute_against_ways`, world/load.rs `flip_right_hand`:** every rail line asks `on_track`.
- **bench.rs `synth`:** `plain_cycle([&[a, b], &[b, a]], None, &[])` run 0.
- **bin/lanes_parity.rs `fingerprint`:** "reroute" prints `CycleInput::route` per rail line; "pairs" prints
  `plain_cycle` run 0 per pair, one line per pair (the arrived-side variants go with `Arrived`).
- **Deletes** (block below), then the compiler's dead-code list: unused `Search` methods (keep what `loop_back`
  uses), unused imports (`wasm.rs`, `perdir.rs`, `route_search.rs`), `Scan::RouteHops` (mod.rs:116-117) and the third
  column of every `BUDGET` row (wasm/scan_tests.rs:15-25; T-5683 adds a row).
- **Comments:** vias.rs :3-4, :11, :32 (`find_hop`, `HopEnds`); net.rs :721 (`HopEnds::of`), :711-712; platgoal.rs
  module doc :1-10 (platform places and picks, the router's lean), :53, :364; perdir.rs :380-386.
- **docs/track-rules.md:** R24 code drops `net/paths.rs find_hop_strict (until T-5685)`; R25 drops `net/paths.rs
  find_hop_in`; R29's code becomes `net/cycle.rs` `search` (its repeat-segment guard), or, if nothing in the router
  holds "never turns back at a waypoint", say so in the report: that is a question about the row. New divergence row,
  next free D: "A part-built line's trains change track at the ends of its built stretch as if a crossover were there."
  Code `net/paths.rs` `part_back`, `net/cycle.rs` `part_cycle`; check `wasm/polylines_tests.rs`
  `t5870_whole_outward_built_blueprint_return_keeps_part_back`; Part A gets one sentence for it beside D4's ("the
  fifth planned divergence"). It documents today's behaviour, so it is an ack, not a wait. **docs/track-and-service.md:** :370-386, :453, :1577-1579,
  :1637-1641 (the hop aim's 120 s / 20 s, replaced by the router's 1.5 s lean, track-rules.md top), :1797, :2312.
  **docs/code-map.md:** :50, :61, :118.

## Readers, from a search (master e67c905ae; T-5683's own deletes left out)
| Thing | Owner | Readers |
|---|---|---|
| `part_back` (step 3 on the router) | net/paths.rs:466 | paths.rs:429 (`line_stretch_with_back` <- :367 `line_stretch`, service/build.rs:330) |
| `part_cycle`, `free_ends` (new) | net/cycle.rs | net/paths.rs `part_back` only |
| `run_nodes_opt_of` (returns `RunStop`) | runs.rs:770 | runs.rs:787 (`run_nodes_of` <- :511, :798), :793 (`run_nodes_opt` <- perdir.rs:661, :662); paths.rs `part_back` (new) |
| `route_hops` / `route` (go) | net/paths.rs:999, :991 | saves.rs:83; world/load.rs:670; bench.rs:199; bin/lanes_parity.rs:213; tests.rs:1490 (`line_data`), :1808, :1810, :2555; derived_tests.rs:247; gap_pass_tests.rs:210; wasm/lanes_tests.rs:138, :237, :240; wasm/plats_tests.rs:529 |
| `find_path` (goes) | net/paths.rs:639 | bin/lanes_parity.rs:226; wasm/oneway_tests.rs:42, :43, :49, :50; wasm/trackrec_tests.rs:49, :52, :53, :129 |
| `route_hops_plain` (goes) | net/paths.rs:1015 | wasm/oneleg_tests.rs:608, :612 |
| `route_exact_hops` (goes) | net/paths.rs:1099 | wasm/exact_tests.rs:1344, :1355, :1600, :1610, :1921 |
| `find_hop`, `find_hop_relaxed` (go) | net/paths.rs:687, :699 | wasm/vias_tests.rs:396, :398 (production readers were route_search.rs, gone with T-5683) |
| `route_legs_t`, `route_legs_with`, `take_legs*` (go) | perdir.rs:392, :396, :475, :480 | paths.rs:1008 only (route_search.rs:163 goes with T-5683) |
| `order_cost`, `REVERSAL_INSERT_M` (go) | wasm/route_search.rs:465; params.rs:592 | wasm/stop_edit_tests.rs:576, :586 |
| `Arrived` (goes) | net/paths.rs:93 | net.rs:1708; wasm.rs:20; perdir.rs:12; tests above |
| `HopEnds`, `hop_vias_of` (go) | platgoal.rs:25; vias.rs:43 | paths.rs:6, :1080, :1136; perdir.rs:13, :485; wasm.rs:22 |
| `Aim`, `PLAT_REACH_S`, `PLAT_TIE_S` (go) | platgoal.rs:55, :19, :16 | paths.rs:124-128, :241 (PathTree, gone) only |
| `path_serves_at` (goes) | platgoal.rs:366 | perdir.rs:406, :453, :458 (all in `route_legs_with` / `leg_run`) |
| `extract_virtual_hops`, `VirtualHop` (go) | net/paths.rs:33, :22 | net.rs:1708 re-export only |
| `Scan::RouteHops` (goes) | mod.rs:116 | paths.rs:1007; wasm/scan_tests.rs:15-25 (column) |
Stay, with readers left: `picks_at` (platgoal.rs:410 `run_at_picks`), `platform_misses`, `run_at_picks` (`partner_back`),
`joined`/`joined_by` (lines.rs:1424), `loop_back` with `Search`, `start_stand`, `arrive_stand`, `fill_first_exact_stop`,
`stop_spread`, `line_ones`/`line_plats`/`StopRules`.

## Deletes
symbols: find_hop, find_hop_strict, find_hop_relaxed, find_hop_in, find_hop_vias, hop_to_avoid, search_hop_in, partway_turn_s, virtual_hops, VirtualHop, extract_virtual_hops, CROSSOVER_PENALTY_S, start_at_picks, find_path, find_path_side, route_hops_t, route_hops_plain, route_hops_plain_t, route_hops_from, route_exact_hops, closing_hop, carry_on_side, carry_worth, hop_from_side, hop_want_side, route_legs_t, route_legs_with, leg_run, take_legs, take_legs_with, HopEnds, hop_vias_of, PLAT_REACH_S, PLAT_TIE_S, path_serves_at, order_cost, REVERSAL_INSERT_M, Arrived, RouteHops
net lines: <= -800
- Also, not in `symbols:` (the words collide: wasm.rs's flyover field `route_legs`, pipeline/realcorridors.py's
  `route_hops`, the word "Aim"): `Network::route`, `route_hops`, `route_legs`, `Mode`, `Aim`.
- Tests: vias_tests.rs `find_hop_repeat_segment_guard_blocks_giant_loop` whole (`t6040_route_cycle_blocks_wrong_way_via_loop`
  holds R25 for the router); the `route_exact_hops` asserts in exact_tests.rs `t5244_stage2_strict_exact_aim_and_undo`.
- What held each up: the old click and marker searches (gone with T-5683), `part_back` step 3, the load passes for
  loops that run once, and the two tools.

## What the player will see
Usually nothing. A partly built line runs the same stretch as before; where its way back came from the old search
it now comes from the router, so at the stretch's ends it may stand at another platform, or take another track,
where the router prices that quicker. On load, or after switching the running side, a one-way or balloon loop left
running against a track's new way is re-routed like every other line; where no lap closes it stays broken (before,
the old search could give it a path ending on a different track from the one it starts on). No new text, no changelog.

## Edit time and derived state
- `part_cycle` runs only where `part_back` step 3 runs now (a part-built line with no built stored slice and no
  partner return, once per start stop, T-5814), in place of `route_hops_t`, under `route_cycle`'s settle cap. The
  load passes run `on_track` once per broken rail line, as they already do for two-way lines. No whole-world scan in
  a loop, no cache skipped, no whole-save work per edit or preview.
- **Derived state: none new.** A part's return is worked out on read, as today.

## Production files
- net/cycle.rs#Pass#next#search#search_one#route_cycle_in#part_cycle#fixture_path
- net/paths.rs#part_back#line_stretch_with_back#route#route_hops#route_hops_t#route_hops_plain#route_hops_plain_t#route_hops_from#route_exact_hops#find_path#find_path_side#start_at_picks#find_hop#find_hop_strict#find_hop_relaxed#find_hop_in#find_hop_vias#hop_to_avoid#partway_turn_s#virtual_hops#search_hop_in#hop_from_side#hop_want_side#closing_hop#carry_on_side#carry_worth#Arrived#Mode#VirtualHop#extract_virtual_hops#CROSSOVER_PENALTY_S#Search
- runs.rs#run_nodes_opt_of#run_nodes_of#run_nodes_opt; perdir.rs#route_legs#route_legs_t#route_legs_with#leg_run#take_legs#take_legs_with#use
- platgoal.rs#HopEnds#Aim#PLAT_REACH_S#PLAT_TIE_S#path_serves_at; vias.rs#hop_vias_of; net.rs#RunRules#StopRules#use; wasm.rs#use
- wasm/route_search.rs#order_cost; params.rs#REVERSAL_INSERT_M; mod.rs#Scan#ALL
- wasm/saves.rs#reroute_against_ways; world/load.rs#flip_right_hand; bench.rs#synth; bin/lanes_parity.rs#fingerprint
- Tests: wasm/scan_tests.rs#BUDGET; wasm/exact_tests.rs#t5244_stage2_strict_exact_aim_and_undo#t5244_review_hop0_refuses_wrong_terminus_platform#t5393_exact_loop_closure_by_node_only;
  wasm/vias_tests.rs#find_hop_repeat_segment_guard_blocks_giant_loop; wasm/oneway_tests.rs#routing_never_runs_against_one_way_track;
  wasm/trackrec_tests.rs#t4031_a_loose_track_end_connects_nothing_across_its_node_and_keeps_through_save_and_undo#t4031_a_loose_end_at_a_station_a_line_runs_through;
  wasm/lanes_tests.rs#t3137_routing_reads_the_table#t3952_turns_read_the_table; tests.rs#line_data#a_route_without_a_reversal_wins_when_similar#loops_save_round_trip_and_open_again;
  derived_tests.rs#stopping_twins; gap_pass_tests.rs#an_edit_works_out_only_the_components_it_touches;
  wasm/plats_tests.rs#t5244_interior_return_side_ones_never_forces_outbound_run; wasm/oneleg_tests.rs#t3651_side_platforms_beside_passing_tracks;
  wasm/stop_edit_tests.rs#t5970_add_exact_stop_after_beats_cheaper_slot; wasm/lines.rs#hop_reaches (made `pub(crate)` for t4031)
- Docs: docs/track-rules.md, docs/track-and-service.md, docs/code-map.md

## Tests, done command, stop rules
- **Before any edit**, in the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  and `... test edit_scans_real_nyc -- --nocapture`; copy both outputs into notes/T-5687.md.
- **Restated tests** (each shows the same claim on the router; none gets a looser expectation):
  - `routing_never_runs_against_one_way_track`: a line A, B: run 0 is e0 itself, run 1 goes round by C (2 entries)
    and never runs e0 against its way; flipped, the other way round.
  - t4031 pair: directed reach through `hop_reaches(.., ways = true)` where they read `find_path`.
  - `t3137_routing_reads_the_table`: the `route` assert goes (`check_line` is an error, already asserted).
  - `t3952_turns_read_the_table`: `fixture_path(&[m, b])` reverses at w; after `drop_turns(w)` it is None.
  - `t5244_review_hop0_refuses_wrong_terminus_platform`: `CycleInput::route` on a line whose run 0 is `wrong` gives
    None and on `right` gives a cycle (R24: a pinned stop on a track that can't leave that way refuses).
  - `t5393_exact_loop_closure_by_node_only`: `CycleInput::route(net, l, &d)` run 0 closes on track.
  - `t5970_add_exact_stop_after_beats_cheaper_slot`: `route_search::line_cycle_cost` for `order_cost`.
  - Fixture paths (`line_data`, :1808-1810, :2555, `stopping_twins`, gap_pass, plats :529, oneleg :608-612): `fixture_path`.
- **Must hold unchanged:** `t5870_whole_outward_built_blueprint_return_keeps_part_back` (polylines_tests.rs:837),
  `upkeep_of_a_ten_km_line_and_its_shares` (tests/ground_tests.rs:230), `t4036_terminus_at_anchor_as_split`
  (derived_route_tests.rs:60), `a_built_arc_of_a_planned_loop_runs_both_ways` (tests.rs:373),
  `a_partly_built_one_way_stretch_never_returns_over_unbuilt_track` (tests.rs:411), `t3672_lines_saved_before_the_rule_load`,
  flip_tests.rs, loop_way_tests.rs, balloon_tests.rs, `t6040_route_cycle_blocks_wrong_way_via_loop`.
- **Stop rules:** the first unexpected failure of any test above: stop and report test, expected, got (CLAUDE.md). t5531
  after: NYC and Tallinn running counts and stopped list as the "before" run in the same tree; a line that turns broken
  is reported by id, not fixed around. `edit_scans_real_nyc`: counts equal to before, less the RouteHops column.
- **Done:** `agent_cargo.py test --full` (routes of part-built lines may move); `node trainworld/checks/track-rules.mjs --enforce`;
  `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-5687-plan.md`. `bin/lanes_parity.rs`
  is a binary: if `agent_cargo.py check` doesn't build it, say so, and the orchestrator runs `checks/t3297-mirror.mjs`
  at landing. No wasm build, no game run, no app change.
- **Budget:** "Trip figures, sim": the full suite; the orchestrator's NYC figure diff beside the landing (part-built
  returns may move); no benchmarks.

## Estimate, builder, order
- Similar deletes (launch to landing, launches.jsonl / landings.jsonl): T-5671 135 min (+117/-298), T-5684 113
  (+49/-171), T-5686 85 (+171/-272), T-5916 77 (+138/-185), T-5877 93 (+167/-180). This: about +150/-1,350 with
  tests, mostly dead code; the part search (about 35 min), eight restated tests (about 35), docs (15), full suite. **About
  130 minutes**, Gemini Neon, the usual Opus review. One landing (under 150). If it runs long, stop after the five
  callers move and the suite passes, and file the dead-code delete, tests and docs as its own task (about 60 min).
- **Order:** after T-5683 lands (it deletes the hop search's other readers). **T-5916 has already landed**
  (3a29f35b6, 12-10, after T-5486 0c7446b6f), and T-5877 (a3f960d93) and T-6024 (c9f0a97fc) too: nothing else waits.
  T-6082 (t6082) edits wasm/exact_tests.rs: rebase only. T-5919 waits on this one.

Answered 12-10 (see the top block): a line not wholly built doesn't run.

VERDICT: simplest
