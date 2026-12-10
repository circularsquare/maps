# T-5687 plan: delete the rest of the stop router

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
- **Part-built returns (the T-5877 hand-over).** Steps 1 and 2 of `part_back` (a built slice of the stored return,
  the partner tracks) give an *open* return: the train changes track at the stretch's two ends for free, with no
  crossover. Step 3 does the same with the hop search. `route_cycle` can't, because on double track with no built
  crossover at the far stop no closed cycle exists (t5870, upkeep, t4036). So step 3 asks the router for the same
  open return: a part search (`Network::part_cycle`, new) is an ordinary open-line search whose two run ends may
  also leave on any entry out of that stop (`cycle_starts`), at the turnaround the run end stands anyway. Only
  `part_back` calls it; `route_cycle` is unchanged. This keeps today's behaviour and writes the free end turn down
  as a divergence row (below), so all three steps follow one stated rule.
- **Why nothing simpler:** dropping step 3 (or making parts physical) stops parts running that run today, in her
  own layouts too (T-5870); that is her rule call (Ask below). Slicing a closed cycle's run 1 was tried in T-5877
  and can't work (the crossover lies between the last two stops). Storing a part's return means a rewrite at every
  construction step (T-5669 chose reading).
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

Ask Anita: when part of a line is built, the game already runs that part even where the crossover its trains need to turn back at the last built station isn't built yet (they switch tracks there as if it were). I'm keeping that and writing it down as a rule. Should such a part instead wait until a crossover there is built, as real track would need? I'd keep it.

VERDICT: simplest
