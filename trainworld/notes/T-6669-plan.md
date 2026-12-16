# T-6669 plan: another platform of the station moves the stop (candidate 8; removes R45, E17, E18)

**Call made mid-build, 12-16 03:27 (orchestrator, to t6669):** Review findings: artifacts/trainworld/gemini/t6669-review.md (Neon, VERDICT: FIX (1)); items 1-6 of the brief pass. Fix finding 1: in lines.rs add_stop, a plain tap on a two-way sister node of an end or turn-back stop (run_heading None) loops both sides against the same visit, so the second move_visit overwrites side 0 with side 1 and pins it. A plain tap on a node must move each visit at most once: decide the side per visit (the one that visit's way uses, or leave it unpinned when the node serves both), not once per platform side. Add one test with that shape. Also put R67's wording back to the wording approved at planning (notes/T-6669-plan.md 'Track rules'): 'A click on another platform of a stop's station, or one R44 may use, moves that run's stop there. It adds a stop instead where the line passes that platform unstopped on another pass, or, on an exact line, where the platform is on another node.' If a gate refuses its length, stop and report the gate's message rather than shortening it. Then the full suite once (agent_cargo.py test --full), the ignored check `agent_cargo.py test t6144_her_quad_loop_adds_a_stop_per_passed_platform -- --ignored --nocapture`, agent_cargo.py check, wasm, held-saves.mjs --new <your tree WASM>, gates, and report. A failing test: fix your own code; ask before you change any expected result.

**Call made mid-build, 12-16 03:37 (orchestrator, answering t6669's question 1):** Approved, your first option: a tap on a node a visit stands at counts as a tap on that stop only when the node is one of that stop's stand nodes (the same station, or an R44 partner by way_group). A side-by-side station or a separate one-way leg stays a stop of its own, as R44 and t3605 say. Restrict tapped_stop's and tiers_in's node matching to that, keep t3605 and both t3651 tests unchanged, and note it in notes/T-6669.md. Question: "T-6669 full suite: t3605_side_by_side_stations_are_stops_of_their_own and both t3651 passing tracks tests require add_stop on the in-use separate opposite one-way leg to add its own listed stop, got LinePath. Plan best_runs and tapped_stop reject or remove any in-use node. Recommend restricting physical-node matching in tapped_stop and tiers_in to stand_nodes eligibility (same station or way_group false, excludes separate one-way legs), keeping all three tests unchanged and plain taps consistent. Alternative keep all node taps removing but permit explicit add_stop for separate legs. Approve wh"

**Call made mid-build, 12-16 03:37 (orchestrator, answering t6669's question 2):** Yes. It's your own new test, and shared ends keep the pin on the arrival copy only, so read it through runs::end_pin == Pinned for both copies and keep the stand().pinned == None and node checks. Rerun the four failures one at a time, then the full suite once as the brief says. Question: "T-6669 received first option approval on stand nodes. Separate remaining test question: t6669_tapping_two_way_sister_at_end_leaves_arrival_side_open expected end.is_pinned on each copy but departing copy is Auto by design in runs.rs:1104. Approve using runs::end_pin == Pinned for both, keeping both stand().pinned == None and node checks? Recommend yes because shared ends store the pin on arrival only. Will rerun four failures individually after fixes and leave full suite at once per brief unless you direct otherwise."

**Call made mid-build, 12-16 03:39 (orchestrator, to t6669):** About R67: the rules gate allows 30 words a row, so use this wording, which keeps the approved meaning: 'Clicking another platform of the station or its R44 partner moves that run''s stop there; it adds a stop on another unstopped pass, or another node on an exact line.' Don't wait for a reply on it.

**Call made at planning, 12-16 02:05 (orchestrator):** the check's two visible points, both decided from the rule she approved (Candidate 8, 'an ordinary platform click that keeps other picks'): (a) on a line without exact stops, a platform button on another node of the station moves the stop there, as tapping another platform does anywhere; (b) tapping the other side of a staggered pair the line already uses takes the stop out, as tapping a platform the line stops at does. Both build; she is told with an ack. The test expectation changes listed under Questions follow from the removal of R45, E17 and E18 she approved and build without stopping.

Written 12-15, revised 12-16 against master bd89a9b56 (read, not run) for the check's five gaps. Since the first
draft, 23499d237 gave `plan_click`'s Move step a balloon-end branch (both laps' first copies); the move below covers
it. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. A removal: no new control,
and no rule beyond the one candidate 8 widens. Exact lines keep adding a second stop for a platform on another node
(her answer to a-40, 12-15: "adding a second stop is probably neater ... players can click the stop they want to remove").

## Simplest model and invariant
- **Invariant: one function, `move_target`, decides what a click on a platform does to a line that already stops at
  that station, for platform buttons and for plain taps on a station node alike.**
  1. A platform the line stands at (a visit's `node`, side and place): off. A plain tap on such a node is a tap on that
     stop: the whole stop goes, as a tap on the stop's own node does (`toggle_stop` takes "stops at" to mean `serves`
     or `node`). Today that is E17's special branch; after, it is what "the line stops here" means.
  2. Another platform of the stop's station, or of a station R44 lets the stop use (`way_group`, the T-4715 staggered
     pair): the visit of the run whose way that platform serves moves there (`node`, side, place, pinned). `serves`
     stays, so the stop keeps its name, boarding-only, one-way setting and the other run's pick. A plain tap on a node
     is a click on each of its platforms: each run whose way it serves moves its visit there. On a line with exact
     stops this case covers only the stop's own node, as R67 does today: a platform on another node adds a second
     stop (her a-40), and a plain tap there adds as today.
  3. Her condition (a line still passes one station several times the same way on purpose): the click adds a stop
     instead where the line passes that platform that way on **another pass**, one not next to the moved visit in its
     run (`passes_unstopped`, which today counts every pass). So a click applies to the visit whose pass it is on;
     repeat visits made by clicking the second pass stay two stops.
- **What goes:** `Network::stand_in` and its three answers (Out, Pick, Swap), `swap_in` (which reset every pick of the
  stop, the "forgets your platform" part) and the stand-in branch in `add_stop` (its `!d.exact` guard stays on the
  move that replaces it).
- **Why nothing simpler:** keeping R67 node-local and only routing taps through it leaves sister nodes as a second
  rule; widening without the "another pass" test breaks T-4715's in-series tram platforms (every platform there is
  passed, so every click would add) and her condition.
- **Rows:** removes R45, E17, E18; changes R67's wording; adds none. Net -3 (117 to 114).

## Track rules (approved at planning)
- **R45** removed. **E17** removed (now the meaning of "a stop": a tap where the line stands is a tap on the stop).
  **E18** removed (case 2 above).
- **R67** new wording (two conditions, after her a-40 answer kept exact lines adding): "A click on another platform
  of a stop's station, or one R44 may use, moves that run's stop there. It adds a stop instead where the line passes
  that platform unstopped on another pass, or, on an exact line, where the platform is on another node."
  Code: `wasm/platforms.rs` `move_target`, `passes_unstopped`; `wasm/lines.rs` `add_stop`, `toggle_stop`; `runs.rs`
  `stand_at`. Check: `wasm/plats_tests.rs` `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`,
  `t6144_her_quad_loop_adds_a_stop_per_passed_platform`; `wasm/stand_in_tests.rs`
  `t6669_sister_platform_moves_one_run_and_keeps_picks`.

## Changes
- **perdir.rs**
  - `run_heading(l, j)`, a new `Network` method: run 0's heading through stop `j` of `line_stops(l)`, read from the
    run's stored path (`run_nodes`, `stop_nodes_for`, `match_run`, `arrive_side`), None at an end, a turn-back or a
    stop the run passes. It is `stand_in`'s `interior_heading` closure lifted out unchanged, and it is the one owner
    of "which way a run goes through a stop" for clicks. `stop_ways` can't serve: it returns nothing unless some stop
    is way-limited or picked, and skips stops neither way-limited nor picked (`both` in t4938, t5866, t6669) and the
    ends. Run 1's heading is run 0's plus pi.
  - `stand_nodes(s)`, a new `Network` method beside `way_group` (private there): the stop's station's other nodes
    (`station_of`) plus `way_group(s, false, ..)` where `s` serves one way. `StandIn`, `stand_in` deleted.
- **wasm/platforms.rs**
  - `move_target`: step (a) has two matches. Same node (as today): a visit with `node == station`, gated as now on
    `side < 2` and a known place. Another stand node (`!d.exact` only, her a-40): a visit whose `stand_nodes` hold
    `station`, with **no** side or place gate, so `side == ONLY` and `place_opt == None` pass (one-track sister nodes
    and staggered partners, whose `platform_sides` is `[ONLY]` and place `NO_PLACE`: `east_only`, t4715's `in_alt`).
    The run is picked by heading: the visit's stop index `j` (its `serves` in `line_stops`, the occurrence its run
    order gives), `run_heading(l, j)`, and the clicked platform's `serves_heading` for that run's way. No heading (an
    end, a turn-back or a passed stop): run 0's visit moves, with its twin at a shared end, as today's Swap moved the
    whole stop, minus the pick reset. Two visits of one run there: the one on the clicked platform's pass, else the
    nearer. An exact line keeps today's same-node step (a) and step (b) only.
  - `passes_unstopped`: skip pass slots whose insert position is next to the moved visit in that run (its own pass).
  - `pin_with_twin`: takes the node to stand at and sets `s.node = station` with side, place and pin on the visit and
    on its twin (the twin is found first, from the old node, as now); `serves` stays. Today it sets only side, place
    and pin, so a cross-node move would keep the old `node`. Its other callers (`plan_click`'s exact-line insert step,
    balloon_tests.rs, tests.rs) pass the visit's own node.
  - `plan_click` "Move" step: passes `station` to `pin_with_twin` on both branches. The balloon-end branch finds each
    lap's first copy by the moved visit's old node (`d.runs[r][idx].node`), not by `station`, so a cross-node move at a
    balloon end still pins both laps. `on_line` (`s.node == station || s.serves == station`) stays the test for the
    later add steps.
- **wasm/lines.rs**
  - `add_stop`: the `stand_in_tap` branch goes. A node tap on a stand node of a stop of the line builds the move from
    `move_target` per side of the node (`platform_sides`) and commits it through `commit_runs` (one undo step); none
    found, `add_stop_with` as today.
  - `best_runs`: its "already a stop" guard (`d.stops.contains`) also covers a node a visit stands at, so `add_stop`
    there refuses as on a stop's own node instead of inserting the stand node as a new stop. Taking out is
    `toggle_stop`'s, the app's plain tap; `insertStop` (LineInspector's turned-line gaps) only sends passed stations.
  - `toggle_stop`: "is a stop" also when a visit stands at the node; it then takes that visit's stop (`serves`) out.
  - `toggle_stops`: the `stand_in(...).is_none()` guard becomes "the station is no stop's stand node" (else STOP_SPLIT).
  - `tiers_in`: a node a visit stands at is tier 0 (as `serves` is); the `stand_in_tier_with` branch goes, so a stand
    node of a stop gets the ordinary on-route (1) or off-route (2) tier.
- **wasm/standin.rs** deleted with its `mod` line (wasm.rs:562). `docs/code-map.md` loses its line.
- **Docs:** track-rules.md rows above; track-and-service.md "Per-direction stops" (the T-4909 tap paragraph) and
  "Platform stops" rewritten to the one rule; ui-building.md's R67 paragraph likewise.

## Readers, from a search on bd89a9b56 (file:line as found)
| Thing | Defined | Readers | Owner after |
|---|---|---|---|
| `move_target` | platforms.rs:217 | platforms.rs:857 `reach_row` (hover "moves" bit), :1105 `plan_click` | platforms.rs |
| `pin_with_twin` | platforms.rs:473 | platforms.rs:1110, :1114 (Move), :1149 (insert); balloon_tests.rs:522; tests.rs:336, :341 | platforms.rs |
| `passes_unstopped` | platforms.rs:201 | platforms.rs:266 | platforms.rs |
| `Network::stand_in` | perdir.rs:525 | standin.rs:11, :44; lines.rs:340 `toggle_stops`; stand_in_tests.rs:147, :181, :208 | deleted |
| `interior_heading` (closure) | perdir.rs:534 | perdir.rs:554, :575 | perdir.rs `run_heading` |
| `stop_ways` | perdir.rs:474 | (not used by this plan; its skip at :478, :498 is why) | perdir.rs |
| `stand_in_tap` | standin.rs:10 | lines.rs:420 `add_stop` | deleted |
| `stand_in_tier(_with)` | standin.rs:39, :43 | lines.rs:867 `tiers_in`; stand_in_tests.rs:118, :148, :182, :209, :240 | deleted |
| `toggle_stop` | lines.rs:299 | lines.rs:310; :373 `click_path` (hover dry run, R36); app/src/workers/clockEdits.ts:451 | lines.rs |
| `add_stop` on an in-use stand node | lines.rs:414 | stand_in_tests.rs:119, :136, :210; perdir_tests.rs:347, :383 | lines.rs |
| `best_runs` | lines.rs:1058 | lines.rs:341, :1106 | lines.rs |
| `pass_slots` | lines.rs:1497 | platforms.rs:208, lines.rs:1528 | lines.rs (unchanged) |
| `set_stop_pick` | wasm/stopchip.rs:31 | standin.rs:13 (goes); clockEdits.ts:590 (the track chip) | stopchip.rs (unchanged) |
The app needs no change: tiers stay the same numbers, and taps and platform buttons send the same ops.

## Deletes
- `perdir.rs` `StandIn`, `Network::stand_in` (about 55 lines; its heading closure stays as `run_heading`).
- `wasm/standin.rs` whole (`stand_in_tap`, `swap_stop`, `stand_in_tier`, `stand_in_tier_with`, `swapped_stops`,
  `swap_in`) and `mod standin;`.
- `add_stop`'s stand-in branch; `tiers_in`'s stand-in tier branch.
- Rows R45, E17, E18.

## What the player will see
1. A tram stop with its two sides as separate platforms (or two staggered stops linked as one). The line stops at
   the east side going east and the west side coming back.
2. She taps a third platform of the same station that serves the way back. Before: the way back moved there, but a
   tap on a platform serving the way out swapped the whole stop and forgot her platform picks and one-way setting.
   After: only the trips that use that platform move; every other pick, boarding-only and one-way setting stays.
3. Tapping a platform the line already stops at takes the stop out, as now. Tapping the other side of a staggered
   pair the line already uses now also takes the stop out, like tapping the stop (today it does nothing). (Call (b).)
4. On a line without exact stops, platform buttons on another node of the station now move the stop there too,
   instead of adding a second stop (call (a)). On an exact line they add a second stop, as today. Where the line
   passes that platform again later (a loop), the click adds a stop there, as R67 does today.
5. A sister node's marker while editing shows the plain on-route or reroute look, where it showed the stand-in one.
No new player text. Changelog (lines): "Tapping another platform of a station a line stops at moves only the trips
that use it, and keeps the line's other platform picks."

## Questions (for Anita, at planning)
- **Exact lines (answered, a-40):** keep adding a second stop for a platform on another node; R67 carries that
  condition.
- **Visible points (decided by the orchestrator's call above, ack to her):** platform buttons on another node move
  on lines without exact stops; tapping the in-use side of a staggered pair takes the stop out.
- **Tests whose expected result changes** (decided at planning so the build need not stop; they follow from removing
  R45, E17 and E18):
  - stand_in_tests.rs `t5866_tap_on_free_sister_node_swaps_stop`: the stop keeps `both` as its name, run 0 stands at
    `east_only`, run 1 stays at `both`, boarding-only stays on `both`; was the stop becoming `east_only`.
  - stand_in_tests.rs `t4938_tap_on_sister_node_overrides_own_node_that_serves_too`: the tier on `east_only` before the
    pick may read 2 (off-route) where the Pick tier read 1; the tap's result is unchanged.
  - stop_edit_tests.rs `t5875_click_path_matches_real_click`, part 7 "Swap": the hover tier on `east_only` becomes -1
    (no stop added) and the stops stay `term[0], both, term[1]`; was tier 2 and `term[0], east_only, term[1]`.
  - perdir_tests.rs `t4715_staggered_tram_stops_y_branch_and_straight`: the partner tap (Y part) takes the stop out
    (stops `p, q`); was no change. Part 2's partner tap does the same if the pick is already set after the first tap,
    as in the Y part; the builder reads which.
  - Every other stand-in test keeps its result; tier asserts read `stop_tiers` instead of `stand_in_tier`.

## Edit time and derived state
- **Edit time ok.** `move_target` is per click and per hovered station's buttons (`reach_row`), and reads one line:
  `stand_nodes` is a station's nodes plus one `way_group` call; `run_heading` is one `match_run`, as `stand_in` was.
  `tiers_in` loses a `stand_in` call per world node for a `node`/`serves` compare (a saving).
- **Derived state: none.** Visits are stored runs (`RunStop.node`, `serves`); nothing new is cached.

## Production files
- sim/src/track/wasm/platforms.rs#move_target#passes_unstopped#pin_with_twin#plan_click
- sim/src/track/wasm/lines.rs#add_stop#best_runs#toggle_stop#toggle_stops#tiers_in
- sim/src/track/wasm/standin.rs#* (deleted); sim/src/track/wasm.rs#standin (mod line)
- sim/src/track/perdir.rs#StandIn#stand_in#run_heading#stand_nodes
- sim/src/track/wasm/stand_in_tests.rs#t4909_tap_on_the_other_nodes_moves_the_forward_run#t4909_what_a_stop_keeps_follows_it#t4909_a_node_of_no_stop_s_station_is_added_as_before#t4938_tap_on_sister_node_overrides_own_node_that_serves_too#t5866_tap_on_free_sister_node_swaps_stop#t6669_sister_platform_moves_one_run_and_keeps_picks
- sim/src/track/wasm/perdir_tests.rs#t4715_staggered_tram_stops_y_branch_and_straight
- sim/src/track/wasm/stop_edit_tests.rs#t5875_click_path_matches_real_click
- sim/src/track/wasm/balloon_tests.rs and sim/src/track/wasm/tests.rs (the `pin_with_twin` calls only)
- docs/track-rules.md; docs/track-and-service.md; docs/ui-building.md; docs/code-map.md

## Tests and done command
- **New** `t6669_sister_platform_moves_one_run_and_keeps_picks` (stand_in_tests.rs), on that file's `quad()` fixture
  as `t5866` builds it (the Span3 station, `both` and `east_only`): with a platform pick and boarding-only on `both`, a
  tap on `east_only` moves run 0 only (its `node` is `east_only`, `serves` stays `both`); run 1's pick, the
  boarding-only and the name stay; one undo restores. The platform button on `east_only` (side ONLY, no place) does
  the same. Then, with the line set to exact stops, that button adds a second stop (her a-40).
- **Changed results:** the four tests under Questions.
- **Setup only, no result change:** taps on a stand node in use call `toggle_stop`, as the app's plain tap does, since
  `add_stop` no longer takes stops out: stand_in_tests.rs t4909 (:119), t4909_what_a_stop_keeps (:136), t4938's second
  tap (:210); perdir_tests.rs t4715's partner tap (:347, and :383 if in use). t4715 adds an `undo()` after the partner
  tap, so its later asserts and its "tap alt" block run on the restored stop. Asserts on `Network::stand_in` and
  `StandIn` (:147, :181, :208) go with the function.
- **Kept as the guard for her condition:** `t6144_her_quad_loop_adds_a_stop_per_passed_platform` must pass unchanged,
  and t4715's "tap alt switches the pick" (an in-series platform on the same pass moves, never adds).
- Done:
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (stops move between runs), then
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6144_her_quad_loop_adds_a_stop_per_passed_platform -- --ignored --nocapture`
  (it is ignored by default, so `--full` skips it; it reads her Helsinki save in artifacts/trainworld/scratch/t6144/fetched/;
  her condition: a line still runs through one station several times in the same direction on purpose),
  then `node trainworld/checks/gates.mjs --change delete`. Budget row "Trip figures, sim"; the orchestrator's NYC figure
  diff at landing should show no change (no NYC line uses a stand node by tap at load).
- Stop rule: any test whose expected result would change beyond the four under Questions: stop and report it.

## Estimate and builder
- Similar: T-5866 (stand-in rows, +112/-98) and T-6144 (R67's pass rule, +116/-70, about 150 min with a fixture retry),
  T-6120 (34 min, +47/-11). This one is about -150/+95 lines with one new test: **about 110 min**, one landing
  (the 12-16 fixes add a guard line in `best_runs` and a few test lines; no change to the estimate).
  Builder: Gemini Neon (track work).
- Overlap: T-6665 edits runs.rs `resplit_routed` only; no shared function. Check `git log` on lines.rs and
  platforms.rs before launch (both moved twice during planning).

VERDICT: simplest
edit time ok
derived state: none
visible: on lines without exact stops, platform buttons at another node of a stopped station move the stop instead of adding one (exact lines keep adding, her a-40); tapping the in-use side of a staggered pair takes the stop out; a sister node's editing marker shows the plain on-route or reroute tier. The first two decided by the orchestrator's 12-16 call, ack to her; the test changes listed under Questions build without stopping
