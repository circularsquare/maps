# T-6669 plan: another platform of the station moves the stop (candidate 8; removes R45, E17, E18)

Written 12-15 against master as of 2f0b4ffee (read, not run). Paths are under `trainworld/sim/src/track/` unless they
start with `app/` or `docs/`. A removal: no new control, and no rule beyond the one candidate 8 widens. Exact lines
keep adding a second stop for a platform on another node (her answer to a-40, 12-15: "adding a second stop is
probably neater ... players can click the stop they want to remove").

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
- **wasm/platforms.rs**
  - `move_target`: step (a) matches a visit whose node is the clicked node **or** one of the stop's stand nodes (one
    small helper, `stand_nodes(net, s)`: `station_of` siblings plus `way_group` where the stop's own node serves one
    way), choosing the run by heading: the clicked platform's heading (`heading(net, station, side)`) against the
    visit's run heading through the stop. The gate stays `side < 2` with a known place for the same-node match only;
    the match on another stand node also takes `side == ONLY` and no place (one-track sister nodes and staggered
    partners, whose `platform_sides` is `[ONLY]` and place `NO_PLACE`: `east_only`, t4715's `in_alt`). The run heading
    comes from `stand_in`'s `interior_heading` closure, kept as a `Network` method (`run_heading(l, j)`, perdir.rs);
    `stop_ways` can't serve, since it skips stops neither way-limited nor picked (`both` in t4938, t5866, t6669) and
    ends. No heading (an end, a turn-back or a stop the run passes): run 0's visit moves, with its twin at a shared
    end, as today's Swap moved the whole stop, minus the pick reset. Two visits of one run at the station that way:
    the one on the clicked platform's pass, else the nearer. The match on another stand node is for lines without
    exact stops only (`!d.exact`, her a-40); an exact line keeps today's same-node step (a) and step (b).
  - `passes_unstopped`: skip pass slots whose insert position is next to the moved visit in that run (its own pass).
  - `pin_with_twin`: also takes the node to stand at and sets it on both copies (the twin is found before, as now);
    `serves` stays. Today it sets only side, place and pin, so a cross-node move would keep the old `node`. Its other
    callers (`plan_click`'s exact-line step, balloon_tests.rs, tests.rs) pass the visit's own node.
  - `plan_click` "Move" step: passes `station` to `pin_with_twin`. `on_line` (`s.node == station || s.serves ==
    station`) stays the test for the later add steps.
- **wasm/lines.rs**
  - `add_stop`: the `stand_in_tap` branch goes. A node tap on a stand node of a stop of the line builds the move from
    `move_target` per side of the node (`platform_sides`) and commits it through `commit_runs` (one undo step); none
    found, `add_stop_with` as today. A node a visit already stands at is no move: `add_stop` treats it as it treats
    a stop's own node today (taking out is `toggle_stop`'s, the app's plain tap).
  - `toggle_stop`: "is a stop" also when a visit stands at the node; it then takes that visit's stop (`serves`) out.
  - `toggle_stops`: the `stand_in(...).is_none()` guard becomes "the station is no stop's stand node" (else STOP_SPLIT).
  - `tiers_in`: a node a visit stands at is tier 0 (as `serves` is); the `stand_in_tier_with` branch goes, so a stand
    node of a stop gets the ordinary on-route (1) or off-route (2) tier.
- **perdir.rs:** `StandIn` and `stand_in` deleted; its `interior_heading` closure becomes `Network::run_heading`.
- **wasm/standin.rs** deleted with its `mod` line (wasm.rs:562). `docs/code-map.md` loses its line.
- **Docs:** track-rules.md rows above; track-and-service.md "Per-direction stops" (the T-4909 tap paragraph,
  :1663-1667) and "Platform stops" (:1726-1728) rewritten to the one rule; ui-building.md :1332 (R67) likewise.

## Readers, from a search (file:line as found; lines.rs was moving under another agent)
| Thing | Defined | Readers | Owner after |
|---|---|---|---|
| `move_target` | platforms.rs:206 | platforms.rs:846 `reach_row` (hover "moves" bit), :1091 `plan_click` | platforms.rs |
| `pin_with_twin` | platforms.rs:462 | platforms.rs:1093, :1127; balloon_tests.rs:522; tests.rs:336, :341 | platforms.rs |
| `passes_unstopped` | platforms.rs:190 | platforms.rs:255 | platforms.rs |
| `Network::stand_in` | perdir.rs:525 | standin.rs:11, :44; lines.rs:337 `toggle_stops`; stand_in_tests.rs:147, :181, :208 | deleted |
| `stand_in_tap` | standin.rs:10 | lines.rs:417 `add_stop` | deleted |
| `stand_in_tier(_with)` | standin.rs:39, :43 | lines.rs:864 `tiers_in`; stand_in_tests.rs:118, :148, :182, :209, :240 | deleted |
| `toggle_stop` | lines.rs:296 | lines.rs:307; app/src/workers/clockEdits.ts:451; `click_path` (lines.rs:370, the hover dry run, R36) | lines.rs |
| `pass_slots` | lines.rs:1500 | platforms.rs:197, lines.rs:1531 | lines.rs (unchanged) |
| `set_stop_pick` | wasm/stopchip.rs:31 | standin.rs:13 (goes); the track chip | stopchip.rs (unchanged) |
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
   pair the line already uses now also takes the stop out, like tapping the stop (today it does nothing).
4. On a line without exact stops, platform buttons on another node of the station now move the stop there too,
   instead of adding a second stop. On an exact line they add a second stop, as today. Where the line passes that
   platform again later (a loop), the click adds a stop there, as R67 does today.
No new player text. Changelog (lines): "Tapping another platform of a station a line stops at moves only the trips
that use it, and keeps the line's other platform picks."

## Questions (for Anita, at planning)
- **Exact lines (answered, a-40):** keep adding a second stop for a platform on another node; R67 carries that
  condition.
- **Tests whose expected result changes** (asked here so the build need not stop): `t5866_tap_on_free_sister_node_swaps_stop`
  (the stop keeps `both` as its name and run 0 stands at `east_only`, instead of the stop becoming `east_only`);
  `t4715_staggered_tram_stops_y_branch_and_straight` (tapping the partner the line already uses takes the stop out,
  instead of nothing); `t5875_click_path_matches_real_click`'s "Swap" part (stop_edit_tests.rs: the hover tier on
  `east_only` becomes -1, no stop added, and the stops stay `term[0], both, term[1]`, instead of tier 2 and
  `east_only` listed). Every other stand-in test keeps its result; tier asserts read `stop_tiers` instead.

## Edit time and derived state
- **Edit time ok.** `move_target` is per click and reads one line: `stand_nodes` is a station's nodes plus one
  `way_group` call; `run_heading` is one `match_run` per click, as `stand_in` was. `tiers_in` loses a `stand_in` call per node (a saving).
- **Derived state: none.** Visits are stored runs (`RunStop.node`, `serves`); nothing new is cached.

## Production files
- sim/src/track/wasm/platforms.rs#move_target#passes_unstopped#pin_with_twin#plan_click
- sim/src/track/wasm/lines.rs#add_stop#toggle_stop#toggle_stops#tiers_in
- sim/src/track/wasm/standin.rs#* (deleted); sim/src/track/wasm.rs#standin (mod line)
- sim/src/track/perdir.rs#StandIn#stand_in#run_heading
- sim/src/track/wasm/stand_in_tests.rs#* (tier reads, taps via toggle_stop, t5866, new t6669_sister_platform_moves_one_run_and_keeps_picks)
- sim/src/track/wasm/perdir_tests.rs#t4715_staggered_tram_stops_y_branch_and_straight
- sim/src/track/wasm/stop_edit_tests.rs#t5875_click_path_matches_real_click
- sim/src/track/wasm/balloon_tests.rs#* and sim/src/track/wasm/tests.rs#* (the `pin_with_twin` calls only)
- docs/track-rules.md; docs/track-and-service.md; docs/ui-building.md; docs/code-map.md

## Tests and done command
- **New** `t6669_sister_platform_moves_one_run_and_keeps_picks` (stand_in_tests.rs), on that file's `quad()` fixture
  as `t5866` builds it (the Span3 station, `both` and `east_only`): with a platform pick and boarding-only on `both`, a
  tap on `east_only` moves run 0 only; run 1's pick, the boarding-only and the name stay; one undo restores. Then,
  with the line set to exact stops, the platform button on `east_only` adds a second stop (her a-40).
- **Changed:** stand_in_tests.rs (tier reads and the results named above), perdir_tests.rs t4715 (partner tap),
  stop_edit_tests.rs t5875 (the Swap part). Setup only, no result change: the taps on a stand node in use
  (stand_in_tests.rs t4909 tests and t4938's second tap; t4715's partner tap) call `toggle_stop`, as the app's plain
  tap does, since `add_stop` no longer takes stops out; t4715 adds an `undo()` before its "tap alt" block, which
  needs the stop back.
- **Kept as the guard for her condition:** `t6144_her_quad_loop_adds_a_stop_per_passed_platform` must pass unchanged,
  and t4715's "tap alt switches the pick" (an in-series platform on the same pass moves, never adds).
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (stops move between runs), then
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6144_her_quad_loop_adds_a_stop_per_passed_platform -- --ignored --nocapture`
  (it is `#[ignore]`, so `--full` skips it; it reads her Helsinki save in artifacts/trainworld/scratch/t6144/fetched/),
  then `node trainworld/checks/gates.mjs --change delete`. Budget row "Trip figures, sim"; the orchestrator's NYC figure
  diff at landing should show no change (no NYC line uses a stand node by tap at load).
- Stop rule: any other test whose expected result would change: stop and report it.

## Estimate and builder
- Similar: T-5866 (stand-in rows, +112/-98) and T-6144 (R67's pass rule, +116/-70, about 150 min with a fixture retry),
  T-6120 (34 min, +47/-11). This one is about -150/+90 lines with one new test: **about 110 min**, one landing.
  Builder: Gemini Neon (track work).
- Overlap: lines.rs was being edited during planning (line numbers moved by 3); check `git log` for the tree that holds
  it before launch. T-6665 edits runs.rs `resplit_routed` only; no shared function.

VERDICT: simplest
edit time ok
derived state: none
visible: on lines without exact stops, platform buttons at another node of a stopped station move the stop instead of adding one (exact lines keep adding, her a-40); tapping the in-use side of a staggered pair takes the stop out (asked, test change)
