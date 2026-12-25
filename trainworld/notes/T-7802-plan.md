# T-7802 plan: the station tool chooses its place once

**Call made mid-build, 12-25 10:46 (orchestrator, to t7802):** Opus reviewed it: C:/Users/anita/projects/maps/artifacts/trainworld/review/t7802-T-7802-code-written-20261225104120852852-opus.md. The place is resolved once now; three spots around it still work it out again. Fix all three the way the review says, each by removing the second calculation: (1) The sim already sends the resolved platform line in world coordinates and clock.worker.ts drops its position: send the middle with way, draw the hover box there, and delete mergeSpot (both faults, the Y island beside a station and the slide across a joint, go with it). If anything else reads mergeSpot, say what. (2) Resolve the places first, then build lanes once from the resolved parts, for a Y and for parallel track alike; is_wedge and hopped go. (3) facing_island_partner considers only Place::Here parts; the Join skip and the End filter go. Rename the comments that still name station_pick. Extend hover_is_click in your existing tests to the shapes in the findings: a Y leg beside a blueprint station, a leg that slides across a joint, a leg that snaps to a station, a pick level with a built station that faces a planned one. No new test. A changed expected result: stop and report it, old and new. Then rebase onto master (T-7801 landing 1 is in), agent_cargo.py test --full, wasm, typecheck, one screenshot of a Y station hover, gates, then report ready to land.

Written 2026-12-25 against master 5d4f6539f, by reading only: nothing was built, run or tested. Paths in the prose are under
`trainworld/sim/src/track/wasm/` unless they say otherwise. Source: notes/T-7745-a.md item 4.

## What I found first
- **Choosing the tracks is already done once.** Hover (`preview_station_pick`) and click (`station_on_edge`) both call `resolve_edge_pick`,
  then `place_planned`.
- **Where along the track the station stands is worked out twice.** The click does it inside `station_ops_with`: join the station here, else slide
  to the loose end, else stand level with a station beside, else stay. The hover does it again in `planned_mid`, for the box and the arrows.
  The two differ in two rare cases (by reading, not seen in the game):
  1. **Near a loose end:** the hover slides with every track of the piece, the click only with the tracks picked. Where a crossover or junction on
     an unpicked track stops the walk within a platform length, the hover's box can stand tens of metres from the station the click builds.
  2. **An island in a Y with a station level beside one leg:** the click moves to that station's level, the hover is told not to (`level_beside` false).
- **I found no difference that is there on purpose** in the place. Those that are on purpose stay: the hover skips the cost scan (`fast_check`), the name and the
  fare zone. R36's one exception (E25) is about lines.
- **The 200 to 250 lines hold for the whole of item 4 (I get about 270), but not in one landing.** This one saves about 150. See "Split".

## 1. Model and invariant
**The pick is resolved once into a station plan that already says, for each piece, which platforms go where and which station they join. The hover's
rows, the hover's box line and the edit all read that plan, and none of them asks the network again where the station stands.**

- The plan holds: the tracks side by side (`lanes`), one part per piece (piece, platforms, place), and the facing station it joins, if any.
- **Place** is one of four: joins station m at its middle; against a loose end (what `end_slide` returns, with its refusal for too little room); level with
  station m beside; where clicked. The order is `station_ops_with`'s today, and the slide uses the picked tracks.
- A Y island is a plan like any other: its two legs' tracks are `lanes`, left to right. So one row builder is enough.
- **Why nothing simpler works:** merging only the two row builders saves most of the lines but leaves the place worked out twice, which is the fault in the
  task's goal. Sending the hover's plan with the click would be a copy that goes stale when an edit lands in between.
- **Track rules:** 0 rows added, 0 removed, no rule text changed. R36 covers it. Its code column gains `wasm/across.rs` `resolve_edge_pick`.
- **Goals:** no new refusal or rollback; Track 9's list is unchanged. Nothing here differs from what she asked.

## 2. What changes
**Step 1: one form and one row builder** (a safe place to stop: the hover must give the same rows as master, apart from the Y order below).
- `across.rs`: the plan type replaces `EdgePlan`. `resolve_edge_pick` returns it. `PlannedPiece` becomes a struct.
- `wedge.rs` `wedge_parts`: gives platforms directly, not a mask and faces, plus the legs' `lanes`: `own_lanes` of each leg, moved sideways by the leg's
  distance from the hovered piece at the leg's middle, `turned` set where it runs the other way. Order: left first, as `lanes_around` gives.
- `across.rs` `station_pick_with`: builds every row, for a Y too. A Y's rows now also count the push and the faces a joined station already has.
- `stations.rs` `preview_station_pick`: one path instead of two arms. The "move pending" check it shares with `station_on_edge` goes into `place_planned`.
- Tests that call `station_pick` read `preview_station_pick` past its first value, through one new helper in `tests/util.rs`.

**Step 2: the place is in the plan.**
- `stations.rs`: `planned_mid` becomes the one function that gives a part its place. `resolve_edge_pick` calls it for each part, with the picked tracks.
- `across.rs` `resolve_edge_pick`: still slides with all tracks first, only to know which tracks are there to pick from. The step that puts the clicked
  chainage back on the part goes. Where the picked tracks carry on to another piece, the part and `lanes` are that piece's (`carry_platforms`).
- `stations.rs` `station_ops_with`: matches on the place instead of asking `anchor_joined`, `bare_end_at` and `beside_level`. `anchor_clear_of` keeps its
  two refusals (move pending, too little room) and stops sliding for itself.
- `wedge.rs` `facing_island_partner`: called once, by `resolve_edge_pick`, and reads the places. `place_planned`, `station_ops_with` and the rows read the plan's.
- `stations.rs` `free_station`: makes its plan while its new track is sketched (loose ends skipped, as today). Then the two "no platforms given, pick again"
  branches in `station_ops_with` and `anchor_plan` go, and so does the `station_ops` wrapper, which only it uses.
- `stations.rs` `preview_way_for`: reads the plan's place.

## 3. Readers
| Thing | Read at (master) | Owner after |
|---|---|---|
| `resolve_edge_pick` | stations.rs:145, :200, :519 | `across.rs`; two callers, hover and click |
| `planned_mid` | across.rs:434; stations.rs:573; wedge.rs:725 | called only by `resolve_edge_pick` and `free_station` |
| `anchor_joined` | across.rs:362; stations.rs:545, :743, :1145; wedge.rs:548 | the place function (and `beside_level` inside it) |
| `beside_level` | stations.rs:552, :788; tests/reach_tests.rs:111 | the place function; the test stays |
| `bare_end_at` | across.rs:313; stations.rs:550, :771; wedge.rs:645; tests/reach_tests.rs:112 | the place function, and the first slide in `resolve_edge_pick` |
| `end_slide` | across.rs:315; stations.rs:558, :1015 | the same two |
| `facing_island_partner` | across.rs:377, :462; stations.rs:730 | `resolve_edge_pick` |
| `pick_plan` | across.rs:323; stations.rs:747, :1053; template_tests.rs:104 | `resolve_edge_pick` and `free_station`; the test stays |
| `place_planned` | stations.rs:160, :173, :538 | hover and click, once each |
| `station_ops`, `station_ops_with` | across.rs:356, :382; stations.rs:698, :710 | `place_planned`, `free_station` |
| `preview_way_for` | stations.rs:155, :168, :533 | hover and dry click |
| `station_pick_with` | stations.rs:163, :205 | `preview_station_pick` |
| `station_pick_wedge` | stations.rs:175, :211 | deleted |
| `part_to_planned`, `parts_to_planned`, `slots_of` | across.rs:208, :224; stations.rs:167, :530; wedge.rs:739 | deleted |
| `station_pick` (11 calls, all tests) | polylines_tests.rs:728; spread_tests.rs:62; station_join_tests.rs:26, :73, :128, :136, :409; template_tests.rs:99, :185, :241; wedge_tests.rs:54 | deleted |
| `preview_station_pick` | app/src/workers/clock.worker.ts:1133; spread_tests.rs:2981, :2989, :3148, :3215, :3233; tests/reach_tests.rs:77, :114, :120, :676, :711; tram_tests.rs:440 | unchanged for callers |
| the rows' columns | app/src/map/toolParts.ts, app/src/map/stationTool.ts, through infoRows.ts `PICK_HDR`, `PICK_COL` | unchanged layout |

`station_pick` has no caller in `app/src`, `checks/` or `tools/`; only comments and two docs name it.

## Deletes
- `across.rs`: `EdgePlan`, `Part`, `slots_of`, `part_to_planned`, `parts_to_planned`, the chainage put back in `resolve_edge_pick`.
- `wedge.rs`: `station_pick_wedge`; `WedgePick::Parts` carries the new form.
- `stations.rs`: `station_pick`, `station_ops`, the second arm of `preview_station_pick`, the second place search in `station_ops_with`, both "pick again" branches.
- Nothing is saved differently, so no save is converted.

| Lines saved | About | How sure |
|---|---|---|
| two row builders into one (78, less about 18 for the legs' lanes) | 60 | counted, less a guess |
| `station_pick` | 24 | counted, its row description moves |
| the hover's second arm | 14 | counted |
| the two forms of a plan | 30 | counted, less a guess |
| the place found once | 25 | estimate |
| **This landing** | **about 150** | |

## Split
Item 4 has two more parts. Neither changes what hover and click read, so each is a task of its own:
- **"Island pairs are found by one function"**: `join_island_pairs` and `station_islands_list` (127 lines together) share one search and one "which side do this
  station's platforms face". Two differences are on purpose and stay as inputs: the first counts blueprint platforms and platforms with no side yet, the second
  neither. Saves about 55. About 40 min, after T-7802 (same file).
- **"A station is always placed with the pointer"**: `add_station`, `preview_station`, `old_pick`, `set_station_one`, `single_one`, `Pick.room` and the app's
  pointer-less branches in `clock.worker.ts` and `clockEdits.ts`. Saves about 65, but 208 test calls place this way and 55 set the point first, across 66 files.
  Those platforms take no room, so moving the tests to the real tool pushes their tracks apart and changes expected results. It also needs `edit_fuzz.rs`
  (after T-7799, which edits it), `checks/t4153-net.mjs` and `checks/incremental-state-rows.mjs`. It needs its own plan, and is hard to justify for 65 lines.
  This is the deletion of the old way that can't fit here.

## What the player will see
Almost nothing. Near the end of a track, where a crossover sits on the track you did not pick, the station preview stands where the station will be built. The
same goes for an island in a Y with a station level beside one leg. On a Y whose legs have two tracks each, with the other leg on the left, the preview is
one box, as it already is with that leg on the right (its rows come in the wrong order today). No text changes. If the builder sees the first case fail on master, it is one changelog item.

## Not asked for
None.

## Edit time and derived state
- **Edit time:** no whole-world scan, no cache skipped, no whole-save work. A hover asks for the facing station once instead of up to three times. A Y hover gains one
  spread calculation for its two legs, the one every other hover already does.
- **Derived state: none.** The plan lives for one call.

## Other tasks
- **T-7799** changes none of the functions here. It edits other tests in `spread_tests.rs`, and `tests/util.rs` `lay_piece`. Land it first.
- **T-7777** changes `vias.rs` and `derived.rs` only: no overlap.
- **T-7801** (joining drawn track): no shared helper to build. The nearest thing is "which tracks is the pointer over": `lane_window` here, `pick_window` in `draw.rs`
  there. They answer different questions (platforms centred on the pointer; tracks a new track joins, by R66), so leave them apart. The two meet only in
  `free_station`, which calls `route_op`: T-7801 may change what `route_op` does, not what it returns.
- **Stops and waypoints:** not touched.

## Production files
- `trainworld/sim/src/track/wasm/across.rs#EdgePlan#PlannedPiece#resolve_edge_pick#pick_plan#place_planned#station_pick_with#part_to_planned#parts_to_planned#slots_of`
- `trainworld/sim/src/track/wasm/wedge.rs#WedgePick#wedge_parts#facing_island_partner#station_pick_wedge`
- `trainworld/sim/src/track/wasm/stations.rs#PlannedMid#planned_mid#preview_station_pick#station_pick#station_on_edge#preview_way_for#free_station#station_ops#station_ops_with#anchor_clear_of#anchor_ops#anchor_plan`
- `trainworld/sim/src/track/wasm/tests/util.rs#hover_is_click` (new function; also returns the hover's rows for the moved tests)
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6485_picked_track_carries_across_a_joint#t6485_one_track_of_each_double_ending_together`
- `trainworld/sim/src/track/wasm/wedge_tests.rs#island_auto_wedge_in_y_and_undo`
- `trainworld/sim/src/track/wasm/station_join_tests.rs#states#t5034_a_pick_beside_a_station_on_another_piece_joins_it_level#t5067_merge_only_within_twelve_percent_and_snap_pick_to_station`, and the two other `station_pick` calls
- `trainworld/sim/src/track/wasm/template_tests.rs`, `trainworld/sim/src/track/wasm/spread_tests.rs`, `trainworld/sim/src/track/wasm/polylines_tests.rs`: the `station_pick` calls only
- `trainworld/docs/track-rules.md` (R36's code column), `trainworld/docs/track-and-service.md`, `trainworld/docs/ui-map.md` (the name `station_pick`)

## Tests and done command
No new test: R36 already names five, so four existing ones are extended. The helper hovers, then clicks the same spot, and shows that the new platforms the
hover drew are on the tracks, and at the middle, of the stations the click placed (`last_stations`), and that the joined station is the same.
- `t6485_picked_track_carries_across_a_joint`: also with a crossover on the unpicked track within a platform length of the loose end (`terminus_track` plus
  `draw_xo`). This should fail on master.
- `t6485_one_track_of_each_double_ending_together`: two pieces against their ends.
- `t5034_a_pick_beside_a_station_on_another_piece_joins_it_level`: level with a station beside.
- `island_auto_wedge_in_y_and_undo`: also two-track legs with the other leg on the left (rows left first), and a station level beside one leg.

If a shape doesn't reproduce in 2 runs, stop and report the shape needed. No other expected result may change; one that does is a question, not an edit.
`t6315_bay_ghost_and_placement_choose_the_end_before_a_station_beside_it` guards the order of the four places.

Commands (checked against the worker's allowed list for another tree, all allowed):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- one `node trainworld/checks/play.mjs` run: hover and click a station near a track end, one screenshot
- `node trainworld/checks/gates.mjs --change refactor`

No benchmark. Results on master were not measured here.

## Estimate
80 to 90 min, Gemini Neon. From launch to landing, waiting included: T-5787 (station placing, +43/-25) took 70 min, T-7654 (a deletion, +92/-576) 101 min.
If step 1 alone takes an hour, land it and make step 2 its own task.

VERDICT: simplest

## Check: PASS (Neon, 12-25), and two points from the short reads to settle in the build
- `mergeSpot` in the app reads `PICK_HDR.joined` and takes the first `state === 1` row as the hovered piece's (`h.edge`). With one row builder, that row must still come first or carry the piece; check it, don't assume it.
- `station_at` refuses on a pending move before the slide, for `edge` and for `parts`. `place_planned` takes that check over and step 2 replaces the part's piece with `slid.home`: check both the piece picked and the piece slid to.
- Starts after T-7799 is on master (both edit `spread_tests.rs` and `tests/util.rs`).
