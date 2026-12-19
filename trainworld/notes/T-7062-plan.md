# T-7062 plan: the old node station builder is deleted (track-simplify)

**Call made mid-build, 12-19 05:10 (orchestrator, to t7062):** Review: artifacts/trainworld/claude-reviews/t7062-code.md, VERDICT PASS; fix any non-blocking findings it lists. Then run the full suite (agent_cargo.py test --full), the landing's gates (gates.mjs --change delete), and report with Fate. A test that fails: fix your own code and carry on; ask before you change a test's expected result, loosen or skip a check, or change a rule (moves only from END_PAD's 3 m are allowed, listed old -> new).

**Calls made while L1-L4 were built (orchestrator 0, 12-19), for the deletion landing:**
- At a 2-port node the piece a station lands on comes from edge-id order (stations.rs about :440) and the caller's pointer is ignored; let the pointer pick the piece, as the player's does (T-7096 review, artifacts/trainworld/claude-reviews/t7096-code.md).
- StationJunction (T-7093) and StationFamily (T-7095) are now reached only from an old save's node station; decide whether each stays.
- End-anchor stations count as stations through Network::station_at_end (T-7094, T-7095): no reader of "a station at this end" may check only node ports or platform_len.

Written 12-19 against master f1f80f270 (T-6485 and T-6621 landed). Paths are under `trainworld/sim/src/track/` unless
they start with `app/`, `checks/` or `bin/` (`trainworld/sim/src/bin/`). Nothing here was run.

**Bigger than one landing: five, below.** The callers are 122 calls in 55 Rust files (plus two scene helpers used by 16
tests), 17 calls in 4 standing checks (.mjs), and 3 tools. No goal is made less true. It does what she asked; one detail
she should know: tests that are about old saves' node stations keep one, set up the way a save loads it, not built.

**Call for the orchestrator before launch.** End stations placed the player's way stand 3 m short of the track end
(END_PAD, T-6485), where the builder put the platform against it. A test figure that moves only by that (a run time, a
distance, a train's place) is a setup consequence; I'd pre-answer "allowed, listed old -> new in the report" so the
builders don't stop on each one. Any other changed expected result still stops.

## Simplest model and invariant
**Invariant: nothing builds a node station. A click on a node is the edge click at that end of its piece, whatever
pick it carries; node stations exist only as loaded from a save.**
- Stored once: every new station's platforms are `StationData::at`, chosen at the click. A node station's come from
  `one` later (`home_at`): derived and lossy. This is T-6485's invariant, extended to the pick-less call.
- `add_station(1, n)` stays, as the app's pointer-less click (clockEdits.ts:246, clock.worker.ts:1105), and now places
  the same end anchor as `add_station_as(1, n)`. No gate or lint is needed: there is no builder left to call.
- Nothing simpler: keeping the builder under `#[cfg(test)]` keeps the old kind in ~100 tests and 3 tools (her 12-18:
  "actually removing these old things"); refusing kind 1 breaks the app's pointer-less click.
- **Track rules: 0 rows added, 0 removed, 0 rewritten.** R33's code column keeps `station_ops_with`; E14 unchanged.

## Landings (files don't overlap except where L1 lands first)
1. **L1 "Test scenes place stations the player's way"** (first; the helper the rest use). About 85-90 min.
2. **L2 "wasm tests a-k place stations the player's way"** {after L1}. 36 calls, 13 files. About 80-90 min.
3. **L3 "wasm tests l-z place stations the player's way"** {after L1}. 33 calls, 23 files. About 85-90 min.
4. **L4 "Track tests, tools and checks place stations the player's way"** {after L1}. 15 + 4 + 17 calls. About 75 min.
5. **T-7062 itself, "The old node station builder is deleted"** {after L2, L3, L4}. About 35-45 min.
L2-L4 can run side by side. Each of L1-L4 leaves the builder in place and the full suite passing.

## Changes
**L1-L4, every call:** `add_station(1, n, ..)` / `add_station(4, ..)` becomes the station tool's call through one helper in
`wasm/tests/util.rs` (new, `tool_station`): `add_station_as` kind 1 on node `n`, the pointer at the node (or at the
test's old `set_station_one` point), asserted accepted with `issue_text`, returning `last_stations()[0]`. Template: Side
count 2 on 1-2 tracks; Single where the test set `set_station_one`; Outer with the track count on 3 or more. Later uses of
the old node as the station (stops, `station_*` reads) take the returned anchor; uses as a track end (routes from it,
`at_node`) keep the node. Each test falls in one of three groups; the builder names each in its report:
- **Setup only** (most): the helper; expected results unchanged (but see the call above).
- **About an old save's node station** (its name, comment or asserts are on `home_of`, `home_end`, `one`, or the station
  being the node): the station is set the way a save loads it, `track::tests::set_old_station` then `reload()`, with the
  `one`, length and built state the test reads. Known: offset_tests `t6579_node_station_shortens_at_a_slope` and part 3
  of `t5399_spread_double_to_spread_double_invariant`, passloop_tests `t4932_node_station_both_sides_loop...`,
  turns_tests `t6671_node_station_turns_back_past_the_platform`, trackplat_tests `t4035_station_on_home_piece_on_three_tracks`,
  trackflip_tests `t5861_...stays_on_the_joint`, nudge/tests `a_master_save_with_held_rows_opens_here`,
  remap_tests `t5862_blueprint_end_station_takes_its_home`.
- **About the builder itself:** the part checking the builder goes with it: reach_tests
  `t6485_side_on_two_way_single_end_lays_its_loop`'s legacy half; anchor_tests `t4037_anchor_lifecycle`'s kind-4 split
  becomes a point added at 600 with `add_point` (the player's split), its "halves join" step the undo of it.
- Refusal tests (bus_tests `t6512_...`, reach_tests `platform_room_refusals_name_what_is_reached`, tram_tests
  `rail_and_tram_track_join_and_cross_flat`) ask the player's call and expect the same refusal.

**L1:** the helper; `wasm/tests/scenes.rs` `Build::node_station` uses it and returns the anchor; `node_station()` renamed
`joint_station()` (it holds no node station now) and its 5 users; `Chain` gets `stations` (its two end anchors) and its
11 users read them where they used the end nodes as stops; the wasm/tests/*.rs calls; docs/test-scenes.md rows 36, 40.
**L2, L3:** the wasm files in their lists. **L4:** the track/ files outside wasm; `bin/edit_fuzz.rs` `apply` ("stationNode"
keeps its name for old replay files), `bin/frontier.rs` `build`, `bin/lanes_parity.rs` `game` read `last_stations()`;
the four checks call `add_station_as(1, ..)` and read `api.last_stations()` where they used the node as a stop.
**T-7062 (wasm/stations.rs):** `station_at` sends every kind-1 click to `station_on_edge` (the `pick.room` gate goes) and
kind 4 is an edge click like 2 and 3; `station_ops`/`station_ops_with` lose `anchor` (always true) and every
`e == u32::MAX` arm (planned pieces are always real pieces); `add_station`'s doc comment; docs/track-and-service.md
:1237-1238 ("kind 4 splits the piece" goes).

## Readers, from a search (owner first)
- `station_at` (stations.rs:422, the one owner of where a station click goes): stations.rs:82, :90, :96, :366.
  App: clockEdits.ts:243 (with pick), :246 (pointer-less, unchanged), clock.worker.ts:1105 (both).
- `station_ops` (stations.rs:684): :464 node (goes), :485 split (goes), :670 `add_free_station` (stays).
- `station_ops_with` (stations.rs:689): stations.rs:685; across.rs:349, :375.
- `one_for_node` (:1189): :800, :822, both deleted. `one_at` (:1119): :1198 only. `lane_one_at` (:1140): :1136 only.
- `old_pick` (:1183): :82, :366 (stays: pointer-less clicks, PlatformPicture.tsx:142's edge add).
- `Build::node_station` (scenes.rs:69): scenes.rs:349, :526.
- `node_station()` (scenes.rs:346): her_cases_tests.rs:66; pick_removal_tests.rs:41, :47; polylines_tests.rs:695;
  tests/platform_tests.rs:177.
- `chain`/`chain_with_tracks` (scenes.rs:517, :521): addtrack_tests.rs:12, :64, :105; bundle_ways_tests.rs:15;
  conns_tests.rs:41; gap_tests.rs:285; spread_tests.rs:2163; trackdraw_tests.rs:15; trackflip_tests.rs:74;
  trackpaths_tests.rs:47; trackplat_tests.rs:16.
- `set_old_station` (track/tests.rs:121): the old-save shape's one owner.
- Checks: t4153-net.mjs:371, :401-402, :479, :544, :637, :646, :654, :665, :671, :695, :720, :734, :756;
  incremental-state-rows.mjs:227; t2290-line8-game.mjs:63; t2405-express-game.mjs:68.

## Deletes
- `station_ops_with`'s node branch (`one_for_node`, `unjoin_near_after` under it, `Op::Station` on the node) and split
  branch (`Op::Split` + station); the `anchor` parameter; the node arms of the fare, `touched`, loop-room and ramp code.
- `station_at`'s legacy node tail and kind-4 branch. `one_for_node`, `one_at`, `lane_one_at`.
- reach_tests' legacy-node comparison; anchor_tests' kind-4 split; the `node_station` scene name.
- Not deleted: `Meets::Joint`, `issues.platformJoint`, `home_at`, `single_one`: old saves' node stations still use them.

## What the player will see
Nothing. The one game path still reaching the builder, a station click on a track end before the pointer has a position
(`Tools.pickAt()` empty), now places the same end station any click there does. No strings, no changelog item.

## Not asked for
- Should a click with no pointer position (that rare one, and the Station Picture's add on the track beside) get faced
  platforms like every other click? Today `old_pick` lays unfaced ones, which take no room. (`add_free_station` already
  does it: Side, pointer at the middle.) Then `add_station` and `old_pick` could go too.
- Should old saves' node stations become anchors on load (T-6485's open idea)? Then `home_at`, `Meets::Joint` and the
  joint refusal could go, and the old-save tests above with them.

## Goals
None less true. Track 1 and 2: a little more true (no more unjoin under a placed station). Track 9: no new refusal; the
player's call already has the goal's list. Stop: a test where the player's call refuses what the builder accepted.

## Edit time and derived state
- **Edit time: unchanged.** The pointer-less click takes T-6485's end walk; no scan, no cache skipped, no save-wide work.
- **Derived state: none added.** New stations stop relying on `home_at` deriving platforms from `one`.

## Done command and tests (fixtures: `scenes::straight`, `double_line`, `chain`, and `util.rs` `at_node`, `node_near`)
- L1-L3: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `node trainworld/checks/gates.mjs --change refactor`.
- L4: the same with `--demand` (frontier needs it); the orchestrator runs t4153-net.mjs (nyc, about 2 min), t2290, t2405,
  incremental-state-rows and t3297-mirror at landing (standing checks don't run in trees).
- T-7062: `agent_cargo.py test`; `gates.mjs --change delete`; done when a search of sim/, checks/ and tools/ for
  `add_station(1,` / `add_station(4,` finds nothing (app/ keeps its pointer-less senders), and the full suite passes.
- Stop rules: an expected result that changes for any reason but the end inset; a test in the old-save group whose asserts
  change on the save shape (it was testing the builder: report it); a refusal the builder didn't give.
- Budget: "Trip figures, sim", no `--full` (no route or capacity rule moves), no WASM build, no figure diff.

## Production files
```
L1: trainworld/sim/src/track/wasm/tests/util.rs#tool_station
    trainworld/sim/src/track/wasm/tests/scenes.rs#node_station#chain_with_tracks#Build::node_station
    trainworld/sim/src/track/wasm/tests/{answer,blueprint,fleet,ground,line,quad,reach,stroke,platform}_tests.rs
    trainworld/sim/src/track/{her_cases_tests,wasm/pick_removal_tests,wasm/polylines_tests}.rs, the 11 chain users
    trainworld/docs/test-scenes.md
L2: trainworld/sim/src/track/wasm/{addtrack,anchor,balloon,bridge,bus,conns,diamond,exact,flip,flyover,keeps,kept}_tests.rs, wasm/service.rs
L3: trainworld/sim/src/track/wasm/{lanes,loop,offset,passloop,perdir,plats,rebuild,related,scope,spread,stand_in,
    station_sweep,stop_edit,t1071,t4116,trackdraw,trackflip,trackplat,tracksel,tram,turns,water_gap}_tests.rs, wasm/trip_memo.rs
L4: trainworld/sim/src/track/{net/cycle_tests,nudge/tests,overtake/tests,runs_tests,span/gaps/tests,timing/tests,world/remap_tests}.rs
    trainworld/sim/src/bin/edit_fuzz.rs#apply, frontier.rs#build, lanes_parity.rs#game
    trainworld/checks/{t4153-net,incremental-state-rows,t2290-line8-game,t2405-express-game}.mjs
T-7062: trainworld/sim/src/track/wasm/stations.rs#add_station#station_at#station_ops#station_ops_with#one_for_node#one_at#lane_one_at
    trainworld/sim/src/track/wasm/across.rs#place_planned
    trainworld/docs/track-and-service.md
```
The enclosing functions of every call, per file (count, then `path#fn...` for `--files`): notes/T-7062-callers.txt.
Many are local helpers (`rail`, `scene`, `placed`, `line_between`, ...) that feed several tests each.

## Estimate
T-6485 (Neon, ~100 lines and 5 tests, with review rounds): 86 min launch to landing; T-6621 (a delete, one caller): 34 min.
Moving a caller is a few lines but each needs its later uses read: about 2.5 min a call with test runs. L1 85-90, L2
80-90, L3 85-90, L4 about 75, T-7062 35-45 min: about 380 agent minutes, about 220 on the clock with L2-L4 side by side.
**Builder: Gemini Neon** for all five.

VERDICT: simplest
