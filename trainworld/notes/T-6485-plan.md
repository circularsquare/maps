# T-6485 plan: a station at a loose end keeps the platforms picked (goal Track 6)

**Call made mid-build, 12-18 20:30 (orchestrator, to t6485):** wasm/vias_tests.rs is held by t6488 (T-6488, rewriting waypoint tests). Change only the two helpers your plan names there (single_bypass_line, stop_twice_line_binds_waypoint_to_exact_hop_occurrence), as small as you can; a rebase onto T-6488 may follow.

**Call made mid-build, 12-18 20:32 (orchestrator, answering t6485's question 1):** Answer: (A), with one change. Fix pair_beside to return (f, sf) so the Platform Picture sends an edge click (anchor), and make the template-on-a-2-port-node path build an anchor (update t6579_node_station_shortens_at_a_slope to test the anchor). No player action may build a node station after this. Keep the legacy add_station(1/4) builder only because ~100 tests and 3 bins use it, and mark it with a one-line comment that it exists only for tests and tools and that nothing in the game calls it; do not add new callers. Plan test 2 (t6485_side_on_two_way_single_end_lays_its_loop) must build its station the player's way (an anchor), not through the legacy builder. The full removal (moving those tests and bins onto anchor stations and deleting the builder) is filed as its own task; name in your report each file that still calls it. Question: "Call 5 in T-6485-plan.md asks to delete every path that still builds a node station (one_for_node as a builder and the API template-on-a-two-port-node path) and says to stop and report if a builder is reached by a player action. Two findings from reading the code: (1) Player action found: PlatformPicture.tsx:142 adds a platform on the parallel piece beside via pair_beside (platpic.rs:109, stations.rs:1152); when that piece has a loose end or joint level with the station, pair_beside returns (u32::MAX, n), sending add_station(1, n) without pick which builds a node station via one_for_node. Drop"

**Call made mid-build, 12-18 20:46 (orchestrator, to t6485):** Clash noted on wasm/vias_tests.rs: t6488 lands first. Keep your edits there to the two helpers; you'll be told to rebase (node trainworld/checks/agent-tree.mjs rebase t6485) once it has landed.

**Call made mid-build, 12-18 21:03 (orchestrator, to t6485):** Review findings: artifacts/trainworld/claude-reviews/t6485-code-written.md (VERDICT FAIL, no plan changes). Fix all of them: the old-save fixture corrupted at nudge/tests.rs:129 (an old-save test must keep building the shape old saves hold), the hover box and the placement disagreeing at short end pieces (one function for both), and delete the dead node-station branches the review names. If t6488 has landed by then, rebase first (node trainworld/checks/agent-tree.mjs rebase t6485). Then agent_cargo.py test --full, gates.mjs --change fix, and report. A failing test: fix your own code; ask before changing any other test's expected result or loosening a check.

**Call made mid-build, 12-18 21:33 (orchestrator, to t6485):** The landing's close check (Opus) refused T-6485: artifacts/trainworld/review/close-check-T-6485-2026-12-18.md. The at_end / level_beside flag added after the review turns off the E15 level join and the T-5166 island join at loose ends (hover and multi-piece placement). That is a new special case the plan doesn't have and a rule change nobody approved. Take it out. If you added it so hover and placement agree at short end pieces, find the one shared function both should call so they agree without switching any join rule off; if that can't be done without changing E15 or T-5166 behaviour, stop and report the case (the layout, what each join does there, what you'd change) instead. Then agent_cargo.py test --full, gates.mjs --change fix, and report.

**Calls before build (orchestrator 19, 12-18 20:20), from notes/T-6485-check.md (PASS WITH FIXES); these override the plan below:**
1. Parallel pieces ending together: in `across.rs` `resolve_edge_pick`, when `bare_end_at` hits, resolve `lanes_at` at the
   slid end-station middle (walking across joints if the end piece is shorter than `end_mid`), so hover
   (`preview_station_pick`) and click both see the parallel piece. Without it test 5 fails except in a 1 m sliver.
2. Change 3: carry keys and faces through the hop that holds the middle, `away.hops.iter().rev().find(|h| h.covered <= shift)`
   as stations.rs does today, not `away.hops.last()`. Deduplicate `keys` from `plats` before `platform_walk_from` (a two-way
   single track's Side gives two `PlatformAt::On` with one key).
3. Readers to keep working (signatures unchanged): `bare_end_at` in wedge.rs and reach_tests.rs; `planned_mid` in across.rs and wedge.rs.
4. Old saves' end and joint stations stay as they are (her 12-18: "no. stay as they are").
5. Her 12-18: "can we remove the older kind of station please if we dont use it? we need to be actually removing these old
   things so that they never get built and avoid confusing situations". After this change nothing a player does builds a
   node station (a station sitting on a track end or joint point). Delete every path that still builds one: `one_for_node` as a
   builder and the API's template-on-a-two-port-node path; the four tests that use it build an anchor station instead. Loading
   and running node stations already in saves stays. List what you deleted in the report; if a builder turns out to be
   reached by a player action, stop and report it.

No goal is made less true (checked below). One landing, Neon, 75-90 min. Separate from T-6488 (a different stored fact; no shared function).

## What master does today (read 12-18, after T-7007, T-6574, T-7021, T-6517)
- **Joints (survey row 1): already right for the player.** The station tool never sends a joint node: `snap` skips nodes for the
  station tool and `danglingEndSnap` only offers one-port nodes. A click near a joint is an edge click, placed as an anchor with
  `pick_plan`'s platforms, and since T-6727, T-6728 and T-6729 its platform runs across one-to-one joins. Only API calls with a
  template on a two-port node (four tests) still make a node station; they stay as they are. The 5 m rule (T-6660) holds splits,
  not anchors, so it is not this task.
- **Loose ends (rows 6, 10, 11): wrong.** `bare_end_at` turns the click into the end node. `anchor_clear_of` then anchors only
  on two or more tracks, and re-picks with no platforms given (`own_lanes` at the new middle), so a pick across two pieces ending
  together can grow from 2 tracks to 4 (row 6, as T-6362's planner corrected it). On single track it gives up: a node station
  through `one_for_node`, where Single's side is lost (`one_at` answers 1 on one track, row 11) and the Station Picture can't
  give its platforms a side (`Where::End` takes face 0, row 10).
- None of today's four landings touch these functions. T-6574 changed loop run-out in `extend_loop_op`, which a single-track
  end station's passing loop reads.

## Simplest model and invariant
**Invariant: a station the station tool places is an anchor holding exactly the platforms `pick_plan` chose for the click
(tracks and sides); a click near a loose end slides those platforms along their own tracks to the end, never re-picking.**
- Stored once, at placement, as `StationData::at` with `Where::Mid`, which is how every mid-piece station already works. A node
  station's platforms are worked out later by `home_at` from `one`: derived, and lossy.
- Nothing simpler: giving node stations faced `Where::End` platforms needs the spread to read End platforms (net/spread.rs reads
  only `Where::Mid`), and a node can't slide or follow joints. Dropping the two-track condition is the change T-6661's Fable
  review set aside for this task.
- **Precedence:** player act (template, tracks, side) over the cheapest automatic choice (re-picking at the new middle).
- **Track rules: 0 rows added, 0 removed, 0 rewritten.** It enforces R14 and R43, and E14 stays as written ("places an end
  station against that end"). E14's code column gains `anchor_clear_of`.

## Changes
1. **wasm/stations.rs `station_at`:** a node click with a template (`pick.room`) on a one-port node becomes an edge click at that
   end of its piece, and goes the edge path (`resolve_edge_pick`, `place_planned`). The checks before it (pending move, station
   already there) and the naming stay. Two-port nodes and no-template (legacy `add_station`) node clicks are unchanged.
2. **`station_ops_with`, the loose-end branch:** passes the piece's planned platforms and the distance to the end (from
   `bare_end_at`) to `anchor_clear_of`. Its passing-loop flag is set as the anchor branch's is: one helper ("two-way single
   track with two platforms on its track") replaces the copies in the anchor branch and the loose-end branch.
3. **`anchor_clear_of`:** works on any track count (the two-track condition goes). It walks the picked tracks only, both ways
   from the click (`platform_walk_from`). The room check stays: refused with `PlatformRoom` where the far side is shorter than
   the platform plus 2 m, as now. The middle goes `end_mid` from the end. Where that moves it across joints, each picked
   platform's key and face is carried through the walk's last hop: keys index-aligned with the hop's, faces swapped on a flip.
   `end_kept_op` does that same carry today. One helper does it for both, and `anchor_ops` gets the carried platforms as
   `want` (never `None` from here).
4. **`planned_mid`:** the end offset is the same for every track count (the single-track half-platform case goes), so the hover
   box sits where the click places the station (R36).
5. **Test helper `single_platform_terminus` (track/tests.rs):** returns the station it placed (`last_stations`) and constructs
   that. Its three callers use the returned node as the stop. That is a setup change, and their expected results must not change.

## Readers, from a search (owner first)
- `station_at` (stations.rs:405): stations.rs:65, :73, :79, :349. App senders: clockEdits.ts:243 (`add_station_as`, node),
  clock.worker.ts:1107 (`preview_station_as`, node). The page's end snap is trackSnap.ts:266 (`danglingEndSnap`), sent by
  stationTool.ts:221. No app change: the page sends the same call.
- `bare_end_at` (stations.rs:1144): stations.rs:487 (`planned_mid`), :719 (`station_ops_with`).
- `anchor_clear_of` (stations.rs:1013): stations.rs:760 only.
- `one_for_node` (stations.rs:1177): stations.rs:773 (node branch, now legacy and two-port only), :794 (split path, kind 4).
- Loop flag: stations.rs:780 (node), :801 (split), :810 (anchor). :810 and the loose-end branch share the new helper.
- The carry: `end_kept_op` (stations.rs:1440), its walk and key map at :1461-1483.
- Page guess, not changed: stationSnap.ts:165 (`layoutIssues` for an end node). The worker's answer replaces it (T-5787).
- Tests that read the end node as the station: `single_platform_terminus` (tests.rs:104), callers nudge/tests.rs:129 and
  wasm/vias_tests.rs:211, :242. Any other failing test found to read the end node gets the same fix.

## Deletes
- `anchor_clear_of`'s two-track condition, and its `None` for platforms.
- `planned_mid`'s single-track offset branch.
- One copy of the passing-loop condition (two become one helper).
- docs/track-and-service.md, the end-station sentences: "On two or more tracks" goes from "the platform normally stops 3 m
  short", and "The end station can join compatible pieces behind it" goes (that is the node station's unjoin).
- **Not deleted: `Meets::Joint` and `issues.platformJoint`.** T-6661 expected them to go here, but `check_station`'s node path
  still names a joint for old saves' node stations and the legacy no-template node click. They go with the "Not asked for" idea.

## What the player will see
A station clicked near the loose end of a single track keeps the side the pointer picked with Single. Side on two-way single
track still lays a passing loop. The station now stands 3 m short of the end, as it does on double track, and its platform sides
can be changed in the Station Picture. Where two doubles end side by side, picking one track of each gives platforms on just
those two tracks, not all four. Stations in old saves don't change.

## Not asked for
- Should old saves' stations at track ends and joints become the new kind of station when the save loads? Their platform sides
  could then be picked in the Station Picture, and the "runs into a joint" refusal would go. End stations would sit up to 3 m
  further back from the track end. (A conversion on load: its own task and plan.)

## Goals
- **Track 6:** more true for loose ends; the joint part is already true for the player.
- **Track 9: no new refusal.** Anchors aren't held to the 5 m split rule, and the walk crosses joints the node path had to
  merge first (`unjoin_near_after`). Its room refusal is the existing `PlatformRoom`. Every station accepted today stays
  accepted: the full suite shows it, and any test that newly refuses is a stop.
- **Track 1:** a little more true: placing a single-track end station no longer merges the pieces under it.

## Edit time and derived state
- **Edit time: same work.** One platform walk per planned piece at hover and click, as `anchor_clear_of` already does on two or
  more tracks (the node path's `unjoin_near_after` sketch goes for these clicks). No whole-world scan, no cache skipped.
- **Derived state: none added.** New end stations stop relying on `home_at` deriving platforms from `one`.

## Tests (wasm/tests/reach_tests.rs; fixtures `straight` and `terminus_track` from test_util scenes and reach_tests.rs:4)
Write the first one before the fix and show it failing on master.
- **`t6485_single_keeps_its_side_at_a_loose_end`:** single track, Single template with the pointer left of the track, clicked
  short of the loose end. Expect an anchor with one platform facing left, standing `end_mid` from the end.
- **`t6485_side_on_two_way_single_end_lays_its_loop`:** the same click with Side on two-way track. Expect two platforms on the
  track and a passing loop under them. In the same test, the legacy no-template call on an identical scene (still a node station)
  must lay a loop too: if the new click lays none where the legacy one does, stop and report.
- **`t6485_end_node_click_is_the_edge_click`:** the page's end-node call and an edge click just short of the end give the same
  platforms, faces and middle.
- **`t6485_picked_track_carries_across_a_joint`:** `terminus_track` with a first piece shorter than half the platform, on
  double track. Single on the right-hand track keeps that track (mapped across the joint) and its face.
- **`t6485_one_track_of_each_double_ending_together`:** two doubles side by side ending together (the setup of
  wasm/bundle_tests.rs `track_drawn_beside_shares_a_bundle`). Side, count 2, pointer between them: two platforms, one on each
  piece, on the picked tracks.
- **Stop rules:** a test that read the end node as the station gets its read fixed (change 5). A test whose platforms, faces,
  line runs, loop or acceptance change is a stop: report it with expected and got, and your read of which is right.

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves where end stations stand, so lines ending there)
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". No WASM build or app typecheck (no app edit). Held saves are not needed: the load path and old
  node stations are untouched.

## Production files
```
trainworld/sim/src/track/wasm/stations.rs#station_at#station_ops_with#anchor_clear_of#end_kept_op#planned_mid
trainworld/sim/src/track/wasm/across.rs#resolve_edge_pick
trainworld/sim/src/track/tests.rs#single_platform_terminus
trainworld/sim/src/track/nudge/tests.rs
trainworld/sim/src/track/wasm/vias_tests.rs#single_bypass_line#stop_twice_line_binds_waypoint_to_exact_hop_occurrence
trainworld/sim/src/track/wasm/tests/reach_tests.rs
trainworld/docs/track-and-service.md
trainworld/docs/track-rules.md
```
- New helpers (the platform carry, the loop condition) live in wasm/stations.rs.
- **Clashes:** no net.rs `Network` or save.rs change. T-6488 adds tests to wasm/vias_tests.rs and edits R25 in
  track-rules.md: text rebase only, either order. T-6492 and T-6660 will edit stations.rs. Run beside T-6516, T-7005 and the
  drawing tree (no shared file).

## Estimate
T-6728 changed these same end-station walks (+134/-116), 36.5 min Astra plus review and fixes; T-6729 took 45.5 min.
This is about 100 production lines, five tests and the helper fallout: **75-90 min, Neon.**

VERDICT: simplest
