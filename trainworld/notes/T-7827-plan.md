# T-7827: the station hover on a Y shows the platforms it builds

**Approved by the orchestrator, 12-27:** two expected results change in `island_auto_wedge_in_y_and_undo`, each leg's offset now in its own piece's
frame, as the click builds them. (1) Two double legs: offsets falling left to right over all four rows -> `[2, -2]` on each leg. (2) Leg B snapped
to a station beside it: its distance from leg A -> 0, its own middle.

Track lead, 2026-12-27; check `T-7827-check.md` folded in. Nothing run. Sonnet, about 100 min. No new text, save change or trip figures.

**Rule: the hover draws one box for each run of tracks side by side that the station plan covers, each along the line the built station
will use, and the island between two boxes by the rule the map uses for built stations.**

## Cause (proved by reading)
Hover and click both read `resolve_edge_pick`, and on a Y it holds both legs. The shape is lost after it (T-7900 changed none of this):
1. `preview_way_for` sends one platform line, the pointed leg's. Built stations get one each (`station_platform_way`).
2. `plan_lanes` turns the other leg's tracks into sideways distances from the pointed leg, measured at one point. `pickSpans` then makes one
   straight box over both, and `pickPreview` averages each track's two end distances.
3. The island's shape (`station_islands`) is only worked out for built stations.

Same fault, fixed here: the mark drawn at the click (`lastBox`) and the one at the edit's word (`placedBox`). Left alone: a side platform joining a
station as an island shows no island in the hover, its tag says so. Tracks side by side keep one box.

## Steps
1. `plan_lanes` returns runs: one if every part is in `lanes_at`'s row (as now), else one per part, its `own_lanes`, left leg first.
2. `station_pick_with` writes the rows run after run, `off` from the run's own piece. `left` and `right` leave the header (5 numbers to 3, also
   `STATION_PICK_HEADER` and `PICK_HDR` in `infoRows.ts`): each run has its own pair, `beside_at` in its own frame.
3. `preview_boxes` replaces `preview_platform_way`: per run its piece, platform length, row count, left, right, then its `platform_way_in` line.
   A refused pick with no plan keeps its one box.
4. `island_between`, the test for one pair, comes out of `station_islands_list`. The list and the hover call it; `preview_island` gives the answer.
   One helper fills both preview fields for `preview_station_pick` and `station_on_edge`. Both are cleared at both entries (`preview_station_pick`, dry `station_at`).
5. `stationCheck` carries `boxes` and `island` in place of `way` and `wayAt`, as do `Verdict` and `tried`. `checkStation`'s callback: `boxes` in
   slot 5, `drawn` stays 6th (`stationFree.ts` reads it there), `island` 7th.
6. `stationGhost` runs today's code once per box; `pickSpans` takes the box's own piece, rows, left and right.
7. `islandOutline` (`stationGeometry.ts`) comes out of `buildStations`; the map and the hover call it. See "Look".
8. `lastBox` becomes a list. While the spot tried is the one the hover showed (`lastBoxAt`), `placedBox` runs from each box's own middle, so each leg's
   station is within its 5 m; for any other spot, from that spot as now. The click's mark shows both boxes, and the island once the edit lands.
9. `pendingSt` and `placePending` go: nothing has filled the list since e94813b87.

**Look.** Each box stays one path with today's fill and rim classes, `.box-have` included, so with no island the drawing and CSS don't change. With an
island, both boxes and their strips are clipped (`clip-path`, evenodd) to outside `islandOutline`'s outer shape. The island fills that shape in the same
blue, with a rim only across its two ends and its grey inner shape among the strips. Nothing overlaps, so nothing shows darker, no rim crosses the
middle, and the seams lie under the track lines.

## What goes away
The projection in `plan_lanes` (about 25 lines), `mergePlat` (the length is sent now), `way`/`wayAt`/`pickAt`, `pendingSt`, `placePending`.

## Traps
- `resolve_place` can slide or snap a leg: work out the island after it, not from `wedge_parts`' stretch.
- `guessFor` and `sameVerdict` must keep and compare the whole list and the island, or one leg lags behind the pointer.
- `boxSpot` also places the 1 km rings (`toolMarks.ts`): it keeps giving the pointed leg's box.
- The hover's line is from before the click pushes tracks apart, so it equals the built one only where nothing is pushed, as on a Y.

## Proof
- `hover_is_click`: its middle check runs for every box. In the Y cases of `wedge_tests.rs`, also: each box's line equals `station_platform_way` of its
  station, and `preview_island` equals `station_islands`, whichever leg is first. `agent_cargo.py test --full`.
- Same expected values, read from `preview_boxes`: `t6485_picked_track_carries_across_a_joint`, and `spread_tests.rs` lines 2682, 2691 (left and right).
- Typecheck; one picture, hover then click on two singles 10 degrees apart, beside `t7802_y_click0.png`. One changelog item. Docs: `track-and-service.md` 928.

## Production files
- `trainworld/sim/src/track/wasm/across.rs#plan_lanes#resolve_edge_pick#station_pick_with`, `trainworld/sim/src/track/wasm/wedge.rs#station_islands_list`
- `trainworld/sim/src/track/wasm/stations.rs#preview_station_pick#station_on_edge#station_at#preview_way_for`
- `trainworld/sim/src/track/wasm/polylines.rs#preview_platform_way`, `trainworld/sim/src/track/wasm.rs#new`
- `trainworld/app/src/workers/clock.worker.ts#platformWayLocal#stationPickLocal`, `trainworld/app/src/workers/clockClient.ts#checkStation`
- `trainworld/app/src/workers/protocolState.ts`, `trainworld/app/src/workers/infoRows.ts`, `trainworld/app/src/map/toolParts.ts`, `trainworld/app/src/map/tools.ts`
- `trainworld/app/src/map/stationTool.ts#stationClick#placePending#mergePlat#boxSpot#stationGhost#pickSpans#mergeBoxes#ghostPlatforms#pickPreview#placedBox#boxGhost#guessFor#checkGhost#sameVerdict`
- `trainworld/app/src/map/networkStations.ts#buildStations`, `trainworld/app/src/map/stationGeometry.ts`

**Size:** about 160 in, 125 out. Start after t7964 lands (`clock.worker.ts`, `clockClient.ts`, `wasm.rs`, other functions). t7993: no shared file.
