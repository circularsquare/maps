# T-7827: the station hover on a Y shows the platforms it builds

Track lead, 2026-12-27. Read only, nothing run. Sonnet, about 90 min. No new text, no save change, no trip figures.

**Rule: the hover draws one box for each run of tracks side by side that the station plan covers, each along the line the built station
will use, and the island between two boxes by the rule the map uses for built stations.**

## Cause (proved by reading)
The plan is right: hover and click both read `resolve_edge_pick`, and on a Y it holds both legs. The shape is lost after it, three times:
1. `preview_way_for` (`stations.rs`) sends one platform line: the pointed leg's. Built stations get one each (`station_platform_way`).
2. `plan_lanes` (`across.rs`) turns the other leg's tracks into sideways distances from the pointed leg, measured at one point, so the angle
   is gone. The app's `pickSpans` then makes one straight box over both, and `pickPreview` averages each track's two end distances.
3. The island's shape (`station_islands`) is only worked out for built stations.

Still on master: T-7900 (12-27) changed which islands are found, in `wedge.rs`, and nothing that draws the hover.

**Same fault nearby:** the mark drawn at the click, until the edit lands, is the hover's box (`lastBox`), and the one drawn when the edit is accepted
(`placedBox`) finds one station only. Both are fixed here. A side platform that joins a station as an island also shows no island in the
hover; its tag says so in words. Left alone. Tracks side by side keep one box: they are parallel, so it is right.

## Steps
1. `plan_lanes` returns runs: one if every part is in `lanes_at`'s row (as now), else one per part, its `own_lanes`, left leg first.
   `StationPlan.lanes` becomes those runs. The code that projects one leg onto the other goes.
2. `station_pick_with` writes the rows run after run. `off` is then from the run's own piece. Header and row sizes stay; `left` is read at
   the first run's left side and `right` at the last run's right, as now.
3. `preview_way_for` gives one line per run by the same `platform_way_in` call built stations use. `preview_boxes` replaces
   `preview_platform_way`: per run its piece, platform length, row count, then its line. A refused pick with no plan keeps its one box.
4. Move the test for one pair of stations out of `station_islands_list` into a function (`island_between`). The list calls it, and so does
   the hover, on the plan's resolved places. A new `preview_island` gives its numbers, or nothing.

5. The worker sends `boxes` (piece, length, rows, line, middle) and `island` in place of `way` and `wayAt`. `Verdict` and `tried` hold the same.
6. `stationGhost` runs today's code once per box: `pickSpans`, `mergeBoxes`, `ghostPlatforms` and `pickPreview` take the box's own piece, rows and line.
7. Move the island outline out of `buildStations` into `stationGeometry.ts` (`islandOutline`: two lines, the shares, two insets). The map and
   the hover both call it.
8. `lastBox` becomes a list, used for the click's mark. `placedBox` runs once per box.

## What goes away
The projection in `plan_lanes` (about 25 lines), `mergePlat` (the app's own guess at a joined station's length, now sent), the
`way`/`wayAt`/`pickAt` fields, and the island outline inside `buildStations`.

## Traps
- `resolve_place` can slide or snap a leg, so work out the island after it. `wedge_parts`' own stretch is from before.
- The ghost's fills are see-through, so overlapping boxes show darker. In one group: all rims, then all fills solid, with the group see-through.
- Boxes come from one answer: `guessFor` and `sameVerdict` must keep or compare the whole list, or one leg lags behind the pointer.
- `boxSpot` also places the 1 km rings (`toolMarks.ts`): it keeps giving the pointed leg's box, or the rings jump.
- Expected results that change in `island_auto_wedge_in_y_and_undo`: the "offsets strictly descending" check holds within each leg, and leg B's
  offset is from its own middle (now: its distance from leg A). List both, old and new.
- Track rule R36 (a preview is a dry run of the real edit). Stops and waypoints are not touched.

## Proof
- `hover_is_click` (`tests/util.rs`) extended: each line in `preview_boxes` equals `station_platform_way` of a station the click placed, and
  `preview_island` equals the click's `station_islands` numbers. The Y cases in `wedge_tests.rs` already call it. `agent_cargo.py test --full`.
- Typecheck, and one picture: hover then click on two singles 10 degrees apart, beside `t7802_y_click0.png`.
- Changelog: one item. `docs/track-and-service.md` line 928 names `preview_platform_way`.

## Production files
- `trainworld/sim/src/track/wasm/across.rs#plan_lanes#resolve_edge_pick#station_pick_with` (and `StationPlan`)
- `trainworld/sim/src/track/wasm/stations.rs#preview_station_pick#station_on_edge#station_at#preview_way_for`
- `trainworld/sim/src/track/wasm/wedge.rs#station_islands_list`, `trainworld/sim/src/track/wasm/polylines.rs#preview_platform_way`
- `trainworld/sim/src/track/wasm.rs#new` (the `preview_way` field), `trainworld/sim/src/track/wasm/tests/util.rs#hover_is_click`
- `trainworld/app/src/workers/clock.worker.ts#platformWayLocal#stationPickLocal` (and the `previewStation` handler)
- `trainworld/app/src/workers/clockClient.ts#checkStation`, `trainworld/app/src/workers/protocolState.ts` (`stationCheck`)
- `trainworld/app/src/map/stationTool.ts#stationClick#placePending#mergePlat#boxSpot#stationGhost#pickSpans#mergeBoxes#ghostPlatforms#pickPreview#placedBox#boxGhost#guessFor#checkGhost#sameVerdict`
- `trainworld/app/src/map/toolParts.ts` (`Verdict`), `trainworld/app/src/map/tools.ts` (`lastBox`, `tried`)
- `trainworld/app/src/map/networkStations.ts#buildStations`, `trainworld/app/src/map/stationGeometry.ts` (new `islandOutline`)
- `trainworld/app/src/ui/style-screens.css` (`.station-ghost`)

**Size:** about 150 lines in, 110 out. **Meets:** t7964 changes `clock.worker.ts`, `clockClient.ts` and `wasm.rs`, in other functions; start after it
lands. t7993: no shared file.
