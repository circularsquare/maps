VERDICT: simplest
Replaces two constants (`ANCHOR_REACH_M`, `ANCHOR_ZOOM`) and `greatCircleM` in [geo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/geo.ts#L96-L109) with one pixel-reach comparison (`ANCHOR_REACH_PX = 2^20`), covering both empty ground and panning across the player's own network without adding chunk-box checks or a multi-landing hi/lo shader rewrite.

2. edit time ok
`anchorWanted` is called only from `ClockClient.followView` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L397-L405)), once per MapLibre `moveend` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L465-L467)). Constant time (`toLocal` + `pxPerUnitAt` + compare); no edit-path or whole-world work.

3. derived state: none
No new state; `anchor()` in [geo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/geo.ts#L86-L93) stays the single stored value.

4. visible: as asked
Panning at city zoom stops freezing every 100 km; zooming in close far away still re-anchors once on `moveend`, and float32 rounding stays under 1/16 px (assuming the zoom 20–22 thrashing bug in #5 is fixed).

4b. limits: ok
The timing stop rule compares against master in the same run (no fixed ms or MB threshold). Removing `ANCHOR_REACH_M` and `ANCHOR_ZOOM` names what they held up (float32 precision near the view), which `ANCHOR_REACH_PX` preserves.

5. gaps: two fixes needed before building (plus one minor note):
- **Missed reader / broken standing check**: [t4170-one-path.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs#L238-L263) calls `map.jumpTo({ center: far, zoom: 10 })` and `c.followView(far[0], far[1], 10)` at lines 249–250 to force an anchor move, then waits 30 s and fails if `R.net.anchor?.version` did not change (`!r.moved` at line 261). At zoom 10 under `ANCHOR_REACH_PX = 2^20`, reach is ~80,150 km (2x Earth's circumference), so `anchorWanted` never moves and `t4170-one-path.mjs` will hang 60 s and fail. Add it to Readers, Production files (bump zoom to 18 as in [t2261-graph-anchor.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2261-graph-anchor.mjs#L42-L44)), and the Done command.
- **Anchor thrashing at zoom 20–22**: Desktop MapLibre allows zoom up to 22 ([mapView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/mapView.ts#L22-L47), `TOUCH_MAX_ZOOM = 20`). Under `ANCHOR_REACH_PX = 2^20`, reach shrinks to 78.3 km local units at z20, 39.1 km at z21, and 19.6 km at z22 — smaller than the `ANCHOR_GRID_DEG = 1` half-cell distance (78.7 km diagonal at the equator; 79.4 km in lat alone at 45.5°N; 124.5 km diagonal at 60°N). Previously `ANCHOR_REACH_M = 100_000` (100 km ground) always exceeded the 1° grid's max 78.7 km ground distance, giving >= 21 km of hysteresis. Without a minimum local-unit reach floor above the 1° grid half-diagonal (e.g., `Math.max(ANCHOR_REACH_PX * unitPerPxAt(zoom), 100_000 * kAtLat(lat))` or similar hysteresis guard) in [geo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/geo.ts#L103-L109), panning 1 px back and forth across any `.5°` meridian or parallel at z21–22 (or z20 at mid/high latitudes) will flip `to` and trigger a 450–820 ms full-world re-anchor on every `moveend`.
- **Minor**: [t4075-on-track.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4075-on-track.mjs#L16-L23) still passes for its 3 default saves (Tallinn ~11,000 km and Amsterdam ~8,800 km exceed z15's ~2,505 km reach; NYC is already at `HOME_ANCHOR`), though an ad-hoc `SAVE=` 100–2,500 km from NYC would time out waiting for `< 100000` m at z15.

6. goal P1 still untrue: removes city-zoom re-anchor stalls (and edits queued behind them), but whole-save panning/edit waits remain from pick-grid rebuilds, `zonesLoaded`, coarse outlines, and edit-path work; held by T-6949, T-6951, T-6952, and other `L:edit-speed` tasks ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L295-L314)).
goals: none further away (once the zoom 20–22 hysteresis floor in #5 is added; no new refusal, rollback, or undone edit).

CHECK: PASS WITH FIXES
