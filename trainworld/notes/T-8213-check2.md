1.
VERDICT: simplest
Dropping the gray platform strips for cable stations is strictly simpler than clipping them in the SVG ghost: no clip-path or inset logic is added, and the same `ST_CABLE` flag (and cable track check in the ghost) skips emitting the strips at the source.
rule: A cable car station is drawn as a rounded box without gray platform strips, on the map and in the placement ghost; exceptions: none.

2. edit time ok
Skipping strip emission for cable stations does strictly less work in `networkStations.ts` and `stationTool.ts` (and fewer instances in `PLATFORM_VS` / `stationCull.ts`).

3. derived state: none
Uses the existing `ST_CABLE` station flag bit in `networkStations.ts` and the station tool's track kind (`stationTrack.peek() === TRACK_SPECS.cable` in `stationTool.ts`, never guessing from size/corner).

4. visible: as asked
Matches Anita's 12-28 words quoted in the plan ("i also think the 'gray 'platforms' are a bit ugly and we can maybe just drop them").

5. limits: ok
No stop rule, refusal, penalty, or track-rule row is changed by this edit.

6. gaps: none
Checked every question for the `27fcb2719` change:
- **Left out in one place per surface (map + ghost)**:
  - **Map (WebGL)**: one loop in [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L579-L646) builds both `stationPlatforms` (`platOut`) and `extraBoxes.plats` (`extraPlatOut`), plus `platformOffsets`. Skipping `(flags & ST_CABLE) !== 0` beside `if (n.brtStation || n.port) continue;` ([networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L582-L583)) omits every strip (including `one`, `emitRun`, and the line 644 fallback). `renderer.ts` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L977-L1002)), `rendererDraw.ts` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L652)), `rendererSelect.ts` ([rendererSelect.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererSelect.ts#L267)), and `stationCull.ts` ([stationCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationCull.ts#L234-L249)) all handle 0 strips per station or 0 strips total cleanly. `plannedStations`, `lineAhead.ts`, `movePlan.ts`, and `stationFree.ts` (`boxGhost` hides `GHOST_LAYERS`) do not emit gray platform strips.
  - **Ghost (SVG)**: `ghostPlatforms` in [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L562-L618) is the sole producer of ghost strips (and the sole caller of `platformStripPath` at `:609`). Returning `[]` when `stationTrack.peek() === TRACK_SPECS.cable` (or passing `cable` from `stationGhost`) omits all ghost strips cleanly.
- **Readers & interactions with the drawn platform**:
  - `stationPlatforms` / `extraBoxes.plats` are read **only** by the WebGL platform-strip renderer (`renderer.ts`, `rendererDraw.ts`, `rendererSelect.ts`, `stationCull.ts`).
  - **Hover & picking**: use `stationShape` / `insideStation` on the station box (`n.stations`, `n.stationShape`, `n.stationLine`) in [rendererSelect.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererSelect.ts#L85-L94) and [movePlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/movePlan.ts#L377), never `stationPlatforms`.
  - **Platform list & stop markers**: `PlatformPicture.tsx`, `StationInspector.tsx`, and `stopMarkers.ts` read the simulation's world/clock node data (`faces`, `slotOffs`, `slots`, visits), which stay untouched in the simulation.
  - **Delete tool**: [toolDelete.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolDelete.ts) uses station/track picking, never `stationPlatforms`.
  - **Crowding marks**: drawn by `STATION_FS` layer 2 ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1299-L1316)) from `rnd.crowds` and `stationTracks` inside the box's `inner` SDF, after `drawPlatforms` disables stencil ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L951), [:1026-1027](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L1026-L1027)); completely independent of `stationPlatforms`.
  - **Old cable stations in saves**: `Network::node_kind` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L100-L109)) derives a station's `TrackKind` from its anchor/incident edges on load, so `n.kind` is `TRACK_SPECS.cable.id` for every cable station in existing saves, setting `ST_CABLE` automatically.
- **What still marks a cable station at each zoom**:
  - **Zoom < 9 (`STATIONS_ZOOM`)**: hidden unless selected, same as all stations ([stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L30), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L76)).
  - **Zoom 9–14 (`STATIONS_ZOOM` to `STATION_BOX_ZOOM`)**: white dot with dark rim (and crowd pie when riders wait), unchanged ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1274-L1298)).
  - **Zoom >= 14 (`STATION_BOX_ZOOM`)**: rounded white box with dark rim (or blueprint blue rim/fill when planned), selection outline/glow, waiting-rider crowd fill (layer 2), wires/line loop drawn through the box stencil, and station label/stop markers. (Gray platforms only faded in above zoom 14.5 via `smoothstep(14.5, 15.5, zoom)` at [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L652) anyway.)
- **File list**: still holds. Both [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts) and [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts) are already in Production files, and no additional file is needed for dropping the gray strips. (Minor note: `networkStations.ts`'s `extraList` flag mask cited as line 593 in plan line 60 is at line 575 on master.)

## Goals
No `{goal:...}` tag on T-8213 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L252-L253).
goals: none further away

CHECK: PASS
