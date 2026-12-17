# T-6891 / T-6892 survey: what is drawn and worked out each frame while panning

Read-only, from the code on master 2026-12-17. Nothing was run or measured; the ranking is by likely cost on her
North America save (hundreds of lines). Her newest copy: `C:\Users\anita\Downloads\trainsworld-north-america-day-792.save`.

## Summary for Anita

Panning with no tool picked:
- The whole network on screen is drawn again from scratch on every frame the map moves. The game keeps a ready-made
  picture of the track for when the map is still, but it is thrown away on every moving frame, so a pan pays for the
  full drawing plus the copy. At station-box zooms the track is drawn twice.
- On top of that, every moving frame copies all the visible track again and sends it to the graphics card, even when
  the same pieces are on screen as the frame before. Skipping that when nothing changed is a safe first fix.
- With the clock running, the trains' spacing check runs every frame. Its big slowdown was fixed on 12-12; a smaller
  part was left for later and is still there.
- Smaller per-frame costs that grow with the save: the ridership circles, the demand bubbles, and the square and ring
  markers at track ends, each redrawn for the whole network rather than only what is on screen.

Panning with the station or track tool picked (why it is worse than no tool):
- Every frame the map moves, the tool works out again what is under the pointer, as if the pointer had moved: snapping,
  the station kind, and a fresh request to the track model for the ghost's price or the station check. While dragging
  the map, the spot under the pointer does not change, so this is all repeated work.
- The station tool rebuilds its ghost box, rings and tag from nothing every frame, and looks through every station
  and every piece of track to fill the tag.
- The track tool with "Snap beside" on repaints the faint blue band along every piece of track in the whole network,
  every frame, not only the track on screen.
- Picking either tool also turns on the direction arrows on all track, which adds drawing every moving frame.

Fixes in order, none changing what she sees except where noted:
1. Tools: redo the pointer work only when the spot under the pointer or the zoom changed, at most once a frame (about 45-60 min).
2. Station tool: keep the ghost and tag and only move them while the map moves (about 60-90 min).
3. Track: send the visible track to the graphics card only when it changed (about 45 min).
4. Track tool's blue band: only the track on screen (about 30-45 min).
5. Measure the rest before touching it: the ready-made picture while moving, the trains' check, circles and markers.

How to measure: there is a pan benchmark already (street, city and zoom sweeps, frame times). It does not pick a tool
yet; adding that is about 30 minutes, then one run before and one after each fix on her North America save.

## 1. No tool, per frame while panning (ranked)

How a frame runs: MapLibre draws the basemap; an empty custom layer `tw-camera` (map/overlay.ts `Overlay` constructor)
hands over the camera and calls `Overlay.drawFrame` -> `renderer.draw` (map/rendererDraw.ts `drawFrame`), then every
`afterMapFrame` hook. The network is our own WebGL2 canvas, not MapLibre layers.

1. **Strokes redrawn every moving frame** (rendererDraw.ts `frameSetup`, `strokesPass`). T-1638's `StrokeCache` key holds
   the camera matrix, so `redraw` is true on every pan frame: all track and line strokes (casing, colour, up to 4 lane
   modes, under/over phases, blueprint parts, marks, one-way chevrons) are drawn into cache layer 0, then blitted
   (`cache.draw(0)`); at box zoom (`through`) the track is drawn again into layer 1. So the cache costs one extra
   full-screen pass per moving frame and saves nothing then. Grows with track on screen, which fits "drops once
   everything is drawn".
2. **Gather re-upload every moving frame** (rendererStrokes.ts `pickStrokes` -> strokeGather.ts `StrokeGather.fill`).
   `visibleRanges` re-culls the chunk boxes each frame (fine), then `fill` copies every visible instance's 10 attributes
   and `bufferSubData`s all 10 buffers even when `ranges` equal last frame's. Chunks are coarse, so on a slow pan the
   visible set rarely changes.
3. **Train guard** (rendererDraw.ts `trainsPass` -> `guardTrains`, map/trainGuard.ts `update`), every frame while the
   clock runs. Cause 1 (quadratic `holdForPlaces`) fixed in T-6250; notes/fps-regression-diagnosis.md "Cause 2" (about
   +0.5 ms a frame vs live: `holdsBody`/`holdsPlat` -> `occupiedBack`, `profileS` per train) was left open.
4. **Other canvases redrawn per MapLibre frame**: demandOverlay.ts `draw` (a second WebGL canvas: bubbles and demand
   lines, whenever a demand view shows anything); stationCircles.ts `draw` (2D canvas; `place` loops every circle of
   `circleList` with `toScreenInto`); faces.ts, realStations.ts `draw` (station tool only), fareZoneTool.ts.
5. **DOM placers per frame**: endMarkers.ts `place` runs with the select tool (the default), projecting every loose end
   and blueprint point (`current()`, no view cull, capped at 400 drawn); stationLabels.ts and capacityMarkers.ts are
   already throttled to every 100 ms while moving (moving.ts, T-1207) and only translate between.
6. **`map.on("move")` handlers**: tools.ts `cameraMoved` (no-op without a tool), zoneLoading.ts `place`, zoneFocus.ts
   `local`, realmOverlay.ts `place`, intercityView.ts, mapView.ts `followRotation`. All small.
7. **MapLibre side**: the basemap style plus our few layers (basemap.ts town/road hints, cityBoundaries.ts 4, realNetwork.ts
   per-country vector layers, on by default as "passenger", zoneLoading.ts shade, stationLabels.ts shadow, terrainTint.ts
   image, realmOverlay.ts custom shade). No `setData`, `setPaintProperty` or feature-state fires on move; the only
   data-driven paint is realStations.ts' `match` on `k` and the hint layers' expressions, set once. Low.

## 2. With the station or track tool armed

- **`cameraMoved` on every `move`** (tools.ts constructor `map.on("move", ...)`, trackDraw.ts `cameraMoved`): calls
  `Tools.move` with the pointer's screen point whenever `hover` or `hoverBeside` is set, which is always with the
  pointer on the map. Not throttled (MapLibre fires about one `move` per frame). `move` runs `snap` (trackSnap.ts, grid
  lookups), station `autoPick` (stationAuto.ts `kindAt`: a second snap, then `busNetUnder` scanning every bus route and
  busway point linearly over open ground, `portAt`), `besideFor`, `streetMove`, `real.move`, then for the track tool with
  a run started `requestPreview` (`JSON.stringify` of the request, `client.preview`: one in flight, a newer replaces the
  waiting one, each answer `showPreview` -> `drawGhost` -> `renderer.setPreview`), and for the station tool a
  `setTimeout(checkGhost)` that posts `client.checkStation` when `altsKey` changes. During a drag pan or wheel zoom the
  map spot under the pointer stays put, so all of it repeats the last answer (a zoom can change what is in snap reach,
  T-4208's reason for the hook).
- **Station tool `place()` every frame** (tools.ts `place` from `afterMapFrame` -> toolMarks.ts `placeMarks`):
  `stationGhost` -> `boxParts` (`w.edges.filter` at node spots, a loop over line rows), `outsideSide` (`w.edges.filter`
  and `.find` on single track), `pickSpans`, then `mergeBoxes`, `ghostPlatforms`, `pickPreview` create new SVG paths and
  `replaceChildren` each call; `helpLines` makes new divs and a Preact `render` of the kind icon, `showTag`
  `replaceChildren`; `lastPlacedName` loops every station, `pickWords` `stations.find`, `tripsNear` is cached by spot.
  Style and layout recalc every frame on top.
- **Track tool, Snap beside on** (toolMarks.ts `drawBand`): its key holds the map centre, so every moving frame clears a
  full-screen 2D canvas and projects every point of every piece in `edgePts` (an array per point from `tk.screen`)
  before the per-piece off-screen test. O(all track points) a frame. Off by default (`snapBeside` saved setting).
- **Draw options** (main.ts `Overlay` options): `showOneWayTrack` for track, station and delete tools (chevrons on all
  track, oneWayMarks.ts, GPU, not view-culled), `allFlatMarks` for the track tool, `showStations` forced for the
  station tool; realStations.ts' ring canvas when "real stations" is on (loops all loaded real stations, `map.project`).
  These ride in the stroke cache when still, so they cost only while moving.

## 3. Fixes, sizes, measuring

| # | Fix | Visible change | Size (one agent) |
|---|---|---|---|
| A | `cameraMoved`: skip when the pointer's map spot (to 0.5 px) and zoom match the last hover; else at most once per frame (rAF) | none on drag or wheel; on a keyboard pan or fly-to the ghost follows as now | 45-60 min |
| B | Station ghost and tag: rebuild only when the verdict key or tag text changes, else `placeAt` only; index the station and edge lookups | none | 60-90 min |
| C | `StrokeGather.fill`: skip when `ranges` and the source arrays' version (`perSegV`, uploads) match last frame | none | 45 min |
| D | `drawBand`: cull pieces by a kept bounding box (or `edgesNear`) before projecting; reuse one out array | none | 30-45 min |
| E | Stroke cache while moving: first measure with `?perfOff=strokeCache`; if faster, bypass the cache while `rnd.moving` (the no-cache path draws through-box track per stencil pass, so it may cost more at box zoom) | none | 30-60 min after the measure |
| F | Train guard cause 2: profile with the clock running, then fix | none | 60 min |
| G | End markers and station circles: cull to the view before projecting | none | 30-45 min each |

Not proposed: turning off the tool's chevrons or marks while moving (visible, her call).

**Measuring.** `tools/fps_bench.mjs` (T-5270) serves a built dist, imports a save and runs street z15, city z12 and a
zoom 11-16 sweep, reporting p50/p95/p99 ms, fps and jank; no tool, clock paused, no wide pan. The T-6250 diagnosis copy
`artifacts/trainworld/scratch/t6250/fpsdiag.mjs` adds Auto cores, a running clock, a CPU profile and a z10.5 wide pan.
No bench arms a tool. Smallest step for T-6892: a `--tool station|track` flag on `fps_bench.mjs` that sets
`window.tw.tool.value`, dispatches one mousemove on the map centre (and for track a click to start a run) before each
phase, and also records `window.tw.overlay.drawMs.avg()` per phase (about 30 min). Zero-code splits through `?perfOff=`
(perfFlags.ts): `overlay`, `strokeCache`, `strokeGather`, `markers`, `labels`, `msaa`, `moving`. Each fix: one run on
master and one on the tree, back to back, through `bench_hold.ps1`, on her NA save (copy it into
`artifacts/trainworld/perfbench/saves/`; `ref-na383` there is an older 134-line NA save). fps runs are not in the CLAUDE.md
budget table: the orchestrator's call, run by a builder.
