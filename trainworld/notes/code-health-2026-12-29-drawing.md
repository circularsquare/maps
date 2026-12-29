# Code health review: `trainworld/app/src/map/`

Checked against master (`c81784d46`, 2026-12-29), using [health-1213.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/health-1213.txt), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md), [ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md), and [code-health-2026-12-13-drawing.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-13-drawing.md). `travelTime.ts` and `travelState.ts` (in `t3418b`) are skipped.

---

## Status of `notes/code-health-2026-12-13-drawing.md`

In `app/src/map/`, **none** of the 12-13 findings remain open:
- **Done (T-6456, 2026-12-28):** #1, #2 (`diagram/`), #3 (`drawTool.ts`), #4 & #10 (`InstanceGather` and `CameraKey` in [gl.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/gl.ts)), #6 (dead `perfOff` switches; `drawing` now has `0` uses), and #7 (`TRACK_PAINT_GLSL` / `setTrackPaint` in [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts); T-6465 closed without code as already done).
- **Declined as not worth doing (T-6456):** #5 (`trainGuard.ts` reservation loops diverge too much) and #9 (`startCommuterView` 1,146-line closure).
- **Still open, outside `map/`:** #8 (two folds in `diagram/riverRoute.ts` and `diagram/view.ts`, deferred in T-6456 to when someone touches those files).

## What today's landings made redundant

- **T-8179 (`c7e4d5d49`):** Already deleted T-5159's `heldStations` / `setHeldStation` path and moved held boxes onto `movePlan.ts#buildMovePlanDraw` + `renderer.ts#uploadRawStations`. What it left redundant: `renderer.ts:889-928` still open-codes the same raw-station VAO+texture upload for `planVao` (and most of `extraVao`) instead of calling `uploadRawStations`, and `rendererDraw.ts:759-793` repeats the exact same 11-line pass-0 draw block three times for `standVao`, `movePlanStVao`, and `planVao` (Finding 2 below). `stationAhead.ts` is still live (`stationGoneShow`, `platformShow`, `stationGuess`).
- **T-8181 & T-8213 (`0cf626f1b`):** Replaced `TURN_M`/`turnAt` cleanly with `roundEnd` in [trainEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainEval.ts) and `straightPlatform` in [stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts). No dead twin left, but adding cable rounding pushed [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts) to **1,999 lines** — 1 line below the 2,000-line gate (Finding 1 below).
- **T-8310 (`5fbb52ded`) & T-8312 (`cea6712d8`):** `CellLevels`' `now` flag, `exact` parameter, and `whenIdle` all still have live callers (`snapIndex.ts`, `rendererHidden.ts`, `stationNames.ts`, `stationTool.ts`). No new dead path there, though [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts) still carries an older dead hook (`onMovingFrame` / `lastMapFrame`, Finding 6).
- **T-8311 (`2d01c2745`):** Clean (`demandLayers.ts:308` dropped `period` from `lastLayers`; `capacityMarkers.ts` builds tips lazily). Nothing left redundant.
- **T-8326 (`c64892148`, `sim/src/track/`) & T-8338 (`191e2a351`, `game/stretchMoney.ts`):** Neither touched `app/src/map/`; nothing made redundant here.

---

## Findings

### 1. `rendererShaders.ts` is at 1,999 lines (1 line under the 2,000-line gate) and bundles four unrelated shader domains

- **Where:** [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts) (1,999 lines: shared paint helpers `:1-173`, `STROKE_VS`/`STROKE_FS` `:174-981`, `STATION_*`/`BRIDGE_VS`/`PLATFORM_*`/`SEL_*` `:982-1587`, `TRAIN_*`/`PROBE_*` `:1588-1946`, `WEDGE_*` `:1947-1999`).
- **What it costs:** Highest-churn file in `drawing` since 12-13 (77 commits, +1,353/-1,125, 35 fix commits). Today's cable-car landing (`0cf626f1b`, T-8213) edited `STATION_FS`, `SEL_FS`, `TRAIN_VS`, and `PROBE_VS` in this one file, leaving 1 line of headroom before `checks/line-limit.mjs` blocks the very next shader edit (e.g. `T-8204`) and forcing unrelated track, station, and train changes to collide in one file.
- **Fix:** Split the shader strings by domain into `strokeShaders.ts` (`STROKE_VS`/`FS`), `stationShaders.ts` (`STATION_*`, `BRIDGE_VS`, `PLATFORM_*`, `SEL_*`, `WEDGE_*`), and `trainShaders.ts` (`TRAIN_*`, `PROBE_*`), keeping shared constants, `TRACK_PAINT_GLSL`, and `setTrackPaint` in `rendererShaders.ts` (re-exporting or updating the ~10 importers). Update the two raw-source tags in [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L1085-L1086) to point at `strokeShaders.ts`.
- **Production lines before / after:** 1,999 → ~2,020 across 4 files (largest ~820 lines; pure structural split).
- **Behaviour change:** No.
- **Minutes:** 40.
- **Files:** `rendererShaders.ts`, new `strokeShaders.ts`, `stationShaders.ts`, `trainShaders.ts`, `renderer.ts`, `rendererTrains.ts`, `strokeWidth.test.ts`, `stationWidth.test.ts`, `networkEval.test.ts`, `bandConstants.test.ts`, `curvedTerminus.test.ts`.
- **Open trees / tasks touching same files:** `T-8204` (waits on `T-8203`, stored modes in `TRAIN_VS`); no active worktree holds `rendererShaders.ts` right now.

### 2. Raw-station VAO uploads and pass-0 draw loops are copy-pasted across `renderer.ts` and `rendererDraw.ts` (inside 487-line `stationsPass`)

- **Where:** [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L889-L928) (`setNetwork` open-coding `planVao` and `extraVao` instead of using `uploadRawStations` at [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1353-L1368)); [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L553-L1039) (`stationsPass` 487 lines, containing three identical 11-line blocks at `:759-793` for `standVao`, `movePlanStVao`, and `planVao`, plus three repeated wedge-visibility loops at `:822-844` and `:926-931`).
- **What it costs:** `rendererDraw.ts` (1,407 lines, 51 commits, 19 fixes) and `renderer.ts` (1,480 lines, 40 commits, 18 fixes) are #2 and #5 most-changed files in `drawing`. In `c7e4d5d49` (T-8179, 12-29), removing the old `heldStations` copy required touching both files; `planVao`, `standVao`, and `movePlanStVao` still duplicate the same texture-swap/bind/draw/restore sequence inside a 487-line function that cannot be read in one go.
- **Fix:** Route `planVao` through `uploadRawStations` (and share the attribute-binding helper with `extraVao`, keeping its mutable `extraSelBuf`), and extract `drawRawStations(vao, lineTex, count)` and `forEachVisibleWedge(...)` in `rendererDraw.ts`. Lift `stationsPass`'s platform/wedge pass (`:860-940`) and cull/gather sync (`:653-694`) into module-level helpers so `stationsPass` fits in ~220 lines.
- **Production lines before / after:** 2,887 (`renderer.ts` + `rendererDraw.ts`) → ~2,825 (~60 lines removed).
- **Behaviour change:** No.
- **Minutes:** 50.
- **Files:** `renderer.ts`, `rendererDraw.ts`.
- **Open trees / tasks touching same files:** `T-8340` (`t8340`, play recorder) may touch frame timing; `T-8183` (not started).

### 3. `StopMarkers` is a 1,415-line monolith (1,653-line file) mixing marker layout, platform reachability, hover copy, and waypoint drag

- **Where:** [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L239-L1653) (`StopMarkers` class, 50+ fields, 60+ methods; `place()` at `:815-1005` is 190 lines).
- **What it costs:** 39 commits (+937/-738) and 20 fix commits since 12-13, including today's `3f67819bd` (T-8328, hiding blueprint targets in Edit stops). Two upcoming P2 tasks (`T-8169` "Show and pick each line's platforms without a switch" and `T-8209` "A stop or waypoint goes exactly where it was clicked") both edit `stopMarkers.ts`, where any change to platform circles or hover text requires reading past interleaved waypoint pointer-drag state and loop-tier timers.
- **Fix:** Extract the pure hover-tag text builders (`words`, `addWords`, `circleWords`, `stationWords`, `loopHint`, `noLoopWhy`, ~140 lines) into `stopMarkerCopy.ts` and the waypoint placement + pointer-drag state machine (`placeVias`, `viaAt`, `resetVias`, `viaGone`, `pressDown`/`Move`/`Up`/`End`, `cancelViaDrag`, ~210 lines) into `stopViaDrag.ts`. Leave `StopMarkers` as the coordinator for station/platform markers and worker queries.
- **Production lines before / after:** 1,653 → ~1,670 across 3 files (`stopMarkers.ts` down to ~1,300 lines).
- **Behaviour change:** No.
- **Minutes:** 70.
- **Files:** `stopMarkers.ts`, new `stopMarkerCopy.ts`, new `stopViaDrag.ts`.
- **Open trees / tasks touching same files:** `T-7911` (`t7911c`, landing now), `T-8169` (next after T-7911 L4), `T-8209` (after T-8169). Land right after `t7911c` and before `T-8169`.

### 4. Low station flag bits (`1`, `2`, `4`, `8`, `16`) are magic literals and local copies across 7 files

- **Where:** [stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts) (defines high bits `ST_ONE`, `ST_TRAM`, `ST_CABLE`, etc. but omits bits `1–16`), [movePlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/movePlan.ts#L16) (`const ST_OFF = 8`, `:303` raw `2 | 4`), [stationAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationAhead.ts#L17) (`const ST_BLUEPRINT = 2`), [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L518) (`1`, `2`, `4`, `8`, `16`; also `:569,638,696`), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L825-L839) (`fl & 2`, `fl & 8`, `:929`), [rendererHidden.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererHidden.ts#L22) (`& 2`, `:56`), and [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1045) (`& 2`, `& 8` at `:1050,1053,1389,1439`).
- **What it costs:** Every visibility or blueprint change (`3f67819bd` T-8328 hiding blueprints, `c7e4d5d49` T-8179 planned boxes, `0cf626f1b` T-8213 `ST_CABLE`) has to hunt for raw `& 2` and `& 8` across TS and GLSL. Missing one site silently breaks blueprint hiding or switched-off fading.
- **Fix:** Export `ST_INTERCHANGE = 1`, `ST_BLUEPRINT = 2`, `ST_LINED = 4`, `ST_OFF = 8`, and `ST_DOUBLE = 16` from `stationGeometry.ts`, delete the local copies in `movePlan.ts` and `stationAhead.ts`, and reference the constants in all TS readers and GLSL interpolations.
- **Production lines before / after:** Net +3 lines (removes 2 duplicate declarations and ~15 magic bitmasks).
- **Behaviour change:** No.
- **Minutes:** 25.
- **Files:** `stationGeometry.ts`, `movePlan.ts`, `stationAhead.ts`, `networkStations.ts`, `rendererDraw.ts`, `rendererHidden.ts`, `rendererShaders.ts` (or `stationShaders.ts` after Finding 1).
- **Open trees / tasks touching same files:** `T-8183` (`movePlan.ts`, not started).

### 5. `buildLines` (359 lines) and `buildStations` (433 lines) pack multi-stage builders into single closures

- **Where:** [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L741-L1099) (`buildLines`, 359 lines, nesting `strokeFlags`, `planOf`, `rowStrokes`, `pieceStrokes`, sample-table patching, and tail packing); [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L284-L716) (`buildStations`, 433 lines, nesting `lined`/`waysAt` patching, `oneStation`, `extraBoxes`, `stationPlatforms`, `stationWedges`, and `plannedStations`).
- **What it costs:** `networkLines.ts` is the #4 most-changed file in `drawing` (48 commits, +946/-1,177, 21 fix commits since 12-13, including `c7e4d5d49` T-8179 and `0cf626f1b` T-8181). Both functions capture ~20 locals across nested closures, making incremental-patch fixes hard to reason about without reading the entire 400-line body.
- **Fix:** Lift `planOf` and `rowStrokes` out of `buildLines` into module-level helpers taking a small context object, and lift the post-station passes (`stationPlatforms`, `stationWedges`, `plannedStations`) out of `buildStations` as pure module-level functions.
- **Production lines before / after:** 2,023 (`networkLines.ts` + `networkStations.ts`) → ~2,035 (readability split; longest function drops from 433 to ~180 lines).
- **Behaviour change:** No.
- **Minutes:** 60.
- **Files:** `networkLines.ts`, `networkStations.ts`.
- **Open trees / tasks touching same files:** `T-7911` (`t7911c`, landing now) and `T-8203` (waits on `T-7911`, `networkLines.ts`). Wait for `t7911c` to land.

### 6. Dead `onMovingFrame` hook and `lastMapFrame` in `overlay.ts` (leftover from T-2840)

- **Where:** [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L101-L103) and [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L146-L148) (`onMovingFrame`, `lastMapFrame`, explicitly commented `unused since the lighter map's Auto went, T-2840`).
- **What it costs:** Zero callers anywhere in the repository, yet `render()` calls `performance.now()` on every MapLibre frame to feed it, adding noise in a hot frame-timing path just touched by `5fbb52ded` (T-8310, 12-29) and read by `T-8340` (`t8340`).
- **Fix:** Delete `onMovingFrame`, `lastMapFrame`, and the three lines computing `t - this.lastMapFrame` in `overlay.ts:146-148`.
- **Production lines before / after:** 457 → 451 (-6 lines).
- **Behaviour change:** No.
- **Minutes:** 5 (fold into Finding 4 or any `overlay.ts` landing).
- **Files:** `overlay.ts`.
- **Open trees / tasks touching same files:** `T-8340` (`t8340`).

---

## Do first

1. **Finding 1 — Split `rendererShaders.ts` (1,999 lines) into `strokeShaders.ts`, `stationShaders.ts`, `trainShaders.ts` + shared `rendererShaders.ts`** (40 min, zero active worktree conflicts; clears the 2,000-line gate before `T-8204` or the next shader fix hits it).
2. **Finding 2 — Deduplicate raw-station VAO upload (`renderer.ts`) and pass-0 draw/wedge loops + split 487-line `stationsPass` (`rendererDraw.ts`)** (50 min, ~60 lines removed; finishes the cleanup T-8179 opened).
3. **Finding 4 + Finding 6 — Export low station flag constants from `stationGeometry.ts` (replacing local/magic copies in 7 files) and delete dead `onMovingFrame` in `overlay.ts`** (30 min, one small safe landing).
4. **Finding 3 — Extract `stopMarkerCopy.ts` and `stopViaDrag.ts` from 1,653-line `stopMarkers.ts`** (70 min, immediately after `t7911c` lands and before `T-8169` / `T-8209` start).
