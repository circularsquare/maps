1. VERDICT: simplest
   - The four Calls after the check ([T-8310-plan.md]) adopt the simplest model across all three parts: a 1-line check interval in [strokeLod.ts], optional frame-time parameters on [clock.ts] plus `lastDrawnTime` on [overlay.ts], and one synchronous `hoverOnly(fn)` scope in [pick.ts] wrapping the four hover entry points (`hoverMap`, `trackHover.update`, `demandHover.show`, `hoverRest.rest`) without threading a flag through readers.
   - `## Production files` ([T-8310-plan.md]) already matches Call 1 (drops `toolDelete.ts`, `blueprintBox.ts`, `tripView.ts`, adds `demandHover.ts`). Lines 66, 70, 76, 80 in the body still describe the earlier parameter-passing design, but Call 1 explicitly overrides them ("these win over the text below") with exact entry points and file boundaries, so nothing misleads the builder. Nothing simpler is left.
   - rule: Simplified track copies yield every 8 runs, each drawn frame places trains at that frame's display time, and hovering waits for the spatial index while clicks stay exact; exceptions: none.

2. edit time ok
   - Part A only checks `performance.now() > deadline` every 8 runs instead of 256 in background `setTimeout` slices ([rendererStrokes.ts], [strokeLod.ts]).
   - Part B samples `document.timeline.currentTime` once per `drawFrame` and passes it down.
   - Part C eliminates O(N) full-network scans on early hovers while the grid builds; clicks keep the existing path. No new scan, cache bypass, or whole-save work on edits.

3. derived state: none
   - `lastDrawnTime` on `Overlay` records the frame timestamp of the picture on screen (updated in `drawFrame`/`drawMain`), not state derived from edits. `hoverOnly` is a synchronous scope restored in `finally`. `netFirstAt` ([main.ts]) already exists and Call 1 restricts it to inside `hoverOnly` so hover misses cannot leak into `demandOnTop` clicks ([main.ts]).

4. visible: as asked
   - Smoother frames, even train steps, and no freeze on first hover; no new UI, strings, or unasked visible behaviour.

5. limits: ok
   - No fixed speed or memory stop rules (the game check counts runs between deadline checks `<= 8`, uneven steady-playback steps `0`, and pending hover full scans `0`). No penalties, refusals, or test limits loosened or removed, and no track rules touched.

6. gaps: none
   - Callers checked: `CellLevels.for(reach)` keeps returning `Grid | null` (Call 2), preserving [snapIndex.ts] and [cellIndex.test.ts]. `GameClock.now()` and `tick()` default to live time, preserving all other `clock.now()` callers. `Overlay.pictureReport` ([overlay.ts]) is covered by Call 3. `busLayer.ts` ([busLayer.ts]) calls `topSeg` and is covered automatically by `hoverOnly`.
   - Minor note (non-blocking): `BlueprintBox.onMove` ([blueprintBox.ts], [blueprintBox.ts]) listens on `window` `pointermove` outside `hoverMap` (which returns early at [main.ts] for `ownsMapDrag`). Default tool on load is `"select"`, so load-time hover is unaffected; only hovering in the blueprint-box tool while a grid is pending after an edit stays exact.
   - Doc headings verified in [architecture.md] (`#### Drawing and picking`, `#### Camera and time`, `### Frame loop and the draw caches`) and [ui-map.md] (`## Trains`, `## Hover tags on the network`, `## Picking`). Game check (Call 4: scratch script against own Vite on `player-typical.save`, no timing benchmark) fits the `App logic` budget row in [CLAUDE.md].

## Goals

- T-8310 ([TASKS.md]) has no goal id in its head tag.
- goals: none further away (checked all goals in [GOALS.md]; no new refusals, rollbacks, or regressions).

CHECK: PASS
