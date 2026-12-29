1. simpler exists: Parts A and B are minimal, but Part C threads a `hover` mode through 8 files and 10+ functions ([pick.ts], where `topSeg` already takes 12 params and `pick` takes 8) and still misses [busLayer.ts]. Instead, put a 3-line synchronous `hoverOnly(fn)` scope flag in [pick.ts], wrap the 4 synchronous hover entry points—`hoverMap` ([main.ts]), `update` ([trackHover.ts]), `show` ([demandHover.ts]), and `rest` ([hoverRest.ts])—and only read/write `netFirstAt` ([main.ts]) inside hover mode. That leaves out [toolDelete.ts], [blueprintBox.ts], [tripView.ts], all internal signature changes in [pick.ts] and [trackHover.ts], and covers [busLayer.ts] automatically.
   rule: Background track simplification yields every 8 runs, each map frame draws and picks trains at one frame timestamp, and hovering skips pending full-network scans while clicks stay exact; exceptions: none.

2. edit time ok — A only checks the 8 ms deadline every 8 runs instead of 256 in background `workLod` ([strokeLod.ts], [rendererStrokes.ts]); B replaces repeated `clock.now()` calls with one read per frame; C skips full segment scans on early hover while keeping carried grids ([cellIndex.ts]). No whole-world scan or edit-path growth.

3. derived state: none — `Overlay.lastDrawnTime` only stores the frame time already passed to `drawMain` (refreshed on each non-lost `drawMain`) so picking, `trainTip`, `cameraFollow`, and `pictureReport` read the same drawn instant without re-deriving it from live wall time.

4. visible: as asked — no new UI, controls, or strings; only smoother frames, even train steps, and no first-hover freeze.

5. limits: ok — no fixed speed/memory stop rule (A checks `<= 8` runs between deadline checks; B uses the relative step formula from [run.mjs] expecting 0 uneven steps in steady playback; C checks 0 full scans on pending hover). No track rule, refusal, or test limit is loosened or removed.

6. gaps: four small items to fix before launch:
   - **Part B missing caller (`pictureReport`)**: [overlay.ts] calls `this.drawMain(cam, ...)` outside `drawFrame`. Pass `this.lastDrawnTime ?? clock.now()` so feedback reports don't advance `TrainGuard` or draw a different time.
   - **Part B audit (readers & `document.timeline.currentTime`)**: All map-side train readers were checked (`Overlay.drawMain`/`drawSnapshot` [overlay.ts], `followTrain` [main.ts], `pick` [pick.ts], `trainTip` [networkTips.ts], `cameraFollow` [cameraFollow.ts], `TrainGuard` [trainGuard.ts], `updateTrainSounds` [trainSound.ts]); none will disagree on train position. (`TrainInspector.tsx:37`, `Speedometer.tsx:60`, `TrainStops.tsx:53`, and station queue counts `networkTips.ts:138` stay on live time and don't place map objects.) `document.timeline.currentTime` edge cases are safe with the plan's fallback + clamp: `null`/missing on first frame or tests falls back to `performance.now()`; after hidden tab (`setHidden(false)` [clock.ts]) or loading hold (`setHeld(false)` [clock.ts]), `reanchor()` sets `anchorWall = performance.now()`, so the next rAF advances normally and any earlier stale `currentTime < anchorWall` clamps to `0` elapsed without moving backwards; after a long freeze before rAF, `currentTime` refreshes at the rAF turn; snapshot + main sharing the same `t` gives `dt = 0` in [trainGuard.ts], preserving lag without double-advancing.
   - **Part C `cellIndex.test.ts:158` & `busLayer.ts`**: keep `CellLevels.for(reach)` returning `Grid | null` (use a separate `supports(reach)` check for pending vs unsupported) so [cellIndex.test.ts] doesn't break; using `hoverOnly` also fixes the omitted [busLayer.ts] callers.
   - **Docs headings & worker script**: new unit tests outside track (Parts A and B) don't name the `docs/` heading their comments will cite. Also clarify that the worker runs its one focused game check via `play.mjs` or a script in its own scratch folder against its Vite (per [worker_allowlist.py] and the App logic budget in [CLAUDE.md]), not by executing `artifacts/trainworld/scratch/t8267/run.mjs` directly (which serves a static dist outside the worker's scratch folder).

## Goals

- No goal id in `T-8310`'s head tag ([TASKS.md]).
- goals: none further away (checked all goals in [GOALS.md]).

CHECK: PASS WITH FIXES
