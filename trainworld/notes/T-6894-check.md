VERDICT: simplest
- The snapped station branch of [toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L104-L326) is where the per-frame rebuild cost lives (`stationGhost` -> `boxParts`/`outsideSide`/`pickSpans`/`mergeBoxes`/`ghostPlatforms`/`pickPreview` and `helpLines` -> `lastPlacedName`/`pickWords`/Preact `render`). Recording the key and shifting the 4 elements via `placeAt`/`shiftPlaced` in [screenPlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/screenPlace.ts#L28-L37) is ~60–80 lines across 3 files and avoids wrapping `tk.tag` (which must stay outside `tk.box` per [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L191-L192)) or threading coordinates back out of `stationTool.ts`.

2. edit time ok
- No new work per edit, trial, or preview. Per pan frame with the station tool, one key check (O(1) reads + `realStationUnder`, which already runs every frame at [toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L217)) and one `tk.screen` replace full SVG/DOM rebuilds and `lastPlacedName`'s station scan ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L336-L346)). One `WeakMap.set` in `placeAt` is negligible.

3. derived state: `tk.stationKept` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts), [toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts)) and the `WeakMap` of last placed points in [screenPlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/screenPlace.ts)
- Both are frame-level UI caches with single writers (`placeMarks` snapped branch; `placeAt`/`shiftPlaced`), invalidated on any key mismatch (`clickWorld()`, `tk.pickNet`, `tk.hover`, `tk.verdict()`, etc.) or in the station-settings effect ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L213-L217)).

4. visible: as asked
- Visually identical during flat-map drag pans (within 0.5 px, since `maxPitch: 0` at [mapView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/mapView.ts#L41) and `cam.globe === null` is in the key); zooms, bearing changes, pointer moves, and worker answers rebuild as today. No new player text or controls.

4b. limits: ok
- The stop rule compares `<b>-tree` against `<b>-master` back-to-back in one `bench_hold.ps1` hold (`drag_pan` p95 below master's); no fixed speed/memory threshold. No penalty, rule, or test limit is removed.

5. gaps: two missing key inputs and one null/hidden guard
- **`waitSpin` mutates `tk.tag` in place:** [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L864-L865) calls `waitSpin(this)` right after `placeMarks(this)`. When `clickWaiting(tk)` is true, [toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L159-L169) prepends `<i class="spin row-dot">` into `tk.tag` (or calls `showTag(tk, [spin], ...)`). If the waiting click then finishes without changing `clickWorld()` (e.g., refused click or `dropClicks`), `stationKept` would still match and leave the spinner stuck in `tk.tag` until the pointer moves. Fix: include `clickWaiting(tk)` (or `!!tk.tag.querySelector(".spin")`) in the key so ending a wait triggers a rebuild.
- **`stationStyle.trackHalfPx` and `doubleOuterPx` omitted from key:** `ghostPlatforms` reads both at [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L570-L573), and they are written separately from line 79 at [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L794-L795). Include both in the key alongside `ringPx`, `linePx`, `halfPitchPx`.
- **Null/hidden elements in `shiftPlaced`:** `tk.ghost` can be `null` before the first answer on an edge, and `tk.ring`/`tk.tag` can be hidden (`display === "none"`) with no `WeakMap` entry yet; `shiftPlaced` should no-op when no point is recorded and `shiftStationMarks` should skip null/hidden marks.
- Readers, done command, fixture (`?new=1` Berlin via `play.mjs`), and gates check out (`placeAt` has 16 `screenPlace.ts` callers in `map/`; the other hits in `game/`/`ui/` are unrelated local `placeAt` functions). No off-by-default mode or edit pricing change.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L255-L257) has no goal tag in its head line. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true; no refusal or rollback is added.

CHECK: PASS WITH FIXES
