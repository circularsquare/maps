VERDICT: simplest
Replaces `distinctTracksClear` + the length-based `platsFit` formula + the along-platform fallback branch with one zoom gate (`PLAT_BUTTON_ZOOM = 14.5`) and one per-track layout reusing `spreadApart` ([stopCircleLayout.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopCircleLayout.ts#L51-L191), [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L757-L767)). Extracting `spreadApart` to a small zero-dependency `map/trackButtonRow.ts` keeps `trackSnap.ts` and `stopCircleLayout.ts` decoupled while sharing one placement helper.

2. edit time ok
`platsFit` drops its per-station `distinctTracksClear` sort for a constant zoom check, `platAnchors` moves behind the gate ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L765-L766)), and `spreadApart` is linear in a station's tracks. No edit-path, preview, or whole-world work is added; `resolveOverlaps` only sees the additional visible buttons of 3+ track stations on screen from z14.5.

3. derived state: none
All circle positions remain computed per camera frame in `StopMarkers.place` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L721-L784)) and read back directly by `hit` (`platMarks`) and `hasPlats` (`platStations`).

4. visible: as asked
All multi-track stations show platform buttons at z14.5 spread across the bundle; the 2-track station change (2x2 square in exact mode, side-by-side across in Pick platforms) is explicitly listed in "Not asked for" and being put to Anita, and the length-independent threshold is a direct consequence of her ask for one fixed zoom.

4b. limits: ok
The stop rule checks rendered `.plat-btn` counts and non-overlap in the Niigata z14.5 screenshot (no fixed speed or memory numbers). No penalty, rule, or test limit is removed.

5. gaps: none
- Readers match `git grep`: `platsFit` ([stopCircleLayout.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopCircleLayout.ts#L79), [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L47), `:766`), `distinctTracksClear` ([stopCircleLayout.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopCircleLayout.ts#L51), `:97`, `:157`), `stationCircles` ([stopCircleLayout.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopCircleLayout.ts#L105), [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L47), `:770`), `spreadApart` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L657), `:720`, `:726`, `:757`), `hasPlats` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L972), [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L105)), and [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1251-L1254), [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1323-L1325).
- Done command (`npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`, 1 screenshot) matches the UI budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L168); fixture `artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save` exists; no unit tests or standing checks in `trainworld/checks/` break; no pricing/edit-charge paths are touched. (Minor note: `docs/code-map.md:353` can mention `trackButtonRow.ts` alongside `stopCircleLayout.ts` if desired.)

CHECK: PASS
