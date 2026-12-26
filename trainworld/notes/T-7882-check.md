VERDICT: simplest

1. Single-source tables replace all four duplicated lists with no old path kept beside them: `TRACK_TYPES` ([trackKinds.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackKinds.ts#L21-L26)) feeds `trackTypeIcons` ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L476-L481)) and `trackTypeShown` ([modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L108-L111)); `STATION_KINDS` in [modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L105-L125) replaces `STATION_KIND_MODE`, `allStationKinds`, `KIND_ICON`, and both `KIND_COLOUR` maps ([ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L276-L278), [toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L383-L384)); `typeOfLines` moves once to [placeLineOrder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/placeLineOrder.ts#L15-L17) replacing both copies ([LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L337-L341), [stationLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/stationLines.ts#L59-L63)); `lineMode` in [transitModes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/transitModes.ts#L42-L51) delegates to `modeOf` ([vehicle.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/vehicle.ts#L21)) and `noShares()` replaces the four `[0, 0, 0, 0, 0]` literals ([transitModes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/transitModes.ts#L69), [L110](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/transitModes.ts#L110), [L121](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/transitModes.ts#L121), [L123](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/transitModes.ts#L123)).
   rule: every track type, station kind and line mode is defined once in the app's tables, so the bars, placing tag and Lines tab show the same kinds with no change a player can see; exceptions: none

2. edit time ok
   None of the touched code runs in a track/sim edit path or adds a scan. `lineMode` keeps the same O(1) `world.value?.lineStats[id]` lookup, and `noShares()` / `typeOfLines` allocate the same 5-element array as before.

3. derived state: none
   `TRACK_TYPES` and `STATION_KINDS` are static tables; `trackTypeIcons()`, `noShares()`, and `typeOfLines()` are computed on call with no cached state to refresh after edits.

4. visible: as asked
   No visible change, no new or edited strings, no changelog item, and `SHOW_MODES_GEAR` ([modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L90)) stays `false`.

5. limits: ok
   No speed/memory thresholds, no removed penalties/limits, and no track rule rows touched.

6. gaps: one minor check-wording fix and one small coverage note in [T-7882-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7882-plan.md#L95-L98):
   - **8800 reference in Checks**: [T-7882-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7882-plan.md#L95-L96) says "They match 8800." Workers are refused any command mentioning `8800` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L123)); reword so the worker verifies on its own Vite only (leaving any 8800 comparison to the orchestrator).
   - **Placing tag shot**: `Done when` ([T-7882-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7882-plan.md#L98)) checks the placing tag ([toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L410-L426)), so have the station-bar screenshot hover over a valid spot to show the placing tag too.
   - All readers and master claims check out: `TRACK_TYPE_MODE`, `STATION_KIND_MODE`, `allStationKinds`, `KIND_ICON`, and both `KIND_COLOUR` maps have no external callers; `trackTypeIcons` callers ([ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L203), [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L268-L276)) keep the same object shape; workers import [trackKinds.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackKinds.ts) ([clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L3), [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L4)), confirming the need for type-only icon/colour imports; [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L129) indeed counts five non-mode accumulators; [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L303-L304) has the exact `TRACK_TYPES` sentence cited. Budget fits the `UI, text, CSS` / `App logic` row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L117-L118)).

## Goals

No goals tagged on T-7882.
goals: none further away

CHECK: PASS WITH FIXES
