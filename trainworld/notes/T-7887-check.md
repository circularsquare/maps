1.
VERDICT: simplest
rule: no player-visible rule changes (internal refactor: one `LEVEL_M` constant and compile-time exhaustive tables for transit modes and station kinds); exceptions: none.
- Replaces two local constants ([markData.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/markData.ts#L44), [LineProfile.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineProfile.tsx#L23)) and eight bare `8`s across five files ([levelCode.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/levelCode.ts#L14-L19), [networkMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkMarks.ts#L470), [oneWayMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L123), [stationFree.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationFree.ts#L98), [trackTagRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackTagRows.ts#L326-L330)) with `LEVEL_M` in [types.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/types.ts#L22-L31). Leaving `heightOf` ([trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L532-L545)) and sim generation for landing 8 is tracked in [T-7581-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581-plan.md#L182).
- Derives `TransitMode` from `TRANSIT_MODES` ([transitModes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/transitModes.ts#L21-L23)), makes `MODE_BY_ID` the typed source table with `MODES = Object.values(MODE_BY_ID)` ([modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L40-L53)), and derives `StationKind` from `STATION_KIND_IDS` ([ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L545-L548)). No old model or fallback is kept.

2. edit time ok
- Only replaces numeric literals with a constant and tightens static module-load tables/types; no edit-time or per-frame work is added.

3. derived state: none
- All added or changed exports (`LEVEL_M`, `TRANSIT_MODES`, `MODE_BY_ID`, `MODES`, `STATION_KIND_IDS`) are static module constants, not mutable state derived from edits.

4. visible: as asked
- No UI, strings, or player-visible behaviour changes.

5. limits: ok
- No fixed speed/memory stop rule, no removed penalty/rule/test limit, no loosened refusal, and no track rule rows added or edited.

6. gaps: none
- Readers checked: `SIM_LEVEL_M` is private to [LineProfile.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineProfile.tsx#L23-L149); `markData.ts`'s `LEVEL_M` is private to [markData.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/markData.ts#L44-L107). Every reader of `TRANSIT_MODES`, `TransitMode`, `MODE_BY_ID`, `MODES`, and `StationKind` stays type-compatible and preserves `MODES` order (`train, hsr, tram, bus, ferry`) for `MODE_RANK` ([modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L52-L53)).
- Exhaustive grep of `trainworld/app/src` confirms no other level-height `8` exists outside the plan's listed files and `heightOf` ([trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L532-L545)); `StationKind` in [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L24) is distinct as noted.
- Commands match the App logic budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)) and are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L294-L306) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L496-L500) (`npm run check`, `app-tests.mjs` / `npm run test:ts`, `play.mjs` on `player-typical.save` from [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L2-L7)). No new tests, no standing game checks, and no off-by-default mode. (Minor note: `LEVEL_H` lives at [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L118).)

## Goals

goal T6 still untrue: T-7887 is an internal constant/type refactor and does not change whether player picks survive later edits ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L21), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L399-L401)); held by T-7678 (and other `{goal:T6}` tasks in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L375-L383)).
goals: none further away

CHECK: PASS
