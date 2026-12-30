VERDICT: simplest

1. Pure cleanup deleting dead code (`lined`/flag 4, `onMovingFrame`/`lastMapFrame`), collapsing three identical draw blocks and three wedge-visibility loops, reusing `uploadRawStations`, and naming shared station flags; dropping the `stationsPass` helper split from [code-health-2026-12-29-drawing.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-29-drawing.md#L41) is the simplest choice.
   rule: none (internal rendering cleanup; a player notices nothing); exceptions: none

2. edit time ok
   Deletes `lined` / `linedNew` patching on every edit ([networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L308-L329), [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L413)) and removes a `performance.now()` read per map frame ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L146-L148)); adds no work.

3. derived state: none
   Removes derived cache `cache.lined` ([network.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/network.ts#L118), [network.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/network.ts#L268)) and adds no new cache or table.

4. visible: as asked
   No player-visible, string, or behaviour change.

5. limits: ok
   No fixed speed/memory stop rule and no track rule or refusal loosened. Only removes the two self-test faults (`lined`, `st-lined`) in [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L62) ([t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L636-L644), [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L689)) that tested the deleted `lined` pass.

6. gaps: missed station-flag writers/copies, unused import, missing master result for `t4153-net.mjs`, and missing 2-run stop instruction for the screenshot run
   - **Deleted-code readers & behaviour check (clean):** No reader of `lined` or station flag bit `4` exists in TS or GLSL (`oneStation` in [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L427-L520) does not rely on `linedNew` for any other output); no reader of `onMovingFrame` or `lastMapFrame` exists ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L102-L103), [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L146-L148)); `uploadRawStations` matches `planVao` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L889-L904) vs [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1353-L1368), keeping `this.planCount = ps.count`); the three raw-station draw blocks and three wedge-visibility loops in [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L759-L793) and [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L822-L844), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L926-L931) are identical.
   - **Missed flag writers and local copies (fix):** [lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L311) still writes bare `2` and dead flag `4`; [pieceAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pieceAhead.ts#L23) and [pieceAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pieceAhead.ts#L37) keep duplicate local `ST_BLUEPRINT = 2` and `ST_OFF = 8`; also use the named constants in [stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L779) (`DOT_GLSL` `& 1`), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L1374) (`& 2`), and [logoNetwork.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/logoNetwork.ts#L308) (`| 1`). Add `lineAhead.ts`, `pieceAhead.ts`, and `logoNetwork.ts` to Step 3 and Production files.
   - **Unused import (fix):** Removing `fault !== "lined"` / `fault !== "st-lined"` leaves `import { fault } from "./selfTest"` unused in [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L24). (Also note: after T-8356 lands, the stroke flags cited at [T-8357-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8357-plan.md#L27) will be in `strokeShaders.ts`.)
   - **Master result for `t4153-net.mjs` (fix):** [T-8357-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8357-plan.md#L39) asks the worker to run `node trainworld/checks/t4153-net.mjs 2 12 nyc` without giving its result on master ([T-8357-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8357-plan.md#L3) says nothing was run).
   - **Game-run fixture / stop rule (fix):** [T-8357-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8357-plan.md#L42) asks for screenshots of a planned station move and a wedge (neither is in [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md)) without the instruction "if it doesn't reproduce in 2 runs, stop and report the shape you need".
   - **Allowlist (clean):** All commands in [T-8357-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8357-plan.md#L38-L40) are permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L479-L506) (note: checked statically because python is disallowed in this review shell).

## Goals

T-8357 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L481-L483).
goals: none further away

CHECK: PASS WITH FIXES
