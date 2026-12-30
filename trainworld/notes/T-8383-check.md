1.
VERDICT: simplest
Reusing `layout(tk, w).byNode` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L1012-L1057)) with `edgeOf(w, id)` ([worldDiff.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/worldDiff.ts#L148)) avoids adding a second cache or O(E) pass (unlike `edgesAt` in [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L499-L511), which only the track tool builds) and keeps the change in one production file.
rule: The station tool's ghost and platform-side lookup behave identically to master, reading incident pieces from the tool's existing node index instead of scanning all track pieces; exceptions: none.

2. edit time ok
Removes `w.edges.filter` in `boxParts` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L736)) and `w.edges.filter` / `w.edges.find` in `outsideSide` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L790-L794), called up to 64 steps / 3 km by `stationOutside` in [stationSide.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationSide.ts#L5-L49)). Reuses `layout(tk, w)` already built on the first move in `ghostReads` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L884)) and `danglingEndSnap` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L316)).

3. derived state: none
Adds no new cache or table; reads existing `tk.lay` (keyed on `w.version` at [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L1012-L1013), bumped on pending edits at [clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L71)) and `edgeOf`. Platform side is still decided by `stationOutside` ([stationSide.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationSide.ts#L18)).

4. visible: as asked
Pure internal lookup change; no visible difference to the player.

5. limits: ok
Done rule counts passes over `w.edges` (0 after the first call), with no fixed speed/memory threshold, no removed or loosened refusal/limit, and no track rule row edits.

6. gaps: none
- Callers/readers: `boxParts` is internal to [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L430) and [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L707) (note: it is not exported on master, so `stationNear.test.ts` will export it or test through it); `outsideSide` is only called at [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L761).
- Master claims verified: `toolMarks.ts:331` calls `stationGhost` ([toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L331)); `nodes &&= !station` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L64)) and `danglingEndSnap` single-edge filter ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L314-L318)) confirm the `n.lines` scan at [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L737-L746) only runs in `placedBox`; `edgesByNode` pushes self-loops twice ([stationSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationSnap.ts#L10-L14)); `plannedMap` preserves topology ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L134-L147)).
- Commands and budget: `npm run test:ts --prefix trainworld/app src/map/stationNear.test.ts` and `npm run check --prefix trainworld/app` match the allowlist in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L210) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L495-L498) (verified by reading the file; unable to execute python in read-only mode), and match the `App logic` budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119).
- Test doc citation: `docs/ui-map.md` `## Stations` / `- **One-platform stations**` ([ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L566) and [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L632-L648)).

## Goals

No goal id in the task's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L492)).
goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

CHECK: PASS
