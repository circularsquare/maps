VERDICT: simplest

1. rule: placing or editing track does not stall the map while the network updates; exceptions: none.
   - Caching `LineBlocks` by `samples` identity (checking `lineTable`, `sampleBend`, `bends`) reuses `SAME_FIELDS` ([clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L149)) and `mergeNet` ([networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L84)) with ~10 lines in [trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L22-L29).
   - Exporting `edgeGridOf` ([snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L273)) removes the dummy `edgesNear(..., 0, 0, 1)` calls in [clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L124) and [clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L174).
   - Reusing `CellLevels`'s existing 4 ms sliced builder and neighbor fallback ([cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L291-L375)) for `now = true` avoids any new scheduler or second model.

2. edit time ok
   - All four changes remove synchronous main-thread work on edits (`buildBlocks` when lines did not move, and `CellIndex.whole` on `clickMap` priming and first queries of unbuilt cell sizes when a neighbor level can answer). No whole-world scan is added and no decision is deferred to a post-build timing check.

3. derived state: `LineBlocks` in [trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L22-L29) (`WeakMap` keyed by `samples`, checked against `lineTable`, `sampleBend`, `bends`); no manual refresh needed.
   - `buildBlocks` reads only those four arrays ([trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L31-L68)), `mergeNet` replaces any changed array's object reference ([networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L84)), no page code mutates them, and `pick.ts` overwrites and consumes `lb.mark` synchronously in one call ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L295-L319)).

4. visible: as asked
   - Purely internal performance work; no UI, text, or player-visible behavior changes.

5. limits: ok
   - Done criteria count `buildBlocks` and `CellIndex.whole` (> 4,096 records) calls via `timed`/`twSteps()` ([stepTimes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stepTimes.ts#L8-L34)) against master in the same run ([T-8312-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8312-plan.md#L55-L59)); no fixed speed/memory numbers, no penalties/refusals/test limits removed, no track rule rows changed.

6. gaps: three small fixes before launch:
   - **`checkNodeGrid` also needs `exact = true`:** [T-8312-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8312-plan.md#L35) mentions `exact` on `edgesNear` and `?patch=check`, but `nodeLayer` also creates `new CellLevels(box, nodes.length, true)` ([snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L64)) and `?patch=check` runs `checkNodeGrid` (`nodesIn`, [snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L157)) as well as `checkEdgeGrid` (`edgesIn`, [snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L355)). Thread `exact = false` through `near`, `nodesIn`, and `edgesIn` so both checks pass `exact = true`.
   - **Avoid duplicate queued builds in `CellLevels.for`:** only call `this.queue(L)` when a neighbor level answers (not before the `this.now` synchronous `CellIndex.whole` fallback), and have `CellLevels.slice` ([cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L291-L304)) drop a job if `job.owner.levels[job.level] !== "asked"` (when an `exact = true` call built it synchronously).
   - **Test command path & game-run save:** [T-8312-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8312-plan.md#L52) writes `<tree>/trainworld/app/src/map/...` for [ts-test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/ts-test.mjs) (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295-L305), [:684-L698](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L684-L698)), but the worker runs from its tree root so the args must be relative (`trainworld/app/src/map/trainCull.test.ts trainworld/app/src/map/cellIndex.test.ts`). Also name the save for the `?patch=check` game run (one with > 4,096 edge segments so the `CellIndex.whole` count is exercised, e.g. `player-typical.save` or `player-big.save` from [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L1-L14)).
   - All other claims verified: `lineBlocks` readers ([trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L123), [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L296)), `edgesNear` callers (including the four `?? []` callers at [rendererHidden.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererHidden.ts#L129), [trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L516), [trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L536), [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L581)), existing [cellIndex.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.test.ts#L48-L88) compatibility, and [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L96-L97) sentence under `### App, map and basemap` ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L44)).

## Goals

- No goal id is in `T-8312`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L106-L108)).
- goals: none further away.

CHECK: PASS WITH FIXES
