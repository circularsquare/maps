VERDICT: simplest

1. Each landing uses the smallest existing mechanism rather than adding a new layer: L1 slices the 4 remaining synchronous whole-set jobs in [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L471-L648) using the existing 8 ms `workLod`/`workBand` pattern; L2 turns `unpackDays` ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L889-L936)) into a generator yielded per day in `daysOf` ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L182-L226)); L3 traces first and only splits signals if a whole-save subscriber is waking on ticks; L4 queues all 4 `CELL_SIDES` levels in [cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L289-L314); L5 is conditional and reuses [demandSums.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.worker.ts#L11-L32).

2. edit time ok
- L1 leaves `carryLod` ([rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L703-L758)) and `keptBoxes` ([rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L678-L684), which already handles `boxes: null`) intact; L4 leaves `CellLevels.carried` ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L91)) unchanged; L2/L3/L5 only split post-solve publish or timer work.

3. derived state: L1 slice state on `StrokeLodState`/`StrokeBand` ([rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L190-L200), [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L473-L494)), invalidated by `lodOf` identity and `StrokeGather.covers` reference checks ([strokeGather.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L115-L120)); L3 split slow/bar signals for `loadProgress` and `zoneLoads` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L67-L90)), which must be cleared/written together across all reset sites.

4. visible: as asked
- No new UI, controls, or text; panning and zooming hitch less on large saves and figures apply a few milliseconds later.

4b. limits: ok
- The stop rule ([T-6946-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6946-plan2.md#L128-L131)) compares tree vs master (and Asia vs Leeds) in the same `bench_hold.ps1` run; 50 ms is Chrome's LoAF long-frame definition ([T-6976-bench.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6976-bench.md#L5)) paired with master showing it. No penalty, rule, or test limit is removed; 0 track rule rows added or rewritten.

5. gaps: five small items to fix before/during execution:
- **L3 missed readers of `loadProgress` / `zoneLoads`**: the plan's readers table omits [loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L87) (`loadProgress.subscribe` for `lastCardLoad`), [LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L182) (`loadProgress.peek()`), [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L502) (`endCardFull(loadProgress.peek())`), [demandProgress.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L88) (`loadProgress.peek()`), and [demandTrace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandTrace.ts#L44-L56) (`loadProgress.peek()`, `zoneLoads.peek()`). All must be updated if the signals split.
- **L1 `trackFull` on bands**: `pickStrokes` calls `trackFull(b)` on `used?.strokes ?? src` ([rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L514)). `workBand` (:602, :609) and `carryLod` (:722, :731) already compute `full` for `!lines` but store `fu: lines ? full : null`; keeping `fu: full` avoids recomputing `trackFull(used.strokes)` on first gather.
- **L1 `perSegV` mid-refresh race**: a sliced band refresh must check whether `rnd.perSegV` bumped again while it was running so `band.v` is not stamped current over stale `wm`/`fu`.
- **L4 eager memory on Asia**: `CellIndex.build` ([cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L58)) sizes each level's hash table to power-of-2 `>= entries * 1.5`, so queueing all 4 levels for both `track` and `lines` in `CellLevels.after` builds 8 grids up front even for unvisited zooms; check memory in the bench (including Auto cores).
- **L5 `demandAside.ts` missing from Files**: `addParts` reader [demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L896) is in Readers but not in L5's Files list; state whether focus-pool `addParts` stays synchronous or moves with `demandClientSolve.ts`.
- Done command, tests, fixtures: ok (no new off-by-default mode/setting; no edit-pricing path touched).

6. goal P1 still untrue: whole-save stalls remain outside these owners (Rebuild quote, Seoul stop clicks, build-tool marks, untimed T-6963, and unattributed clock-worker `arrive` frames); held by T-6959, T-6972, T-6938, T-6963 (clock-worker `arrive` held by nobody until traced).
goals: none further away

CHECK: PASS WITH FIXES
