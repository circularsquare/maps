1.
VERDICT: simplest
`DemandClientMemory` already owns pool sizing; extracting `shrink`'s existing inline check ([demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L735)) into `solvedHeld()`, guarding `capPool` ([demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L602)) once, and deleting the now-dead T-3757 block in `memCheck` ([demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L486-L495)) covers every post-final caller with one file and zero caller changes.

2. edit time ok
`solvedHeld()` reads four existing scalar/signal values (`this.h.hold`, `gameLoadArmed()`, `this.h.cache.cacheShown()`, `demandView.peek()?.final`), with no scans or skipped caches, and stops `dispatch` ([demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L235)) from cutting workers on an edit after load.

3. derived state: none
`solvedHeld()` is a read-only predicate over existing state; nothing is stored or synced after edits.

4. visible: as asked
Big saves on Auto keep their full worker count after loading instead of cutting to 1 and recalculating everything, with no new UI or player text and ~0.2 GB/worker higher memory from keeping the workers.

4b. limits: ok
The stop rule ([T-6595-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6595-plan.md#L110-L114)) checks for no `"solving workers to"` console line after the final and unchanged `running()` against master's 3→1 cut on the same save/driver (memory is reported, not gated). It removes the post-final `capPool` cut and names what that held up: T-3757's picked-count cap (already superseded by T-3932's `shareCapped` guard at [demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L603)) and unsplit-pool per-worker memory savings, whereas on the default split pool ([exactSum.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/exactSum.ts#L13-L21)) `capPool` ([demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L614-L615)) only frees ~0.2 GB/worker while `maybeRedeal` ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L458-L466)) trims excess copies and `memoryShort`/`restartForSave` remain for real OOM.

5. gaps: three minor doc/comment items (all code readers verified via `git grep`: `capPool` callers are `demandClientSolve.ts:235`, `demandClientSolve.ts:513`, and `demandClientMemory.ts:493`; `capAhead` is `demandClientPacks.ts:257`; `memoryResolve` and `t1205-memory.mjs:44` match the plan; fixture `na640.save` and `driver.mjs` exist; done command and budget row match `CLAUDE.md:182`; no new off-by-default mode or edit pricing):
- Delete the stale "A cut of the pool (above) is the budget's line and does not wait." clause at [demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L511) and "; a cut of the pool does not wait either." at [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L697) when removing `memCheck:486-495`.
- Add `trainworld/docs/test-scenes.md` to the `## Production files` list ([T-6595-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6595-plan.md#L92-L95)) since line 104 instructs editing it.
- Minor invariant wording ([T-6595-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6595-plan.md#L8)): say Auto's memory rule never *cuts* the pool after a final (rather than "never changes the pool's size"), since `growTo` ([demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L497-L522)) still grows it.

6.
goal P2 still untrue: NYC, Tokyo, and Belgrade first map, load calculation, and station removal remain >20% slower than 0.4.7; held by T-6260, T-6269, T-6596, T-6761 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L125-L144)).
goal P3 still untrue: the city in view still waits behind the whole-save solve and idle refresh on big saves; held by T-6594 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L138-L141)).
goals: none further away

CHECK: PASS WITH FIXES
