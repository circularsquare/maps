# T-6595 plan: workers stay at full count after a big load

**Call made mid-build, 12-16 19:01 (orchestrator, to t6595):** Orchestrator: review findings in artifacts/trainworld/review/T-6595-code-review.md; fix both, they share one cause: solvedHeld() can see the previous game after an in-tab load (import, new, slot open). (1) During stationsAhead of a second load, use the packs' own in-load test (packs.inGameLoad(), which already covers ahead-not-arrived) so capPool still runs while the new game loads. (2) Scope the 'solved' check to a solve of the current game (after the last gameLoad), not demandView's final flag from the previous game. One test or game check that loads a second save in the same tab and shows capPool runs during its load. Then typecheck, gates, and report. The NYC perf_bench is still mine.

Written 12-16 against master 63b2ceb0a. Paths are under `trainworld/app/src/workers/` unless they say otherwise. Nothing
was run. Source: notes/city-load-scale-2026-12-14.md (her North America save on Auto: 3 solving workers through the
load, cut to 1 at 288 s, 1.5 s after the load's final; 208 packs opened again and the whole network solved again, 131 s).

## Simplest model and invariant
- **Invariant: once the workers hold a solved game's figures, Auto's memory rule never cuts the pool. The
  pool is sized while a game loads (`capAhead` on estimates, `capPool` as packs open and before the load's solve);
  after that only a real out of memory cuts it (`memoryShort`, `restartForSave`).**
- Why the cut happens. Before a solve, `needOf` has no solve peak (`solvePeak` 0), so neither `capAhead`'s estimate
  nor `capPool` during the load can see a solve's working memory (the market's, 176 s of work on this save). The first
  `capPool` after the final sees it and cuts. Any call can make that cut: `dispatch` (demandClientSolve.ts:235),
  `opened` while no solve runs (:513), or `memCheck` 20 s after the final (demandClientMemory.ts:486-495). In her run
  the cut came 1.5 s after the final, so it was one of the first two, not `memCheck`.
- Why the cut buys almost nothing. Under the split pool (on by default, exactSum.ts:13-21), each zone and the market
  have their own holder. `capPool`'s share test is `sum + n x 0.15 GB > 25% of the budget` (:614-615). `sum` is the
  data held, which a cut moves to the workers left and does not free. So once the data passes the share, the loop
  cuts all the way to 1 and saves only each stopped worker's JS heap and WASM floor (`SPLIT_EXTRA`, 0.2 GB). Copies
  over the room are already trimmed after each final by `maybeRedeal` (demandClientPublish.ts:458-466), against the
  same share (`planRoom`).
- Why nothing simpler works.
  - A better estimate is T-4263's fix: it counted the aux worker. The fault came back because no estimate made before
    a solve can see that solve's working memory. Any miss means a whole recalculation.
  - Deleting `capPool` outright changes how big saves are sized at load. That is her memory-over-speed policy
    (11-16, 11-21), so it goes under "Not asked for".
- **One owner.** `DemandClientMemory` already owns the pool's size: `computeN` changes only in `shrink`, `grow` and
  `memoryShort`. "The workers hold a solved game" is already written once, inline in `shrink` (:735, T-3868: "only a
  game already solved is solved again"). It becomes a named method that both `shrink` and `capPool` read.

## Changes (demandClientMemory.ts only, plus docs)
1. **New `solvedHeld()`**, made from `shrink`'s inline test at :735: no game-load hold, no load armed, no cached
   result shown, and a final on screen. `shrink` reads it for `memoryResolve`, with no change in behaviour.
2. **`capPool`**: return at once when `solvedHeld()`. It is one guard on the function that every after-load caller goes
   through, so `dispatch`, `opened` and any future caller are covered. No new branch in the callers.
3. **`memCheck`**: delete the T-3757 block (:486-495). It runs only after a final (`quietIn` waits for one), where
   `capPool` would now return anyway. Growth and the T-4204 restarts below it stay as they are.
4. **Comments**: in `capAhead` (:620-624), drop "a pool it would cut after the load's first final is solved again
   whole" and keep its sizing reason. In `growTo` (:547-550), drop "a step away from being cut again" and say a grown
   pool is cut only by a real out of memory. Keep T-3757's 7,000-station reason where it sizes the load.
5. **docs/architecture.md** pool paragraph (:698-720): replace "and once the pool is quiet after a final (T-3757)"
   and "A pool cut after a solve holds periods it never solved ... (4-6 minutes ...)" with the invariant above. Fix the
   stale share figure at the same time: the split pool uses 25% (`SPLIT_SHARE`, 2 GB on a reported 8), not 17.5%.
6. **DECISIONS.md**: rewrite the T-4263 line's lie, "an estimate miss still costs one whole re-solve", which is no
   longer true. Add a T-6595 line: Lie: a game whose workers need more than the load estimated keeps them after its
   final. On the split pool a cut would free about 0.2 GB a worker and cost a whole recalculation. A real out of memory
   still halves the pool (T-2867), and a tab that crashes reopens with fewer (T-3933).

## Readers, from a search
- `capPool`: demandClientSolve.ts:235 (`dispatch`), :513 (`opened`), demandClientMemory.ts:493 (`memCheck`, deleted).
  Comments that name it: demandClientCores.ts:91, :403; game/memoryEstimate.ts:22 (load-time, still true);
  demandClientMemory.ts:550, :621-622; docs/architecture.md:706-711.
- `shrink`'s test (the new `solvedHeld`): demandClientMemory.ts:735 only. `memoryResolve` is set at
  demandClientMemory.ts:203, :391, :735 and cleared at demandClientSolve.ts:680, demandClient.ts:617 and
  game/loading.ts:469. It is read at ui/StatusTag.tsx:200 ("freed memory"). Restarts and out-of-memory cuts still set
  it, so the string stays.
- `capAhead`: demandClientPacks.ts:257 only. It is unchanged and not guarded, since it is the load's own sizing.
- A picked Cores count: `capPool`, `capAhead` and `growTo` already return for a pick (`shareCapped`, :603, :626, :553).
  This change cannot reach a picked pool.
- Checks: none read the after-final cut. t1205-memory.mjs:44 only logs "solving workers to".

## Deletes
- demandClientMemory.ts `memCheck`: the T-3757 cut block and its comment (:486-495).
- demandClientMemory.ts `shrink`: the inline T-3868 condition, now `solvedHeld()`.
- docs/architecture.md: the "once the pool is quiet after a final (T-3757)" clause, the "A pool cut after a solve ...
  4-6 minutes" sentence, and the 17.5% / 1.4 GB figures for the default pool.
- DECISIONS.md: the T-4263 line's "Lie: an estimate miss still costs one whole re-solve."

## What the player will see
On a big save with Cores on Auto, the game keeps its calculating workers once the trips are calculated after loading.
The second round of "calculating trips after freeing memory" is gone: on her North America save, 131 s of recalculating
everything on one worker. Edits and refreshes after the load also run on 3 workers instead of 1. Memory stays a little
higher than after a cut, about 0.2 GB for each worker kept (an estimate; the run reports the real figure). A picked
Cores count already never cut, so nothing changes there. No new player text. One changelog item, area loading, `--fix`:
"Big saves no longer calculate all their trips again on fewer workers right after loading."

## Not asked for
- On Auto, a big save still starts its load on fewer workers when its zones' data passes a quarter of the memory budget
  (`capAhead`, and `capPool` as packs open). Under the split pool each extra worker costs only about 0.2 GB, not a
  whole copy. Should Auto stop cutting for that at load too? Her North America save's first calculation would then run
  on 3 workers from the start (it did here), for about 0.4 GB more. This would delete `capPool`'s share test. It is not
  in this build.

## Edit time
No whole-world scan, no skipped cache, no per-edit work. The guard is a few field reads. The change removes a whole
recalculation after big loads, and the cut it could have made at an edit's `dispatch`.

## Derived state
None new. `solvedHeld()` reads existing state (`hold`, `gameLoadArmed`, `cacheShown`, `demandView`) at the moment it
is asked. Nothing is stored.

## Production files
- `trainworld/app/src/workers/demandClientMemory.ts#solvedHeld#capPool#memCheck#shrink#capAhead#growTo`
  (capAhead and growTo: doc comments only)
- `trainworld/docs/architecture.md` (pool paragraph), `trainworld/DECISIONS.md` (two lines)
- `trainworld/docs/test-scenes.md` (North America fixture under Her saves)

Test files: none. The fault happened twice, and the fix removes the path: one guard on the one function every
after-load cut goes through. A standing check would need a 5-minute big-save load, and that cost is not worth it.

## Done command, test, budget, fixture
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **One game run, on Auto** (claim 4 cores with `python cores.py claim 4 t6595 --pid <pid>`; release when done).
  - Fixture: her save `artifacts/trainworld/scratch/cityload/na640.save`. List it under "Her saves" in
    docs/test-scenes.md.
  - Driver: copy `artifacts/trainworld/scratch/cityload/driver.mjs` into the worker's scratch folder and point it at
    its own Vite instead of the 0.5.0.2 dist. Keep `TW_NOPIN=1`: no `?demandWorkers`, which turns `capPool` off
    (notes/T-4263.md). No Cores pick. Open the file over `?new=1&debug=1`.
  - At the load's final, record `twDemand.client.running()`. Wait 40 s, which is past `MEM_QUIET_MS` (20 s). Pan to
    Philadelphia so a zone opens or refines (the `opened` path), then wait for its refine.
  - **Stop rule:** pass when no "solving workers to" console line comes after the final, and `running()` at the end
    equals its value at the final. Master's figure, from the same save and driver (notes/city-load-scale-2026-12-14.md):
    3 workers cut to 1 at 288 s. If `running()` is already 1 at the final, the run shows nothing. Report the
    `capAhead` console line and stop.
  - Report `twDemand.client.memory()` at the end against the 8 GB budget. This is not a gate.
- **Budget row: "Loading, memory"**: the above, plus 1 `perf_bench` NYC run. That run is the orchestrator's, through a
  builder. Judge it on memory first: if NYC was being cut after its load, memory rises and the wait drops.
- A picked-count run is not owed, because the change cannot reach a picked pool (see Readers). Say so in the report.

## Estimate and builder
About 40 min. The code is about 15 lines changed and 12 deleted, plus two doc edits. The game run is about 10 min of
wall time (the load's final came at 287 s on 4 cores). Comparable: T-4263, 44 min (Opus, same file, with a big-save
run); T-6603 and T-6722, 21-29 min (Astra, "Loading, memory"). Median for "Loading, memory": 21 min. **Builder:
Astra** (app).

## Questions on the old code (for the report)
- T-3757's comment in `memCheck` ("so a big save opened on a picked count does not hold every worker") is out of date.
  T-3932 exempted picked counts from `capPool`, so that cut has only ever run on Auto since then.
- `capPool`'s share test counts, under the split pool, data that a cut cannot free (covered above).

VERDICT: simplest
