VERDICT: simplest
Deleting `viaCache` / `cacheNet` / `cacheReadyAt` / `expectCache` / `CACHE_SHOW_MS` removes the whole optimistic cache-bar branch and its miss-rollback state instead of trying to repair or delay it, and one pure helper (`solveGuess`) in [loadBarCore.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loadBarCore.ts) unifies the unbounded-units floor across all three readers ([demandProgress.ts:116](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L116), [demandProgress.ts:382-389](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L382-L389), [StatusTag.tsx:100-103](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StatusTag.tsx#L100-L103)).

2. edit time ok
`jobProgress` and `zoneProgress` ([demandProgress.ts:78-87](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L78-L87)) are throttled to 100 ms (`PROGRESS_GAP_MS`) and `leftNow` ([StatusTag.tsx:97-111](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StatusTag.tsx#L97-L111)) runs on UI render; `solveGuess` adds only O(1) `Math.max`/`Math.min` comparisons, with no scans, no skipped caches, and no work on edits or previews.

3. derived state: none
It removes three derived fields (`viaCache`, `cacheNet`, `cacheReadyAt`) from `LoadJob` ([demandProgress.ts:43-45](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L43-L45)) that previously had to be set, cleared on miss/`dropEarly` ([demandClientCache.ts:141-150](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L141-L150)), and carried across `submitNetwork` ([demandClient.ts:657](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L657)).

4. visible: as asked
No new strings or controls; on a cold load or cache miss the card and hover no longer dip to "A few seconds left" and grow, and on a cache hit showing the full-load estimate for a few seconds before `endCardFull` ([demandClient.ts:487](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L487)) is settled yes by Anita's 12-11 note.

4b. limits: ok
No fixed speed or memory stop rules; removing `CACHE_SHOW_MS` ([loadBarCore.ts:20](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loadBarCore.ts#L20)) and the T-2574 cache-hit bar model ([ui-panels.md:1861-1866](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L1861-L1866)) explicitly names what it held up (the running-to-full bar on a cache hit, while keeping `endCardFull`'s 0.4 s end beat) and updates `ui-panels.md` and `DECISIONS.md`.

5. gaps: none
Independent `git grep` confirms every code reader of `viaCache` / `cacheNet` / `cacheReadyAt`, `expectCache`, `CACHE_SHOW_MS`, `unitsBound`, and `solveLeft` matches the plan's Readers table (`checks/t3599-replay.mjs:11` also imports `nextLeft` from `loadBarCore.ts`, unaffected). No check in `trainworld/checks/` asserts the deleted T-2574 cache-bar path; `window.twDemand.client.bars.barParts` ([demandClient.ts:751](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L751), [demandProgress.ts:211](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L211)), the real NYC fixture, the unit check ([load-bar-model.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/load-bar-model.mjs)), typecheck, and `gates.mjs --change fix` are all valid; no edit pricing/charging paths are touched.

CHECK: PASS
