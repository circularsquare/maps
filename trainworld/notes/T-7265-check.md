VERDICT: simplest
Storing `copy` (whole copy bytes, held + working) once on `UnitMeasure` alongside `held` removes `UnitMeasure.work` and the `noteMeasured` back-out (`cur.work ??= Math.max(0, (cur.mem ?? data.mem) - data.mem)` in [demandPlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPlan.ts#L66-L69)) instead of repairing a seeded whole after packs open.

2. edit time ok
`Holding` plans only at load ([demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L273)), pool resize (`redealPlan`), and between solves ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L473)); no edit path or new scan is touched.

3. derived state: none
`UnitMeasure.copy` is a stored measurement (from `seed` or `noteWork`), replacing the derived `work` back-out in [demandPlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPlan.ts#L68).

4. visible: as asked
On Auto, 0.5 saves with saved `demandCosts` share their dominant zone on the first load; 0.4 saves and new games keep option (b) (`a-2026-12-06-10`, [asks-log.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/asks-log.jsonl#L647-L649)), picked Cores counts are unchanged, and no UI or player strings change.

4b. limits: ok
The stop rule compares head against master in the same interleaved `compare` run using run spread (no fixed speed or memory numbers), removes no penalty/rule/test limit, and touches 0 track rule rows.

5. gaps: two fixes needed before launch
- **`perf_bench.mjs` `--workers auto` will silently defeat Auto if it omits `demandWorkers` (plan lines 16, 52):** [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L480) launches Chrome via `launchChrome` ([lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L106)) with `TW_CORES` set ([perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L732), [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L809)), which installs `workersInit(plan.workers)` ([cores.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/cores.mjs#L200)). Whenever `demandWorkers=` is absent from the URL, `workersInit` injects `?demandWorkers=3` (for 4 cores) via `history.replaceState`, turning `shareCapped` off. Fix: pass `demandWorkers=auto` in [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L497) (as [memory-breakdown.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/memory-breakdown.mjs#L136) does) — that suppresses `workersInit` while `workersAsked()` ([demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L113-L116)) returns `null` (Auto).
- **Zero `copy` guard in `noteWork` / `copyBytes` (plan lines 34-35):** If a solved unit has `held === undefined` (e.g. `deltaMem === 0` at [demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L477)), no `memEst`, and `most === 0` (not the costliest pass on its worker), `noteWork` would write `copy = 0`, making `unsized` (`m?.copy === undefined`) treat it as sized at 0 bytes and `copyBytes` (`m?.copy ?? ...`) return `0` instead of falling back to `fallback` (or keeping a seeded `copy`). Fix: only set `copy` in `noteWork` when `bytes > 0` (or check `!(m?.copy > 0)` in `unsized` and `m?.copy || ...` in `copyBytes`).
- **Readers & tests:** All readers of `seed`, `noteMeasured`, `noteWork`, `savedCosts`, `capped`, `UnitMeasure`, `unsized`, `copyBytes`, and `WORKERS` match the repo search. [t3373-plan.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3373-plan.mjs#L140-L142) and [t5453-split-balance.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5453-split-balance.mjs#L125-L127) (`memEst` already set by `planAll`) stay compatible. No off-by-default mode or edit pricing path is added.

6. goal P2 still untrue: this closes only the 0.5-save Auto first-load copy gap (0.4 saves on Auto stay uncopied per `a-2026-12-06-10` (b), and bad saved costs / outlines / edit-time gaps remain); held by T-7252, T-7259, and other P2 loading/editing tasks.
goals: none further away

CHECK: PASS WITH FIXES
