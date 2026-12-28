1.
VERDICT: simplest
Deleting `?split=0`, `?split=all`, `?exactSum=1`, `?sumOrder=reverse`, T-1607 market sharing, and non-exact f32 sums removes the second multi-worker layout while keeping `holding: Holding | null` solely for a phone's 1-worker shared-aux pool (`n === 1 && phoneLoad()`, [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L256-L260)). Because `demandFocus.ts` already runs without `split` ([demandFocus.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandFocus.ts#L48-L82)) and phones need `auxShared` to save ~65–80 MB, moving phones onto `Holding(1)` would not remove the non-`split` worker path.
rule: Each solving worker holds and calculates every period of the cities and market the holding plan assigns to it, using exact sums so trip figures never depend on worker count or order; exceptions: a phone's single solving worker holds everything and also answers helper queries (`auxShared`) — keep (without it, phones pay ~65–80 MB for a second aux worker or extra query round-trips in [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L1349-L1354)).

2. edit time ok
Pure deletion of inactive fallback branches; players already run `SPLIT === "plan"` and `SUM_FLAGS.exactSum === true` on master ([exactSum.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/exactSum.ts#L13-L28)).

3. derived state: none
Only deletes derived state (`marketsOf`, `state.mkt`, `state.shareMarkets`, `state.exactSums`, `state.reverseSums`, `sharedParts`, and `sharedMkt`/`sharedTrail`).

4. visible: as asked
No player-visible changes, strings, or changelog item; trip figures stay identical to the bit.

5. limits: ok
Stop rule compares trip figures with master in the same run (no fixed speed/memory numbers); removes no penalty, rule, or test limit; no track rules touched.

6. gaps: missed callers/dead T-1607 code, inaccurate/missed doc lines, missing master check results, and un-allowlisted `perf_bench` wording.
- **Missed callers / dead T-1607 sharing code**:
  - [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L98) and [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L123) import and re-export `marketsOfWorkers` from `demandClientCores.ts`; making `marketsOfWorkers` private breaks `demandClient.ts` unless that re-export is dropped.
  - [demandWorkerNet.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerNet.ts#L257-L268) (`moveSum`, `sharedMkt`, `sharedTrail`, plus clear/delete at [L292-L293](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerNet.ts#L292-L293), [L306](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerNet.ts#L306)) is omitted from the plan and Production files; it is only populated under `if (sharing)` ([demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L854-L864)) and becomes dead along with `sharedOf` ([demandWorkerTools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerTools.ts#L322)), `partner()` ([demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L90)), and `"cities" | "market"` in `Side`/`onSide` ([demandWorkerState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerState.ts#L164-L165)).
  - [demandProtocol.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProtocol.ts#L356) (`periods` message) also carries `markets?: number[]; share?: boolean` alongside `init` ([L250](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProtocol.ts#L250)).
- **Doc / comment claims**:
  - [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L551) lists `?exactSum=1`, not `?split`.
  - [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L1246) and [demandCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L12) still mention `the split mode (when not default)` in the cache key; [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L76-L80), [L106-L107](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L106-L107), and [L134](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L134) also reference `?split=0`, `SOLVING_SHARE`, and `?exactSum=1` outside line 114's paragraph. (Verified T-6260 is closed 12-24 in [ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L530).)
- **Checks, allowlist, and budget**:
  - The plan omits master's current results for the existing checks it instructs the worker to run (`t3373-plan.mjs`, `t3373-sums.mjs`, `t5453-split-balance.mjs`, `t5382-aux-invariants.mjs`, plus the game runs).
  - Bare `perf_bench.mjs` is refused by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L75-L89); the brief must give the `bench_hold.ps1` wrapper form (`powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Run "node trainworld/tools/perf_bench.mjs ..."`). Also, `perf_bench` on `typical` already runs the typical save and records riders by line id ([perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L28-L29)), so fold the typical-save run into `perf_bench` to stay within the Loading/memory budget (1 game run for the phone `auxShared` start + 1 `perf_bench` run).

## Goals
No `{goal:...}` tag on `T-7720` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L58-L61).
goals: none further away

CHECK: PASS WITH FIXES
