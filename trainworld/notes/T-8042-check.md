VERDICT: simplest

1. Simplest model: deletes four duplicate retry loops ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L337), [demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L330), [demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L391-L405), [wasmInit.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/wasmInit.ts#L6-L22)), keeps no old path beside the new one, routes the corridor file through the existing `DemandClientPacks.download`, and lets `wasmInit.ts` construct a local `WholeFiles` inside workers rather than adding page IPC.
   rule: A worker whose script or WebAssembly file fails to start has that file fetched patiently past the browser's cache and is started once more, and a slow clock worker gets at least twice its first download's time before timing out; exceptions: memory refusals are never tried again (keep — retrying an OOM fails the same way), the focus pool is not restarted (keep — the main pool already covers it), and a missing corridor file falls back to computing corridors on the spot (keep — the game still runs without it).

2. edit time ok
   Touches only worker startup, WASM init, and corridor-file fetching; no edit path, preview, or loop over stops/pairs/lines is touched.

3. derived state: none
   `tookMs` is written once per successful download and discarded with the page; `startedAgain` replaces `bootTries` + `respawned`, and `spawn`'s boolean replaces `scriptTries: number[]`.

4. visible: as asked
   No new UI, strings, or changelog entry (covered by T-7937's unpublished item); existing failure texts stay unchanged.

5. limits: ok
   No fixed speed or memory stop rules. `BOOT_LIMIT_MS` (60 s) and `READY_LIMIT_MS` (180 s) stay as floors (`max(limit, 2 * tookMs)`), and restarted workers drop from 2 quick retries to 1 start after `WholeFiles.again` does the patient retrying. Track rule rows: 0 added, 0 removed.

6. gaps: four small plan fixes before launch:
   - **Outdated master check notes** ([T-8042-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8042-plan.md#L86)): `loadfail.mjs` no longer fails on master — T-8047 fixed its route filter ([loadfail.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/loadfail.mjs#L20)) and passed on master ([T-8047.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8047.md#L18)). Also, `t2704-worker-retry.mjs` *does* have a passing master result on all four cases in [T-7531.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7531.md#L12). Update line 86 with both master results.
   - **`watchStart` limit timing** ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L476-L480), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L530-L532)): `watchStart()` is called before `filesGate` resolves, when `tookMs` is still `0`. Specify that `bootLimit` and `readyLimit` are computed inside the interval callback (while keeping `?startMs=N` overriding both), not once at `watchStart()` entry.
   - **Failed `again()` handling** ([T-8042-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8042-plan.md#L27-L34)): state explicitly that if `again` returns a `FileFailed` error, `clockClient.ts#startAgain` calls `this.failed(...)` and does *not* call `spawnWorker()`, and `demandClientMemory.ts#scriptFailed` stops the pool via `this.h.fail(...)` (passing `gone` or `await buildChanged()`) instead of calling `workerDied`.
   - **Fresh `WholeFiles.again()` cache bypass** ([wholeFiles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/wholeFiles.ts#L26), [wholeFiles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/wholeFiles.ts#L49)): `wasmInit.ts` calls `again` on a brand-new `WholeFiles` where `failedOnce` starts `false`; specify that `again` always sets `failedOnce = true` (forcing `cache: "reload"`) even on a file not previously fetched by that instance.
   - Verified with no gaps: all readers in the plan's table match `git grep` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L157), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L333-L342), [demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L330-L405), [demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L217-L262), [demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L1214-L1223), [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L260-L383), [demandProgress.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L314), [wasmInit.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/wasmInit.ts#L12-L105), [linePlaces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/linePlaces.ts#L40)); `deploy.py` checks the corridor file ([deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L191-L196)); `artifacts/trainworld/scratch/t7937/run2.mjs` and `demandKept.test.ts` exist; `wholeFiles.test.ts` already cites `docs/architecture.md "Loading, panics and memory"` ([wholeFiles.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/wholeFiles.test.ts#L1)); all worker commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210-L337); budget matches App logic ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)).

## Goals
No goal tag on T-8042 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L103).
goals: none further away

## Worth its size for a player?
Small for players directly (~5 of 95 failed starts in [T-7937-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7937-plan.md#L42), plus patient retries on rare worker script/WASM drops), but worth doing as a small (~+10 net lines, ~1 h) cleanup that deletes four separate retry loops; keeping it P3 and behind T-8016 when `clockClient.ts` frees up is the right priority.

CHECK: PASS WITH FIXES
