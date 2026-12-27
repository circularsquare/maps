# T-8042 plan: a worker that didn't start gets its files from the one owner

T-7937 landing 2. Read 12-27 on master, with landing 1 (6c0e7bc09) and T-7827 (9f5f70793) in. Nothing was run. `workers/` and `game/` are in `trainworld/app/src/`. One landing. No goal in GOALS.md is made less true. Track rule rows: 0 added, 0 removed.

**Worth doing, but small for players.** 5 of the 95 failed starts in T-7937's table fit the 60 s limit. The rest of the gain is four retry loops gone.

**Two differences from T-7937-plan.md's sketch, both simpler:**
- The corridor file is not a worker's start file. It goes through the pack line (`DemandClientPacks.download`) that already fetches the market rows beside it.
- A restarted worker gets one more start, not two, because the owner now does the patient part.

## Rule
**A worker that didn't start has its file fetched again by `WholeFiles`, past the browser's cache, and is then started once more. A second failure ends it.**

Nothing simpler works:
- With no second start, one dropped request ends the game's load.
- Handing the worker the page's bytes would need no second request, but loses Chrome's saved compiled code (settled in T-7937).
- Moving the clock's WASM start ahead of `booted` would give one limit instead of two. But a slow phone's compile would then fall under the 60 s limit, or a silent script would wait 180 s.

## What changes
1. **`workers/wholeFiles.ts#WholeFiles`**
   - New `again(names)`: a file already in is fetched anew past the cache, and one still on its way is joined. So five demand workers failing together share one download. The rule for tries is untouched.
   - Each file also keeps how long its successful try took (`tookMs`).
2. **`workers/startFiles.ts` (new, names no file):** what the worker clients may ask of the owner: the first gate (today's `filesGate`), `again` for the clock's or the trips' script, and `tookMs`. The defaults answer "in" and 0, so tests need no setup. `main.ts` sets it in `startLoad`.
3. **`workers/workerWarm.ts`:** exports `again` and `tookMs` from its one `files` set.
4. **`main.ts#startLoad`:** sets the three. For the clock, a refetch that fails goes through `startFilesFailed` first, so a missing file (404) still says there is a new version. The trips' failure must not: it can happen in a running game, where a loading failure screen would be wrong.
5. **`workers/clockClient.ts`**
   - `spawnWorker`'s script error and `watchStart`'s script limit call one new private function, `startAgain`. It ends the worker, sets `this.worker` to null, asks for the script again and calls `spawnWorker`.
   - One flag, `startedAgain`, replaces `bootTries` and `respawned`.
   - While `this.worker` is null, `watchStart` already counts nothing and `post` already holds messages.
   - The limits become the longer of 60 s and twice the script's `tookMs`, and the longer of 180 s and twice the WASM's.
   - While a limit is longer than its fixed value, `watchStart` calls `markAlive`. Otherwise the loading card's own 180 s would end the start first.
6. **`workers/demandClientMemory.ts`**
   - `scriptFailed` asks for the script again, then calls `workerDied` as a download, as now.
   - `spawn` is told when it makes such a replacement. A replacement that fails before its first message stops the pool with today's text and `buildChanged` question. No table of tries by worker is needed.
7. **`workers/wasmInit.ts#initWasm`:** takes the file's address. A failed start that isn't a memory refusal asks a `WholeFiles` of its own for that file with `again`, then starts once more. `initWasmWithMax` and `linePlaces.ts#compile` pass theirs. `clock.worker.ts` imports the track WASM's address as `linePlaces.ts` does.
8. **`workers/demandClientPacks.ts#marketRows`:** the corridor file comes from `this.download`, and a failure gives null, as today. `fetchPackFile` takes both bundled addresses as they are. A build without the file now waits about 6 s before working the corridors out; `deploy.py` checks for the file.
9. **Docs:** in `architecture.md`, "Loading, panics and memory" and the paragraph on a demand worker whose code did not download. In `code-map.md`, the line with `wholeFiles.ts`.

## Readers (from a search)
| Thing | Read at | Owner after |
|---|---|---|
| `filesGate`, `setFilesGate` | clockClient.ts:333, 334, 480; main.ts:157, 259 | startFiles.ts |
| `BOOT_WAITS_MS`, `bootTries` | clockClient.ts:337, 520, 573, 576 | gone |
| `BOOT_LIMIT_MS`, `READY_LIMIT_MS` | clockClient.ts:342, 532 | clockClient.ts, as the least each limit can be |
| `respawned` | clockClient.ts:371, 523, 544, 546 | `startedAgain` |
| `SCRIPT_WAITS_MS`, `scriptTries` | demandClientCores.ts:330; demandClientMemory.ts:48, 67, 251-261 | gone |
| `spawn` | demandClient.ts:260; demandClientMemory.ts:217, 241, 343, 374, 559 | same; only :217 passes the new argument |
| `initWasm` | clock.worker.ts:289; demand.worker.ts:53; linePlaces.ts:40; wasmInit.ts:101 | wasmInit.ts |
| `initWasmWithMax` | demand.worker.ts:52 | wasmInit.ts, same arguments |
| `fetchCorridorFile`, `CORRIDOR_RETRY_MS`, `MARKET_CORRIDORS` | demandClientCores.ts:389-405; demandClientPacks.ts:38, 1215 | `DemandClientPacks.download`; the address stays |
| `packs.downloads` (gains the corridor file) | demandClient.ts:383 (report text); demandProgress.ts:314 (by pack name, so the bar is unchanged) | same |

The focus pool (demandFocus.ts:45) isn't restarted, as now; its WASM goes through `initWasm`. `marketRule.ts`'s loop for the drives stays.

## Deletes
- `clockClient.ts`: `BOOT_WAITS_MS`, `bootTries`, `respawned`, `filesGate`, `setFilesGate`
- `demandClientCores.ts`: `SCRIPT_WAITS_MS`, `CORRIDOR_RETRY_MS`, `fetchCorridorFile`
- `demandClientMemory.ts`: `scriptTries`
- `wasmInit.ts`: `WAITS_MS` and `initWasm`'s loop

## What the player will see
Usually nothing. On a very slow connection in a browser that doesn't keep the files, the game starts where it gave up before. If a worker's file breaks off, it is fetched patiently instead of three quick tries. The failure texts stay as they are.

**Not asked for:** none. **Strings:** none. **Changelog:** none; T-7937's unpublished item covers it.

## Edit time and derived state
Edits: untouched. Derived state: none. `tookMs` is written once per download and gone with the page. Saved trip results are calculated once more after the update, as with any change to the demand code.

## Traps
1. `startFiles.ts`, `wholeFiles.ts` and `wasmInit.ts` are in the trips cache's key: none may import `workerWarm.ts`, which names the track WASM.
2. After the refetch, look again: the load may have failed, and the demand worker's place may have moved (`scriptFailed` finds it by the worker, keep that).
3. `startAgain` is only for a clock worker that hasn't said `booted`. After that, the held messages and their transfers are gone.
4. Keep the console texts "did not download; trying again": `t2704-worker-retry.mjs` reads them.
5. `initWasm`'s memory test stays: a refusal for memory is never tried again.

## Tests and done
- **`wholeFiles.test.ts`, extended:** `again` fetches a file that is in, past the cache; two asks at once share one download; a failed `again` can be asked once more; `tookMs` is the successful try's time.
- **`linePlaces.test.ts`** must pass unchanged.
- `npm run test:ts --prefix trainworld/app src/workers/wholeFiles.test.ts`, the same for `src/workers/linePlaces.test.ts` and `src/workers/demandKept.test.ts`, then `npm run check --prefix trainworld/app`.
- **One game run**, `?new=1`, through a small server in front of the tree's Vite, in your own scratch folder. `artifacts/trainworld/scratch/t7937/run2.mjs` has one to copy.
  1. The clock script takes 40 s for the page, is sent as not to be kept, and takes 70 s for the worker: the game starts with one worker made. Master makes a second at 60 s (from its code).
  2. The worker's own request for each WASM file is cut once: the game and its trips start. Master does too; this guards the loop that goes.
  3. The corridor file always fails: trips still come.

  If the worker's own request can't be told from the page's in 2 runs, stop and report.
- `node trainworld/checks/t2704-worker-retry.mjs <url>` at the landing, no expected result changed. The notes don't give its result on master: if it fails, run it there once and report both. Leave `loadfail.mjs` out: its first part fails on the dev server on master too (notes/T-7937.md).
- `node trainworld/checks/gates.mjs --change refactor`. Budget row: App logic. No benchmarks.

## What has to wait
| Task | Shared with this | Order |
|---|---|---|
| T-7916 (landing now) | `clockClient.ts` (`stationsAhead` only), `main.ts`, `demandClientCores.ts`, `demandClientPacks.ts` | **T-8042 waits for it** |
| T-7302 landing 1 (being built) | `ClockClient.start` (the init message), `clock.worker.ts#dispatch` a few lines from the `initWasm` call, `linePlaces.ts` | **T-8042 waits for it** |
| T-8006 (being built) | `ClockClient.post`, `clock.worker.ts#enqueue`, `architecture.md`, `code-map.md` | **T-8042 waits for it** |
| T-8016 | `clockClient.ts`, only the `loaded` message and the purchase notice | Either order, not side by side |

Nothing has to wait for T-8042. T-8016 also waits for T-8006 and T-7302: if both come free together, start T-8016 first, since players meet it more often. T-7985 also changes `clockClient.ts`: not side by side. T-8049 shares only the two docs.

## Production files
- `trainworld/app/src/workers/startFiles.ts` (new)
- `trainworld/app/src/workers/wholeFiles.ts#WholeFiles`
- `trainworld/app/src/workers/workerWarm.ts#askWorkerFiles`
- `trainworld/app/src/main.ts#startLoad#startFilesFailed`
- `trainworld/app/src/workers/clockClient.ts#setFilesGate#start#watchStart#spawnWorker#diagnosis`
- `trainworld/app/src/workers/clock.worker.ts#dispatch`
- `trainworld/app/src/workers/wasmInit.ts#initWasm#initWasmWithMax`
- `trainworld/app/src/workers/demand.worker.ts#onmessage`
- `trainworld/app/src/workers/linePlaces.ts#compile`
- `trainworld/app/src/workers/demandClientMemory.ts#spawn#workerDied#scriptFailed`
- `trainworld/app/src/workers/demandClientCores.ts#fetchCorridorFile`
- `trainworld/app/src/workers/demandClientPacks.ts#marketRows#fetchPackFile`
- `trainworld/app/src/workers/wholeFiles.test.ts`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`

## Size
About 80 lines in and 70 out. **About 60 minutes, Claude Opus**: a wrong order in the clock's restart loses the game's first messages without an error. The nearest finished task is T-7937 (162 in, 78 out), about 2 h 45 min from launch to landing with its reviews. T-8042's entry says 45 minutes; the game run adds the rest.

VERDICT: simplest

## Taken in from the check (these win over the text above)

- Master results: `loadfail.mjs` passes since T-8047, `t2704-worker-retry.mjs` passes on all four cases (notes/T-7531.md). Nobody runs
  `loadfail.mjs --dist` before T-8049 has taken the fake clock out of it.
- `bootLimit` and `readyLimit` are worked out inside the interval callback, since `tookMs` is still 0 when `watchStart()` is called;
  `?startMs=N` still overrides both.
- When `again` ends in `FileFailed`, `startAgain` calls `this.failed(...)` and never `spawnWorker()`; `scriptFailed` stops the pool
  through `this.h.fail(...)` (`gone`, or `await buildChanged()`), never `workerDied`.
- `again` always sets `failedOnce`, so it goes past the browser's cache even for a file this `WholeFiles` hasn't fetched before.
