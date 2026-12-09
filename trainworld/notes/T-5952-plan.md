The Write tool is turned off in this session, so I couldn't save the plan file. The full plan is below for the orchestrator to save as `trainworld/notes/T-5952-plan.md`. I ran nothing beyond read-only greps and `git` queries.

# T-5952 plan: checks read pack fields from their owner

Written against master 14a8fc7dd. The demand files and the checks below are unchanged since 409f99a88. Paths are under `trainworld/app/src/workers/` unless they start with `checks/`.

## Simplest model and invariant
- **Invariant: each piece of pack state is stored once, on the module that owns it. Every reader (app code, the trace, checks) reads it there. The hub (`DemandClient`, which every demand sub-module reaches as `this.h`) keeps no copy, counter or forwarder for it.**
  - **Pack sets:** `fetching`, `opened`, `auxFetching` and `auxOpen` belong to `DemandClientPacks` (`packs`). It accounts for 65 of the 114 `this.h.` uses of the six fields.
  - **`job`:** belongs to `DemandProgress` (`bars`). It creates the job, its type `LoadJob` is already there, and `endJob` already stops bars' own tick.
  - **`ready` is deleted, not moved.** It is a counter kept by hand to mirror `memCtrl.isReady.size`: six `++`/`--` updates sit beside the Set's add/delete, and `shrink` re-syncs it (Memory:724). Storing it once means keeping only the Set. Every reader compares it with `workers.length`, so the comparison becomes one `memCtrl.allReady()`.
- **`demandTrace.ts` gets a real type (`DemandClient`, not `any`).** Its sampler swallows every error (:146), so a stale read fails silently. That has already happened:
  - T-4650 stage 1 (185e7f5bc, 11-28) moved `client.levelPosted` to `client.levels`.
  - Since then the loop at :98 runs over `undefined` and throws on every tick, so dm-state, dm-load, dm-tag and dm-cache have not been recorded.
  - `Object.fromEntries(undefined)` at :149 also throws, so `demandNow` in every diagnostics download is null.
  - With the type, the compiler rejects reads like these.
- **Why nothing simpler works:**
  - Leaving the fields on the hub keeps packs reading 61 of its own fields through `this.h`, and keeps the counter that has to be re-synced.
  - A shared read helper in `checks/lib/reads.mjs` would add a second copy of the field list. Most reads sit inside larger `page.evaluate` closures, and two checks write through them (t5382 deletes from the aux sets, t2793 calls `want`).
- **On the edge, out of scope:** `opened` is partly re-derived from `packs.acks` after a shrink or redeal (Memory:687, :728). Making it a computed check would remove that loop, but `openEverywhere` has side effects (waiters, the load log, the bars). That would be a redesign, not an ownership move.

## What differs from what the task assumed
- **About 85 `this.h.` uses go, not about 150.** The 150 counted every use of the six fields, but uses outside the owner only change receiver (`this.h.opened` becomes `this.h.packs.opened`).
  - Packs: -65.
  - Memory: -10.
  - Progress: -8.
  - Solve: -2.
  - That is out of 1,159 uses today. Eleven members leave the hub: the six fields, `endJob`, and four forwarders.
- **The checks have already rotted.** Several read pack members that left the hub long ago:
  - every-pack-opens.mjs:80 reads `c.broken.has(...)`, which throws today, so `--broken` cannot pass.
  - t1205-memory.mjs:119, :132, :133 read `c.nearOf`, `c.keepSet` and `c.held`.
  - t2793-figure-dips.mjs:148, :165, :176 read `c.viewedSet` and `c.want`.
- **Folded in: the same kind of rot, not pack state.**
  - t2793:150-152 `c.rough` and `c.roughSoon`, on the same statement as a `solveNeed` read.
  - t2793:76-80 patches 11 methods on the client, and all of them have moved, so `R.calls` is always empty.
  - t2802-memory.mjs:56 `c.mem`.
  - A stale comment at t5453-split-balance.mjs:104.
- **`auxShared` and `auxAt` stay on the client.** They say which worker is the aux worker (the shape of the pool), not pack state.

## One landing
- About 60-75 min.
- Builder: Claude Opus, with Neon reviewing (the task's own split; this is not track work).
- No split needed.

## What the player will see
Nothing changes for players: every edit is a new receiver, or a counter replaced by the size of the Set it mirrored. A diagnostics download (`?diagnostics=1`, read with `tools/diag_report.mjs`) gets its demand state back: the pool's status lines, the load in hand, the status tag and zone bars, cache reads and writes, and the pool at download. These have been missing since 11-28. No new player text and no changelog item.

## Changes (in order; each step typechecks)
1. **The four sets go to packs.**
   - `demandClient.ts`: delete them (:184-190). The DemandLod hooks (:209, :210, :212) and `selectedFirst` (:544) read `this.packs.*`.
   - `demandClientPacks.ts`: add them beside `fetchingBare` (:164-168) with their doc comments. `this.h.<set>` becomes `this.<set>` (61 uses).
   - Everywhere else, `this.h.<set>` becomes `this.h.packs.<set>` (lines under Readers).
2. **`ready` is stored once as `memCtrl.isReady`.**
   - `demandClientMemory.ts`:
     - Add `allReady(): boolean { return this.isReady.size === this.h.workers.length; }` beside `isReady` (:111).
     - :209, :236, :353 and :385 become a bare `this.isReady.delete(...)`.
     - :316 becomes `this.isReady.add(i)`.
     - Delete :724.
     - :323 and :465 use `!this.allReady()`.
   - `demandClientSolve.ts`:
     - :453-454 becomes `this.h.memCtrl.isReady.add(i); if (this.h.memCtrl.allReady()) {`.
     - :202 uses `!this.h.memCtrl.allReady()`.
   - `demandClientPacks.ts` :459, :537, :1241 and :1257 use `this.h.memCtrl.allReady()`.
   - `demandClient.ts`: delete `ready = 0` (:172).
   - Behaviour is the same. A duplicate "ready" from one worker used to push the counter past `workers.length` for good; the Set ignores it.
3. **`job` goes to bars.**
   - `demandProgress.ts`:
     - Add `job: LoadJob | null = null` and `endJob() { this.job = null; this.stopTick(); }` beside `stopTick` (:60).
     - :140, :142, :217, :236, :243 and :245 read `this.job`. :217 and :301 call `this.endJob()`.
   - `demandClient.ts`:
     - Delete `job` (:191-192) and `endJob` (:259-262).
     - :382, :505, :521 and :565 call `this.bars.endJob()`.
     - :673-675 use `this.bars.job`.
     - `newJob` and `jobNeedsSolve` stay on the client.
   - Cache :142, :334, :432 and Memory :465 use `this.h.bars.job`.
   - Solve :244: `const job = this.h.bars.job; if (job && this.h.jobNeedsSolve(job) && job.cities.every(...)) job.version = version;`
4. **Delete the hub's pack forwarders:** `get openFails()` :242, `knownReach()` :248, `isOpen()` :249 and `solveNeed()` :250. Only the checks and the trace call them; DemandLod's hooks at :204 and :209 are its own.
5. **Type the trace.**
   - Add `import type { DemandClient } from "./demandClient"`. It is type-only, so no import cycle at run time. Type both functions.
   - Reads:
     - :42 `client.bars.job`
     - :67 `client.packs.solveNeed(w.svc)`
     - :68 and :148 `client.packs.opened`
     - :97 and :149 `client.levels.levelPosted`
     - :114 `client.memCtrl.isReady.size + "/" + client.workers.length`
   - Drop `?.` where the type says the member exists.
6. **Checks read from the owner.**
   - every-pack-opens.mjs:
     - :80 `c.packs.openFails` and `c.packs.broken`
     - :85 and :100 `client.packs.openFails`
   - memory-breakdown.mjs:126 `client?.packs?.opened?.size ?? null`
   - t1205-memory.mjs:
     - :70, :90 and :130 `packs.opened`
     - :117 and :122 `packs.knownReach()`
     - :119 `c.packs.nearOf(svc)`
     - :132 `c.packs.keepSet()`
     - :133 `c.packs.opened`, `c.packs.knownReach()`, `!!c.bars.job`, `!!c.packs.held`, `c.memCtrl.isReady.size`
   - t2793-figure-dips.mjs:
     - :148 `c.packs.viewedSet()` and `c.packs.opened`
     - :150-152 `c.solver.rough` and `c.solver.roughSoon(svc, c.packs.solveNeed(svc))`
     - :159 and :174 `c.packs.isOpen` and `c.packs.fetching`
     - :165 and :176 `c.packs.want`
     - :269 `client.packs.isOpen`
     - :76-80: patch each method on its owner:
       - pub: publish, publishCluster, publishNewLines, fillNewZones, selectedRound
       - asides: publishFocus, publishRefine
       - memCtrl: workerDied
       - solver: dispatch
       - cache: applyCache, dropEarly
   - t2794-mobile-memory.mjs:103 `c.packs.opened` (three times)
   - t5382-aux-invariants.mjs:
     - :152 `c.packs.opened`
     - :180-181 `c.packs.auxOpen` and `c.packs.auxFetching`
     - :194 `c.packs.fetching`
     - :202 `c.packs.auxOpen`
     - `auxShared` and `auxAt` stay as they are.
   - t2802-memory.mjs:56 `client?.memCtrl?.mem`
   - t5453-split-balance.mjs:104: the comment names `DemandClientMemory.planRoom`.
7. **`notes/T-5952.md`:** what moved, the diagnostics finding, and the numbers.

## Readers, from a search (owner after the change in brackets)
- **fetching [packs]:**
  - Client :210, :544
  - Memory :277, :297 (2), :467, :651 (2), :690, :692
  - Packs :218, 273, 280, 434, 496, 513, 547, 569, 654, 667, 707, 718, 874, 888, 891, 892, 923, 966, 979, 1011, 1061, 1089, 1091, 1114, 1146, 1234, 1267
  - Solve :141
  - Progress :137
  - Queries :233, :833
  - Checks: t2793:159, :174; t5382:194
- **opened [packs]:**
  - Client :209, 210, 212, 544
  - Aside :136
  - Memory :467, 667, 687, 728
  - Packs :300, 440, 459 (2), 545, 547, 549, 554, 563, 568, 569, 603, 651, 1152, 1209, 1242, 1257, 1269, 1280, 1289
  - Solve :140, 141, 142, 202, 240, 256
  - Progress :150, 226, 227
  - Queries :233, 471, 502
  - Trace :68, :148 (2)
  - Checks: memory-breakdown:126; t1205:70, 90, 130, 133; t2793:148; t2794:103; t5382:152
- **auxFetching [packs]:**
  - Memory :277, 297, 467
  - Packs :631, 656, 910, 966, 972, 976, 977, 979, 986, 997, 1017, 1116
  - Checks: t5382:181
- **auxOpen [packs]:**
  - Memory :207, 234, 467
  - Packs :580, 630, 655, 910, 966, 976, 987, 998, 1006, 1117, 1244, 1296
  - Queries :673, 892
  - Checks: t5382:180, 202
- **ready [deleted; the fact stays in memCtrl.isReady]:**
  - Writes: Memory :209, 236, 316, 353, 385, 724; Solve :454
  - Reads: Memory :323, 465; Packs :459, 537, 1241, 1257; Solve :202, 454; Trace :114; t1205:133
  - isReady itself: Memory :111, 209, 236, 316, 353, 385, 578, 721-724; Solve :453
- **job and endJob [bars]:**
  - Client :192, 259-262, 382, 505, 521, 565, 673-675
  - Cache :142, 334, 432
  - Memory :465
  - Solve :244
  - Progress :140, 142, 217, 236, 243, 245, 301
  - Trace :42
  - Checks: t1205:133
- **Forwarders deleted (readers go to packs):**
  - openFails: every-pack-opens:80, 85, 100
  - knownReach: t1205:117, 122, 133
  - isOpen: t2793:159, 174, 269
  - solveNeed: Trace :67; t2793:152
- **Not readers:**
  - tools/ (perf_bench, fps_bench and edit_bench run against older builds too) read only `waiting`, `fversions` and `memory()`.
  - checks/lib.mjs and lib/reads.mjs read only `fversions` and `waiting`.
  - Live notes/ scripts read only `lodState()`, which stays.
  - Same-named fields on other objects: the save header's `opened` in t1053 and removed-zone-ids, a worker's `ready` in t4220, and `opened` in game/pending.ts.
  - Source-text regexes in t5382 (:96-117) and t5453-standin (:101-106) match no moved name.

## Deletes
```
DemandClient: fetching, opened, auxFetching, auxOpen        -> DemandClientPacks
DemandClient: job, endJob()                                  -> DemandProgress
DemandClient: ready (counter)                                 deleted; memCtrl.isReady + allReady()
DemandClient: get openFails(), knownReach(), isOpen(), solveNeed()   deleted
demandClientMemory.ts: ready++/-- at :209 :236 :316 :353 :385 and the re-sync at :724
demandClientSolve.ts:454: ++this.h.ready
demandTrace.ts: client: any
```

## Edit time and derived state
- **Edit time is fine.**
  - No new loop over the whole world, stops, pairs or lines.
  - No cache skipped, and no extra work per edit or preview.
  - Every change is a new receiver or an O(1) `Set.size`.
- **Derived state:** one piece removed (`ready`), none added.
  - On the edge and left alone: `opened` re-derived from `acks` (Memory:687, :728).

## Done command, fixture, budget
- `npm run check --prefix trainworld/app`
- **t5382:** `node trainworld/checks/t5382-aux-invariants.mjs`, then the same with `--game --port <port>`.
  - Fixture: a fresh Boston game with `split=1` on 2 workers and a 2-station line. It exercises the aux sets, `opened`, `fetching`, `auxShared` and `auxAt`.
  - About 2 min.
- **every-pack-opens:** `$env:PACKS_PORT='<port>'; node trainworld/checks/every-pack-opens.mjs --broken city`.
  - About 2 min.
  - Stops on master at `c.broken`; should pass after the change.
- **NYC load:** copy `artifacts/trainworld/scratch/t5895/nyc.mjs` to your own scratch folder.
  - Change it to read `c.packs.opened.size`, and add `c.memCtrl.isReady.size + '/' + c.workers.length` and `!!c.bars.job`.
  - Run with TW_CORES_WANT=2.
  - Expect status ready, ready N of N, no job, no page errors, and 12,659,174 rail trips a day.
  - If the trips differ, run the same script on the tree's base first: nothing here touches what the solver reads.
- **Syntax check:** `node --check trainworld/checks/<f>.mjs` for the edited checks not run: t1205-memory, t2793-figure-dips, t2794-mobile-memory, t2802-memory, memory-breakdown, t5453-split-balance.
- `node trainworld/checks/gates.mjs --change refactor`
- **Budget:** the "App logic" row.
  - The NYC load is its one game run.
  - The two short check runs above prove the edits to those checks.
  - No benchmarks.

## Production files
- **App:** demandClient.ts, demandClientPacks.ts, demandClientMemory.ts, demandClientSolve.ts, demandClientCache.ts, demandProgress.ts, demandQueries.ts, demandAside.ts, demandTrace.ts.
- **Checks:** every-pack-opens.mjs, memory-breakdown.mjs, t1205-memory.mjs, t2793-figure-dips.mjs, t2794-mobile-memory.mjs, t2802-memory.mjs, t5382-aux-invariants.mjs, t5453-split-balance.mjs (comment only).
- **Notes:** notes/T-5952.md.
- **Docs:** no changes, since no rule moves. docs/memory-breakdown.md:134 is a "Stage 1 done" record and stays as history.
- **Overlap:** no open tree on master touches these files. t5900 shows demandClient.ts only because it is the hotfix tree on the release branch.

## Estimate
- **Similar finished tasks:**
  - T-5895: the same ten files, +590/-607 lines, 92 min from launch to landing including plan, check, review and compare.
  - T-5677: +124/-143 lines, 77 min.
  - T-4650 stage 4: 38 min for the worker alone.
- **This one:** about 150 lines each way, mostly new receivers, plus about 8 min of game checks. **60-75 min, Claude Opus;** Neon reviews.

## For the orchestrator
- **The 150 figure:** her 12-09 question asked what "150 more uses" meant. The real figure is about 85 `this.h.` uses and 11 members off the hub.
- **The diagnostics finding is older than this task and worth telling her.** Since 11-28, every diagnostics download has been missing the demand section that `diag_report.mjs` prints (dm-state, dm-load, dm-tag, dm-cache, `demandNow`). Any Discord diagnostics read since then had none. Step 5 brings it back.

Plan check: PASS. Ownership is stored once, the one counter that had to be re-synced is deleted, and the trace's reads are caught by the compiler.
edit time ok
derived state: one removed (ready), none added; on the edge, out of scope: opened re-derived from acks after a shrink (Memory:687, :728)
visible: nothing to players; diagnostics downloads get their demand lines back

VERDICT: simplest
