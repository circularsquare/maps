# T-7720 plan (12-28, from reading the code)

**Call made mid-build, 12-28 10:34 (orchestrator, answering t7720's question 1):** Yes, the latter: one run of the typical save on your tree, every number it gives, no claim of parity. Write its full command and record path in notes/T-7720.md; the same run on the master commit your tree starts from is the orchestrator's, before the landing. Meanwhile show from the code that nothing changes: the periods and holding each worker gets with your change against master's defaults, for a desktop pool and for a phone's single worker. The phone path stays unrun; say so in the report. Question: "T-7720: perfbench/baseline.json is absent and the approved single perf_bench run uses last published instead. Is there a specific matching master record to use for bytes, memory and riders, or should I give the typical result without claiming parity and leave the master comparison to landing? I favor the latter to stay within one run. No hosted game per launch so phone start unavailable."

**Call made mid-build, 12-29 07:26 (orchestrator, to t7720):** Bring your tree onto today's master yourself: node trainworld/checks/agent-tree.mjs rebase t7720. Your work is WIP commit 35a0a6cab. It will stop on conflicts in app/src/workers/demandClientSolve.ts, demandWorkerQuery.ts, demandWorkerSolve.ts, demandWorkerTools.ts and docs architecture.md, code-map.md, demand-runtime.md: master brought fare per stop (T-3744) into the workers and folded demand-mode.md and demand-kernel.md into other docs (T-6852). Settle each by the rules: master's new behaviour stays, your one worker layout stays, nothing of the removed layouts comes back; then agent-tree.mjs continue t7720. Check that everything T-3744 added reaches the solver in the one layout. Then typecheck, the targeted app and Node checks, gates. Your earlier perf_bench failed because Chrome's debugger never answered: read how perf_bench starts Chrome, then try once more on typical against master with 3 cores when there is room (bytes, memory and figures equal; seconds don't count, the computer is busy); if it fails the same way, stop and give the cause. Report.

**Call made mid-build, 12-29 07:29 (orchestrator, answering t7720's question 1):** Yes to Float64Array and state.mine in the demandKept fixture, on two conditions: the page in production always runs that layout with exact sums (name the line in the report), and the stale and held assertions stay as they are. Perf: yes to one run with --cores 3 --workers 3 --no-ledger under the normal hold. Compare it with a master record only if that record has the same save, freeze, cores and workers and was made on or after T-3744 (aa0defd63); state its commit and date. If there is none, run master once the same way. Bytes, memory and figures count, seconds don't: the computer is busy. Question: "Rebase found a new demandKept.test.ts held-round assertion expecting Float32Array because master Node ran without exact sums. I propose Float64Array and state.mine in the fixture to test the sole production layout, same stale and held assertions. Approve? Also no perfbench/baseline.json. Which master dist or run should I compare to? I propose a single run with --cores 3 --workers 3 --no-ledger under the normal hold and compare to your matching master record as agreed yesterday."

**Call made mid-build, 12-29 07:30 (orchestrator, answering t7720's question 2):** Yes: I'm building master 41b8cc97b with the label t7720-master (artifacts/trainworld/perfbench/dist/t7720-master). It starts when the 8800 build ends, about 07:50, and may take 20 minutes more; I'll write when it is there. Meanwhile finish the rebase, the checks and your own build and run. If you're done before mine is ready, report with your tree's figures and I'll resume you for the master run; don't wait in a loop. Question: "Latest typical record and latest dist both predate aa0defd63. worker_allowlist.py:354 allows me only build . --label t7720-name. Can you build master 41b8cc97b under a new label and tell me which, so I can run it once with the same flags after my tree succeeds? I will build my tree t7720-rebased now."

**Call made mid-build, 12-29 07:55 (orchestrator, answering t7720's question 3):** Go on with the checks and the production perf run; leave the phone check for now and put it in the report as not run. When you have reported I resume you, which starts your hosted game fresh on the rebased config, and the phone check is then all that's left. Question: "Phone setup on provided :6172 via play.mjs reload hit startup pageerror __PAGE_COLOURS__ is not defined before app startup. Hosted Vite was started before rebase brought T-8149 vite.config.ts transform. I cannot restart it. Can you refresh the provided Vite or leave the phone check unrun as before? I favor continuing the requested checks and production perf independently."

**Call made mid-build, 12-29 08:04 (orchestrator, to t7720):** Opus reviewed the whole diff: riders, fares, markets, held rounds, previews and memory are right by reading. Four leftovers to remove, in your tree's trainworld/notes/T-7720-review-opus.md, under FIX (delete that copy before you report): 1 the edit preview in parts, 2 the non-exact path in addParts, 3 loads.side, 4 two stale texts. Before each deletion check yourself that nothing reaches it; if something does, leave it and say what. Then typecheck, targeted app and Node checks, gates, a production build of the final code under the label t7720-final, the phone check on your hosted game (it starts fresh with this resume), and the typical run on t7720-final and on t7720-master, one after the other with the same flags (--cores 3 --workers 3 --no-ledger under the normal hold). The master build is at artifacts/trainworld/perfbench/dist/t7720-master once it's done (about 08:20; if it isn't there when you need it, report without it). What counts: riders and trips the same to the last digit, line by line; bytes and memory not above master. End with Fate: done if all of it holds.

**Call made mid-build, 12-29 08:10 (orchestrator, to t7720):** The master build is ready: artifacts/trainworld/perfbench/dist/t7720-master (41b8cc97b).

**Call made mid-build, 12-29 08:33 (orchestrator, answering t7720's question 1):** It means what the workers and the sim hold, which is identical: that passes. A renderer peak 35 MB (2%) higher in one run each and a settled total 1 MB higher are within what one run varies; give both numbers in the report. No extra run, fate done. Exact riders on all 50 lines is what I wanted to see, well done. Question: "T-7720: typical master to final exact all 50 lines and totals, identical bytes and workers (demandWasm 161/129/161/33, settled solving 452 aux 33, buffers 145). Peak renderer 1824.59 to 1859.37 MB, settled total 1745 to 1746 (tab 1310 to 1307, GPU 368 to 371). Does memory not above master mean these peaks and settled total block, or only worker memory? I would report left under the literal total limit and no extra run unless directed."

**Checked 12-28:** The check (notes/T-7720-check.md) passes the plan; its section 6 is part of the plan: the dead T-1607 parts in demandWorkerNet.ts and the re-export of marketsOfWorkers go too, and the doc lines it lists.

**Worth doing.** T-6260 is closed (12-24), so nothing needs `?split=0` or `?split=all` any more.

**Rule:** the solving workers hold what the holding plan gives them, and calculate every period of it. A phone's single worker holds everything.

**The trap:** `holding = null` is not only the switch. `demandClient.ts` also sets it for a phone's pool of one solving worker (`n === 1 && phoneLoad()`), which goes with `auxShared`. Keep `Holding | null` with only that meaning. Moving phones to `Holding(1)` would change how questions are routed, so it isn't part of this.

**Changes, main thread**
- `exactSum.ts`: `SPLIT` and `SUM_FLAGS` go. Exact sums are already always on for players. `?exactSum=1` and `?sumOrder=reverse` go too: no check or tool uses `sumOrder`, and `checks/t3373-sums.mjs` covers order.
- `demandClientCores.ts`: `SOLVING_SHARE` (0.175) and its branches in `poolBytes` and `solvingShare` go; 0.25 stays. `marketsOfWorkers` stays, private to `busiestShare`, because Settings' "a load takes about" figures read it.
- `demandClientMemory.ts`: `marketsOf` and `marketsMsg` go. `dealPeriods` gives every worker all periods, and `auxGroups` is one group. A `holding ?` formula goes only where both sides agree for one worker. Leave the `auxShared` ones.
- `demandClientSolve.ts`: `postSolve`'s whole-pool `part: [i, n]`, and `receive` forwarding "cities"/"market" loads.
- `demandLoadModel.ts#wholeLeft`: the `marketsOf` fallback.
- `demandClientCache.ts#keyBase`: flags become `perfOff` only. A player's key doesn't change, so kept results still match.
- `game/memoryCheck.ts#memoryNeed`: its split branch.

**Changes, messages and workers**
- `demandProtocol.ts`: `markets`, `share`, `exactSum`, `reverseSums`; `Loads.side` keeps only "held".
- `demandWorkerState.ts`: `mkt`, `shareMarkets`, `exactSums`, `reverseSums`, `sharedParts` and the branches in `newSum`, `termOf`, `inOrder`.
- Their readers in `demand.worker.ts`, `demandWorkerPlan.ts` (`sharing`, `marketQs`, `shared`, `apartKept`), `demandWorkerSolve.ts`, `demandWorkerMarket.ts#sendsTable`, `demandWorkerTools.ts`, `demandWorkerQuery.ts`, `demandQueries.ts`, and `demandFocus.ts`'s init message.

**Stays:** `periodsOfWorker` (the focus pool, and re-dealing); `part` for the focus pool; the merging of `msg.part` results, since split solves send parts too.

## Deletes
Both switches, the unsplit layout, the separate market set and the non-exact sums. Also the "Unsplit fallback and a market set apart" paragraph in `docs/demand-runtime.md`; move its sentence on parts to the focus pool. Also `?split` in `docs/code-map.md`, `docs/memory-breakdown.md`, `tools/perf_bench.mjs` and `checks/t5382-aux-invariants.mjs`, and stale "?split=1" comments.

**Player sees:** nothing. Trips are the same to the bit. No strings, no changelog item, no added edit time, no new derived state. Not asked for: none.

**Tests**
- Typecheck and unit tests. In Node the split was "off" until now, so `demandKept`, `demandWorkerQuery`, `cityBubbles` and `fetchLine` start running the exact sums. `demandKept.test.ts` has two lines on the key.
- `checks/t3373-plan.mjs`, `t3373-sums.mjs`, `t5453-split-balance.mjs`, `t5382-aux-invariants.mjs`.
- One game run on the typical save, one start with the phone setup (one shared worker), one `perf_bench` against master on bytes and memory.

**Stop rule:** any trip figure that differs from master in the same run.

**Possible follow-up:** the Settings estimate still models the old deal. An even share would move it a few percent.

**Estimate:** 75 min, Astra.

VERDICT: simplest

## Production files
- `trainworld/app/src/workers/demandWorkerNet.ts#*`
- `trainworld/app/src/workers/exactSum.ts#SPLIT`
- `trainworld/app/src/workers/exactSum.ts#SUM_FLAGS`
- `trainworld/app/src/workers/demandClient.ts#constructor`
- `trainworld/app/src/workers/demandClientCores.ts#poolBytes`
- `trainworld/app/src/workers/demandClientCores.ts#solvingShare`
- `trainworld/app/src/workers/demandClientCores.ts#marketsOfWorkers`
- `trainworld/app/src/workers/demandClientMemory.ts#marketsOf`
- `trainworld/app/src/workers/demandClientMemory.ts#marketsMsg`
- `trainworld/app/src/workers/demandClientMemory.ts#dealPeriods`
- `trainworld/app/src/workers/demandClientMemory.ts#auxGroups`
- `trainworld/app/src/workers/demandClientSolve.ts#postSolve`
- `trainworld/app/src/workers/demandClientSolve.ts#receive`
- `trainworld/app/src/workers/demandClientCache.ts#keyBase`
- `trainworld/app/src/workers/demandLoadModel.ts#wholeLeft`
- `trainworld/app/src/workers/demandProtocol.ts#*`
- `trainworld/app/src/workers/demandFocus.ts#*`
- `trainworld/app/src/workers/demand.worker.ts#*`
- `trainworld/app/src/workers/demandWorkerState.ts#newSum`
- `trainworld/app/src/workers/demandWorkerState.ts#termOf`
- `trainworld/app/src/workers/demandWorkerState.ts#inOrder`
- `trainworld/app/src/workers/demandWorkerPlan.ts#*`
- `trainworld/app/src/workers/demandWorkerSolve.ts#*`
- `trainworld/app/src/workers/demandWorkerMarket.ts#sendsTable`
- `trainworld/app/src/workers/demandWorkerTools.ts#*`
- `trainworld/app/src/workers/demandWorkerQuery.ts#*`
- `trainworld/app/src/workers/demandQueries.ts#*`
- `trainworld/app/src/game/memoryCheck.ts#memoryNeed`
