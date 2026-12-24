VERDICT: simplest

1. **Simplicity:** No simpler model exists.
   - **Unreachable on default pages (verified):** `SPLIT` defaults to `"plan"` ([exactSum.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/exactSum.ts#L13-L20)), so `DemandClient.holding` is non-null on desktop ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L158), [L262](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L262)) and null only when `n === 1 && phoneLoad()`, where `phoneLoad()` is `mobileDevice()` ([deviceMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/deviceMemory.ts#L65)) and therefore `smallDevice()` is true ([deviceMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/deviceMemory.ts#L69-L72)). Both `snapOn()` ([demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L387-L389)) and `asideOff()` ([demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L113-L120)) reject `holding || smallDevice()`.
   - **Trap 1 (1 s timer vs calling `refineAside()` directly):** Calling `refineAside()` directly in `flush()` without the 1 s timer is *not* viable: whenever `svc` changes, `refineAside()` fails its guard and calls `this.endFocus(); this.startFocus()` ([demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L677-L680)), terminating and respawning the focus worker(s) and re-opening the city pack on every edit in a burst. Replacing `asideSoon`/`asideGo`/`asideDecide`/`asideNothing`/`asideNone` with one `refineSoon` timer and one `heldEdit()` predicate shared with `refineAside()` is the simplest replacement.
   - **Trap 2 (`whole.early` / `state.wholeEarly`):** Verified live in T-2879 at [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L643) (`earlyRound` reads `state.wholeEarly >= job.version` to show two crowding rounds early when `wholeGo(s, true)` skipped the local stage); only the `befores` copy check at [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L547) goes.
   - **Old model:** Deleted in one landing (including `mainDemandByDay`/`mainDays`), with `?split=0`/`?split=all` named as a follow-up once T-6260 finishes comparing with them.
   - rule: While a full trip calculation holds your edits, the city you are looking at recalculates on its own 1 s after you stop editing; exceptions: none (small/32-bit devices have no focus pool, a hardware limit unchanged here).

2. edit time ok
   - Removes per-edit `windowShown`/`shownIntact` tracking ([demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L517-L521), [L602-L607](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L602-L607)) and the redundant `mainDemandByDay` signal write ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L113-L119)); adds no work per edit.

3. derived state: none
   - Adds no derived state; deletes `ShownStore`, `shownIntact`, `windowShown`, `asideNone`, `netSeq`, `coveredAt`, `mainDays`, and `mainDemandByDay`.

4. visible: as asked
   - No player-visible change on default pages. The plan notes Anita should be told before/at landing since T-4220 was her earlier yes ([DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L264)) and has been off since 2026-11-30.

5. limits: ok
   - No fixed speed or memory stop rules; the game run compares the tree against master in the same session ([T-7656-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7656-plan.md#L112-L117)). No track rules or test limits removed.

6. gaps: one minor plan fix needed
   - **`DECISIONS.md` cannot be edited by a worker:** [T-7656-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7656-plan.md#L105) lists `trainworld/DECISIONS.md` under `Production files` (`Docs`), but workers are blocked from writing `DECISIONS.md` ([tree_guard.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/tree_guard.py#L8), [L28](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/tree_guard.py#L28); [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L192); [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L210)). Mark `DECISIONS.md` as an orchestrator landing edit (not a worker file).
   - **Readers verified:** All readers of `demandShown.ts`, `demandWorkerAside.ts`, `shownSnap`, `asideSoon`, `asideNone`, `netSeq`/`netCount`, `sideOver`/`sideCovered`/`dropSide`/`dropOverlay`/`endAside`/`asideIdle`, `shownIntact`/`windowShown`, `ShownPop`/`Reader`, `mainDemandByDay`/`mainDays`, `t4220-aside-equal.mjs` ([standing.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/standing.mjs#L65), [INDEX.md](file:///C:/Users/anita/projects/maps/trainworld/checks/INDEX.md#L156)), and [memory-breakdown.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/memory-breakdown.mjs#L100) match master.
   - **Commands & budget verified:** `gates.mjs --change delete`, `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/workers/{demandKept,demandWorkerQuery,solveGot}.test.ts`, `checks/play.mjs`, and `checks/t3925-restart-solve.mjs` are all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L208-L216), [L294-L306](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L294-L306) and fit the App logic budget (1 game run on the `typical` save from [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L2-L7) with the 2-try stop rule).

## Goals

- Task T-7656 carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L208).
- goals: none further away (Performance 3 is preserved by Trap 1's `refineSoon` + `heldEdit` replacement and verified by both the new `demandKept.test.ts` test and the game run).

CHECK: PASS WITH FIXES
