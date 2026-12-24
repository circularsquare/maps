# T-7656 plan: delete the side pool that solves an edit aside

Written 2026-12-24 against master 94b0366dd, from reading only. Nothing was run. App paths without a folder are in `trainworld/app/src/workers/`.

**Delete it.** One landing. Two things that look like part of it are in use for every player and must stay (see "Two traps").

**She should be told:** T-4220 was her own yes (DECISIONS.md:264, 2026-11-27). It has been off since 2026-11-30, when the split between workers became the default (b3c985c09), so before 0.5. Her later "edit speed is good enough as it is ... no speedups that only help players with many cores" (DECISIONS.md:552, 12-22) points to deleting, but neither line is a yes to the deletion.

## Model
**Invariant: while a whole solve holds an edit, the only thing that works on that edit is the focus pool, on the zone in view, once edits have been quiet for 1 s.**

Nothing simpler works: without the 1 s, every edit of a burst restarts the focus pool; without the pool, a held edit of the city in view waits for the whole solve. No track rule rows added or removed.

## The caller's questions
1. **Where it runs today:** only on a desktop with `?split=0` or `?split=all` typed in the address. `DemandClient.holding` is made whenever `SPLIT === "plan"`, the default, and is null only on a phone's one-worker pool, which `smallDevice()` refuses. No setting, core count or save turns it on. In practice it stops before `asideOff()`: `snapOn()` is false, so `asideDecide` finds no snapshot. Players lose nothing.
2. **Switch it on instead? No.** T-4220 measured a Yamanote edit on Asia in 19 s against an estimated 299 s, but on New York it beat the main result by about 1 s. It cost 30 MB of snapshot on Asia plus a worker of 300-600 MB. It also plans from workers that each hold every zone; under the split each holds only its own, so it would need a redesign (docs/memory-breakdown.md, "Code facts").
3. **Shared parts:** see "Two traps" and "Deletes". No snapshot is made on a default page, so no snapshot memory or time is saved. What goes for players is small: a market window's per-period blocks kept after an intercity edit (`windowShown`, not measured) and some empty bookkeeping.
4. **`?split=0` stays.** `tools/perf_bench.mjs` uses it for T-6260 (open), and `holding === null` is also the phone's path. It only loses its side job. Follow-up below.

## Two traps
1. **The refused side job is what lets the focus pool take a held edit.** `flush` -> `asideSoon` waits 1 s -> `asideGo` -> `asideNothing` adds the network to `asideNone` -> `afterAside` -> `refineAside`, whose `edit` test needs `asideNone`. Delete that chain without a replacement and the city in view stops refining during a whole solve, with no error.
2. **`whole.early` and `state.wholeEarly` stay.** They were added for snapshots, but `runEarly`'s `earlyRound` (T-2879) reads them: they let an edit's whole solve show its first figures after two rounds when no local result was shown. `wholeGo(s, true)` stays too. Only their T-4220 comments change.

## What changes
- **demandAside.ts.** `asideSoon` becomes `refineSoon`: clear the timer; if an edit is held and edits have been quiet for under 1 s, wait and look again; else `refineAside()`, then `focusSoon()`. "An edit is held" is one small function, the first half of today's `asideWanted`: a running whole solve without the barrier, not rough, not published to its last round, no hold, no game load, and `waiting` of another network with `firm()` and not `quickHold`. `refineAside`'s `edit` uses the same function in place of `asideNone` and `side`. The timer guards in `refineAside` and `focusSoon` stay. `ASIDE_QUIET_MS` becomes `REFINE_QUIET_MS`.
  - Today the 1 s wait also covers a solve with no local stage and nothing held. That half goes: a zone zoomed into right after such an edit may start up to 1 s sooner. Figures are the same.
- **Callers of `refineSoon`:** `flush` and the `plan` branch in demandClientSolve.ts. The other two (`shownIn`, `asideWaitsLeft`) go.
- **demandClientPublish.ts:** `days` becomes one plain value written to `demandByDay`; `mainDays` and `mainDemandByDay` go. With no side job the two signals always hold the same object, so money, points and the clock's feeds read `demandByDay`.
- **demandWorkerState.ts:** `SnapFares` moves in from demandShown.ts as `FareOf`. `Reader` becomes plain `Population`. `JobCluster` loses its type parameter.
- **demandWorkerTools.ts:** `LocalOpts.keep` goes and `books` is always given.

## Order that keeps it compiling
1. Page: `refineSoon` and the held-edit function first, then the side job's code in demandAside.ts and its calls in the demandClient files.
2. demandFocus.ts: `maxZones`, `asideGen`, `aside`, `asideSolve`, `snapGoes`.
3. Worker: move `FareOf`; then demand.worker, Solve, Plan, Net, Market, Tools, State.
4. demandProtocol.ts messages; then delete demandWorkerAside.ts, demandShown.ts, the check and its row in standing.mjs.
5. `mainDemandByDay` and its five readers. Docs last.

## Deletes
About 1,500 app lines (whole files counted, the rest estimated from the ranges) and a 359-line check. The "roughly 600" in the brief is demandAside.ts alone.

| where | lines | what |
|---|---|---|
| demandWorkerAside.ts | 280, counted | whole file |
| demandShown.ts | 388, counted | whole file; one type moves |
| demandAside.ts | ~575 of 1,047 | everything before `fpool` except `h`, the timer and the held-edit half of `asideWanted`; then unused imports |
| demandFocus.ts | ~25 | the five members in step 2 |
| demandWorkerSolve.ts | ~70 | `sendShown`, `befores`, `deltas` (not `delta`), `r.snapping`, `shownIntact` and `windowShown` lines, the side job branch in `run` |
| demandClientSolve.ts | ~45 | `snapOn`, `shownIn`, the three receives, `asideWaitsLeft` |
| demandProtocol.ts | ~30 | `solve.snap`, `solve.aside`, messages `aside`, `shown`, `asidePlan`, `asideDone`, `cluster.aside`, `sums.aside` |
| other worker and client files | ~90 | see "Readers" |
| checks/t4220-aside-equal.mjs | 359, counted | whole file |

After the deletion, check these for a last single use: `memHeld` (public only for the side job), `zoneGB`, `takesMarketless`, `linesSettled`.

**Follow-up landing (new task):** remove `?split=0` and `?split=all`, once T-6260 no longer compares with them.

## Readers (grep on master; owner after the change)
- **Focus timer** (owner: demandAside.ts `refineSoon`): demandAside.ts:123, 671, 844; demandClientSolve.ts:109, 414, 622, 643.
- **`asideNone`**: demandAside.ts:90, 260, 675.
- **Side job calls:** demandClient.ts:52, 196, 339, 580-582, 674, 684-687; demandClientMemory.ts:223, 348, 370; demandClientPacks.ts:241-242; demandClientPublish.ts:117, 234, 288, 298, 310, 686; demandClientCores.ts:323.
- **`wholeEarly`** (owner: demand.worker.ts:117; stays): demandWorkerSolve.ts:547 goes, :643 stays.
- **`shownIntact` / `windowShown`**: demandWorkerAside.ts:38; demandWorkerNet.ts:7, 231-232; demandWorkerSolve.ts:81, 414, 518-520, 549-551, 602, 607, 885; demandWorkerState.ts:398, 402.
- **`shownOf` / `inOf`**: demandWorkerPlan.ts:542-543, 650; demandWorkerSolve.ts:78-79, 518, 607.
- **`ShownPop`, `Reader`, `kindOf`, `isEveryday`**: demandWorkerState.ts:10, 163-166, 181, 328-330; demandWorkerMarket.ts:10, 189-198 and `purposeParts`; demandWorkerTools.ts:15, 260-266; demandWorkerPlan.ts:158, 173, 356, 559-566; demandWorkerSolve.ts:131, 335.
- **`asideCities` (worker)**: demandWorkerState.ts:71, 460.
- **`mainDemandByDay`** (owner after: `demandByDay`): game/demand.ts:310; game/clockFeeds.ts:7, 36; game/demandFeed.ts:8, 56, 106; game/money.ts:15, 124; game/points.ts:17, 115; game/regionMoney.ts:9, 34; demandClientPublish.ts:23, 116.
- **Tests and checks:** demandKept.test.ts:129-130 (stubs `shownSnap`, `sideOver`); checks/standing.mjs:65; checks/INDEX.md; checks/memory-breakdown.mjs:100, 120, 177 (prints `snap` and `ShownStore`).
- **Focus pool, unchanged:** `withZone` and its `aside` flag, `asideOver`, `refineOver`, `refineKept`, `shownCoarse`, `publishRefine`, `withFocus` are T-2605's. checks/t2793-figure-dips.mjs wraps `publishFocus` and `publishRefine` by name.
- **No reader:** wiki, SPEC, GOALS. The shipped changelogs hold one hidden item about it: leave them.

**T-5382 (open, distant regions) names `ShownStore`** as a piece its stages 3-5 could reuse. Its own notes say the store is empty on default pools and needs three changes first, and Anita's 12-22 pause idea replaced the frozen figures it was for. Delete it; git keeps it. Add one line to notes/T-5382-plan.md saying so.

## What the player will see
Nothing changes. The city in view still updates during a long calculation, 1 s after the last edit.

## Not asked for
Folding `mainDemandByDay` into `demandByDay`: it exists only to keep side job figures out of money and points.

## Edit time
The same. No new work per edit; a little less in the workers.

## Derived state
None added. `mainDemandByDay`, `shownIntact`, `windowShown` and the snapshot store go. Nothing is saved to disk.

## Production files
- `trainworld/app/src/workers/demandAside.ts#asideSoon#asideWanted#refineAside#focusSoon#asideGo#asideDecide#asideRun#asideShow#sideOver#asideOpen#devAside`
- `trainworld/app/src/workers/demandWorkerAside.ts#*` (deleted)
- `trainworld/app/src/workers/demandShown.ts#*` (deleted)
- `trainworld/app/src/workers/demandFocus.ts#constructor#aside#asideSolve#snapGoes`
- `trainworld/app/src/workers/demandClient.ts#submitNetwork`
- `trainworld/app/src/workers/demandClientSolve.ts#flush#dispatch#snapOn#shownIn`
- `trainworld/app/src/workers/demandClientPublish.ts#days#publish#publishCluster`
- `trainworld/app/src/workers/demandClientMemory.ts`, `trainworld/app/src/workers/demandClientPacks.ts`, `trainworld/app/src/workers/demandClientCores.ts` (calls and one field)
- `trainworld/app/src/workers/demandProtocol.ts`
- `trainworld/app/src/workers/demand.worker.ts`
- `trainworld/app/src/workers/demandWorkerSolve.ts#solved#sendShown#runEditLocal#runEarly#finishJob#run`
- `trainworld/app/src/workers/demandWorkerPlan.ts#setupWork`
- `trainworld/app/src/workers/demandWorkerState.ts#keptIn#inHand#kindOf#isEveryday`
- `trainworld/app/src/workers/demandWorkerNet.ts#disturbed`
- `trainworld/app/src/workers/demandWorkerMarket.ts#zonePops#purposeParts`
- `trainworld/app/src/workers/demandWorkerTools.ts#jobTools`
- `trainworld/app/src/game/demand.ts`, `trainworld/app/src/game/clockFeeds.ts`, `trainworld/app/src/game/demandFeed.ts`, `trainworld/app/src/game/money.ts`, `trainworld/app/src/game/points.ts`, `trainworld/app/src/game/regionMoney.ts`
- Tests and checks: `trainworld/app/src/workers/demandKept.test.ts`, `trainworld/checks/t4220-aside-equal.mjs` (deleted), `trainworld/checks/standing.mjs`, `trainworld/checks/INDEX.md`, `trainworld/checks/memory-breakdown.mjs`
- Docs: `trainworld/docs/demand-runtime.md` ("An edit solved aside" goes; keep its sentence on `settledDemand`; reword the T-3925, `HOLD_QUIET_MS`, city view and T-2605 paragraphs), `trainworld/docs/memory-breakdown.md` ("Code facts"), `trainworld/docs/code-map.md`, `trainworld/DECISIONS.md` (264, 605, 606, 608, 609 become one line; 607 is another task's), `trainworld/notes/T-5382-plan.md`

**Running trees (12-24):** none edits a demand worker or client file. docs/code-map.md is held by t7618 and t7679, game/money.ts by t7679; neither touches the lines changed here. t5900 lists several of these files but is a closed task's old tree.

## Done command and tests
- Done: `node trainworld/checks/gates.mjs --change delete`, with `npm run check --prefix trainworld/app` clean and the tests in demandKept.test.ts, demandWorkerQuery.test.ts and solveGot.test.ts passing.
- **New test in demandKept.test.ts**, on its existing stubbed client: an edit held behind a whole solve asks for the zone's refine only after the quiet time, a second edit starts the wait again, and an edit that will go at its local result asks for none. It must fail with the timer removed.
- **The one game run:** the "typical" save in checks/player-saves.json, through checks/play.mjs with `?debug=1`, the same steps on master and on the tree in one session.
  1. Wait for the final. Change the base fare, which needs everything calculated.
  2. When the solve is well past `RESTART_SHARE` (40%; before that a new edit restarts it, T-3925), add a train to a line of the city in view. Confirm it is held: `twDemand.client.waiting` is set and `solver.firm()` is true.
  3. Read `asides.frefine`, the last `asides.flog` entry's `sentAt` minus `pub.editAt`, and every line's riders at the final.
  - Pass: the focus pool starts for the same city on both, after the quiet time on both, and the final riders are equal line by line.
  - Stop rule: if master doesn't start the focus pool in 2 tries, stop and report the state it was in. Don't change the save or the code to force it.
- `node trainworld/checks/t3925-restart-solve.mjs` runs in Node and must still pass.

## Goals
None further away. Performance 3 (the city you're looking at loads first) depends on trap 1 being kept.

## Estimate
60-80 minutes, guessed from size: T-7621, a smaller fix in the same files, took its Opus builder 43 minutes. Opus, because both traps fail silently. If it passes 90 minutes, land without the `mainDemandByDay` fold and file that.

VERDICT: simplest
