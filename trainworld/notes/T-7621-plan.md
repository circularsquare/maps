# T-7621 plan: a game nobody touches doesn't recalculate

Revised 2026-12-23 after notes/T-7621-check.md (FAIL). From the code and from diagnostics on disk (151 files, 113 sessions with trip calculations); nothing was run. Code paths are under `trainworld/app/src/workers/` unless they start with `trainworld/`.

**Goals: loads are as today. One calculation cost is left, bounded in "Edit time"** (Performance goal 2, "Opening a save and calculating trips are each within 20% of 0.4.7").
**Tell Anita**: her rule that cities left alone go to low detail stays (DECISIONS, 2026-11-03, T-1222). When it is decided doesn't change; it takes effect with the next quiet recalculation.

**The first plan was also wrong in a way the check didn't find.** It decided which cities to drop 2 minutes after an edit. But `lodCheck` restarts every open city's 10 minutes while an edit settles (T-2180), so it would rarely have found one. This version leaves that decision where it is.

## Cause

**Proved: a city going to low detail sends an ordinary calculation, with the notice, when nothing was edited.** `lodCheck` runs every 30 s; a city not looked at for 10 minutes is dropped from the fine set, `lodApply` opens it again coarse, `covers` is then false, and `flush` sends a solve. The logs have 15 of these with nothing edited or newly opened. 10 logged the notice, for 0.4 to 7.4 s.

**The figures move too.** Low detail uses fewer samples: on all of Tokyo (notes/T-4086.md) lines move 0.9% in the middle case and 6.6% at worst, the total about 0.003%. Hiding the notice alone would cover that up.

**"About every 2 minutes" is not supported.** An untouched game gets one, about 10 minutes in. One session of 113 had two 124 s apart. A diagnostics download from a game showing it would settle it (`dm-pass`, `dm-level`, `dm-tag`, already recorded).

**A second fault (read in the code, not seen in a log since T-7065).** `solveDone` restarts the 2-minute wait only after a level change. After an edit that took over 2 minutes, the quiet recalculation starts before the edit's figures are published, and the notice stays on until it ends.

## Simplest model and invariant

**Nothing is recalculated only because time passed. What should be at low detail is decided as today; an open city goes there in the quiet recalculation after the player's next change, or at once when memory is over the budget.**

- Both facts are already stored: `fine` (what is wanted, also the save's list) and `levelPosted` (what is open). A city waiting to go is one open fine and not wanted fine. It is worked out when asked. No second set.
- Track rule rows: 0 added, 0 removed.
- Simpler, and why not: sending the calculation quietly still moves the figures. Never dropping by time reverses her decision and makes saves load slower.

## Changes

1. `demandLodState.ts` `leaving` (new): the open cities waiting to go to low detail, on automatic detail only.
2. `demandLodState.ts` `lodApply`: leaves those out, unless it is called for the quiet recalculation or the cities really open at full detail are over `lodBudgetGB`. Cities going to full detail, and the player's detail setting, apply at once as today.
3. `demandClientPublish.ts` `solveDone`, `refreshSoon`: the quiet recalculation is owed when a solve leaves local results (as today) or cities are waiting. This covers fare and intercity edits, which leave no local results. Whenever it is owed, the 2 minutes restart at that solve's end, whatever kind it was. That also fixes the second fault.
4. `demandClientPublish.ts` `refreshNow`: after its present conditions, the waiting cities reopen at low detail. If any did, or anything the solve needs is still opening, it notes the solve's version (`refreshFor`, new), sets its timer again and stops. Otherwise it dispatches as today, if one is still owed or the solve in hand no longer covers what is open. It must never dispatch while a city is reopening: `reopen` takes it out of `opened`, and the solve would leave it out.
5. `demandClientSolve.ts` `onlyCoarser` (new, beside `covers`): the solve in hand has the same cities and markets as now, and differs only in cities gone from fine to coarse.
6. `demandClientSolve.ts` `flush`, last step: when `refreshFor` is the solve in hand and `onlyCoarser` holds, it calls `refreshNow` instead of dispatching. That keeps one place that checks a paused game or a held clock: pausing while the cities reopen makes it wait, as today's quiet recalculation does. If the player selected a low-detail city meanwhile, it dispatches as today.
7. `demandWorkerPlan.ts` `planJob`: a refresh is never `localable`. Otherwise the reopened cities would be solved alone (T-1609), leave local results, and owe another refresh. The separate `!job.refresh` on the edit branch goes.

## Loads

- **The save's list is the same as today**, minute for minute. It is written from `fine`, which this plan doesn't change, so the 10-minute rule already applies to it. No filter is needed.
- A load therefore opens the same cities at the same detail as today.
- **Kept figures**: a player who leaves a city for 10 minutes, edits nothing and closes the game has figures kept with that city at full detail, while the list says low. `tryCache` then shows them as a stand-in. They still show at once, and every load with kept figures solves the network again anyway (`applyCache`, T-2560, T-4202), so the wait is the same.
- **What the player sees move**: when that load's calculation ends, lines through those cities shift by about 1%. Today the same shift came during play, at the 10-minute mark. It comes once either way.

## Edit time

- **City edits**: no change. The cities waiting are frozen and not recalculated.
- **Editing without a pause**: mostly as today. An edit already restarts the 10 minutes for every open city, so cities rarely drop then on master either.
- **What is left**: after a spell of 10 minutes or more without edits, fare and intercity edits redo the waiting cities at full detail until the first 2-minute pause. In the logs that is 1 city in 10 of the 15 drops and 6 to 11 in the other 5, with about 200 to 260 cities open in the large games. The same edit made just before the 10 minutes were up costs that much on master.
- **Why not drop them in that edit's own calculation**: the workers only tell a city edit from an intercity one after it is sent, and a city can only change detail between calculations. Reopening first would make every edit wait for it, make city edits recalculate those cities too, and suppress the edit's note (T-2180).
- The quiet recalculation is no larger than today's: today the drop leaves local results, so the next one already solves those clusters whole. After fare and intercity edits it is new, but only when cities are waiting.
- An edit made in the second or two while cities reopen waits for them, as today.

## What the player will see

Leaving the game running, or only looking around, no longer brings up "Calculating trips" for cities left behind, and lines no longer change riders by themselves. Two minutes after an edit, the quiet recalculation also puts those cities at low detail, with no notice. After an edit that took over 2 minutes to calculate, the notice goes away when its figures arrive. Going back to a city that is still waiting needs no calculation at all.

What stays: looking at a low-detail city or opening a new place shows the notice, and so does a drop because memory is over the budget. A loaded game with a city open at more detail than its save lists gets one quiet recalculation 2 minutes in.

No new in-game text.

## Not asked for

Nothing in the build. Seen on the way: the notice can read "Calculating trips in 1 cities…" (`StatusTag.tsx`).

## Readers (grep on master, 12-23)

- `levelFor`: demandAside.ts:674, 861; demandClientCache.ts:182; demandClientPacks.ts:188, 934; demandLodState.ts:226, 227, 247. All ask what a city should open at, so all stay.
- `levelPosted`: demandAside.ts:211, 605, 674; demandClientMemory.ts:285; demandClientPacks.ts:665, 935; demandClientSolve.ts:143; demandLodState.ts:71, 226, 247, 254; demandTrace.ts:103, 156. All ask what is open, so all stay.
- `lodApply`: demandLodState.ts:175, 192, 208. Only `refreshNow` is a new caller.
- `lodSoon`: demandClient.ts:291, 298, 301, 543, 697; demandClientPublish.ts:349; demandLodState.ts:220. Unchanged.
- `refreshNow`, `refreshSoon`, `localAt`, `localEdits`: demandClientPublish.ts:69-125, 365, 481-527; demandKept.test.ts:142-157.
- `covers`: demandClientSolve.ts:135; demandClientPublish.ts:319. Unchanged.
- `job.refresh`: demandWorkerPlan.ts:119, 244, 249, 377, 463; demandWorkerSolve.ts:642. `localable`: demandWorkerPlan.ts:227, 245, 348, 351, 418, 463.

## Deletes

- The `s.local?.length` condition in `solveDone`, and `!job.refresh` on `planJob`'s edit branch.
- The recalculation a city left alone caused by itself.

## Derived state

None stored. `leaving` is computed from the two existing sets. `refreshFor` is a version number that means nothing once another solve is sent.

## Production files

- trainworld/app/src/workers/demandLodState.ts#lodApply#leaving (leaving is new)
- trainworld/app/src/workers/demandClientPublish.ts#solveDone#refreshSoon#refreshNow
- trainworld/app/src/workers/demandClientSolve.ts#flush#onlyCoarser (onlyCoarser is new)
- trainworld/app/src/workers/demandWorkerPlan.ts#planJob
- trainworld/app/src/workers/demandKept.test.ts
- trainworld/docs/demand-runtime.md (levels of detail; the idle refresh)
- trainworld/DECISIONS.md (one line: cities left alone go to low detail with the quiet recalculation)
- trainworld/changelog/next.json

The level-of-detail rules themselves and the recent-builds check are no longer touched.

## Order and overlap

T-7552, T-7561, T-7607, then this. T-7561 changes demandWorkerPlan.ts, demandClientPublish.ts, demandClientSolve.ts and demand-runtime.md. T-7607 changes `planJob`, demandKept.test.ts and demand-runtime.md. t7481, t7460, t7596 and t7558 touch none of the code files; t7596 and t7460 also add to next.json.

## Checks (app logic row)

1. `npm run check --prefix trainworld/app`.
2. `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, with one new block on its page harness (this refresh broke before in T-7065 and takes minutes to see in a game):
   - a waiting city sends nothing by itself, and is sent at once over the budget;
   - after a whole solve with a city waiting, one solve goes, marked refresh, once the city is open again, with the notice off;
   - paused while it reopens, nothing goes until the game runs;
   - with another city gone fine meanwhile, an ordinary solve goes;
   - an edit ending at its local result restarts the 2 minutes.
3. One game run, about 20 minutes unattended: player-typical.save, Cores on Auto. Look at a second city until it is at full detail, go back, and leave the game 11 minutes after any refresh it owes: no `dm-pass`. Take one train off a line and leave it 5 minutes: the edit's calculation, one quiet one with that city going coarse in it, no "calculating" line during it, none after. If the city doesn't become a waiting one, report what held it instead of trying other saves.
4. `node trainworld/checks/gates.mjs --change fix`.

**Results on master still to record** (nothing was run for this plan): 1, 2 before the new block, and 4. For 3, master's behaviour is in the logs above but not on this save. The run needs no master twin, since the task's budget is one game run.

**Done** when 1 to 4 pass. Stop and report if the refresh with reopened cities ends holding local results, since it would then repeat every 2 minutes.

Changelog: one item, area `demand`, `--fix`.

## Size and builder

About 40 lines of code, plus about 40 of test. About 65 minutes for Claude Opus, the unattended run included (T-7065 took 30, T-7598 35, T-7606 73). Opus because a mistake here repeats quietly or drops a city from the figures.

**Is it worth it?** The notice alone, a few seconds about once in a long session, is minor. What justifies it is that lines stop changing by themselves, and that the second fault can keep the notice on for minutes on big saves. If only that second fault is wanted, it is one condition in `solveDone` (change 3 without the waiting cities) and can go in with T-7607.

VERDICT: simplest
