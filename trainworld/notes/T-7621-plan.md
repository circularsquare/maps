# T-7621 plan: a game nobody touches doesn't recalculate

Written 2026-12-23 from the code and from diagnostics already on disk (151 files, 113 sessions with trip calculations). Nothing was run. Code paths are under `trainworld/app/src/workers/` unless they start with `trainworld/`.

**No goal is made less true.** Performance goal 2 is the one to watch (see "Loads").
**One departure to tell Anita about**: her rule that every zone left alone goes to low detail stays (DECISIONS, 2026-11-03, T-1222), but the change waits for the next quiet recalculation instead of happening at exactly 10 minutes.

## Cause

**Proved: a city going to low detail sends an ordinary calculation, with the notice, when nothing was edited.**
- `lodCheck` runs every 30 s. A zone not looked at for 10 minutes is dropped by `planFine`, `lodApply` opens it again coarse, `covers` is then false, and `flush` sends a normal solve.
- The logs have 15 such calculations with no edit and nothing newly opened. 10 have a "calculating" line, lasting 0.4 to 7.4 s. The other 5 have no such line within 1.5 s. Clearest: session f7d6506f, 767 s after the last edit, Wuhan goes coarse, notice for 7.4 s.

**Two things are wrong, not one: the notice shows, and the figures move.**
- Low detail uses fewer samples. On all of Tokyo (notes/T-4086.md) lines move by 0.9% in the middle case and 6.6% at worst, large stations by 2.1% and 21%. The total hardly moves (about 0.003%).
- Hiding the notice alone would leave lines changing riders and money by themselves.

**Not supported: "about every 2 minutes".**
- A load stamps every fine zone with the same time, so a truly untouched game gets one such calculation about 10 minutes in, then none. Repeats only echo, 10 minutes later, cities the player looked at one by one.
- One session of 113 had two about 2 minutes apart (13cd620d, 124 s).
- The only 2-minute timer is the quiet recalculation after an edit (`REFRESH_IDLE_MS`). It ran once per batch of edits in all 29 cases, without the notice, and never repeated.
- Other sources with nothing edited: looking at a coarse city (18), or panning to a place not open yet (84, loads included). Those are the player's doing and stay.
- What would settle it: a diagnostics download from a game that shows it. The lines `dm-pass`, `dm-level` and `dm-tag` are already recorded.

**A second fault that keeps the notice on for minutes (read in the code, not seen in a log since T-7065).**
- `solveDone` restarts the 2-minute wait only for a level change, not for an edit that ended at its local result.
- If that edit took over 2 minutes, the quiet recalculation starts at once, before the edit's own figures are published. They then never clear the notice, which stays for the whole recalculation.
- Before T-7065 the same race showed after level changes, for 261 s, 307 s and up to 820 s. That may be the notice people remember.

## Simplest model and invariant

**Nothing is recalculated only because time passed. A zone left alone goes coarse in the quiet recalculation an edit already owes, and a game that owes none leaves its zones as they are.**

- `planFine` gets one more input, `leave`: whether zones left alone may go now. It is true only when the quiet recalculation is due. The memory budget's drops, the held zones and the last two builds' zones work as today.
- The wanted set therefore always equals what is open, so the save's list of fine zones and the cached figures' key keep matching with no change.
- Track rule rows: 0 added, 0 removed.

**Why nothing simpler works**
- Sending the calculation quietly (about 10 lines): the figures still move.
- Never going coarse by time: reverses her decision, and big saves load slower (Tokyo loaded 40 to 63% faster coarse).

## Changes

1. `demandLod.ts` `LodInput`, `planFine`: the new `leave` input. Without it the 10-minute test drops nothing.
2. `demandLodState.ts` `lodCheck`: takes `leave`, off by default, and can be called by the publisher. The 30 s tick, clicks and edits call it without.
3. `demandLodState.ts` `onlyCoarser` (new): true when a solve's zones and markets are the ones wanted now, and the only difference is zones that went from fine to coarse.
4. `demandClientPublish.ts` `refreshNow`: once its present conditions pass, it runs the level check with `leave`.
   - If everything the solve needs is still open, it dispatches as today.
   - If zones are opening again, it notes the solve in hand (`refreshFor`, new) and sets its timer again. It must never dispatch with a zone missing: `reopen` takes the zone out of `opened`, and a solve covers only what is open.
5. `demandClientSolve.ts` `flush`, last step: when `refreshFor` is the solve in hand and `onlyCoarser` holds, it dispatches as the quiet refresh. Otherwise (the player selected a coarse city meanwhile) it dispatches as today and the refresh comes 2 minutes later. Any dispatch replaces the solve in hand, so `refreshFor` needs no clearing.
6. `demandWorkerPlan.ts` `planJob`: a refresh is never `localable`. Otherwise the reopened zones would be solved alone against frozen loads (T-1609), which leaves local figures and owes another refresh. The separate `!job.refresh` on the edit branch then goes.
7. `demandClientPublish.ts` `solveDone`: `localAt` is set whenever a solve leaves a local result, whichever kind.

## Readers (grep on master, 12-23)

- `planFine`: demandLodState.ts:201 and trainworld/checks/recent-builds-lod.mjs (12, 40-57, 103). Owner demandLod.ts.
- `LEFT_ALONE_MS`: demandLod.ts:105, demandLodState.ts:204, recent-builds-lod.mjs.
- `lodCheck`: demandLodState.ts:107, 108. Everything else goes through `lodSoon`: demandClient.ts:298, 301, 543, 697; demandClientPublish.ts:349; demandLodState.ts:220.
- `fine`, through `levelFor` and `reportDemandFine`: demandLodState.ts only. The save's list and `demandClientCache.ts`'s key read the result and don't change.
- `refreshNow`, `localAt`, `localEdits`: demandClientPublish.ts only (69-125, 365, 481-527), plus demandKept.test.ts:142-157.
- `dispatch(`: demandClientSolve.ts:125, 135, 327; demandClientPublish.ts:527; demandClientMemory.ts:333. Only 135 and 527 change.
- `job.refresh` in the worker: demandWorkerPlan.ts:119, 244, 249, 377, 463; demandWorkerSolve.ts:642.
- `localable`: demandWorkerPlan.ts:227, 245, 348, 351, 418, 463.

## Deletes

- The `s.local?.length` condition in `solveDone`.
- The `!job.refresh` test on `planJob`'s edit branch.
- The recalculation a zone left alone caused by itself.

## What the player will see

Leaving the game running, or only looking around, no longer brings up "Calculating trips" for cities left behind, and lines no longer change riders by themselves. After an edit, the quiet recalculation 2 minutes later also puts the cities left alone at low detail, with no notice. After an edit that took more than 2 minutes to calculate, the notice goes away when its figures arrive. Looking at a low-detail city, or opening a new place, still shows the notice.

What stays: if the open cities are over the memory budget, one is still dropped at once with the notice. That is mostly in the same calculation as a city the player just looked at, or once about 5 minutes after loading a save made on a machine with more memory.

No new in-game text.

## Not asked for

Nothing in the build. Seen on the way: `StatusTag.tsx` can read "Calculating trips in 1 cities…" (in two of the logs, and still possible on master).

## Edit time

- No edit gains work. The level check runs inside a timer that already exists, over the open zones.
- The quiet recalculation solves every period of a cluster with a zone going coarse. Today the separate calculation leaves those periods local, so the next refresh solves them anyway.
- An edit made in the few seconds while zones reopen waits for them, as it does today at the 10-minute mark.
- **Cost**: someone who edits without ever pausing 2 minutes keeps more cities at full detail, up to the memory budget, so an edit that recalculates a whole region can take longer there. Not measured.

## Loads

A save made after a long look around with no edits lists more full-detail cities than today, so it can load slower, within the budget. After an edit and a 2-minute pause the list is as today. The bench saves carry their own lists, so their loads don't change.

## Derived state

None. `refreshFor` names the solve in hand and means nothing once another is sent.

## Production files

- trainworld/app/src/workers/demandLod.ts#LodInput#planFine
- trainworld/app/src/workers/demandLodState.ts#lodCheck#onlyCoarser (onlyCoarser is new)
- trainworld/app/src/workers/demandClientPublish.ts#solveDone#refreshNow
- trainworld/app/src/workers/demandClientSolve.ts#flush
- trainworld/app/src/workers/demandWorkerPlan.ts#planJob
- trainworld/app/src/workers/demandKept.test.ts
- trainworld/checks/recent-builds-lod.mjs
- trainworld/docs/demand-runtime.md (levels of detail; the idle refresh)
- trainworld/DECISIONS.md (one line: zones left alone go coarse with the quiet recalculation)

## Overlap

- t7481, t7460, t7596, t7558: none of these files. t7603 has landed and its tree is gone.
- **t7561** changes demandWorkerPlan.ts (`agreeSplit`, `planJob`), demandClientPublish.ts, demandClientSolve.ts and demand-runtime.md. Start this after it lands or is dropped.
- T-7607 edits demandWorkerPlan.ts `planJob` and demandKept.test.ts too. Build them one after the other, in either order.

## Checks (app logic row)

1. `npm run check --prefix trainworld/app`.
2. `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, with one new block on its page harness. This refresh has broken before (T-7065) and takes minutes to see in a game. It shows:
   - a due refresh with a zone left alone sends one solve, marked refresh, after the zone is open again, and the notice stays off;
   - with a zone also gone fine, an ordinary solve goes instead;
   - an edit ending at its local result restarts the 2-minute wait.
3. `node trainworld/checks/recent-builds-lod.mjs`: its calls pass `leave` on, and every expected result stays. Add one case: with `leave` off, nothing goes for being left alone.
4. One game run, about 15 minutes unattended: player-typical.save, Cores on Auto. Leave it 11 minutes after the load and any refresh it owes: no `dm-pass`. Then take one train off a line and leave it 3 minutes: the edit's calculation, then one quiet one with zones going coarse in it, no "calculating" line during it, and none after. If no zone goes coarse, report which zones were held instead of trying other saves.
5. `node trainworld/checks/gates.mjs --change fix`.

**Done** when 1 to 5 pass. Stop and report if the refresh with reopened zones still ends holding local figures (it would then repeat every 2 minutes).

Changelog: one fix item.

## Size and builder

About 45 lines of code plus the test. About 60 minutes for Claude Opus, the unattended run included (T-7065 took 30, T-7598 35, T-7606 73). Opus because a mistake here repeats quietly or drops a city from the figures.

VERDICT: simplest
