# T-7607 plan: an edit recalculates the cities it touches, and no others

Written 2026-12-23 from the code, and revised after notes/T-7607-check.md (PASS WITH FIXES; both fixes are in). Nothing was run. Code paths are under `trainworld/app/src/workers/` unless they start with `trainworld/`.

No goal is made less true. Both parts serve Performance goal 2 (calculating trips). This is a different fault from T-7621, in different functions, so one change doesn't fix both.

## Cause (both proved from the code)

**1. The wrong line is looked up.** An edit skips a line that only crosses a city: 3 stops or fewer in the city's part of the network, and running on past it. `viewDiff` (demandView.ts) finds a value's line by dividing by 3 for trains per hour and by 6 for run times. There are now 5 periods, so the right numbers are 5 and 10. The formula for service span is right.

What that does today:
- A change to a line that only crosses a city usually still counts, so that city is recalculated for nothing.
- A change to a line that really serves a city can be skipped, when the wrong lookup lands on a crossing line. That city keeps its old figures until the quiet recalculation about 2 minutes later.
- It can differ by period on one line. That was step 1 of the lost trips in T-7598, whose result is now prevented.

A line's wait factor for uneven gaps (`gaps`, T-4514) was added later in the same layout as span, and was never added to the skip. It follows from trains the same way, so a train change on a crossing line would still count through it.

**2. A later edit can recalculate 5 periods, not 1.** `setOn` (T-7598) remembers the whole cluster's signature per period from when a city was last set up. An edit in city A changes that signature. City B's next edit then drops every period A's edit changed, even if nothing in B's own part of the network moved.

## Which way waits move

- Part 1: mostly shorter, since fewer cities count as touched. Longer only where a touched city was wrongly skipped, and that wait is right. Not measured.
- Part 2: shorter or the same, never longer.
- **Part 2 helps a narrow case**: a train change in one city, within about 2 minutes of an edit in another city of the same cluster whose lines don't reach the first. An edit that adds or moves a stop recalculates all 5 periods of the cities it reaches either way, since the sim drops them all for a changed layout.
- It is still worth doing: about 20 lines, no new state, and for that edit the local calculation covers 1 period instead of up to 5. If it grows past that, land part 1 alone and close the task.

## Simplest model and invariant

**A city is recalculated for a period exactly when that period's inputs changed in the city's own view.**

- Part 1: the lookup uses `PERIODS.length` and `TIMES_PER_STOP` from `game/periods.ts`, the constants the arrays are built with. No other stale 3 or 6 was found in `demand*.ts`.
- Part 2: `setOn` holds the view the population was last set up on, instead of the cluster's signatures. `keptIn` asks whether that view and the new one have the same signature for the period.
- The signature comes from the one calculation that exists: the per-period part of `subNetwork` (demandClusters.ts) becomes a function of a network, used for clusters and views alike. It covers everything the sim's `same_periods` compares and more, so an equal signature always means the sim keeps the period.
- Track rule rows: 0 added, 0 removed.

**Why nothing simpler works**
- Reusing `cityOn` (the view a city is solved on) and deleting `setOn`: `cityOn` is dropped at set-up and comes back only when the solve ends, so an edit stopped by the next one would lose the periods it had kept.
- Comparing with the tolerances of `sameView`: the sim compares exactly. That mismatch is what lost the trips in T-7598.

## Changes

1. `demandView.ts` `viewDiff`: the two divisors from the constants, and `gaps` looked up as span is. The comment on `FEW_STOPS` says the quiet recalculation brings these lines in (it still says a whole solve follows every edit, untrue since T-2188).
2. `demandClusters.ts` `periodSigs` (new), taken out of `subNetwork`, which calls it. Cluster signatures must come out unchanged, since cached figures depend on them.
3. `demandWorkerState.ts` `setOn`, `keptIn`: as above.
   - The `heldQ` test against the cluster's signature stays. It covers fares and everything outside the view.
   - A market population about to be set up is never kept by this test. Edits and refines never set one up here.
   - Signatures are worked out only when asked, for populations about to be set up, and once per view within a call (a local map). A city's commute and outings share a view, and the test runs once per period, so without it a view would be hashed up to 10 times.
4. `demandWorkerTools.ts` `setUpPops`: stores the view.
5. `keptOf` (in `demandWorkerPlan.ts` `planJob`) also takes the cities about to be set up. On the path with one worker and no split, every caller that runs before set-up passes the cities it is about to solve:
   - `freshShare` and the dev log in `planJob`, so the share that decides between a local and a whole calculation is right;
   - both places in `setupWork`, so the progress bar counts the periods really solved;
   - `runEditLocal` in `demandWorkerSolve.ts`. This closes T-7598's leftover, where a dropped period sent its first result from old figures and was solved again at the next edit.
   - Under the split nothing changes: the workers' agreement already asked with the cities.

**The one thing to get right**: the signature hashes the arrays exactly as they are sent to the sim. Never sort, round or renumber them first. A signature that is equal where the sim sees a difference loses trips again.

## Readers (grep on master, 12-23)

- `viewDiff`, `sameView`: demandShown.ts:9, 126, 146, 156, 161, 318; demandWorkerAside.ts:7, 111, 131, 155; demandWorkerPlan.ts:7, 347, 441, 473. All want the corrected answer. Owner demandView.ts.
- `setOn`: demandWorkerState.ts:316, 326; demandWorkerTools.ts:76; demandKept.test.ts:21, 33, 34, 37. Written only in `setUpPops`.
- `keptIn`: demandWorkerPlan.ts:248, 258, 344; demandWorkerAside.ts:191 (nothing to set up, so no change); demandKept.test.ts.
- `keptOf`: demandWorkerPlan.ts:393, 486, 594, 604; demandWorkerSolve.ts:329, 407, 488; demandWorkerTools.ts:381 (after set-up, right as it is). 393, 486, 488, 594 and 604 run before set-up and pass the cities. 407 has none to pass, and 329 runs only under the split.
- `psig`: still the cluster's everywhere else (`heldQ`, `heldOn`, `noiseOk`).

## Deletes

- The 3 and the 6 in `viewDiff`.
- `setOn`'s copy of the cluster's signatures.
- The per-period signature code inside `subNetwork` (moved, not copied).

## What the player will see

After a train change, "Calculating trips" is mostly shorter, because cities the line only passes through are left out. A city whose own line changed no longer sometimes keeps old figures for 2 minutes. Changing trains in one city and then in another nearby recalculates only the period changed. Finished figures after the quiet recalculation are the same as now. No new in-game text.

## Not asked for

Nothing.

## Edit time

- Part 1 adds nothing.
- Part 2 hashes two views for each touched city, once each, over arrays `sameView` already walks for the same cities. No whole-world scan and no work per line of the save.

## Derived state

`setOn` stays, holding a view instead of signatures, written at the one place a population is set up. It is needed because the sim compares each set-up with the one before.

## Production files

- trainworld/app/src/workers/demandView.ts#viewDiff
- trainworld/app/src/workers/demandClusters.ts#subNetwork#periodSigs (periodSigs is new)
- trainworld/app/src/workers/demandWorkerState.ts#setOn#keptIn
- trainworld/app/src/workers/demandWorkerTools.ts#setUpPops
- trainworld/app/src/workers/demandWorkerPlan.ts#planJob#setupWork
- trainworld/app/src/workers/demandWorkerSolve.ts#runEditLocal
- trainworld/app/src/workers/demandKept.test.ts
- trainworld/docs/demand-runtime.md (the paragraph that names `setOn`)

## Overlap

- t7481, t7460, t7596, t7558: none of these files. t7603 has landed and its tree is gone.
- **t7561** changes demandWorkerPlan.ts, demandWorkerSolve.ts (`runEditLocal`), demandWorkerState.ts, demandWorkerTools.ts and demand-runtime.md. It doesn't change `keptIn`, `setOn` or `setUpPops`. 
- **Order**: T-7552, T-7561, this, then T-7621, which also edits `planJob`, demandKept.test.ts and demand-runtime.md.

## Checks

App logic row, plus the figure diff the orchestrator runs at landing for changes to trip figures. `edit-work.mjs` counts only the track worker, so it says nothing about this change.

1. `npm run check --prefix trainworld/app`.
2. `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`.
   - The existing "what is kept" block gets views in its setup. Its three expected results don't change.
   - New: a period moved elsewhere in the cluster but not in the city's view is kept; one moved in the view is not.
   - New: in a view with a crossing line and a served line, a change to trains, run times, span or gaps in any of the 5 periods counts for the served line and not for the crossing one. Worth a test because this broke silently when the periods went from 3 to 5.
3. One game run in the tree: player-typical.save, Cores on Auto, the way T-7598 did it (notes/T-7598.md). Read the periods kept and the populations touched from the worker's log.
   - Line 45, morning, 3 trains fewer.
   - Then a midday train change of more than 5% on a line in the same cluster that isn't in line 45's cities.
   - Then line 45, morning, 3 fewer again, all within 2 minutes.
   - Expected: the last edit solves 1 period, rail trips stay near 7.29 million and no city's rail share is 0.
   - Line 48, the one T-7598 changed, may run through those cities. If it does, 2 periods is the right answer for it. If the save has no such line, report that and rely on the test.
4. `node trainworld/checks/gates.mjs --change fix`.

At landing the orchestrator runs one figure diff on the real NYC save. Finished figures should match master's. Local ones may differ where a city is now counted or skipped.

**Results on master**: the game run's are in notes/T-7598.md for its own three edits (2 periods, 7,292,285 trips a day). Still to record: 1, 2 before the new cases, and 4.

**Done** when 1 to 4 pass. Stop and report if any period comes out empty after an edit.

Changelog: one item, area `performance`, trips calculated faster after a train change, only if the game run shows fewer cities or periods than master would solve.

## Size and builder

About 40 lines of code plus the tests. About 45 minutes for Claude Opus (T-7598 took 35 in the same functions, T-7606 73). Opus because a wrong answer here is a quiet loss of trips.

VERDICT: simplest
