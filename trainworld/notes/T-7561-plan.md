# T-7561 plan: an edit's trips are dealt evenly between the workers that hold the city

This comes from reading the code and the stored record. No game was run. Paths are under `trainworld/app/src/workers/` unless they start otherwise.

I ran one shell command (a file size and a `git log`), against my read-only brief. It changed nothing.

## Can it still happen on master? Yes, with 2 workers and with 3

**Cause:**
- The planner (`demandPlan.ts` `laid`, then `dealPeriods`) balances a **whole** calculation, which is New York plus the regional market. The worker without the market gets more of New York's five periods to make up for it.
- A city edit leaves the market frozen and calculates New York alone (`demandWorkerPlan.ts` `agreeSplit`, `agreedEnds`). The make-up then becomes the imbalance.
- The record fits this. In 0.5.0.6 the load was even (68.8 and 67.5 s) and the edit was not (56.6 and 27.2 s). The edit was one calculation of 5 periods with no whole one after it (`work.edit`: 1 solve, 5 periods, 10 units, two per period).

**T-7265 didn't touch this.** It changed when Auto may copy a city, not how periods are dealt. With a picked count it changes nothing: `shareCapped` is false, so `capped` is false. Tonight's 2-worker runs therefore use 0.5.0.6's dealing rule.

Worked out from the times in boblovespi's day 489 save (the rows in `t5453-split-balance.mjs`, small zones left out):

| Workers | Whole calculation, busiest | City edit now | City edit dealt evenly |
|---|---|---|---|
| 2 | 58.8 of 114.7 s | 58.8 / 15.7 | 38.0 / 36.5 |
| 3 | 40.2 of 114.7 s | 38.0 / 36.5 / 0 | the same |

With 3 workers New York is on two of them. This save splits evenly there by luck, and another may not. The third worker stays idle, and using it would need another copy of New York, so this plan leaves it.

## What still stands in the measurement
- **0.5.0.6's 57/27 stands.** It needs no comparison with 0.4.7.4, and it was seen twice: the untimed opening in the same record read 56.8/28.7.
- **0.4.7.4's 43/42 stands as a split.** Its untimed opening read 44.2/44.0. These are the trip workers' own processor times, and they draw no map.
- **The 48 s wait is weak.** A page with no map competes less for the processor, and its untimed opening took 61 s. "19 s slower" is not a safe figure.
- The split explains at most about 15 of those 19 s.

## Tonight's comparison
Read `res.base.nyc[*].cpu.editThreads` and `res.head.nyc[*].cpu.editThreads` in the compare's JSON, first two numbers. The printed report doesn't show them.
- I expect 0.5.1 near 57/27.
- **If 0.5.1's two are within 10% of each other in every run, close the task.** My reading is then wrong.

## Gain at best
- **About 21% of the wait after a city edit on New York with 2 workers:** 14 of 67 s (56.6 down to about 42.7, since periods can't be cut). In the slower untimed opening it is 16%.
- That puts the wait near 53 s, within the task's 20% of 0.4.7.4 if the 48 s holds.
- An edit that recalculates only some periods, such as a train count, can gain more or nothing, depending on where those periods sit.
- Loads, fare changes and other whole calculations: no change.

## Simplest model
**Rule: the periods an edit calculates locally are dealt evenly over the workers that already hold the city. A whole calculation uses the planner's deal.**

Two simpler models were rejected:
- **Always split New York evenly (about 2 lines).** The market's worker then has 76.7 s instead of 58.8 at each load, about 30% more on the busiest worker. That works against goal P2.
- **Also copy the market to both workers.** This is even everywhere, as in 0.4.7.4, but costs about 130 MB by the save's own figure. Memory must not grow.

**Why moving a period is safe:** only periods this edit recalculates move, and they end marked `LOCAL`. Every whole calculation redoes `LOCAL` periods anyway, so going back to the planner's deal costs no extra work. Sums are exact, so figures don't depend on which worker did a period.

## Changes
1. **`demandPlan.ts`**
   - New pure `evenOut(zones, need)`. It starts from where the periods are and moves one from the busiest worker to another holder while that shortens the busiest.
   - It never empties a holder, so questions still go to the same workers. With one period to do, nothing moves.
   - `Holding` keeps `now`, the zones whose periods sit off the planner's deal. `applyPlan`, `shrinkPlan`, `redeal` and `drop` clear it.
2. **`demandProtocol.ts`**
   - `SplitPlan.cities[]` gets `now?`, beside `solver`.
   - The worker's `plan` message gets `now`, the full list after this solve.
   - `ClusterFacts.edit.ms` becomes per zone instead of one sum. This is the existing cost model (`passMs`), already exchanged between workers.
3. **`demandWorkerPlan.ts`**
   - `prepareJob` starts from `now ?? solver`.
   - After `agreeSplit` decides, every worker runs `evenOut` on the touched zones' periods that aren't kept, then updates `solverByCity` and `popMask`. Everything later reads through those two. A zone with an unknown time isn't moved.
   - Clusters calculated whole with no local stage go back to `solver` in `planJob`. A worker holding none of the cluster does this too.
   - `intact` must require the exact set of periods, as `same` does. Today a worker holding one period too many passes, and questions about the city would then come back empty.
4. **`demandWorkerSolve.ts`**: at the end of `runEditLocal`, when a whole calculation follows, its clusters go back to `solver`.
5. **`demandWorkerTools.ts` `localSolve`**
   - Forget every period not kept here, including those moved away. Today's `hl.solvesQ` condition would leave them counted twice.
   - Time its passes with `addPass`. Otherwise a moved period has no time on its new worker, and the next intercity edit wrongly gets a local stage first.
6. **`demandClientSolve.ts`**: `splitPlan` sends `now`, and the `plan` message stores it.
7. **`trainworld/tools/perf_bench.mjs`**: `editCounts` gets `busiestShare` (below).
8. **`trainworld/docs/demand-runtime.md`**, "Split zones and the holding plan": the rule above, in two sentences.

**Deletes:** the single summed `ms` in the facts and the `hl.solvesQ` exception in `localSolve`. It is a net addition of about 80 lines.

**Risk:** a message that arrives after a newer edit leaves the page with an old `now`. The exact-set test then makes the workers recalculate those periods: slower once, never wrong.

## The count to check
**`busiestShare`: the busiest worker's share of the city's period times**, from the save's own `demandCosts` and where each period sits after the edit. It is arithmetic, so a busy machine doesn't move it.
- Day 489, 2 workers: 79% now, 51% after.
- The bench's New York should read about two thirds now and close to half after.
- `work.edit.periodsSolved` must stay 5 and `solves` 1.

## Tests
- `trainworld/checks/t5453-split-balance.mjs`, new cases on the day 489 rows:
  - 2 workers go from 79% to at most 52%, and the planner's own deal is unchanged.
  - One period to do moves nothing, no holder is emptied, and an unknown time moves nothing.
- One game run on New York with 2 workers, tree against master: remove a stop, change a train count, change the fares, then wait for the idle refresh.
  - Every line's riders and the rail total are identical after each step.
  - A click on a New York station answers after each step.
- `trainworld/checks/t3373-plan.mjs` passes unchanged.

## Landing: one, after 0.5.1
- **Bench:** `compare` master against the tree, `--saves nyc --workers 2 --pairs 2`.
- **Land only if:**
  - `busiestShare` falls as above and rail trips are identical.
  - The load's top two threads are unchanged within the spread.
  - `mem.demandWasmSum` is not above master's by more than one 32 MB step. The market's worker takes on one more New York period, so this is the number to watch.
- **Minutes:** build 40, review 10, bench and landing 40. About 90 in all. Opus, since a wrong period map would be quiet.

## What the player will see
A shorter wait after an edit in a big city on 2 workers. There is no new setting and no in-game text.

Changelog, area performance: "Trips are calculated faster after an edit in a big city on computers with few cores".

## For the orchestrator
`notes/handoff.md` line 23 records Anita's answer "calculation speed set aside". Check that this task still has its place after 0.5.1.

## Production files
- `trainworld/app/src/workers/demandPlan.ts`
- `trainworld/app/src/workers/demandProtocol.ts`
- `trainworld/app/src/workers/demandWorkerPlan.ts`
- `trainworld/app/src/workers/demandWorkerSolve.ts`
- `trainworld/app/src/workers/demandWorkerTools.ts`
- `trainworld/app/src/workers/demandClientSolve.ts`
- `trainworld/tools/perf_bench.mjs`
- `trainworld/checks/t5453-split-balance.mjs`
- `trainworld/docs/demand-runtime.md`

VERDICT: PASS - simplest that evens out edits without slowing loads or adding memory. It is on the edge: about 80 lines and a second period map for about a fifth of one wait, so build it only if tonight's `editThreads` still show the gap.
