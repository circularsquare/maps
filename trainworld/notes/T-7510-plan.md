# T-7510 plan: why some openings calculate trips 50% slower

VERDICT: simplest

## Context

New York on one build (v0.5.0.5) took 150 or 187 s for trips in 1 of 8 openings, against 96-128 s, because one worker did most of the work.

**The cause is already gone on master: T-7336 fixed it (97f5d2e3f, landed 12-21 11:25 UTC).** The slow runs used v0.5.0.5, built about ten hours earlier (63ef9cf7f, 01:39 UTC). No game code is needed, only one confirming measurement and one line in the bench notes.

## Cause

**How work is given out:** it is fixed before each solve.
- `Holding` (`trainworld/app/src/workers/demandPlan.ts:38`) decides which workers hold a city and which of them solves each of the five periods.
- `splitPlan` (`demandClientSolve.ts:323`) copies that into the solve message.
- No worker takes work from another, so a solve lasts as long as its busiest worker.

**What happened in a slow opening:**
1. The bench opens a new game, then imports the save into the running page.
2. `stationsAhead` (`demandClientPacks.ts:229`) opens the save's cities before its lines arrive, with New York on all three workers.
3. In v0.5.0.5, `flush` waited only on `gameLoadArmed()`, which the later "loaded" message sets. If the packs opened first, it solved the old, empty game over the new cities, in about 40-140 ms.
4. `solveDone` could take those tiny times as New York's real cost and deal the cities again. New York then went to one worker just before the real solve.

### Sure, from code and records
- v0.5.0.5 has neither guard: its built JS has no `netOnItsWay`, and `flush` tests only the armed flag.
- Only openings with the extra solve were slow (`T-007-real-nyc`, 3 workers):

| Openings | Count | Slow |
|---|---|---|
| Before the fix, with the extra solve (3 solves) | 19 | 4 |
| Before the fix, without it (2 solves) | 7 | 0 |
| After T-7336 (1 solve) | 4, plus 4 of boblovespi's New York | 0 |

- The "before" records are compare-2026-12-211059, -220337, -220631 and laptop 230235 and 230318. The "after" record is compare-2026-12-211231. The head of 220631 is a different build (088900a47) with the same gap.
- Master closes both steps:
  - `flush` returns while `netOnItsWay()` (`demandClientSolve.ts:117`).
  - `solveDone` records costs and re-deals only for the network in hand (`demandClientPublish.ts:463`, T-7252).
- Trip figures did not change: 11,866,853 rail trips a day in slow and normal runs alike.

### Likely, not proven
- **The re-deal in step 4 is the link.** The run records don't keep who held New York. It fits, because saved costs of `nyc [1,1,1,0,0]` gave the same shape (notes/T-7252.md), and slow runs downloaded extra packs, which matches New York being copied again after the trips.
- **Why only 4 of 19:** the re-deal needs the busiest worker over 25% above even, which is timer noise on times this small.
- **The four fixed New York runs are weak evidence on seconds.** They would all be normal by luck about 4 times in 10. The solve count is the real evidence.

### Ruled out as direct causes
Cached packs, worker start order and message order don't enter the plan. The page works it out from trips, sizes and costs. They only decide whether the packs beat the network in step 3.

### Where sources disagree
- The task's "111 s, the others 18" is this PC's run. The laptop's was 160 / 39 / 24.
- T-7306 says the 3-solve runs are the slow ones. All 8 laptop runs had 3 solves and 7 were normal, so the extra solve is needed for a slow run but doesn't always cause one.
- T-6260's diagnosis blamed plans made from guesses. The planner gives the same answer for the same inputs, so the likelier fault is the inputs.

### Who met it
Mostly the bench. Opening a save from the menus reloads the page, and the armed flag already held the solve there (notes/T-7336.md). A player could meet it when a newer copy of the game on their account opened in place. Saves written with bad costs were a separate route to the same slowness, closed by T-7252.

## The rule

"No trips are calculated for a loading game until its own network arrives, and only a solve of the network in hand can change who holds what." Exceptions: none. Master already does this.

- **Memory:** no change. New York stays on three workers, as in the normal runs.
- **Trip figures:** no change.
- **Auto:** both guards apply whatever the worker count. Separately, a save with no recorded sizes keeps New York on one worker for its first load on Auto, by Anita's 12-06 choice. That is every such load, not an unlucky one, and it stays.
- **Not doing:** workers taking work from each other mid-solve. It needs every city in every worker and changes the round-by-round exchange, for a fault that is gone.

## Changes

- **Production files:** none.
- **`trainworld/notes/T-4025.md`, "Work" (line 70), one line:** "A New York run of a build from before T-7336 (v0.5.0.5 and older) with one more solve than its pair calculated the old game first, and about 1 in 5 of those is 50% slower: leave that pair out of the seconds." If v0.5.0.5 is the base of the next release comparison, a slow base run would make the new build look faster than it is.
- **Tests:** none new. `trainworld/checks/t3373-plan.mjs` already covers bad cost rows, and `perf_bench` already prints a changed `work.solves`.

## Verification

The orchestrator starts this through `bench_hold.ps1 -Cores 4`, after building master once:

1. `node trainworld/tools/perf_bench.mjs run <dist> --label t7510 --saves nyc --runs 4 --no-ledger`
2. `node trainworld/tools/perf_bench.mjs run <dist> --label t7510-auto --saves boblovespi-nyc-day489 --runs 2 --workers auto`

That is six openings, over the budget row's one run, because the fault is one in several. To spend less, take the first set from T-6260's planned session of master against v0.4.7.4.

Read each `artifacts/trainworld/perfbench/runs/t7510*.json`, not the median:
- **Pass:** `counts.solves` is 1 in every opening. In the first set the three busiest `threadsLoad` figures are also close together (normal is about 57 / 50 / 49, slow 111 / 20 / 20). In the Auto set, compare however many workers Auto started.
- **More than 1 solve:** `timeline.solves` shows what was sent before the network arrived. Find that caller of `dispatch` and put it behind `flush`'s guard.
- **One solve but uneven:** the cause above is incomplete. Add one count to `COUNTS` in `perf_bench.mjs`: the last solve's `s.plan` (holders and solver per city). Run again and stop with the result. New York on one worker points to the plan's inputs; on three, to the solve itself.

Then close T-7510: "Cause: the previous game was calculated first and its times misled the split; fixed by T-7336 and T-7252."

## Time

About 35 minutes, nearly all machine time:
- **Build:** about 10 (recent ones took 9-14).
- **Six openings:** about 20 (T-7306 did 16 in 53 minutes).
- **Note and reading:** about 5.

Similar bench agents took 13-44 minutes.

## Goals

- goals: none further away. T-7510 carries no goal.
- Performance 2 is still untrue, and T-6260 holds New York's load. Judge its "within 20%" on openings without the extra solve.

No questions for Anita.
