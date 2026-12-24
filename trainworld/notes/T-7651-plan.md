# T-7651 plan: an edit's first part is weighed with everything it calculates

Cause and counts: notes/T-7651.md. Line numbers are tree t7621's `demandWorkerPlan.ts` as of 2026-12-24 07:30 (its changes are not landed yet); build after it lands. Nothing was built for this plan.

## Rule

**After an edit, the cities it touched are calculated first only when all of that first part is under 35% of what has to be recalculated.** "All of it" is the touched cities plus the long trips near the edit (the market window).

Exceptions, both as today:
- A small edit that ends with its first part (a "city edit", T-2188) always calculates it, whatever the share. Keep: it opens no window and nothing follows it.
- When a pass has never been timed (right after a city changes detail level), the first part goes ahead. Keep.

## Cause

`localSolve` calculates the touched cities, and beside them the window. Three places work out what that is, and each lists only the cities:
- `agreeSplit`'s `decide` (lines 288-293): the share, with 2 or more workers.
- `freshShare` (407-420): the share with 1 worker.
- `localExp` (566): the expected time.

On Arab Homeland that made 15% of about 70%, and 703 s where 44 and 121 were expected.

## Simplest model

**One record of an edit's first part, one function that lists its work.** `EditInfo` already holds the touched populations (`fresh`) and the window. The plan adds the window's share to it and one function:

`localParts(e)`: each touched population with weight 1, and the market with the window's share of its passes.

The share, the expected time and the solve all read this record. Nothing else says what a first part consists of.

Simpler models, and why not:
- **Count the window as the whole market** (no Rust). On the Asia save all 16 local-first edits of 56 would go whole; the real share turns none.
- **No first part for any edit that needs a whole calculation**, and delete the window (T-1735). That is the simplest code. On the Asia save the same 16 edits lose their early figures, though their first part is 10 to 26% of the work; on New York and the typical save no sampled edit has a first part of this kind any more. Not proposed here, because it removes something players of big saves have. The orchestrator may want to weigh it: it would delete far more than this adds.

## Changes

1. **One `editOf(c)` in demandWorkerPlan.ts** works out the touched populations, the frozen market, the changed stations, whether the edit is intercity, and the window. Today the same expressions stand three times: `factsOf` (253-262), the agreed branch (469-476) and the one-worker branch (481-505). All three call it. This is a net deletion.
2. **The window's share**, new in Rust: `IntercityApi.window_share(st_mask, reach, share, floor)`. The stations read by zones that have a changed station, or the window's budget (9% or 800) if that is more and the edit has a reach, over the stations the market searches; never over 1. `refresh_window` takes its budget and its station lists from the same helper, so the two can't differ. It reads the access lists the held market already has. No graph is built and no route is searched.
3. **`localParts(e)`** beside `passPrior` in demandWorkerState.ts. The window makes 4 passes a period (1 for the old loads, 1 fresh, 2 crowding rounds) and a whole calculation makes 4 (`rounds + 1`), so its weight is the share times 4 over `rounds + 1`. The 2 crowding rounds become one named constant that `localSolve` uses too (today a bare `2`, demandWorkerTools.ts line 581).
4. **The share**: the facts each worker sends gain `win`, the window's ms per period, from the worker that solves the market in that period. `decide` adds it to what the edit takes. `freshShare` sums `localParts` instead of the touched cities. `decide`'s arithmetic becomes a plain function, `localShare`, so a test can call it.
5. **The expected time**: `localExp` returns the early and the late piece of a period instead of one number that two callers split by rounds. The window is all in the late piece, on the worker that solves the market that period.
6. docs/demand-runtime.md: the T-3512 sentence says what the 35% counts.

`evenOut` (T-7561) doesn't change: it deals the cities' periods between workers. An edit that still goes local first has a small window.

## How many edits change

Counted natively on master with `artifacts/trainworld/scratch/t7651/switch.mjs`: lines picked evenly through the save; for each, one more train, the middle station removed, the line deleted, and the line added (the deletion read backwards).

| save | edits | city edits | already whole at once | local first today | turn whole |
|---|---|---|---|---|---|
| typical (50 lines) | 100 | 56 | 44 | 0 | **0** |
| New York (89 lines, boblovespi day 489) | 80 | 40 | 40 | 0 | **0** |
| Asia day 633 (275 lines) | 56 | 40 | 0 | 16 | **0** (10% to 26%) |
| Arab Homeland (331 lines) | 47 | 27 | 0 | 20 | **8** (24% -> 63-69%) |

So ordinary players lose nothing. In New York and the typical save the touched cities alone are already over 35%. No extra limit is needed.

The real New York save (`T-007-real-nyc`) keeps no pass times, so it was not counted. T-3512 measured its touched cities at 46 to 82%, which is whole at once already.

How good the share is: for the diagnosed kind of edit it says 55%. The counted window did 56% of the market's station search and 66% of its instructions. It is low by up to a fifth. The nearest edit that stays local is at 30% (Arab Homeland), and would be at 33% with the window a fifth dearer.

## What the player will see

On a very big save, a large edit goes straight to calculating everything, and the final figures come sooner: about 40% off the wait on Arab Homeland (703 of about 1,690 s, partly expected times).

**What gets worse:** for those edits the edited line's own figures no longer show ahead of the rest. They show with the whole calculation's first figures, after its first three rounds of a period. How much later that is was not measured. The time left shown at the start of an edit goes up where a window opens, because it was too low.

No new text. Changelog: one item (fix, performance).

## Edit time

One pass over the held market's access lists per edit that opens a window, on the worker that holds the market, before the plan is agreed. `zones_at` makes the same pass today when the window is set up. Nothing per line, no preview or trial.

## Derived state

None. The share is worked out once per edit and lives in the edit's own record.

## Goals

Performance 2 (calculating trips within 20% of 0.4.7): nearer on big saves, unchanged on others. None further away.

## Production files

- trainworld/sim/src/demand/intercity/setup.rs
- trainworld/sim/src/demand/intercity/exports.rs
- trainworld/sim/src/demand/intercity/tests.rs
- trainworld/app/src/workers/demandProtocol.ts
- trainworld/app/src/workers/demandWorkerNet.ts
- trainworld/app/src/workers/demandWorkerState.ts
- trainworld/app/src/workers/demandWorkerPlan.ts
- trainworld/app/src/workers/demandWorkerTools.ts
- trainworld/app/src/workers/demandWorkerSolve.ts
- trainworld/app/src/workers/demandKept.test.ts
- trainworld/docs/demand-runtime.md

## Overlap with t7621

- **demandWorkerPlan.ts 253-262** (`factsOf`): t7621 takes the `if (!job.refresh)` off and moves these lines out one level. This plan replaces them with the call.
- **demandWorkerPlan.ts 478**: t7621 turns `else if (localable && !job.refresh)` into `else if (localable)`. This plan rewrites the branch under it (479-506).
- **demandWorkerPlan.ts 361** (`localable`): t7621 only. This plan relies on it: a quiet recalculation never has a first part.
- demandKept.test.ts and demand-runtime.md: both add to them, in different places.
- `flush` and demandClientPublish.ts: t7621 only.

## Budget and proof

Row: **App logic**, plus `agent_cargo.py test --demand` for the Rust function. No benchmark by the builder.

It is done when:
1. A Rust test shows `window_share` equal to the stations the window's zones really read over those searched, on an existing window fixture whose marked zones exceed the budget, and equal to the budget's share where they don't.
2. `demandKept.test.ts` calls `localShare` with the counts above: Arab 24% of cities with a 55% window goes whole; Asia 8% with a 24% window stays local; the same Arab numbers with no window stay local.
3. `switch.mjs` run on the tree (`V.m` in count.mjs pointed at it) gives the table's last column again: 0, 0, 0 and 8, with the share read from the new function. The script stays in scratch.
4. One game run on the typical save: delete line 41 (the Tokaido Shinkansen). The worker's console line gives the share with the window, 74% -> 100%, and no first part runs. The line's figures after the final equal master's.
5. Typecheck and `gates.mjs --change fix`.

For the orchestrator, once, when a benchmark is next run on Arab Homeland: the same station removal shows no first part (`of: [0, 20]` pieces per worker, where it was `[10, 20]`). This is a count; the seconds aren't judged.

## Size

One landing, one builder. The merge in change 1 is where a mistake would be quiet: with 2 or more workers the edit is agreed between them, with 1 it isn't.
