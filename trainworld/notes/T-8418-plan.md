# T-8418: making a long line's track one way freezes the game (plan, 2026-12-30)

**What happens.** It is the click, not a hover: `oneWay.ts` asks `trackWays` / `oneWays` after the click, before the confirmation. Nothing asks it on hover, so there is nothing to call off when the pointer moves. The answer is needed (it names the lines that change), and the same search runs again in the edit.
On player-big the question takes about 5 s and the edit after it is worse: 12 s (line 35, piece 5267) and 54 s (line 89, piece 1209).

**Cause.** A way is found, so the no-way question at 20,000 states has nothing to prove. The click turns the whole stretch between two junctions one way: 64 pieces for line 35. The return has to serve the stops there in the order opposite to the only way left, so it runs a whole lap of the network for each stop, 16 laps of 4 hours: 970 km becomes 15,385 km. The estimate ignores directions, so each lap floods the network again: about 16,500 states in each of some 70 layers, 1.17 million in all. The edit is slow because it then works out the timetable of a line that long.

**Tried in a scratch build (player-big, question / edit; states are the question's).**
| | line 35 | line 89, piece 1209 | line 115, piece 2873 |
|---|---|---|---|
| now | 4.9 s, 1,167,000 states / 12.6 s | 4.5 s, 1,095,000 / 54.8 s | 2.0 s, 404,000 / 7.5 s |
| whole trip at most 5 times its least | 9.2 s, 1,905,000 / 11.2 s | 15.0 s, 3,434,000 / 16.8 s | 1.1 s, 251,000 / 3.2 s |
| each hop at most 2 h late | 1.3 s, 238,000 / 4.2 s | 2.0 s, 270,000 / 4.5 s | 1.2 s, 174,000 / 6.6 s |
| **each hop at most 1 h late** | **0.2 s, 39,000 / 2.8 s** | **0.4 s, 56,000 / 2.7 s** | 1.0 s, 139,000 / 6.5 s |
| each hop at most 30 min late | 0.1 s, 7,500 / 2.6 s | 0.2 s, 23,000 / 2.6 s | 0.2 s, 28,000 / 2.6 s |

A limit on the whole trip is no use: the search fills everything below it, twice. Adding up each hop's least time with directions changed nothing (its starts include arrivals no train can make).

**Fix.** One constant in `Pass::search`, `HOP_LATE_S` = 3,600: a train never gets to its next stop more than an hour later than the direct way. `Label` gets `hop_f`, the cost plus `rest` when it left its last stop. A step whose cost (without crossover charges) plus `rest` is over `hop_f + HOP_LATE_S` is dropped. It holds in every route search, so a line stopped by one edit isn't given the laps by the next (`back_watch`). It doesn't set `cut`: under the rule there is no way. Working code: `artifacts/trainworld/scratch/t8418/proto.patch` (against master; `hop_f` and `most` are the fix, the rest is counting). On claude/t-8370 `State` has a new `way`; `hop_f` belongs in `Label`, not there.

**This changes a rule, so it needs Anita's yes.** A line whose only other way is over an hour late at some stop now has no other way: it is listed as stopping, and stops, instead of running the laps. In 550 clicks spread over the running lines (400 typical, 150 big) 548 answers were the same. The two others: line 35, and line 89 at piece 2138, which today goes 1,747 to 2,276 km and would stop. 2 hours keeps that one, with questions up to 2 s. 30 minutes also stops lines 93 and 333 at piece 7903.

**Stays the same.** Saved routes stay as saved until something routes them again. Every way within the hour keeps its exact route. Still slow after this: line 115, whose laps are just under an hour.
**To check in the build.** Waypoints should count as part of the direct way (`rest` goes through their layers): test it. Two labels of one state can have different `hop_f` and the cheaper is kept, so right at the hour a way can be missed. My build had the limit in all searches, but only one-way clicks were measured: drawing a line and repairs on opening were not.
**Proof.** (1) `edit-work.mjs` with the steps in `artifacts/trainworld/scratch/t8413/count/temporary-steps.patch`: the four one-way steps (27 to 763 G now) at or below `long-cut` (36.8 G), no other step up over 1%, same reopened bytes. (2) `sweep-hop.mjs` against `sweep-*.log` by `cmp.mjs` in `scratch/t8418`: only those two clicks differ. (3) Rust tests: a one-way stretch with three stops on a big ring gives no way; the same on a small ring still laps; a waypoint over an hour away still routes; a second edit elsewhere leaves the stopped line stopped. (4) The old-save checks give the same repairs.

## Production files
- `trainworld/sim/src/track/net/cycle.rs` (the constant, `Label`, `search`), with its tests
- `trainworld/docs/track-and-service.md` (the rule, by "Long detours"), `trainworld/changelog/next.json`
