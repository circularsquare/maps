# T-6260 diagnosis: NYC's load calculates trips slower than v0.4.7.2 (2026-12-12)

Read-only: no runs or builds. Sources: `artifacts/trainworld/perfbench/compare-2026-12-120641.json` (v0472 =
1270443ae, beta96ab = 96ab62b68, 2 runs each, 4 cores), the run records in `artifacts/trainworld/perfbench/runs/`
(timelines: when the load solve was sent), the NYC lines of `notes/perf-ledger.jsonl`, and master's code.

## Verdict

No plan yet. The 22-41 s gap (49/50 s against 91/72 s) is three things, and only the third could be T-6260's own
code fix; the code alone can't say how big it is. One paired measurement (below) settles it.

1. **The base does less work: no markets.** v0472 opened 0 of NYC's 9 market packs (`work.markets` 0 against 9);
   the old code can't read today's market packs (notes/T-6192-bench-read.md, mismatch 2; T-6262). Live players on
   v0.4.7.2 get the markets. This is the "each worker did more CPU" in the task: base's 3 demand threads sum 103 CPU s,
   the beta's 130-138, and the 4-core unsplit master lines with the markets from 11-28 to 11-29 sum 115-158, mostly
   135-148 (v0.4.7 itself 122.5 on 5 cores). So the beta's demand CPU is no higher than late November's with markets; no extra demand
   work runs on load (see "What runs on load" below). The goal "within 20% of v0.4.7.2" against a markets-free base
   (about 60 s) would need the beta to beat the old code doing the same work.
2. **The load solve starts later, with the map (T-6269).** The load solve is sent when the save's lines are drawn
   (timelines: rc1 sent 15.18 s / drawn 15.39; t5984 11.70 / 11.76; t5837 15.59 / 15.73; v0.4.7 9.67 / 7.44), so a
   later first map adds straight to trips. firstMap: base 6.8/7.3 s, beta 16.5/13.9 s: +7 to +9 s of this task's gap
   belongs to T-6269 and goes when it does.
3. **The solve itself (trips minus first map) is slower and noisier since the split pool.** Solve wall, NYC, 4 cores:
   - unsplit with markets, master 11-28 to 11-29 (13 4-core ledger lines; one at 93 s on a 92%-busy machine left
     out): 58-72 s, median about 63 s;
   - split pool on (T-3373 stage 9, b3c985c09, 11-30), 12-04 to 12-12 (8 lines): 58, 67, 74, 74, 76, 78, 81, 93 s,
     median about 75 s, with the same or less demand CPU (sum of the 3 threads 120-138 s).
   - base today (no markets): 42 s.
   Less CPU but more wall means the workers wait more: demand CPU over solve wall, late November 2.0-2.4 workers busy
   of 3; since the split 1.3-2.0, except beta run 2 at 2.4 (run 1 1.75). That fits the split plan's own named risk
   (notes/T-3373-B-plan.md "Risks": "every round of a cluster is a meeting point for its holders", 5-15% idle) and its
   variable plans: NYC's save has no `demandCosts`, so the plan deals on guesses (T-5453 `HEDGE`, `laid` in
   `workers/demandPlan.ts`), and twice (pre5984 12-09, the 12-12 0615 compare) one worker held all of New York City
   (threads 88.6/16.6/14.8). T-3373's stage 8 stop rule ("New York at 2 and 3 workers no slower than `?split=0` in
   paired runs") was never run as a paired perf_bench run (its stage 8 results note it was outside the allowlist).
   But df210148c (11-29) to fd5468c4a (12-04) also holds about 150 other commits to `sim/src/demand` and
   `app/src/workers`, so this is a strong lead, not a cause.

Rough split of the beta's gap over base (base: map 7.1 s + solve 42.1 s). Run 2, 72.1 s: map +6.9, solve +16.1,
about all of it the markets. Run 1, 90.6 s: map +9.5, solve +32, of which the markets about 16-21 (late November's
63 s median against base's 42) and waits the other 11-16. Against a fair base with markets (late-November 4-core
master, trips 65.5-79.9 s, median about 70 s; within 20% is 84 s), beta run 2 is within and run 1 is not.

## What runs on load now, against v0.4.7.2 (from the compare's work counts and code)

| work | base | beta | effect |
|---|---|---|---|
| markets solved | 0 | 9 | the bench fault above; about 20-35 CPU s and 16-21 s of wall |
| rounds | 4 | 4 | same |
| focus pool solve | 1 | 1 | same |
| main-pool solves | 1 | 2 | the extra is the near-empty solve sent before the save's lines (since about 12-04; t5837's took 43 ms setup, 62 ms passes). Costs nothing; it is what fools PROBE on Tokyo (T-6262) |
| periodsSolved / busiest | 5 / 2 | 10 / 5 | counted differently: unsplit deals periods by worker (2, 2, 1); under the split each holder solves every period of what it holds (perf_bench COUNTS). Not more work by itself |
| setupMs | 5.8-6.0 s | 4.0-7.3 s | same |
| page / other threads CPU | 3.7 page; 13 s on threads 4-6 | 9.2-9.5 page; 29-31 s on threads 4-6 | +16 CPU s off the demand workers on 4 cores (page traffic of the split's per-round `loads`, map drawing: T-6269 reads the same lines) |
| rail trips/day | 12.53M (no markets) | 11.86M | rule changes since 12-04 (T-5984, T-5901), not speed |

Not a cause: T-6268 (14 unused switches removed) and T-6266 (round average folded) both landed after 96ab62b68 and
change no work. No warm-up, round count or aside-job change shows in the counts.

## The one measurement

On the beta dist, NYC, the split pool against the old unsplit pool (`?split=0`, still in the code: `exactSum.ts`
`SPLIT`), interleaved ABBA under the core hold (about 12 minutes):

    powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs run artifacts/trainworld/perfbench/dist/beta96ab --label t6260-unsplit-a --saves nyc --query split=0 --no-ledger"

Use one command per hold for the builder. Run labels `t6260-split-a`, `t6260-unsplit-a`, `t6260-unsplit-b`,
`t6260-split-b` in order, omitting `--query split=0` on the two split runs.

Read from each run record (`runs/t6260-*-nyc-1.json`): the solve wall (`marks.final` minus the load solve's `sent`
in `timeline.solves`, the one with zones 4 and markets 9 and periodMs in the tens of thousands), the 3 demand
threads (`threadsLoad`), `counts.periodsBusiest`, and `railTripsPerDay` (must be within rounding: exact sums are off
unsplit). Then:

- **Unsplit's solve wall about 10 s or more under split's in both pairs**: the split pool's scheduling is T-6260's
  cause. Plan it then (Opus, app code: `workers/demandPlan.ts` and the worker's round loop); it is T-3373's design
  ground and Anita's 11-16 call (memory before CPU speed) bounds it, so the plan says what memory any fix gives back.
- **Within noise of each other**: the split costs nothing here; T-6260 is items 1 and 2. Close it once T-6269 lands,
  or restate its goal against a fair base (late-November master with markets, or a v0.4.7.2 run on packs it can read
  once T-6262 makes that possible).

## Result of the one measurement (2026-12-14)

Beta dist `beta96ab`, NYC, under the 4-core hold, run order split-a, unsplit-a, unsplit-b, split-b, no flag changes.
Solve wall is `marks.final` minus the `sent` of the load solve (v3, zones 4, markets 9, periodMs 118-158 s).

| run | solve wall | demand threads (CPU s) | periodsBusiest | railTripsPerDay |
|---|---|---|---|---|
| split-a | 59.1 s | 49.6 / 45.1 / 40.8 | 5 | 11,864,571 |
| unsplit-a | 68.4 s | 50.4 / 44.0 / 40.2 | 2 | 11,864,571 |
| unsplit-b | 65.9 s | 51.3 / 45.4 / 41.3 | 2 | 11,864,571 |
| split-b | 69.7 s | 47.3 / 43.1 / 38.3 | 5 | 11,864,571 |

Whole trips wait (perf_bench "trips"): split 73.3 and 84.4 s, unsplit 84.7 and 82.2 s.

Verdict: within noise. Unsplit is 9.3 s slower in pair A (split-a, unsplit-a) and 3.7 s faster in pair B
(unsplit-b, split-b); the two split runs differ from each other by 10.6 s. The demand threads do the same CPU work
either way (about 48 / 44 / 40 s). railTripsPerDay is identical, so the exact-sum difference does not show in the total.
The split pool's scheduling does not cost time here. T-6260 is items 1 and 2 only: close it once T-6269 lands, or
restate its goal against a fair base (late-November master with markets, or a v0.4.7.2 run once T-6262 allows).
