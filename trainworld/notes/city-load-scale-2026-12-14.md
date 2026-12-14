# Why a focused city waits on the whole save (2026-12-14, read-only diagnosis)

Anita, 12-14, on 0.5.0.2: 40 s to load the focused city's data on her big North America save, about 3 minutes for larger
ones; "this shouldn't be scaling with save size". Screenshot: "Loading New Haven, 50% / Calculating trips / About 40 s left".

She is right. New Haven's own calculation is 1.6 s on that save. The rest is a queue behind the whole game.

## What was run

- Save: `Downloads/trainsworld-north-america-day-640.save` (12-04, the newest North America file found), copied to
  `artifacts/trainworld/scratch/cityload/na640.save`. 218 lines, 2,815 stations, 6,442 route nodes, 219 city zones (her
  lines reach Europe and Mexico too), 453 market packs.
- Build: `perfbench/dist/v0.5.0.2` (built from 65d17dc9c; up to f2c471673 only texts and repeatTrack differ), Auto cores.
- One browser, 4 logical cores held for it (`bench_hold.ps1`, `benchhold/20261214-154511.json`), opened as a file over a new
  game, so with no kept result. One run; driver, commands and answers are `cmd-*.js` / `out-*.json` in the scratch folder.
- Not run: New Haven in a small game with a line. The check waited for cores on a full machine and was stopped. A new
  New Haven game with no line showed its figures 2.9 s after the page opened. The "alone" figure below is the focus pool's.

## Measured

| Seconds from opening the file | What happened |
|---|---|
| 55.7 | whole solve sent: 219 zones, 3 solving workers |
| 68.0-69.6 | focus pool solves New Haven alone, every round: **1.6 s** (coarse level) |
| 69-242 | New Haven's last focus round is in, yet the loading card stays up |
| 242 | first group (the 157-zone cluster that holds the view) done; card goes; **62 other zones** still "loading" |
| 286.5 | those 62 done, **44.6 s** after the card |
| 288-419 | pool cut from 3 workers to 1: 208 packs opened again (50 s), the long-distance trips solved again (80 s) |
| 428-648 | the quiet "idle refresh": the whole game solved again, 220 s on 1 worker |
| 648-662 | Philadelphia focused, goes from coarse to fine: 14.3 s from the jump, **2.8 s** of it the solve |
| 662.7 | 0.3 s after that: another whole refresh of the 157-zone cluster starts |

Work in the load's solve, worker time: 268 s in all; trips between cities (the market) **176 s, all on one worker**; New York
31 s; Boston 1.9 s; New Haven **0.06 s**.

Within 30 km of each city (counted from zone boxes by lon/lat, so approximate):

| | stations | lines | route nodes |
|---|---|---|---|
| New Haven | 22 | 3 | 50 |
| Boston | 88 | 8 | 220 |
| Philadelphia | 311 | 45 | 824 |
| whole save | 2,815 | 218 | 6,442 |

## Each step and what its cost grows with (read, unless marked)

| Step | Grows with | Needed for the city? |
|---|---|---|
| Download and open the city's pack | this city | yes |
| Other zones' packs and all market packs open before a whole solve is sent (`allOpen`) | every zone and market in the save | no |
| Network posted to each worker, clusters joined again (`splitClusters`) | all lines and stations | no, but small |
| City's own graph, searches and rounds (`reachView`, 30 km; a line is cut one stop outside) | this city and the lines through it | yes: 1.6 s (measured) |
| Market set-up and rounds (`IntercityApi` on the whole cluster) | all stations and places in the cluster | no: 176 s of 268 (measured) |
| Round barrier: no round shows until every worker has it (`go`) | the slowest worker, here the market's | no |
| Group order: the cluster with the view first, then all the others together (`groups`) | the whole save | no: 44.6 s for the second group (measured) |
| A level change after the load (`local refine`) | this city | yes: 2.8 s (measured) |
| The idle refresh after a local result | whole clusters | no: 220 s (measured) |

## Why the label says 40 s or 3 minutes

`zoneProgress` (demandProgress.ts) gives every zone left when the card goes (`unsettled`), and every reached zone with no
figures, the **whole solve's** time left, never the zone's own. "Calculating trips" with a time therefore means "waiting for the
whole solve". In this run a zone in the second group would have read about 45 s and one in the first group about 3 minutes,
the two waits she describes. That it was the same two groups in her session is inferred: which zones are in which group
depends on where the view was when the game opened, and I don't have her session.

The focus pool (T-2045) exists to give the zone in view its own time, but it:
1. does not release the card: `viewHasFinal` wants the zone's cluster's round, and one cluster is most of a big save;
2. ends at the main solve's round 0 (`retireFocus`, T-2495, for memory), so a city panned to after that has no pool;
3. never runs again after the load, except beside an edit's solve (`refineAside`);
4. shows nothing while a kept result is up (`hideFocus`), even for a zone that result does not cover.

## Should an earlier result have shown at once?

Yes when there is one. The final is kept per slot, keyed on the exact network, and shows even after an update if the network
is the same (T-4202, T-5453). It misses (read) when:
- the save was opened from a file or another slot (this run: "none");
- the update works out a different network from the same save (0.5 changed track, run times and train counts);
- the zone was first reached after the kept result was made: the others show, that one waits for the whole solve.

Which one hit her is not known. Her diagnostics download says it (the `dm-cache` line). The key is all or nothing: one
changed line anywhere loses New Haven's figures too. T-6525 changes fares, which are in the key, so if it changes a save's fare
settings the first load after it lands is cold for everyone.

## How much was the busy machine?

Little of the shape, some of the length. This run had 4 logical cores to itself and still had 45 s and 186 s waits. The load's
length is mostly one worker's 176 s of market work, which more free cores do not shorten. How much slower her run was is not measured.

## The fix

**Invariant: a city's load depends on that city and the lines through it. No city waits for another city, for the trips
between cities, or for a whole-game solve.**

1. **The city in view or selected always gets its own solve** when it has no settled figures: at load, after the load, with a
   kept result up. The focus pool's last round settles the zone (no bar, no grey), and its label counts its own solve.
   - Stops: whole-solve time on a zone's label, `unsettled` for a zone the pool has finished, `hideFocus` for zones the
     kept result lacks.
   - Deletes: `retireFocus`'s early end and `fretiredAt`; the pool ends at the whole solve's final only.
   - Cost: the pool's memory for the rest of the load, about 0.4-0.5 GB at the peak on 2-3 workers (T-2495's figures,
     not measured now). If that is too much, end the pool when idle and start it again on a pan (about 1-2 s).
   - The lie, as today in a load: until the whole solve lands, the city's figures leave out trips to other cities and other
     cities' riders on shared lines.
   - 40-60 min, Opus (it touches what counts as final).
2. **Focusing a city never starts a whole-game solve.** `solveDone` counts a level change's local result as a city edit
   (`!this.localEdits` then `++`), and with the last edit long past `refreshSoon` fires at once. Count only edits.
   - 15-20 min, Sonnet.
3. **The card and the clock** could go at the city's own final too. The clock is different: lines elsewhere have no riders until
   the whole solve lands, so income would be wrong for minutes. Suggested: card and grey go, clock waits. Anita's call.
   - 30 min once decided.

Expected after 1 and 2 (worked out from the run, not measured): New Haven 2-4 s after its pack is in, Boston or Philadelphia
5-15 s, New York longer since it is itself big; the same in a small game. The whole-game figures still take as long as now.

Separate, also save-sized, not needed for the invariant:
- Pool cut from 3 to 1 right after the load: 131 s of reopening and re-solving (T-4263 meant to prevent it: the estimate before the load
  allowed 3 workers, the measured memory after it 1).
- Opening a file over a running game solved the old empty network with 91 of the new save's packs first (25-50 s).
- T-5382 stages 3-5 (keep distant cities' results, solve them one at a time) is the lasting cure for the whole solve's length.

## A check that stops it growing back

Count work, not time, on one save with many zones. Focus a city in the second group during the load and another after the final, and assert:
- the solve that settles it names 1 zone and 0 markets (`log` entry: `cities.length === 1`, `markets.length === 0`);
- its route nodes equal the city's reach view, and stay the same with an unconnected far network added to the save;
- no solve of more than 1 zone is sent in the 10 s after a focus with no edit;
- the zone leaves `zoneLoads` before the whole solve's final.

## Related tasks

T-6260 and T-6269 shorten the whole solve and do not change who waits for it. T-5382 as above. T-6525 edits the same demand code:
land it first, then landing 1.
