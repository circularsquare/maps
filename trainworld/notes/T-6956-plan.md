# T-6956 plan: map views show an exact line's way back (T-6879 split, part A)

Planner p6956, 12-18, read-only, against master 333297ee3 (T-6879 landed; T-6957 building in tree t6957). Paths under
`trainworld/app/src/`. Nothing here was run.

Goals: none made less true (GOALS.md read; "Lines and trains on the map" 1-4 and Performance 1-3 untouched: no width
rule, path or train position changes, work per line stays O(stops)).

## Simplest model and invariant
- **Invariant: a run's figures are numbered on that run's own stops (T-6879's layout). Any reader that shows run 1 on
  run 0's places asks `lineRuns.ts` where it goes: `runStops(stops, back, r)` (run r's stations in travel order: run 1 is
  `backRun` where there is one, else run 0 reversed), `run0Stop` (run 1's stop m to its index on run 0, -1 where run 0
  doesn't stop there), `run0Cover` (run 1's stretch j to the run-0 stretches it lies over, between the nearest stops both
  runs share), and `backLoadAt(row, stops, back, k)` (run 1's riders on run 0's stretch k: the busiest way-back stretch
  over it, 0 where none). For a line whose runs mirror these give `n - 1 - m`, `[n - 2 - j, n - 1 - j)` and
  `row[n - 1 + (n - 2 - k)]`, so every such line is byte for byte as today.**
- Why nothing simpler: the fault is one assumption (run 1 is run 0 reversed, so stretch j sits on n - 2 - j), copied
  into seven readers as `paired(...) ? row[n - 1 + (n - 2 - k)] : 0`, which drops run 1 whenever counts differ. Patching
  each with its own index sum would make seven copies of a rule that now needs a search. The figures themselves are
  already right (T-6879); nothing to store.
- "Busiest" where two way-back stretches lie inside one way-out stretch (the way back stops at a station the way out
  passes): a single number per run-0 stretch can't hold both; the busier is what a rider would meet. Recorded as the lie
  in DECISIONS.md (map). It never happens on a mirrored line.
- Profit placement needs no mapping: run 1's rows already carry run 1's own stretch numbers (`runSpans` with
  `backRun.length`), so its fares go on its own stretch j.
- **Moved to T-6960:** rider samples (OneRider, and `alightShares`/`runCarry` it shares with TrainStops). They live in
  the train panel beside T-6960's reads and its `runStops` fault (OneRider and TrainStops both list run 1 as
  `[...stops].reverse()`). riderSample.ts itself is already right (its offsets use run 0's count). The orchestrator
  moves "rider samples" from T-6956's Context to T-6960's.

## Changes
- **game/lineRuns.ts**: new `runStops`, `run0Stop`, `run0Cover`, `backLoadAt`, generic over string or number ids (T-6960
  calls them with the clock rows' numbers). Keep `paired` until T-6960 removes its last readers.
- **map/demandLayers.ts** `stretchDay` (takes the line's `backRun`; its three callers pass `st?.backRun`, buses none)
  and `lineNumbers` (the g1 gauge): `backLoadAt` replaces the mirrored read.
- **map/trackHover.ts** `dailyRiders`: the same, with `backRun` from the world's line stats, so its seven callers stay as
  they are.
- **ui/inspector/ComplexMap.tsx**: `ridersAt` becomes per line: for each run, each of its stations gets that run's
  busier of arriving and leaving load (own numbering) and its boardings (`dm.boardings` is per run for such a line, per
  station otherwise). The platform list in `ComplexMap` takes every station either run stops at, once per line, so a
  station only the way back stops at shows too.
- **game/achievements.ts** `longestRide`: each run on its own count, board and loads at its own offsets; run 1's time at
  its stop m is run 0's at `run0Stop` mirrored (T minus it); a stop run 0 doesn't make is never a ride's end.
- **workers/demandSteps.ts** `localStep` (`stationsOf`): such a line's run-1 boardings and alightings land on its own
  stations, its return row's `stops`. The solve's layout has no `backRun` field: an asymmetric line is two rows, `id`
  and `id:back` with `backOf` (demandPack.ts). So **workers/demandClientPublish.ts** builds `layoutNow`/`layoutWas` from
  `foldedLayout(fresh)` / `foldedLayout(was)` (demandSums.ts, the one owner of that fold), and the layout type names
  `returnRow`. No second "id:back" lookup. Where the shown layout's stations don't match, run 1's old figures are left
  out, as today.
- **Length guards follow `backRun`, not `backCount`** (Neon check): once `backLoadAt` indexes by `st.backRun`, the
  figures must be checked against that same count, or an edit that changes `backRun` before trips are calculated
  accepts a stale row and reads past its end. `stretchDay` and `dailyRiders` pass `backRun?.length` to `lineLoadsFor`;
  `lineNumbers` and `ComplexMap` pass `st?.backRun?.length` and `dm` to `figuresFit`.
- **game/stretchMoney.ts** `stretchMoneyOf`: an asymmetric line's run-1 riders x km x scale per run-1 stretch j, its fare
  spread over `placedBack`'s stretch j; with no back rows, over run 0's pieces by length as today.
- DECISIONS.md (map): the busiest rule above. Changelog: one `--fix` item, area schematic.

## Readers, from a search (owner in brackets)
- **Run 1 on run 0's stretches** [`lineRuns.ts#backLoadAt` over `#run0Cover`]: demandLayers.ts:74, :112; trackHover.ts:71.
  T-6960 adds `run0Stretch` on the same cover for networkLines.ts:1095 and the train readers.
- **Run r's stations** [`lineRuns.ts#runStops`; the data is `LineStats.backRun`, written at stateRowsParts.ts:672]:
  ComplexMap.tsx:166; achievements.ts:364 (via `run0Stop`); demandSteps.ts:34 (the demand layout's return row, split at
  demandPack.ts:84, folded by demandSums.ts:437 `foldedLayout`, passed from demandClientPublish.ts:575).
- **The figures' run-1 count** [`LineStats.backRun.length`, checked by `lineRuns.ts#figuresFit` / `lineLoadsFor`]:
  demandLayers.ts:68-69, :108; trackHover.ts:65-66; ComplexMap.tsx:34 switch from `dm.backCount` to it. T-6960's: TrainInspector.tsx:37, TrainStops.tsx:94, OneRider.tsx:58, :80, stationLife.ts:203-210.
  Existing copies left (name them in the report): regionRules.ts:102 (zones), lineRuns.ts `runsOf` readers
  moneyRules.ts:355, achievements.ts:500, transitModes.ts:77, worldDiff.ts:172-177.
- **`paired`** [lineRuns.ts]: removed here from achievements.ts:363, demandLayers.ts:74, :112, trackHover.ts:71,
  ComplexMap.tsx:35, demandSteps.ts:36. Left: boarding.ts:26 (T-6957 removes), TrainInspector.tsx:138,
  TrainStops.tsx:89 (T-6960 removes, then deletes `paired`).
- **`dailyRiders`** callers, unchanged: diagram/view.ts:612, LineInspector.tsx:364, trackHover.ts:83, :101, :109, :157,
  :422. **`stretchDay`** callers: demandLayers.ts:106, :136, :153.
- **Run 1's own stretches for Profit** [`stretchMoney.ts#runSpans` on `LineStats.runRows.back`]: stretchMoney.ts:151,
  :169-179, :189, :192-196.
- **Already per run, unchanged**: riderSample.ts:38, :54; moneyRules, pointsRules, regionRules, fareEstimate, carryLoads
  (T-6879).

## Deletes
- The mirrored index sums `n - 1 + (n - 2 - k)` in demandLayers.ts (both), trackHover.ts, ComplexMap.tsx (both).
- `paired` imports in demandLayers, trackHover, ComplexMap, achievements, demandSteps.
- stretchMoney.ts: the `separate` total and its spread over the whole way back by length.
- The "run 1 runs the stops backwards" comments at those reads.

## What the player will see
On an exact-stops line whose way back stops at a different number of stations, the Traffic view's width and the
hover's riders on each stretch include the way back; trains' fill where no train account exists yet includes it; the
station's complex map counts the way back's riders and boardings, and lists a platform only the way back stops at; the
Profit view puts the way back's fares on the stretches it runs instead of spread over its whole route; the sleeper
achievement can count a long ride on the way back; and station counts include the way back while trips are calculated.
Every other line is exactly as before.

## Not asked for
- The timetable views also take the way back as the way out reversed (SchedulePanel.tsx:132, StationTimetable.tsx:151,
  TrainTable.tsx:266, MareyChart.tsx:42, ttRows.ts:41), so on such a line they name the wrong next stops. File a task?

## Edit time and derived state
- **Edit time ok.** No whole-world scan per edit, frame or hover. `backLoadAt` is O(1) on a mirrored line and scans run
  1's stretches (O(n1)) only on an asymmetric one. demandLayers stays kept per line (`numsKept`, whose key already holds
  `st`, which holds `backRun`); a hover reads one line.
- **Derived state: none.** Everything reads `l.stops` and `LineStats.backRun` from the same heavy read as `stopS`.

## Production files
- `trainworld/app/src/game/lineRuns.ts#runStops#run0Stop#run0Cover#backLoadAt`
- `trainworld/app/src/game/lineRuns.test.ts#*` (new)
- `trainworld/app/src/map/demandLayers.ts#stretchDay#lineNumbers#busiestDay#busWidths`
- `trainworld/app/src/map/trackHover.ts#dailyRiders`
- `trainworld/app/src/ui/inspector/ComplexMap.tsx#ridersAt#ComplexMap`
- `trainworld/app/src/game/achievements.ts#longestRide`
- `trainworld/app/src/workers/demandSteps.ts#localStep`
- `trainworld/app/src/workers/demandClientPublish.ts` (the function holding `layoutWas`/`layoutNow`, at the `localStep` call)
- `trainworld/app/src/game/stretchMoney.ts#stretchMoneyOf`
- `trainworld/DECISIONS.md` (map: busiest way-back stretch)
- Apart from T-6957 (boarding.ts, sim/): no shared file. Meets T-6960 only at lineRuns.ts (T-6960 adds `run0Stretch`
  and deletes `paired` after this lands).

## Tests, done command, fixture
- **lineRuns.test.ts** (new; copy moneyRules.test.ts's `express` line: out A-E, back E, D, B, A): `run0Cover` puts back
  stretch 1 (D to B) over run-0 stretches 1 and 2; `backLoadAt` gives D-to-B's load on both, E-to-D's on 3, B-to-A's on
  0; a way back that adds a stop (out A, E; back E, C, A) gives the busier of its two stretches on stretch 0; a mirrored
  four-stop line gives exactly `row[n - 1 + (n - 2 - k)]` for every k and `n - 1 - m` for every stop.
- `moneyRules.test.ts` passes unchanged (no expected value moves).
- **One game run** (`checks/play.mjs`, own Vite), T-6879's fixture: a fresh Berlin game, a rail line of 5 or more stops
  laid the player's way, exact stops, one intermediate stop dropped on the way back only. Before (master): the hover on
  the stretch the way back skips counts the way out only. After: it counts both (higher), and the Profit view's
  way-back stretches carry fares. If the shape doesn't reproduce in 2 runs, stop and report the shape needed.
- Done command (Astra; all allowed): `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app src/game/lineRuns.test.ts`;
  `npm run test:ts --prefix trainworld/app src/game/moneyRules.test.ts`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: App logic (typecheck + 1 game run; no benchmarks).

## Order and estimate
- Builds beside T-6957 now (no shared file); T-6960 lands after both.
- T-6879 (Astra, +264/-188, nine readers through one helper) ran 63 min launch to landing (launches.jsonl:1546,
  landings.jsonl:1101) against a 150-min plan. This is about +150/-70 over seven files: **about 55-65 min, Astra.** If it
  runs long, split by landing: (1) lineRuns, demandLayers, trackHover, ComplexMap (the map and hover, the goal);
  (2) achievements, demandSteps, stretchMoney. Each leaves the rest reading run 0 only, as now.

VERDICT: simplest
