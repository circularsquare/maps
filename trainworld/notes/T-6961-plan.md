# T-6961 plan: timetables show an exact line's way back on its own stops

Planner p6961, 12-18, read-only, against master 5ae054cea (T-6956 and T-6960 landed). Paths under
`trainworld/app/src/`. Nothing here was run. Revised 12-18 after the Neon check (notes/T-6961-check.md, pass with
two fixes, both folded in: `useColumns` row counts per direction; the chart's shared knots and way-back-only stop
labels, with a game-run shape that adds a stop on the way back) and the orchestrator's call on the chart's labels.

Goals: none made less true (GOALS.md has no timetable or chart goal; nothing here refuses, rolls back or slows an
edit). Track rules: none touched; rows added 0, removed 0.

## Simplest model and invariant
- **Invariant: a timetable view names run r's stops as `lineRuns.ts#runStops(stops, back, r)`, in that run's own
  order, and places run 1's stop m on run 0's axis only through `lineRuns.ts#run0Stop` (-1 where run 0 doesn't stop
  there). The timetable layout stores each run's rows in that run's own order (`TtLayout.rowOf[line][run][k]`), so a
  train's stop k is `rowOf[run][k]` with no index sum.** For a line whose runs mirror, `runStops(.., 1)` is run 0
  reversed and `run0Stop` is `n - 1 - m`, so every such line's table, board, headings and chart are as today.
- The fault is one assumption copied five times: run 1's stop k is run 0's stop `n - 1 - k` (TrainTable.tsx:266,
  ttRows.ts:41, MareyChart.tsx:42) or its next stop is `n - 2 - k` and its terminus `l.stops[0]`
  (SchedulePanel.tsx:132-135, StationTimetable.tsx:151-154, TrainTable.tsx:799-801, MareyChart.tsx:221, :265).
- **Why rowOf goes per run.** Today `rowOf[line][dir]` is indexed by run 0's stop for both directions. Swapping
  `n - 1 - k` for `run0Stop` there (about five lines) would fix the shift, but a stop only the way back makes (an
  exact line's "Add a stop after" on the way back) has no run-0 index, so it could never get a row: the goal ("list
  the way back's own stops") would stay false for it. Indexed per run, the line table's way-back direction simply
  lists `runStops(.., 1)`, and group and related sources reach run 0's places through `run0Stop`, as today through
  `n - 1 - k`. Nothing to store or keep in sync: both lists come from `l.stops` and `LineStats.backRun`.

## Changes
- **ui/inspector/ttRows.ts**
  - `TtLayout.rowOf`: per line, per run, each of the run's stops' row (-1 none) in its own stop order, in the table
    of the direction that run goes (direction = run, flipped where `flipped`). Its doc comment says so.
  - `lineRows(l, back)`: rows[0] are `l.stops`, rows[1] are `runStops(l.stops, back, 1)`; rowOf run 0 is 0..n0-1 and
    run 1 is 0..n1-1. `TrainTable` passes `st.backRun`.
  - `groupTable`: run 0's rows are `placeOf` in its direction, as now; run 1's stop m takes
    `placeOf[run0Stop(l.stops, back, m, index)]` in the other direction (-1 where run 0 doesn't stop: a group
    table's places are run 0's stops, as today). `back` from `w.lineStats[l.id]?.backRun`; one index map per line.
- **ui/inspector/TrainTable.tsx**
  - `Src.rowOf`: the same per-run meaning (doc comment).
  - `useColumns`: a trip's stop k is `src.rowOf[run][k]`; `dir` is computed as now. The `n` there goes. (Neon
    check, fix 1) It takes both directions' row counts, `lay.rows[0].length` and `lay.rows[1].length`, as two
    numbers (memo deps stay plain), and a column's `cells` and its `lo` start use its own direction's count: a way
    back that adds a stop has more rows than the way out, and one shared count would drop its last rows' times.
  - `sourcesOf`: a related line's rows. Build once the axis's row of each axis run-0 stop per direction
    (`axisRows[d][i]`: direction 0 is `lay.rowOf[0][0][i]`; direction 1 walks the axis's run-1 stops m and sets
    `axisRows[1][run0Stop(axis.stops, axisBack, m)] = lay.rowOf[0][1][m]`, -1 elsewhere). The related line's run 0
    stop s is `axisRows[its dir][r.rowOf[s]]`; its run-1 stop m goes through `run0Stop(o.stops, oBack, m)` first.
    Its `fill` uses `axisRows[d]` in place of `ax[d]`. For a mirrored axis `axisRows` equals today's `ax`.
  - `TrainTable`: `lineRows(axis, st.backRun)`; `label` takes `runStops(axis.stops, st.backRun, d)`: a loop's "via"
    is its stop 1, otherwise "to" its last stop.
- **ui/inspector/MareyChart.tsx**
  - `toRun0`: run 1's offset maps onto run 0's distance piecewise between the stops both runs make (run 1's
    `stopS[1][m]` against run 0's `stopS[0][run0Stop(m)]`, stops with -1 skipped); the length-mismatch fallback
    (`total - s`) goes. With fewer than two shared stops, the old `total - s`.
  - `MareyBody` (Neon check, fix 2): the knot list is built once per render above the `drawn` memo (one `useMemo`
    keyed on `st.stopS`, `l.stops`, `st.backRun`), so `drawn` and the side labels share one `toRun0`, never a copy.
  - `MareyBody`, side labels and grid lines (orchestrator's call 12-18: the Goal covers it): one list of axis stops,
    run 0's stops at `yOf(stopS[0][i])` then each way-back-only stop (`st.backRun[m]` with `run0Stop` -1) at
    `yOf(toRun0(.., 1, stopS[1][m]))`. Both the labels (the same "keep where it clears the last one, ends always"
    pass; the ends stay run 0's first and last) and the grid lines read that list, in place of `l.stops` twice. A
    mirrored line has no way-back-only stop, so its list is today's.
  - `MareyBody`: the tip's first and last stop of a run from `runStops` (own line, :221; another line, :265, with
    its own `backRun`).
- **ui/inspector/SchedulePanel.tsx** `Board`: `label` from `runStops(l.stops, st.backRun, run)`; the station list is
  every station either run stops at (`runsOf`, de-duplicated; a way-back-only stop after run 0's). `SchedulePanel`'s
  station `hasRunning` uses the helper below.
- **ui/inspector/StationTimetable.tsx** `depDirection`: the same `runStops` rule (its loop and terminus).
  New exported `linesAt(w, ids)`: lines with either run stopping at one of `ids` (through `runsOf`). It replaces the
  three copies of `l.stops.some(..)`: `StationTimetableBody`'s `anyWeekend`, SchedulePanel's `hasRunning`,
  StationInspector's `hasRunning`, so a station only a way back stops at opens its timetable.
- Changelog: one `--fix` item, area scheduling, `--note 'follow-up of unreleased T-6956, T-6960'`. No new player text.

## Readers, from a search (owner in brackets)
- **`TtLayout.rowOf`** [ttRows.ts `lineRows`, `groupTable`]: ttRows.ts:26, :41, :82; TrainTable.tsx:106 (`Src`),
  :185-190 and :193-199 (`sourcesOf`), :262-266 (`useColumns`). No other reader (grep `rowOf|lineRows|groupTable`).
- **`Related.rowOf`** (axis run-0 index per related run-0 stop; unchanged meaning) [TrainTable.tsx `useRelated`]:
  :111, :153, :156, :169; read in `sourcesOf` :196-199.
- **Run r's stop list / next stop / terminus** [lineRuns.ts `runStops`]: SchedulePanel.tsx:132, :135;
  StationTimetable.tsx:151, :154; TrainTable.tsx:799-801; MareyChart.tsx:221, :265.
- **Run 1 onto run 0's axis** [lineRuns.ts `run0Stop`]: TrainTable.tsx:266 (through rowOf now), MareyChart.tsx:42
  (`toRun0`, called at :210, :223, and now the side list).
- **The chart's side stops** [MareyChart.tsx `MareyBody`'s axis-stop list]: :479-489 (labels), :502 (grid lines).
- **Table row counts** [`lay.rows[d].length`]: TrainTable.tsx:497 (`useColumns` call), :263-264 (cells), :807 (`rowsH`,
  the shown direction's, already per direction).
- **"A running line stops here"** [new StationTimetable.tsx `linesAt` over lineRuns.ts `runsOf`]:
  StationTimetable.tsx:183, SchedulePanel.tsx:476, StationInspector.tsx:310. Board's list: SchedulePanel.tsx:110.
- `runsOf` existing readers, unchanged: moneyRules.ts:355 and the others T-6956 named.

## Deletes
- The mirrored sums: TrainTable.tsx `n - 1 - k`, ttRows.ts `idx.map((i) => n - 1 - i)`, MareyChart.tsx `a[n - 1 - k]`,
  and the `n - 2 - k` / `l.stops[0]` / `l.stops[n - 1]` heading rules in SchedulePanel, StationTimetable, TrainTable
  and MareyChart (both tips).
- `toRun0`'s `from` parameter and the per-path `stopS` in `MareyBody`'s `paths` map: dead (`pathFrom` is never called
  with `from`, and every path's `stopS` is `st.stopS`, so the stands call passes undefined too).
- The three `l.stops.some(...)` "stops here" copies.

## What the player will see
On an exact-stops line whose way back stops at a different number of stations, the schedule panel's timetable in the
way-back direction lists the way back's own stops with each train's times on them (today the times from the dropped
stop on sit one row off, and a stop only the way back makes is missing); the chart draws way-back trains standing at
the right heights and names a stop only the way back makes, with its grid line; the departures board and station timetable name the right next stop on a loop and the right
terminus, and the board's station list and the station's timetable button include a stop only the way back makes.
Every other line is exactly as before.

## Not asked for
- None open. Settled 12-18 by the orchestrator: the chart names a way-back-only stop (built, above); a group's
  timetable keeps run 0's places only, so a way-back-only stop's time is left out there as today (rare, no follow-up).

## Edit time and derived state
- **Edit time ok.** Panel-only reads, rebuilt per `w.version` as now: `lineRows`/`groupTable` add one O(n) pass per
  line; `axisRows` O(n0 + n1); the chart's knots once per line's stops in their own memo (today `toRun0` already loops the stops per point).
  No hover, frame or edit path touched.
- **Derived state: none.** `backRun` arrives with `l.stops` in the same world version the memos key on.

## Production files
- `trainworld/app/src/ui/inspector/ttRows.ts#TtLayout#lineRows#groupTable`
- `trainworld/app/src/ui/inspector/TrainTable.tsx#Src#sourcesOf#useColumns#TrainTable`
- `trainworld/app/src/ui/inspector/MareyChart.tsx#toRun0#MareyBody`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx#Board#SchedulePanel`
- `trainworld/app/src/ui/inspector/StationTimetable.tsx#depDirection#linesAt#StationTimetableBody`
- `trainworld/app/src/ui/inspector/StationInspector.tsx#StationInspector`
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)
- lineRuns.ts read only. No overlap with open trees known at master 5ae054cea.

## Tests, done command, fixture
- No new unit test: each reader is a direct call into `runStops` / `run0Stop`, whose shapes (dropped stop, added
  stop, loop end, mirrored identity) lineRuns.test.ts already pins; it must pass unchanged.
- **One game run** (`checks/play.mjs`, own Vite), T-6960's Berlin fixture (notes/T-6960.md "Berlin"): a fresh
  Berlin game, double track, five stations laid the player's way, exact stops, the second visit to the middle stop
  removed (out 2-3-4-5-6, back 6-5-3-2), service set. Open the line's schedule panel, way-back direction. After: the
  rows read 6, 5, 3, 2 and each way-back column has a time at 3 and at 2. Before (master, same run): rows 6-5-4-3-2,
  the time at 3 printed on 4's row and at 2 on 3's, 2's row blank. Then, same game (Neon check, fix 2), turn the
  shape around: add 4 back on the way back (Add a stop after 5) and remove 4 from the way out, so out 2-3-5-6 and
  back 6-5-4-3-2. The way back now has more stops than the way out and 4 is a way-back-only stop: the way-back rows
  read 6, 5, 4, 3, 2 with a time in every column down to 2, and the chart names 4 with a grid line where its trains
  stand.
  One screenshot of the table and chart for each shape. If a shape doesn't reproduce in 2 runs, stop and report the
  shape needed.
- Done command (Astra; all allowed): `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app src/game/lineRuns.test.ts`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: App logic (typecheck + 1 game run; no benchmarks).

## Estimate
- T-6956 (Astra, +146/-77, seven files) ran 23 min launch to landing; T-6960 (Astra, +74/-42) 26 min
  (launches.jsonl:1556, :1560; landings.jsonl:1106, :1110). This is about +110/-55 over six files plus two Berlin
  shapes: **about 40-50 min, Astra.**

VERDICT: simplest
