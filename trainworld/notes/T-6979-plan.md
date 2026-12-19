# T-6979 plan: a way-back-only station shows its boardings and its line

**Call made mid-build, 12-19 02:35 (orchestrator, to t6979):** Orchestrator 0: review FAIL (artifacts/trainworld/claude-reviews/t6979-code.md): linesAtMap now counts way-back stops but lineIndicesAt and transferLines don't, so a stop row can show the interchange mark without that line's bullet. Fix it at the root: every lines-at-a-station reader goes through one index built on runsOf (this is also T-7097: the line panel's transfer bullets, the group panel's lines at each place, the city panel's top lines). Do all of them here if it stays small; report which you did. Then rerun your checks, one game run showing a way-back-only line in the line panel and station panel, and report.

Planner p6979, 12-19, read-only, against master f1f80f270. Nothing here was run. Paths under `trainworld/`.
Found by the 0.5.0.4 release review (artifacts/trainworld/gemini/rel0504-appui.md, notes/release-findings.md).
This is the part T-6957 left out on purpose (notes/T-6957-plan.md: "a station only the way back stops at counts in
the total, not in the per-stop list").

## Cause
- **sim/src/track/boarding/day.rs `DayKept::block`**: the per-stop boardings array is sized to run 0's stops (`n`).
  Run 1's stops go through `LineSvc::run0_stops`, and a stop with no run-0 station (`None`) is added to the line's
  `boarded` total but to no slot. So the counts never reach the app.
- **app/src/game/today.ts `lineBoardingsAt`, `stationsToday`** then read the counts by `l.stops` only, and
  **app/src/ui/StationsTab.tsx `stationRows`** builds a station's lines from `l.stops` only (no bullet). The station
  panel already lists the line (it uses `runsOf`), so it shows the line with 0.
- **sim/src/track/wasm/lines.rs `line_visits`** gives every way-back row of an asymmetric line place -1, so
  ExactStops.tsx shows no count on it.

## Simplest model and invariant
- **Invariant: every boarding a line counts lands in exactly one slot of its per-stop counts.** The slots are the
  line's stops in order, then the stations only the way back stops at, in the way back's order. The sum of the slots
  equals the line's riders, on every line.
- **Store once:** the counts carry their stations. `LineToday` gets `at`, the station of each slot, filled when the
  answer is read. Every station-keyed reader goes through `at`. `today.ts`'s side map `readFor` (the stops each line's
  counts were read for) is the same thing kept beside it, and goes.
- The first `l.stops.length` slots are unchanged, so every reader that indexes the counts by stop position (the line
  panel's stop list, group and city panels) stays correct without an edit.
- **Why nothing simpler:** the numbers exist only in the sim, so it must emit them. Laying the counts out per run,
  both runs in full (demand's layout, `runsOf`), would split a shared station's boardings over two slots and break
  every positional reader. A station-keyed trailer was tried before (T-3335's `byStation`); its writer went on 12-05
  (7bea119fc) and only its dead reader is left.
- **One rule, two sides, already paired:** the sim decides "not among the line's stops" with `LineSvc::stop_index`,
  the app with `lineRuns.ts` `run0Stop` (returns -1). The new app helper is built on `run0Stop`, and the Rust test
  below checks the sim's `line_visits` places against the block's slots.
- **Track rules:** 0 rows added, 0 removed. This is boarding display, not track.
- **Goals:** none made less true; no refusal or rollback. It does what she asked.

## Changes
- **sim/src/track/service.rs**: new `LineSvc::back_slots(n1)`: each run-1 stop's slot, `stop_index(1, k)` when it
  is below `stops.len()`, else on an asymmetric line the next slot after `stops.len()` in run-1 order (None for a
  symmetric line's unmatched stop, as now). Also a free function under it that takes the stops and the run-1
  stations, so `line_visits` can use the same rule without a `LineSvc`.
- **sim/src/track/boarding/day.rs `DayKept::block`**: use `back_slots` for run 1 on an asymmetric line. Size `stops`
  to the line's stops plus those extra slots. The block's second number (`n`) becomes that length. Nothing else in
  the layout moves.
- **sim/src/track/boarding.rs `Boarding::today`** doc: "boardings at each stop ... then the stations only the way
  back stops at".
- **sim/src/track/wasm/lines.rs `line_visits`**: on an asymmetric line, a run-1 row's place is its slot from the
  shared function, read from the row's `node` (the station `stop_node` gives, so it matches the block). The other
  branches stay as they are. Doc comment says place is the stop's slot in the line's counts.
- **app/src/game/lineRuns.ts**: new `countedStops(stops, back)`: `stops`, then each `back` station with
  `run0Stop < 0`, in order. `stops` itself when there is no `back`.
- **app/src/game/today.ts**
  - `LineToday`: add `at`; `stops` doc says slots follow `at`. Delete `byStation`.
  - `readToday`: fill `at` from `world.peek()` (`countedStops(l.stops, lineStats[id].backRun)`). Drop the trailer.
  - `lineBoardingsAt(d, station)`: sums the slots whose `at` is the station; the `LineInput` argument goes.
  - `stationsToday`: iterates `at`.
  - `sameToday`: compares `at`, drops `byStation`.
  - `ask` and the `world.subscribe` remap (T-648): compare lengths and stations with the line's counted stops, and
    remap from `d.at`, not `readFor` or `l.stops`. A new or moved stop still gets 0 until the next answer.
- **app/src/ui/inspector/StationInspector.tsx** `complexRows`, `BoardingsToday`, `StationDetails`: the new
  `lineBoardingsAt` signature. Fix the T-3335 quad-share comments there.
- **app/src/ui/StationsTab.tsx `stationRows`**: a station's lines from `runsOf(l.stops, lineStats)`, the helper
  the station panel uses. Both callers in `StationsTab` pass `w.lineStats`.
- **app/src/game/exactRows.ts `Visit`**: doc for `place` only. ExactStops.tsx needs no edit: its way-back row now
  has a place ≥ 0 and shows its count on its first row, like every other stop.
- **docs/track-and-service.md** (the exact-stops item, "boarding account runs each on its own stops (T-6957)"):
  add that the per-stop counts list the line's stops, then the stations only the way back stops at.
- **Changelog**: one `--fix` item, area stations: "A station only the way back of an exact-stops line stops at
  shows its boardings and the line." If T-6957 turns out unreleased, `--note 'fixes unreleased T-6957'`.
  No new player text.

## Deletes
- `LineToday.byStation`, `readToday`'s by-station trailer parse, and the `byStation` branches of
  `lineBoardingsAt`, `stationsToday`, `sameToday` and `ask` (dead since 7bea119fc deleted its only writer).
- `today.ts` `readFor` (replaced by `LineToday.at`).
- The `LineInput` argument of `lineBoardingsAt`.

## Readers, from a search
- **The block's `n` and stops** (owner `DayKept::block`): app/src/game/today.ts:288-292 (`readToday`);
  app/src/workers/clockMoney.ts:585 (block length from `n`, so it follows); sim boarding/tests.rs:1731-1741 (the
  T-6957 test, updated below); tests.rs:223, 310, 373, 409, 421, 436, 449-453, 630, 758, 902, 970, 1174, 1253,
  1481 and wasm/bus_tests.rs:637, 681 (symmetric or bus lines, unchanged); bin/boarding_bench.rs:127-155 (prints).
- **`run0_stops`** (unchanged, not reused): boarding.rs:1240, day.rs:198 (replaced by `back_slots`), hour.rs:198,
  service.rs:365.
- **`LineToday.stops` by position** (owner `readToday`, unchanged because the first slots are the stops):
  LineInspector.tsx:278, :382; GroupInspector.tsx:153, :308; CityDetails.tsx:112; StationInspector.tsx:206 (bus
  `at`); BusStopInspector.tsx:98; today.ts:316, :331, :342, :379, :389, :423-431 (all rewritten above).
- **`lineBoardingsAt`**: StationInspector.tsx:98, :205, :488.
- **`stationsToday`**: StationsTab.tsx:39, CityDetails.tsx:116.
- **`Visit.place`**: ExactStops.tsx:125-136 only. Other `line_visits` readers read run, node, side, pin only:
  runs_tests.rs:347, exact_tests.rs:716, :724, plats_tests.rs:649, :675, :705-711, :769, touched.rs:114 (fingerprint).
- **`stationRows`**: StationsTab.tsx:272, :283.

## What the player will see
On an exact-stops line whose way back stops at a station the way out skips, that station's panel shows the line's
boardings there and counts them in its total. The Stations tab shows the line's bullet on that station's row and
counts its boardings. The city panel's station list counts them too. The line panel's stop list shows the count on
that stop's row. Every other line and station looks the same as before.

## Not asked for
Nothing goes in the build. One idea for her, as a question: other places still read a line's stations from its
way out only: the transfer bullets beside a stop in the line panel (`stops.ts` `lineIndicesAt`), the group panel's
lines at each place, and the city panel's top lines. A line stopping only on its way back at a station doesn't show
there. Should one follow-up make all of them read the same "lines at a station" index the station panel uses
(`worldDiff.ts` `stopsAtOf`, built on `runsOf`)? I'd file it P3; a player meets it only on these lines.

## Edit time and derived state
- **Edit time ok.** No whole-world scan in a loop. `back_slots` is the same per-line search `run0_stops` already
  did in each block read. `countedStops` runs once per asymmetric line per answer (4 a second while a panel is
  open), over that line's stops; other lines reuse `l.stops`. No cache skipped, no whole-save work per edit.
- **Derived state:** `LineToday.at`, from the world when the answer is read, kept in step by the existing T-648
  remap on each world change. It replaces `readFor`, which held the same thing, so the derived count stays at one.

## Production files
- trainworld/sim/src/track/service.rs#LineSvc::back_slots#back_slots
- trainworld/sim/src/track/boarding/day.rs#DayKept::block
- trainworld/sim/src/track/boarding.rs#Boarding::today
- trainworld/sim/src/track/wasm/lines.rs#line_visits
- trainworld/sim/src/track/boarding/tests.rs#t6957_the_way_back_boards_on_its_own_stops
- trainworld/app/src/game/lineRuns.ts#countedStops
- trainworld/app/src/game/lineRuns.test.ts (one added case)
- trainworld/app/src/game/today.ts#LineToday#readToday#lineBoardingsAt#stationsToday#sameToday#ask#readFor
- trainworld/app/src/game/exactRows.ts#Visit
- trainworld/app/src/ui/inspector/StationInspector.tsx#complexRows#BoardingsToday#StationDetails
- trainworld/app/src/ui/StationsTab.tsx#stationRows#StationsTab
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json (through `tools/changelog.py add`)

## Tests, done command, fixture
- **Rust, `t6957_the_way_back_boards_on_its_own_stops`** (boarding/tests.rs, scene `double_line`, both shapes it
  already builds). It must show, for each shape:
  - the block's `n` is the way out's stops plus the way-back-only ones: n0 for "n1 < n0", n0 + 1 (Mid) for
    "n1 > n0";
  - the invariant: the block's slots sum to its riders, within the test's 2%;
  - in "n1 > n0", slot n0 holds run 1's Mid share (`ra1.boarded` times 100/400), and West and East as now;
  - `line_visits`' run-1 places equal `back_slots` for the same line.
  - This changes the test's expected `n` from n0 to n0 + 1 in the second shape. That is the fix itself, covered by
    this plan, so the builder doesn't stop to ask for it.
- **lineRuns.test.ts**: `countedStops` of out W, E with back E, M, W gives W, E, M; with no back, the stops.
- **One game run** (`checks/play.mjs`, own Vite, own WASM), T-6960's Berlin fixture's second shape (notes/T-6960.md
  "Berlin", notes/T-6961-plan.md): out 2-3-5-6, back 6-5-4-3-2, so 4 is way-back-only, service set, clock run until
  the line has counts. After: station 4's panel lists the line with a count above 0; the Stations tab row for 4 has
  the line's bullet and a figure; the line panel's row 4 shows a count; the line's stop counts sum to its riders.
  Before (master, same run): 0, no bullet, blank. One screenshot of the station panel. If the shape doesn't
  reproduce in 2 runs, stop and report the shape needed.
- **Done command** (Neon; all allowed):
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`;
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app src/game/lineRuns.test.ts`;
  `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" without `--full` (no route or capacity change; riders totals don't move, so no
  NYC figure diff), plus the App logic game run. No benchmarks.

## Estimate
- T-6957 (+247/-135, sim boarding, the same test) ran 49 min launch to landing; T-6960 (+74/-42) 26 min
  (launches.jsonl:1554, :1560; landings.jsonl:1107, :1110). This is about +130/-60 over ten files and one game run:
  **about 50-60 min, Gemini Neon.**

VERDICT: simplest
