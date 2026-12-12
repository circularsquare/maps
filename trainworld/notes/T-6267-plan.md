# T-6267 plan: service edits use the row functions only

**Mid-build call (orchestrator 9, 12-12 10:20):** the step-2 test found `set_line_row_weekend` writing the weekday trains into `Extra` places 3 and 4 of a 3-row line (dead state there, but a different op than the three-level setter). Decided: `set_line_row_weekend` writes only the places of the line's own rows and keeps `d.x`'s others, the same rule `set_line_row_trains` and `row_headways` already follow, so a 3-row edit's Extra is unchanged and the step-5 helper drops it. The test stays as written. sim/src/track/wasm/schedule.rs#set_line_row_weekend was already in the plan's files.

Written 12-12 against master 08d3b0034, after her yes the same day ("lets do this. tidying good ... we're not in a rush"; she accepts that a 3-row line then shows each row's worst slot, as 4- and 5-row lines do). Replaces the earlier STOP version of this file; notes/T-6267-check.md reviewed that version and its fixes are folded in. Paths are under `trainworld/`. Nothing here was run but `agent_tokens.py stats` and a read of the NYC save's section markers.

## Simplest model and invariant
- **Every line has rows, 3-row lines included.** `LineStats.rows` is required and always holds `periods` entries per array; the world.ts row functions are the only service-edit functions, with no "no rows" fallback.
- Why this is the simplest: the sim already stores one thing, five places per line (`params::places`), and `ROW_PLACES[0] = [0, 1, 2]` reads a 3-row line's three. The three-level set is a second reader and writer of the same places, kept apart only by `periodsOf` returning `rows: undefined` for `periods <= 3` (workers/stateRowsParts.ts:242). Dropping that early return removes the fork at its root; nothing has to be kept in sync.
- Nothing simpler works: keeping the three-level set and deleting the row one would lose 4- and 5-row lines.
- **One rule for rows that span slots** (sim `line_rows`, `line_row_held`, `places_most`): a row over several worked slots shows the longest round trip, most trains and delay, and fewest trains an hour of them, and takes the tightest headway limit. It now holds for every line.

## What the player will see
Nothing, in a game where every line uses 3 periods at the default hours. Her NYC save is one: it has no row-count section (`LPD1`) and no hours section (`LHR1`), which encode.rs:501 and :552 write whenever any line or the game uses other than 3 rows or the default hours. Elsewhere, on a line set in 3 periods (High, Medium, Low), a row that covers more than one stretch of the day the game works out now shows what 4- and 5-period lines already show: the longest round trip, the most trains and the most delay of those stretches, and the fewest trains an hour, weekdays and weekends; its shortest-headway limit is the tightest of them. In practice that is the High row in a game where some line uses 4 or 5 periods (High then spans morning, midday and afternoon; today it shows the morning alone), or a row whose hours were moved into another period's stretch. Medium and Low cover one stretch each and do not change. Two smaller things follow the same rule: the line panel's delay and wait marks follow the period in force, not the row, and the cash check before a count or headway edit compares with the busiest stretch's trains. Counts and headways are stored and run as before. No new or changed player text. One changelog item (area: the schedule's; `--note "T-6267"`): "In a game where some lines use 4 or 5 periods, a 3-period line's High row shows the busiest of the stretches it covers, as 4- and 5-period lines do."

## Old games and saves
No save change and no migration. Rows are not saved app state: the worker reads them from the sim on every state read (`periodsOf`: `line_rows`, `line_row_headways`, and `line_row_weekend` from the batched `weekendsOf`). A 3-row line's counts, headways and weekends live in places 0-2 (`line_trains`, `line_auto`, `line_weekend`), which `ROW_PLACES[0]` reads, so a loaded 3-row line, from any save, old ones before T-3542 included, gets its rows on the first read. Undo: the row setters send `Op::Batch([main, Op::Extra])` even when the Extra is unchanged (schedule.rs:343, :373, :522), and `set_extra` touches the line's weekend (net/edit.rs:574). They get `high_rows`'s rule (schedule.rs:64-70): Extra only when it changed. Then a 3-row edit is the same op as before, and a custom weekend is not touched by a weekday edit.

## Changes
1. **Rows for every line (worker).**
   - workers/stateRowsParts.ts `periodsOf`: no `periods <= 3` return; no `line_row_trains` call (its result is only used for its length). `NO_OWN.rows`: empty arrays.
   - workers/protocolState.ts `ClockLine.rows`: required, no `set`.
   - workers/stateRows.ts `StateRows.lines`: the rows numbers go into `extra` unconditionally.
2. **Snapshot (one owner of the row shape).** workers/clockSnapshot.ts `rowFigsOf`: n = `figs.length / 5`, not `set.length`. When `line_row_weekend` is empty (a line whose trains were never set, schedule.rs:24), weekend = share 100, not custom, counts = the row trains, headways 0, as `weekendShown` did. `toWorld` always sets `rows`. game/types.ts: `LineStats.rows` required; `RowFigs` doc says "every line".
3. **world.ts.** Delete the three-level set (see Deletes). Each row function loses its `!st?.rows` fallback (15 sites: :747, :755, :802, :807, :840, :849, :860, :866, :873, :884, :905, :916, :937, :964, :976). `fleetOf` reads `st.rows.trains`. The section comment at :729-732 says one set for 3, 4 or 5 rows.
4. **Readers that fork on rows or row count**, each to the rows branch alone:
   - game/bridge.ts `buildScheduleRows`: no `hasRows`.
   - workers/clockQueries.ts `lineHeld`: `line_row_limits_rest` for weekends, else `line_row_held`; protocolEdits.ts drops `rows?` from the `lineHeld` query; LineInspector.tsx `RailLineInspector` and SchedulePanel.tsx `LineBody` stop sending it.
   - ui/inspector/LineInspector.tsx `RailLineInspector`: no `byRow`; `lev` from `rowCount(own)`; delays and waits asked by period; `st` takes `rows.roundTrip` and `rows.delay`.
   - ui/inspector/schedule.tsx `rowsFigs`, `rowTph`, `busyTip`; StationTimetable.tsx `hasWeekendDiff`; game/money.ts `trainShortfall`: rows only.
   - game/editCap.ts: `baselineOf` from rows only (drop its `byRow` argument; a three-level op from a check on a 4- or 5-row line then fails the length test and is "not quiet", the safe answer); `isQuiet`'s `inForce` uses `st.periods`; the stop-edit case drops `!st?.rows ||`.
   - game/lineRunning.ts: `trainsNowAt(id)` reads the row now (`rowAt(hours, periods, ...)`) from `rowTrainsShown`/`rowWeekendShown`, with no `lev` argument; `idleLines` reads that row's headway from `rowHeadwayShown`, not `st.autoS[lev]`. Its callers drop the argument: ui/LinesTab.tsx `LinesTab` (:244, :549), ui/inspector/GroupInspector.tsx `trainsNow` (:54), ui/stationLines.ts `stationLineOrder` (:67).
   - game/guide.ts `guideSteps`: default `rowTrainsShown`.
   - workers/clockEdits.ts `applyInner` (addLine :374, copyLine :425): `set_line_row_headways` for every row count.
5. **Rust.** sim/src/track/wasm/schedule.rs: one helper for "main op, plus Extra only when it changed", used by `high_rows`, `set_line_row_trains`, `row_headways` and `set_line_row_weekend`.
6. **Checks** that call deleted functions, to the row ones (row 0 is High on a 3-row line): t1792-idle-bullets.mjs:34, t2123-tutorial.mjs:202, :227, t2794-phone-tutorial.mjs:100, :116, t3521-weekends.mjs:98, :119 (`setRowCount`), :192, :211 (`trainsNowAt(id)`), t4170-one-path.mjs:245, :259 (`rowTrainsShown`), t2766-stopwait.mjs:65 (`setRowAuto`). Their reads of `lineStats[id].autoS/weekend/restTph` stay valid.
7. **Docs.** docs/ui-panels.md, the schedule panel's Left: the slot rule above, one sentence, for every line. docs/track-and-service.md:2173-2174 and docs/ui-map.md:972 name the row functions (`pendingRowTrains`, `rowHeadwayTrains`).

## Deletes
- world.ts: `pendingTrains`, `trainsShown`, `stepTrainCount`, `setTrainCount`, `changeTrains`, `WeekendShown`, `pendingWeekend`, `weekendShown`, `restShown`, `sendWeekend`, `setWeekendShare`, `setWeekendCount`, `restTphShown`, `shownRestHeadway`, `setWeekendHeadway`, `stepWeekendHeadway`, `sendTrainCounts`, `setTrainCounts`, `pendingHeadway`, `headwayShown`, `setHeadway`, `setHeadways`, `sendHeadway`, `headwayTrains`, `queueHeadway`, `stepHeadway`, `setAutoTrains`, `headwaysOfTrains`, and the 15 fallbacks. About 300 lines.
- Stay (shared by the row set or the UI): `WEEKEND_SHARE_*`, `weekendCount`, `weekendHeadwayAt`, `restHeadwayStep`, `setWeekendShareAll`, `trainStep`, `refusedForCash`, `noteAnswer`, `folded`, `setTrainBuyCheck`, `setCarBuyCheck`, `pendingCars`, `stepLineCars`, `HEADWAY_MAX_S`, `headwayFloor`, `nextHeadway`, `autoTrainsFor`, `AUTO_SLACK`, `headwayFromMinutes`, `noteHeadwayLimits`, `headwayOfTrains`, `Intent`.
- The `periods <= 3` return, `ClockLine.rows.set`, the `line_row_trains` read, the `lineHeld` `rows` flag, `trainsNowAt`'s `lev`, `editCap`'s `byRow`, the `rows === 3` forks in clockEdits.ts.
- **Not in this task:** the worker edit ops `setTrainCount`, `setHeadway`, `weekendCounts` and their Rust setters stay: the load cap (game/capLoad.ts:42) and about 30 checks send them. `LineStats.autoS`, `weekend`, `restTph` lose their last game reader but stay: checks t1071, t1174, t2766 and t3521 read them. Dropping them would save two WASM reads per changed line and nothing a player sees; I would not file it.

## Readers, from a search (one owner each)
- **The three-level set** (owner: world.ts, deleted): guide.ts:14, :143 (`trainsShown`); lineRunning.ts:11, :22 (`restShown`); the checks in step 6; docs/track-and-service.md:2173, docs/ui-map.md:972. No UI file imports one (grep of all 28 names).
- **`LineStats.rows`** (owner: worker `periodsOf`, shaped once in `rowFigsOf`): world.ts:735, :747-749, :755-761, :765, :771, :802, :807, :813, :840, :849, :852, :860, :866-868, :873, :884-889, :905, :916, :936-944, :964, :976; bridge.ts:327-338; editCap.ts:50-55, :78, :126; money.ts:48; lineRunning.ts:21; LineInspector.tsx:569-572, :611; schedule.tsx:118-119, :123, :129; StationTimetable.tsx:67-69; clockSnapshot.ts:13-15, :572; protocolState.ts:417; stateRows.ts:941; stateRowsParts.ts:242-244, :275.
- **The same fork on row count**: clockQueries.ts:53; protocolEdits.ts:593; LineInspector.tsx:576; SchedulePanel.tsx:318; clockEdits.ts:374, :425; bridge.ts:327.
- **`trainsNowAt`**: lineRunning.ts:45; LinesTab.tsx:244, :549; GroupInspector.tsx:54; stationLines.ts:67; t3521-weekends.mjs:192, :211.
- **Rust row setters** (owner: wasm/schedule.rs): `set_line_row_trains` from clockEdits.ts:529, daily.rs:541, bus_tests.rs:722, :725, edit_bench.rs:250; `set_line_row_headways` from clockEdits.ts:531 (and :374, :425 after this); `set_line_row_weekend` from clockEdits.ts:533. `line_row_trains` stays for touched.rs:106, edit_fuzz.rs:519, edit_bench.rs:248, bus_tests.rs:720.

## Edit time and derived state
- **Edit time ok.** Each state read now calls `line_rows` and `line_row_headways` for a changed 3-row line (4- and 5-row lines already do) and drops `line_row_trains` for every line. Both are per line, rows times slots, no whole-world scan; `line_rows`'s `fleet_on` runs only for a line with mixed hours, as now. Weekend rows are already read for every changed line in one batched call (`line_weekends`). About 30 more numbers per line in `extra`'s compare. No new cache skipped, nothing per preview.
- **Derived state: none new.** `RowFigs` is read from the sim on every read. The three-level `LineStats` fields still come from `lines_info` at one slot per row; both are read fresh each time, and they agree wherever each row covers one slot.

## Production files
- app/src/game/world.ts#pendingTrains#trainsShown#stepTrainCount#setTrainCount#changeTrains#WeekendShown#pendingWeekend#weekendShown#restShown#sendWeekend#setWeekendShare#setWeekendCount#restTphShown#shownRestHeadway#setWeekendHeadway#stepWeekendHeadway#sendTrainCounts#setTrainCounts#pendingHeadway#headwayShown#setHeadway#setHeadways#sendHeadway#headwayTrains#queueHeadway#stepHeadway#setAutoTrains#headwaysOfTrains#fleetOf#rowTrainsShown#rowHeadwayShown#stepRowCount#setRowCount#rowHeadwayTrains#setRowHeadway#stepRowHeadway#setRowHeadways#rowHeadwaysOfTrains#setRowAuto#rowWeekendShown#setRowWeekendShare#setRowWeekendCount#restRowTphShown#stepRowWeekendHeadway#typeRowWeekendHeadway
- app/src/game/types.ts#LineStats#RowFigs
- app/src/workers/protocolState.ts#ClockLine
- app/src/workers/stateRowsParts.ts#periodsOf#NO_OWN
- app/src/workers/stateRows.ts#lines
- app/src/workers/clockSnapshot.ts#rowFigsOf#toWorld
- app/src/workers/clockQueries.ts#QUERY_HANDLERS
- app/src/workers/protocolEdits.ts#ToClock
- app/src/workers/clockEdits.ts#applyInner
- app/src/workers/clockPatchLines.test.ts#makeLineRow (only if the required `rows` trips the typecheck)
- app/src/game/bridge.ts#buildScheduleRows
- app/src/game/editCap.ts#baselineOf#isQuiet
- app/src/game/money.ts#trainShortfall
- app/src/game/lineRunning.ts#trainsNowAt#idleLines
- app/src/game/guide.ts#guideSteps
- app/src/ui/inspector/LineInspector.tsx#RailLineInspector
- app/src/ui/inspector/SchedulePanel.tsx#LineBody
- app/src/ui/inspector/schedule.tsx#rowsFigs#rowTph#busyTip
- app/src/ui/inspector/StationTimetable.tsx#hasWeekendDiff
- app/src/ui/inspector/GroupInspector.tsx#trainsNow
- app/src/ui/LinesTab.tsx#LinesTab
- app/src/ui/stationLines.ts#stationLineOrder
- sim/src/track/wasm/schedule.rs#high_rows#set_line_row_trains#row_headways#set_line_row_weekend
- sim/src/track/wasm/tests/line_tests.rs#t6267_row_setters_match_three_level_on_three_rows
- checks/t1792-idle-bullets.mjs, checks/t2123-tutorial.mjs, checks/t2794-phone-tutorial.mjs, checks/t3521-weekends.mjs, checks/t4170-one-path.mjs, checks/t2766-stopwait.mjs
- docs/ui-panels.md, docs/track-and-service.md, docs/ui-map.md
- Overlap: no open tree touches these files (t6242s, t6277, t6210, t5548nc checked; t5900 is the release tree).

## Done command, tests, fixture
- **Rust test** `t6267_row_setters_match_three_level_on_three_rows` in wasm/tests/line_tests.rs, copying the setup of `mixed_hours_none_low_reads_zero_trains_and_tph` (:351) without its `set_game_hours`, built twice. It shows, on a 3-row line in a 3-row game at default hours: each row setter (`set_line_row_trains`, `set_line_row_headways`, `set_line_row_weekend` with and without headways) leaves the same line data (trains, auto, weekend, extra) as its three-level twin (`set_train_counts`, `set_auto_headway`, `set_line_weekend_counts`, `set_line_weekend_headways`) on the other world; one undo takes each back to the same state; and `line_rows`'s trains, round trips and weekday rates equal `lines_info`'s. **Stop rule:** if any of these differ, stop and report the field: 3-row-only games would change, which she did not accept.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (not `--full`: no route or capacity change).
- `npm run check --prefix trainworld/app`; `node --check` on each edited check file (no standing checks run).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run (`node trainworld/checks/play.mjs`) on the real NYC save in the builder's own Vite:
  - at load, every line has `rows`, and `rows.trains`, `rows.roundTrip`, `rows.auto` equal `trainsNeeded`, `roundTripByLevel`, `autoS` (**stop rule**: any difference on NYC is a fault, since every NYC line is 3 rows at default hours);
  - on one line through the panel: High trains +1, switch to Headway and step High, step the weekend High count; each shows in the world and the save, and undo takes each back;
  - set another line to 5 periods ("Set for this line"), then the first line's panel shows three rows with no empty or NaN cell, and its High round trip is at least `roundTripByLevel[0]`.
- `node trainworld/checks/gates.mjs --change refactor`.
- Budget: App logic plus the Rust suite; no benchmarks. The orchestrator's NYC figure diff at landing should show no change: a load runs no edit path, and every NYC line reads the same places.

## Estimate and builder
- Similar finished landings, launch to landing: T-6264 (refactor, +217 -97) 78 min; T-5862 (delete, +158 -600) 65 min; T-5687 (delete, +65 -1230) 64 min; T-6107 (delete, +107 -263) 40 min. App logic agents' median is 18 min, the sim row's 40 (`agent_tokens.py stats`).
- This: about -420 +130 lines over 25 production files, a Rust helper and test, six check edits, one game run: **about 100 min, one landing** (under 150, so no split). If it must stop, the clean cut is after step 4 with typecheck passing; steps 5-7 become the rest.
- **Builder: Claude Opus** (her brief; quiet-wrong risk on the panel's money and headway numbers).

VERDICT: simplest
edit time ok: two cheap per-line reads for changed 3-row lines, one fewer for every line
derived state: none new
visible: nothing in a 3-row-only game at default hours (NYC); elsewhere a 3-row line's rows spanning several slots show the worst slot, as she accepted, plus delay marks by period
gaps: the worker's three-level edit ops and Rust setters stay (load cap and checks use them); LineStats.autoS/weekend/restTph stay for checks; not worth a task
