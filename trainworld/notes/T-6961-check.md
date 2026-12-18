1.
VERDICT: simplest
Reading `l.stops` and `LineStats.backRun` through `lineRuns.ts#runStops`, `#run0Stop` and `#runsOf` with `TtLayout.rowOf` / `Src.rowOf` indexed per run in that run's own order ([ttRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ttRows.ts#L26), [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L106)) removes all mirrored `n - 1 - k` / `n - 2 - k` assumptions without storing anything new.

2. edit time ok
All changes are panel-only reads in `ui/inspector/` keyed on `w.version` as today: O(stops) per line in `lineRows`/`groupTable`/`sourcesOf`, and `toRun0` knots built once per answer/render in [MareyChart.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L204-L233) instead of looping stops per profile point. No edit, frame, hover or whole-save path is touched.

3. derived state: none
Every view reads `l.stops` and `LineStats.backRun` from the same `WorldView` snapshot (`w.version`).

4. visible: as asked
Matches the task's Goal and the orchestrator's call: way-back timetables list the way back's own stops and times, the Marey chart draws way-back trains at the right heights and names/draws grid lines for way-back-only stops, the departures board and station timetable name the right next stop/terminus and open for way-back-only stops, and group timetables stay as today. No new player text or controls.

4b. limits: ok
No fixed speed/memory stop rule, and no penalty, rule or test limit removed.

5. gaps: two fixes needed before launch
- **`useColumns` truncates when the way back has more stops than the way out:** [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L497) passes a single `lay.rows[0].length` into `useColumns(srcs, rows, day0)` ([TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L219), [:263-264](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L263-L264)). When an exact line adds a stop on the way back (`lay.rows[1].length > lay.rows[0].length`), `new Float64Array(rows)` for `dir === 1` is too short, so writes at `row >= lay.rows[0].length` are silently dropped and `Cells` loses the tail stop(s). Fix: pass both direction counts (e.g. `rows0 = lay.rows[0].length, rows1 = lay.rows[1].length`, so memo deps stay primitive) and allocate `new Float64Array(dir === 0 ? rows0 : rows1)` with `lo = nRows`.
- **Orchestrator's Marey chart call:** the plan builds `toRun0`'s knots inside `drawn`'s `useMemo` ([MareyChart.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L204)) and leaves SVG labels/grid lines on `l.stops` only ([MareyChart.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L479-L502)). Move the knot list above `drawn` so both `drawn` and the SVG labels/grid lines share `toRun0`, and append any way-back-only stop (`st.backRun[m]` with `run0Stop < 0`) at `yOf(toRun0(..., 1, st.stopS[1][m]))`. Also exercise an added way-back-only stop in the Berlin game run (the current Berlin shape only drops a stop, so it wouldn't test either the `rows[1] > rows[0]` fix or the new Marey label/grid line).
- Readers, done command, and existing tests check out: grep confirms no other callers of `TtLayout.rowOf`, `lineRows`, `groupTable`, `toRun0`, `depDirection`, or timetable `l.stops.some` checks; `station_departures` / `station_timetable` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L242-L253)) already emit `k` in run `r`'s own stop order; no new off-by-default setting or edit pricing path.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L370) has no `{goal:...}` tag on `T-6961`. [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) has no timetable or chart goal, and this plan adds no refusal, rollback, edit-path work, map-drawing change or demand/data change.

CHECK: PASS WITH FIXES
