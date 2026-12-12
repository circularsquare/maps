The STOP finding in [T-6267-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6267-plan.md) checks out against master: open point 1 fails because [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L240) returns `rows: undefined` for every `periods <= 3` line and games start at 3 rows ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L169)).

VERDICT: simplest
Stopping until the readout decision is made, then unifying on `rows` for all lines (`T-6267a`) before deleting the three-level copy in [world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L266-L733) (`T-6267b`), is the simplest model: one row representation instead of two parallel paths.

2. edit time ok
As a STOP plan it adds no work. For the sketched split 1 (`T-6267a`), dropping the early return at [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L240) adds three WASM calls (`line_rows`, `line_row_trains`, `line_row_headways`) per deep 3-row line ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L921-L933)), plus ~24 numbers in `extra` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L941)); each call is O(rows × slots) with no whole-world scan (`line_weekends` is already batched at [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L247)).

3. derived state: none
Stopping changes nothing; the proposed split removes the 3-level vs. row fork rather than adding derived state.

4. visible: as asked
Stopping changes nothing visible; the plan rightly flags the mixed-row panel readout difference ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L443-L470) vs. [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L524-L555)) for Anita before any edit lands.

4b. limits: ok
No fixed speed or memory thresholds, and no penalty, rule, or test limit is removed.

5. gaps: minor omissions in the sketched split (`T-6267a`/`T-6267b`) to fold in if unblocked
- **Missed `LineStats.rows` readers for `T-6267a`:** [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L569-L575) (`byRow = !!own?.rows` also switches `lineDelays`/`lineWaits` from `level` to `period` at [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L86-L87), and `:611` swaps `roundTripByLevel`/`delayS`), [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L118-L129), [StationTimetable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationTimetable.tsx#L67-L69), [money.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L48) (`trainShortfall`, cash check on train buys), [editCap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/editCap.ts#L50-L55) (and `:78`, `:126`), [protocolState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolState.ts#L414-L417) (`ClockLine.rows`), and [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L272-L273) (`NO_OWN` sets `rows: undefined`).
- **Missed shared helper in `T-6267b` keep-list:** `headwayOfTrains` ([world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L719)) is called by `rowHeadwaysOfTrains` ([world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L868)) and must stay.
- **Undo history:** `row_headways` ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L373)) sends the same unconditional `Op::Batch([main, Op::Extra])` as `set_line_row_trains` ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L343)); both can skip `Op::Extra` when unchanged or 3-row (as `high_rows` does at [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L66-L69)).
- **Citation slip:** plan line 24 cites [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L424) (which is the `?patch=check` parity check) instead of [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L929) / [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L247) (`weekendsOf`).

CHECK: PASS WITH FIXES
