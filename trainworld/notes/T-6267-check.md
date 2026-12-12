1. Does a simpler model exist?
VERDICT: simplest
The sim already stores five places per line and `ROW_PLACES[0] = [0, 1, 2]` reads a 3-row line's three ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L27), [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L337-L358), [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L501)). Dropping the `periods <= 3` early return in [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L242) removes the three-level vs. row fork at its source, deleting ~300 lines and 15 fallbacks in [world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L266-L976) without adding any parallel path. Leaving the worker ops (`setTrainCount`, `setHeadway`, `weekendCounts`) and `LineStats.autoS/weekend/restTph` in place for [capLoad.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/capLoad.ts#L41) and ~30 checks is right-sized.

2. Edit time
edit time ok
`StateRows.lines` only calls `lineOwnOf`/`periodsOf` for `deep` (changed) lines ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L921-L933)). For changed 3-row lines, `periodsOf` adds `line_rows` and `line_row_headways` (both O(rows × slots) per line; `fleet_on` in [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L450) only runs when `net.mix(l)` is set) and drops `line_row_trains` for every line. `weekendsOf` already batches `line_row_weekend_in` with shared `Limits` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L249-L262), [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L480-L493)). No whole-world scan in a loop, no cache skipped, no per-preview work.

3. Derived state
derived state: none
`RowFigs` is constructed fresh in `rowFigsOf` on every state read ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L13-L16), [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L572)); no new state must be kept in sync after edits.

4. Player visibility
visible: as asked
In 3-row-only games at default hours (including NYC), each row covers one slot so figures are unchanged. In mixed-row or custom-hours games, 3-row lines match 4- and 5-row lines by showing each row's worst slot (accepted by Anita 12-12), `LineInspector` asks `lineDelays`/`lineWaits` by `period`, and `trainShortfall` checks cash against `st.rows.trains` ([money.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L48))—all accounted for in the plan.

4b. Limits and stop rules
limits: ok
No fixed speed or memory thresholds (stop rules are exact-equality checks on 3-row default-hours games in the new Rust test and NYC load). No penalty, rule, or test limit is removed.

5. Gaps
gaps: four minor fixes to fold in before launch (all readers of the 28 deleted `world.ts` symbols, `LineStats.rows`, `trainsNowAt`, `lineHeld`, and Rust row setters match a repo-wide `git grep`; no post-edit step or pricing path is added, and no overlap with T-6017):
- [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L574-L575): once `byRow` is removed and `period` is always passed to `lineDelays`/`lineWaits`, replace `lev, byRow` in both `useClockQuery` dependency arrays with `period`; otherwise a 3-row line in a 5-period game won't refetch delays/waits when `period` changes while `lev` stays `0`.
- [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L329): `lineRowOf` spreads `...(rows ? { rows } : {})`, which must become `rows,` once `ClockLine.rows` is required (add `#lineRowOf` to the Production files entry for `stateRowsParts.ts`).
- [t1792-idle-bullets.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1792-idle-bullets.mjs#L33-L34): `lev` is a `Demand` string from `ck.demandAt(ck.lineSeconds(st))`, so converting `w.setTrainCount(l.id, lev, 0)` to `setRowCount` needs `ty.DEMAND_INDEX[lev]` (not hardcoded row `0`).
- [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2173-L2174): line 2174 also names `pendingHeadway` (update to `pendingRowHeadway` alongside `pendingTrains` -> `pendingRowTrains`).

CHECK: PASS WITH FIXES
