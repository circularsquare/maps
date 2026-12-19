VERDICT: simplest

1. One invariant (every counted boarding lands in one slot: `l.stops` then way-back-only stations in run-1 order, summing to riders) and one stored mapping (`LineToday.at` filled in `readToday`, replacing the side map `readFor` and deleting the dead `byStation` reader/branches in [today.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L52)). Keeping the first `l.stops.length` slots untouched preserves every positional reader; sharing `back_slots` between [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L336-L348), [day.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/day.rs#L195-L212), and [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L174-L185) and reusing `runsOf` in [StationsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StationsTab.tsx#L159) avoids duplicate rules.

2. edit time ok
`back_slots` in [day.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/day.rs#L198) does the same per-line scan `run0_stops` already does; `countedStops` in [lineRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRuns.ts#L26-L31) runs once per asymmetric line per `today` poll (4/s while a panel is open) and reuses `l.stops` for all other lines. No whole-world scan in a loop, no cache skipped, no whole-save work on edits.

3. derived state: `LineToday.at` in [today.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L29-L53), filled from `world.peek()` in `readToday` and kept in sync by the existing T-648 `world.subscribe` remap ([today.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L416-L438)). It replaces `readFor` ([today.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L412)), so net derived state does not grow.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L357-L359): way-back-only stations show boardings and the line bullet in the station panel, Stations tab, city panel's station list, and the line panel's stop list ([ExactStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ExactStops.tsx#L125-L136)). The unasked follow-up (transfer bullets, group panel, city top lines) is left out of the build as a question.

4b. limits: ok
No fixed speed/memory stop rule, 0 track rule rows added or rewritten, and no penalty/rule/limit removed (the only test expectation updated is `v[2]` from `n0` to `n0 + 1` in `t6957_the_way_back_boards_on_its_own_stops` at [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/tests.rs#L1734), which is the fix itself).

5. gaps: none
Independent `git grep` confirms all readers of `byStation`, `readFor`, `lineBoardingsAt`, `stationsToday`, `stationRows`, `DayKept::block` (`clockMoney.ts:585`, `today.ts:288-292`, `boarding/tests.rs`), and `line_visits`/`Visit.place` (`ExactStops.tsx:125-136` is the only reader of `place`; `readToday`'s other callers in [achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts#L637), [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L529), and [TroubleList.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TroubleList.tsx#L160) keep the same signature). Minor implementation note: in [today.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L389), keep `at` paired with `stops` when restoring `settled` during `pend.get(id) === "change"`. Done command, fixtures (`double_line` and T-6960's Berlin shape), and budget are sound; no setting starts off and no edit pricing path changes.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L357) carries no `{goal:...}` tag. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true (display-only change, no refusals, rollbacks, or performance/route regressions).

CHECK: PASS
