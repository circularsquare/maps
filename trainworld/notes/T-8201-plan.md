# T-8201: a line with an end loop shows its real headway (track lead, 12-28; fourth version, app only)

Anita, 12-28, on loop lines run both ways: "its obvious that its kinda just running the line twice. and it would be nice if we kinda hid that in 2 ways. first by making the headway halved [...]". Her other ask is T-8200 (`notes/T-8200-plan.md`), which lands first. [R] read. Nothing was run.

**The panel's headway is the gap between the line's trains where they all run.** On a loop whose two sets share track in the same direction (the sim's `loop_meet`) that is half the gap within one set: 8 trains and a 60 minute lap read 7.5 min, not 15. Riders already get that wait.

**Why not in the sim:** versions 2 and 3 changed what a stored headway means. Each check found about ten more places (`T-8201-check1.md`, `T-8201-check.md`): counts, weekends, snaps, overtakes, periods, a conversion of every old save. All that for one figure in a panel. The sim's headway per set is right as it is; only the panel says it wrongly. So nothing in the sim or in saves changes, and no line's trains can.

## The change
1. **One flag** `loopMeet` on `LineStats`, from `LineSvc::loop_meet.is_some()`, beside the line's other loop fields. Rings, buses, ferries and broken lines: false.
2. **One pair of functions in `app/src/game/world.ts`,** per set to shown and back: a factor of 2 where `loopMeet`, else 1. They are used only in that file's exported functions, so everything outside it is in shown headways:
   - out: `rowHeadwayShown`, `rowHeadwaysOfTrains`, `restRowTphShown`, the limits kept by `noteHeadwayLimits` as the panel reads them;
   - in: `stepRowHeadway`, `typeRowHeadway`, `setRowHeadways`, `stepRowWeekendHeadway`, `typeRowWeekendHeadway` (their `shown`, `least` and minutes are shown headways). Steps and rounding are done on the shown figure, then doubled, so every step is a whole one.
   - `setRowAuto`, `sendRowHeadway`, `rowHeadwayTrains`, `autoTrainsFor` and what waits for the sim's answer stay per set. `newHeadway.ts` and `SchedulePanel` then need no change.
3. **`schedule.tsx`:** the settled rate (`st.rows.tph`) and the pending one (`n * 3600 / trip`) become a headway through the same function; `autoTrainsFor` in the button's hover gets the per set figure. The round trip, a lap's time and the average speed don't change. `limitText` gets the shown limit.
4. Other readers of `rows.tph` or `rowHeadwayShown` (`StationTimetable.tsx`, `editCap.ts`, `lineRunning.ts`, the bridge): say in the report for each which of the two it wants. A departures list shows real trains already.
5. The offset cell keeps shifting one set's trains. Exact schedules keep a count per set. The most a player can set reads 2 hours on these lines instead of 4.
6. The headway's hover, on these lines only. Draft: "On the loop, trains alternate direction". On the string list for her.

## What stays as today
A line set by headway and switched from One way to Both ways keeps its headway per set: twice the trains, and now it reads half the headway, which is true. A new line's default is per set too. A line set by trains keeps its trains, and its shown headway doesn't move.

## Test
A unit test beside `world.ts`'s own: shown, typed and stepped headways on a line with and without `loopMeet`, a round trip through both functions, the least one. One game run on T-8200's fixture: type 7.5 min and read it back; the figure equals the gap between departures at a shared stop in the station timetable, on a weekday and a weekend. If it doesn't reproduce in 2 runs, stop and report. Typecheck. Budget row: app logic (the flag needs the tree's WASM). Opus or Sonnet, about an hour. **Stop and report** if a figure has to be converted outside `world.ts` and `schedule.tsx`.

## Production files
app/src/game/world.ts, app/src/game/types.ts, app/src/ui/inspector/schedule.tsx, app/src/workers/stateRows.ts, app/src/workers/stateRowsParts.ts, app/src/workers/protocolState.ts, sim/src/track/wasm/snapshot.rs, app/src/i18n/messages/en.json, app/src/i18n/context.json, docs/ui-inspectors.md

VERDICT: simplest (one figure said right at the file every reader goes through; nothing in the sim or saves)
edit time: same
derived state: none (one flag sent with the line's row)
visible: as asked
goals: none less true
