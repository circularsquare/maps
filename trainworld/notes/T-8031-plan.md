# T-8031 plan: one line marks reader and one set of timetable cells

Read 12-27 on master (d5069e635). Nothing was run. Paths without a folder are in `trainworld/app/src/ui/inspector/`.
**Two of the three copies are folded here. The stop removal guard is left out**: T-8011, T-8017 and T-7783 change what it guards and sends,
so it would be written twice. The task's Goal line needs that part taken off (see "Left out").

## Rule
Each answer or cell has one reader: a line's marks are decoded in one place, and a weekday and a weekend cell are the same component, told which day it is.
Nothing simpler: the two cells send different edits, so one flag has to stay. No track rule rows added or removed. No goal is touched.

## What is really a copy
**Line marks: yes.** `marksFrom` + `markTip` (LineInspector) and `flatsFrom` (MareyChart) walk the same `line_marks` answer with the same stride, the
same "Line 5" fallback, the same nearest station and the same two messages. The chart also reads the place within the gap, and leaves out marks no other line uses.

**Timetable cells: mostly.** `LevelCells` (65 lines) and `WeekendCells` (54). Since 12-13, 7 commits changed the first and 6 the second, and all 6
changed both. Real copies: the round trip hovers, both steppers' layout, the typed count's rules, the limit and red state, the order of the two cells.
Only alike: the edits they send, how the shown headway is found, and what a headway step does at its ends (`game/world.ts`). Those stay two.

**`period` and `manyOf`: dead.** `Schedule` never reads `period`; four callers pass it. `manyOf` has no caller.

## Where the copies differ today
Changes a player could notice, both small:

| What | Today | Pick |
|---|---|---|
| Names in a mark's hover, two or more other lines | Stops list: "Also used by A, B, C". Chart: "Also used by A, B and C" | "A, B, C" in both. `i18n/context.json` tells translators the names are joined by commas |
| Weekend stepper's hover (what a step buys), in the seconds a weekday headway edit is being worked out | Counts the old weekday trains. The weekday cells count the new ones | The new ones in both |

Differences that stay, since each has a reason or lives in `game/world.ts`. The one component keeps them:

| What | Weekdays | Weekends |
|---|---|---|
| Marks no other line uses | Stops list shows them ("No other line uses it") | (the chart leaves them out: it draws where other trains cross) |
| A raise the cash can't cover | The cell shakes and turns red (`refusedRaise`) | Only the notice; nothing records a refused weekend raise |
| Hover on the headway of a line set by count (time lost to other lines) | Yes | No: the round trip and wait read there are the weekdays' |
| Plus at the longest headway | Refused, shakes | Goes to no service |
| Hover on a headway step that can't move | Names the same count again | Only the Shift and Ctrl hint |
| Minus where the count is over what the track takes | One step down | Down to what the track takes |
| An odd count typed on a loop run both ways | Rounded up to even | Kept odd |
| Screen reader labels, tutorial marks | Its own label; has `data-guide` | Its own label; none, or the tutorial would point at two cells |

The odd weekend count on a loop looks like an oversight (docs say a loop's count is rounded up). Not fixed here: what the sim does with it wasn't checked.

## Change
1. **New `lineMarks.ts`**: the mark type (crossing, gap, place in the gap, near, others), its decoder and `markTip`, moved from LineInspector with the
   place added. A new file, since either panel importing the other would add an import loop.
2. **LineInspector**: import both; `RouteMarks` stays there. **MareyChart**: `flatsFrom` and `Flat` go. The query decodes with the shared reader, keeps
   the marks with other lines and adds the distance from `st.stopS[0]` as today; the hover text comes from `markTip` where the mark is drawn.
3. **schedule.tsx**: one `ScheduleCells` with a `weekend` flag replaces both. At the top it works out once: the weekday counts (with the pending headway's,
   as `LevelCells`), the weekend counts, which of them is this cell's and which the other day's, the trains an hour, the headway (null on a line set by
   count), the limit. Then one count layout and one headway layout. The flag picks only the edit functions, the label, and the rows of the second table above.
   `DaySections` passes `weekend={row === 1}` with that day's limits and caps.
4. `Schedule` loses `period`, and its four callers stop passing it; BusInspector's `periodAt` import goes with it. The comment's words on `period` go, and
   `manyCap`'s comment no longer refers to `manyOf`.
5. `docs/code-map.md`: `lineMarks.ts` beside `lineTrips.ts`.

## Traps
- `auto` is the weekday headways or null. A weekend cell needs only whether it is null, plus its own headway from `restRowTphShown`.
- A weekday raise is cut to the cap before `setRowCount`; the weekend functions take the cap themselves. Don't move the cut into `game/world.ts`.
- `busyTip`, `refusedRaise` and `data-guide` are for weekdays only. The span that shakes may wrap both (no CSS picks direct children there).
- Weekend headway hovers keep the cut to the cap; weekday ones have none.
- Keep the cells two `td`s in one fragment: the Offset column and `DaySections`' `colSpan` count on it.
- If `ScheduleCells` comes out near the two old ones added together, stop and report: the fold isn't worth it then.

## Readers (grep, one owner each)
- `line_marks`: LineInspector.tsx:626, MareyChart.tsx:200. Owner: `lineMarks.ts`. (`map/gradeMarks.ts` has its own `markTip`, for grade marks: another thing.)
- `LevelCells`: schedule.tsx:410, 480. `WeekendCells`: schedule.tsx:480. Owner: `ScheduleCells`.
- `<Schedule period>`: BusInspector.tsx:563, LineInspector.tsx:986, SchedulePanel.tsx:332, 356.
- `manyOf`: none.

## Deletes
`marksFrom`, `RouteMark` and `markTip` in LineInspector; `Flat` and `flatsFrom` in MareyChart; `LevelCells`, `WeekendCells`; `Schedule`'s `period`; `manyOf`.
The message `schedule.many` is then unread. It stays: it sits in about 33 language files, many of them changed in t8014. It can go with the next clean-up of messages.

## Left out: the stop removal guard
- T-8011 makes a line one circle without ends, T-8017 puts waypoints among the stops, and T-7783 replaces the messages that take a stop off. The guard's
  "is it an end", the Shift click and both edits all change. T-7783 should fold the two copies, or a small task right after it.
- What is a copy: the test for a stop that can't go, and Shift ending the line. What isn't: the line panel's rows for a line turned round a loop.
- **What differs today**: in the group view a second click while the first is worked out does nothing, without a word. In the line panel it waits its turn.
  Pick then: the queue (`queueLineStopEdit` in `game/lineActions.ts`), with stops named by `refAt`. A player would see quick clicks in the group view all count.
- Not a difference: a station a loop passes twice. `drop_stop` in the sim takes the station off with all its visits, whichever view sends it.

## What the player will see
Commas in place of "and" in the timetable chart's mark hovers. Nothing else, apart from a weekend price hover that is right a few seconds sooner. No strings added or
changed, no changelog item.

## Edit time and derived state
No new query and no work per edit. The chart now looks up a station name for the few marks it leaves out. Derived state: none.

## Proof
Typecheck, then one game run in the tree on the typical save. Before the first code change (the tree is master then) and again after it, open the schedule window and
save the text and every `data-tip` of `table.sched` for: a rail line set by headway, one set by count, a loop if the save has one, a bus line. Do the same for the
stops list's marks and the chart's on one line that has some. The two sets must be the same but for the commas. Then one weekend step up and one typed weekend
count, each landing. One screenshot of the window. No benchmarks and no new unit test: the comparison covers it, and the cells are only layout.

## Production files
trainworld/app/src/ui/inspector/lineMarks.ts
trainworld/app/src/ui/inspector/LineInspector.tsx#RouteMark#marksFrom#RouteMarks#markTip#RailLineInspector#use
trainworld/app/src/ui/inspector/MareyChart.tsx#Flat#flatsFrom#MareyBody#use
trainworld/app/src/ui/inspector/schedule.tsx#manyOf#manyCap#LevelCells#WeekendCells#ScheduleCells#Schedule#DaySections
trainworld/app/src/ui/inspector/BusInspector.tsx#BusInspector#use
trainworld/app/src/ui/inspector/SchedulePanel.tsx#LineBody#BusBody
trainworld/docs/code-map.md

## Test files
None.

## Size and order
About 50 lines fewer (cells about 45, marks and dead code about 10, minus the doc line). An estimate from reading. 45 minutes, Sonnet: the open choices are made above.
**Can start now.** `checks/overlap.mjs startable` finds nothing in the way. t8014 changes one line of `TrainType` in LineInspector.tsx, which this doesn't touch; whichever
lands second rebases. T-7827, T-8011, T-8017, T-8016 and T-7916 share no code file with it. It can run beside T-8030.

VERDICT: simplest
