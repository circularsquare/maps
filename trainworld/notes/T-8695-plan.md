# T-8695 plan: move all trains of one direction at once in Exact

Plan, 2027-01-01, by reading only. [R] = read in the code. Same update as T-8684: after its steps 1 and 2, before its step 3.
**Worth building:** the single move already does nearly all of it, and about 50 moves a direction (a train every 20 min) become one.
## Rule
**With the box ticked, moving one train moves every train of its direction by the same time, on the kind of day shown, as one edit.**
## Where it sits
One new control: a checkbox in the row above the timetable, beside "Add train", only in Exact. That row already holds the direction switch and Weekdays / Weekends, and it wraps on a phone. Off when the window opens or another line is shown.
The player picks the train that should meet, then uses what is there [R]: the arrows over it (1 min, Shift 15 s, Ctrl 10 min), a typed time (8:23) or a typed shift (+4), or a drag in the chart (mouse only today). A typed time is one edit for any distance, on a phone too. The picked train lands on that time and the rest follow, so nobody works out minutes. No second stepper in the left column: it would need its own range, typing and hover.
## What the single move already answers, reused as it is [R]
| Case | What happens |
|---|---|
| Trains that turn round at the end | The other direction stays. A train arriving too late for its next departure leaves it to one that is ready, or to one more train (`run_day`) |
| One more train needed | Bought with the edit, refused without the money. On even gaps one end's wait grows and the other's shrinks, so mostly 0 or 1 more. The chart drag says how many and the price first; the arrows don't, as today |
| Lines that carry on at an end | Each direction has its own list, so the stand there gets longer or shorter. To keep it, move the other direction too |
| Two trains clash | Exact never refuses for that: a train waits, and the chart rings meetings on single track. The 90 s rule doesn't move Exact trains |
| Kinds of day | A train moved past midnight wraps round within its kind of day. "Same as weekdays" moves both; with "Custom" only the kind shown. Demand and T-8684 read weekdays |
| + and - on the daily count | After a move, + fills gaps and doesn't space the day anew, so the shift stays |
| Undo | One edit holds the whole day's list (`Op::DailySchedule`), so one undo. Ten arrow clicks can be several undos, as today |
The single move's only refusal for a clash, two trains at the same second, can't happen here: the direction keeps its gaps.
**Loops:** a two-way loop's directions move apart from each other; a one-way loop has one, so all its trains move and each lap keeps its gap. **Buses and boats:** no Exact, so no checkbox. **Simple:** none either, as Offset is that.
## What changes
1. `moved_daily` in `wasm/schedule.rs` gets `all: bool`, and so do `move_daily_train` and `moved_daily_fleet`, which both go through it. With `all` it adds `to - from` to every train of the direction, wraps and sorts, and skips the same-second refusal. Existing calls in the tests pass false.
2. `moveDailyTrain` and the `movedFleet` question get `all?: true`, set in one place: `SchedulePanel.tsx` `onDragMove`. The arrows over this line's own Exact train always go through `onDragMove` (by `stepMove`'s `drop`, as a chart drag does), ticked or not. A related line's train can be picked in the same table: it keeps its own single move (`moveTrain`), box or no box, as `onDragMove` names this line only. Same test as the Remove button: `exact && found.line === axis.num`.
3. `trainMove.ts`: before a move of all, wait for steps still out on other trains of that direction, then drop them: they name trains by their old times. In a chart drag only the dragged train follows the pointer; the rest jump at the drop.
**With T-8684:** the edit lists its line as changed, as every `DailySchedule` edit does, so the meetings are compared and trips calculate. Its wait row asks live, so it follows each step. Both change `SchedulePanel.tsx`, `clockQueries.ts` and `protocolEdits.ts`: one after the other, never side by side.
## Texts
- `trainMove.all`, checkbox: "Move all trains in this direction". On a one-way loop, where the table has no direction switch: "Move all trains". Trams likewise.
- `trainMove.allTip`, hover: "Move one train to move every train in its direction". One-way loop: "Move one train to move them all". Trams likewise.
- Changelog: "can move all trains in one direction at once in Exact"
- Wiki `scheduling.md`, after "Moving one train": "**Moving a whole direction.** In Exact, check "Move all trains in this direction", then move any train. Every train in its direction moves by the same time, on weekdays or weekends as shown. The other direction stays, so the line can need one more train."
## Risks, tests, done when
- The box is left ticked and one train was meant: one undo. It goes off with the window. Remove still takes out only the picked train, ticked or not. The label says "Move". Tests, `daily.rs`: all gaps kept, past midnight, both kinds of day, a one-way loop, fleet as previewed, one undo gives the old list and money back. One game run: type a time on a phone-sized screen, undo. Done when a 20 minute line's direction moves 7 minutes in one edit and one undo takes it back. No save change. **Estimate:** 90 minutes.

## Production files
trainworld/sim/src/track/daily.rs
trainworld/sim/src/track/wasm/schedule.rs
trainworld/sim/src/track/wasm/move_tests.rs
trainworld/app/src/workers/protocolEdits.ts
trainworld/app/src/workers/clockEdits.ts
trainworld/app/src/workers/clockQueries.ts
trainworld/app/src/game/trainMove.ts
trainworld/app/src/ui/inspector/TrainMove.tsx
trainworld/app/src/ui/inspector/TrainTable.tsx
trainworld/app/src/ui/inspector/SchedulePanel.tsx
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/en.json
trainworld/docs/track-and-service.md
trainworld/wiki/scheduling.md
trainworld/changelog/next.json
