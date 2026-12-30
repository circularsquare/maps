# T-8351: say when a dragged train needs one more train

**Call made mid-build, 12-29 21:54 (orchestrator, to t8351):** Review: trainworld/notes/T-8351-review.md in the main copy (Neon, FIX 2). Both are right. 1. moved_daily_fleet returns the fleet after the move and the fleet now, from the same state, and the hint compares those two (daily.fleet can be old just after another edit). 2. An edit to this line that arrives during a drag (Ctrl+Z, Simple/Exact switched, the line deleted) ends the drag: no drop, no tag. Not on any new w.version as the review says: the world also changes when ground lands or trips come in, and that must not take the train out of the player's hand. Key it to what the drag was drawn from: this line's own departures and mode. Write notes/T-8351.md, which is missing. A test for each where one can be written without the game. Then the filtered Rust test, compile check, gates. SchedulePanel.tsx is also changed by t8224 (sounds), which lands first; the landing joins them.

Worth doing: yes, small, mostly for what the reading turned up: **with a mouse the drag hint never shows at all.** `ui/tip.ts` puts every hover away on a press and on each move with a button held (`if (e.buttons) return hide()`), so the time and the meeting T-7791 writes while dragging are never seen. Found in the code, not run; the builder confirms it first, with a real held mouse. If it does show, step 1 falls away. And dropping a train can spend money without a word before it: the trains are bought at the drop. The panel's "5 trains needed" only changes afterwards.
**The rule afterwards:** while a train is dragged, its hint gives the new time, the meeting if there is one, and the trains needed if they are more than now, with the price if any must be bought.
## Steps
1. `ui/tip.ts` `move`: a held button hides the hover unless what is under it has `data-tip-drag`. `MareyChart.tsx` `onMove` sets that on the canvas once the train has moved; `onUp` takes it off. The watch that is there refreshes a hover whose text changes under a still pointer, so a later answer shows by itself.
2. `wasm/schedule.rs`: the part of `move_daily_train` that finds the departure and makes the new timetable becomes `moved_daily(...) -> Option<DailySchedule>`; the edit and the new read-only `moved_daily_fleet(id, run, from, to, weekend)` both use it, so the hint counts exactly what the drop does. The count is `daily_fleet_most`'s own (weekdays or weekends, whichever needs more), split so it takes a timetable. A refused move gives an empty answer: no line.
3. A question `movedFleet` in `protocolEdits.ts` and `clockQueries.ts`, asked with an `asker` as the rebuild quote is (`PickQuery` in `clockClient.ts`): one in flight, only the newest waits, older ones dropped.
4. `SchedulePanel.tsx` makes the text (it has the trains needed now, the vehicle and the price rule `carsCost`); `TrainTable.tsx` turns times into local seconds once, for this and the drop. `onMove` writes time and meeting at once, then adds the lines when the answer is still for the time shown.
Nothing is deleted. About +55 lines of production code. Nothing is kept or saved.
## The questions asked
- **Both apply?** Both show, one line each: time, meeting, trains needed, price. They don't compete: the meeting is why the time was taken, the train is what it costs.
- **Does the page know?** No. It has the departures and today's count, but the count for another time needs each period's trip and turning times and the sim's own day-long count (`run_day`). A copy of that in the page would be a second rule.
- **How often, at what cost?** Only when the time changes (15 s steps), never more than one at a time. One count goes through the line's departures for two or three days: typically a few hundred, at most 2,880 a day. It doesn't grow with the save, only with this line. Not timed. While the worker is busy with an edit the lines come late or not at all; the time and the meeting don't wait.
- **How often would a player see it?** Whenever a move uses up the train's spare time at an end: T-7791's look met it in an ordinary drag (5 to 6).
## Text: nothing new, both reused as they are
- `schedulePanel.dailyFleet`: "6 trains needed" ("trams" on a tram line), as on the panel beside the chart. Only when more than now.
- `lineInspector.extraCars`: "Extra cars cost $1.2M", under it, only when `carsCost` is above 0; spare trains the player owns cost nothing.
Not said: fewer trains needed, or a train close behind another of its line (the task's context mentions it, its goal doesn't).
## Proof
Stays the same: every edit's result, prices, the hover everywhere else (still hidden while a button is held). `exact_daily*` tests pass with no expected value changed.
New Rust test: for a move that needs one more, one that needs none, a weekend one and a refused one, `moved_daily_fleet` equals `line_daily_deps`' count after the same `move_daily_train`.
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test exact_daily` (name the new test to match), `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, one game run with `node trainworld/checks/play.mjs`: an Exact line, the mouse held mid-drag, one screenshot on a time that needs another train; drop it and the panel shows the same count.
Docs: `docs/ui-inspectors.md` "Meeting on single track", `docs/ui-panels.md` "Hover tags". Changelog: "dragging a train on the timetable chart shows its new time, and tells you when the line needs another train". Waits for nothing. Astra, about 60 min.

## After the check (this wins over the steps)

- The find holds: with a button down the hover tag is hidden and unwatched (T-8351-check.md).
- No new `#[test]` under sim/src/track: extend `exact_daily_fleet_counts_each_slot_trip` or `exact_daily_weekend_cost_and_undo_delete`.
- Game run on the typical save, or New York with two Exact lines on single track. Not reproduced in two runs: stop and report the shape needed.
- The first move past 4 px still hides the tag (capture before bubble): the probe moves in several steps, and the tag must show from the second one on.
- `carsCost` takes cars: `(new trains - trains now) * st.cars`. `SchedulePanel.tsx` imports it.

## Production files
- `trainworld/app/src/ui/tip.ts#startTips`
- `trainworld/app/src/ui/inspector/MareyChart.tsx#MareyBody`
- `trainworld/app/src/ui/inspector/TrainTable.tsx#TrainTable`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx`
- `trainworld/app/src/workers/clockClient.ts#PickQuery`
- `trainworld/app/src/workers/clockQueries.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/sim/src/track/wasm/schedule.rs#move_daily_train`
- `trainworld/sim/src/track/service/lattice.rs#daily_fleet_most`
