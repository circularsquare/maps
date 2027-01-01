# T-8599, T-8600, T-8601: the schedule window moves the marked train, keeps its height, and shows the time at the ends

**Checked:** pass with fixes (`T-8599-check.md`), both part of the build: `mareyMeet.test.ts` builds nine elements once `TRIP_STRIDE` is 9, and the heading "Set stop time for" also shows on a 2-stop Exact line, where `calls` is empty. Settled (orchestrator, 2026-12-31 20:58): all three tasks in one tree; T-8600 and T-8601 first, each working on its own, so they can land without T-8599 if its step 0 finds another cause.

**What changes for a player**
- The train marked thick in the chart is the one that moves when you click plus or minus, at once, also when it has already left. The train on the map finishes its trip as it was; it leaves at the new time from its next day.
- Changing a stop time no longer makes the panel jump, and a picked train stays picked.
- On Exact, the first and last stop show how long trains stand there, with one sentence on why it can't be set.

**Rust: T-8599 needs it** (small: `wasm/service.rs`, `service.rs`, `move_train.rs`). **T-8600 and T-8601 are app only** and can land without it. Build them first, so they can go alone if the Rust part is late for the cut.
Estimate: 75-100 minutes for one builder, of which T-8600 and T-8601 about 35.

## Causes

**1. Marked and moved (T-8599).** The thick line, the tinted column and the train the arrows send are one and the same pick (`TrainTable.tsx` `found`/`picked`/`target`; `MareyChart.tsx` `sel`). The difference is in what the window draws:
- **Exact line**: `wasm/service.rs` `schedule_trips` reads the stored timetable (`line_trips_stored`, since T-8454, which is in the build she played). A train that has left moves in the chart. I found no fault here by reading.
- **Simple line** (also a Simple line's train picked in another line's chart): `schedule_trips` reads what ran (`line_trips`, with `Service::eras`). A train that left before the edit stays where it was; only the number between the arrows changes. That is "nothing gets shifted".
- **Why the next train moved instead (likely, not reproduced)**: a Simple move is stored as a time of day and goes to the nearest departure of the *current* pattern within half a headway (`moves::secs`). After an earlier change to the line, a running train can be from the old pattern, so its move lands on a neighbour still to leave, like her 7:39.
- "Current time" in the pattern: a move applies to that departure every day of its kind (weekdays or weekends). Trains that left before the click keep the old times through the era.
- **What isn't proven**: her words match Simple exactly, but the task says Exact. Diagnostics (77) and (78) hold no schedule edits, so they can't tell which mode she was in. Step 0 settles it.

**2. The jump (T-8600).** `SchedulePanel.tsx` `useStopTimes` passes `reset = true` to `useClockQuery`. Each edit raises `w.version`, so the answer is null until the worker replies: the stop time rows unmount, and the heading flips from "Set stop time for" to "Departures" and back. Also, `StopTime.set` clears `pickedTrain`, which closes the 30 px arrow band over the timetable.

**3. The ends (T-8601).** `LineSvc::stop_times` leaves out a run's last stop unless trains carry on there (`carries_on`), so there is nothing to show. The time there is what is left between arriving and the train's next departure (`LineSvc::stand_left` plus the turnaround). It differs by train.

## Rule

**The schedule window shows the timetable as it is set now, and the arrows move the marked train in it; trains already out finish their trip as they left.** Exceptions: none (Simple, Exact, every mode). This replaces the branch in `schedule_trips`; the "what ran" reading stays for the map, riders and capacity only.

## Changes by file

**Step 0, before coding.** On master, in one game run, pick a train that has left and press plus: once on an Exact line, once on the same line on Simple. Expected: Exact moves, Simple doesn't. If Exact doesn't move, stop and report what you saw: the cause above is then incomplete.

**T-8600, `app/src/ui/inspector/SchedulePanel.tsx`**
- `useStopTimes`: drop `reset`; return null when not `exact`; return the answer with the `w.version` it was asked at.
- `StopTime`: key by `run/stop` only. Don't clear `pickedTrain` (a stop time changes no departure, and `pickedOf` finds the train by `at`).
- The stepper now stays clickable while an edit is out, so clicks must add up: keep the value last asked for, step from it and show it, until an answer whose version is at or past the world's version after the last edit. A refused edit drops it. Same idea as `from` in `game/trainMove.ts` `stepMove`; a small local state is enough.
- `useClockQuery.ts` keeps `reset`: `LineInspector.tsx` and `StationUpgrades.tsx` use it.

**T-8601, same file, `Board`**
- `st.daily` line, chosen station is the last stop of a live run (`dailyRuns`, `runStops(...).at(-1)`), and that run has no settable call in that row: show one `.sp-exact` row instead of the stepper.
- Value: ask `lineTrips` for the board's 24 hours (only while an end is chosen, with `useClockQuery`). For each trip of that run with a `next`: `next - dep - arriveS(net, p)` (`map/networkEval.ts` `arriveS`; `net` as in `TrainTable.tsx` `useColumns`). Trains that go out of service have no `next` and are left out. Show one duration when all round to the same text, else shortest-longest. No trips with a `next`: the sentence alone.
- Put the sums in `stopTime.ts` as a small pure function (`endStand(trips, arrive)` giving `[min, max] | null`).
- The sentence sits under it, `muted small`, wrapping. The heading stays "Set stop time for" so the picker doesn't move between stations.

**T-8599, Rust**
- `sim/src/track/service.rs`: `line_trips_stored` takes `row: Option<usize>`. `line_trips_on` goes if nothing else uses it (fold it into `line_trips`).
- `sim/src/track/wasm/service.rs`: `schedule_trips` becomes `line_trips_stored(net, l, None, t0, t1)` for every line. `line_trips`: drop `edited`, `lat` and the tenth number (it always equals `moved` now); `LINE_TRIP_STRIDE` 10 -> 9. `moved_info`: read the line's moves now, without the era search.
- `sim/src/track/move_train.rs`: `range_on` (both reads) and `group` use `line_trips_stored`, and `move_reach` gets no eras, so the arrows look up the train in the list the window drew. `cur` stays as it is (the player's own move, not the gap's or auto-space's).
- App: `lineTrips.ts` (`TRIP_STRIDE` 9, `set` gone), `TrainTable.tsx` (`Col.set` gone, `moved={found.moved}`). Typecheck after the WASM build (`agent_cargo.py wasm`).
- Readers checked: `TrainTable`, `MareyChart`, `bridge.ts` `getTimetable`, `bin/edit_fuzz.rs`, the board (`station_departures`), Rust tests. The station's own timetable window doesn't use `schedule_trips`.

**Also true after this, tell Anita**: on Simple, earlier hours of today in this window show the timetable as set now, not what ran before a change. Exact already does this.

## Other modes
- **Trams**, monorail, rubber tyred, maglev: same as trains in all three.
- **Cable cars, buses, ferries**: no Exact and no moving of single trains (`holdsTrack` false), so only the "as set now" reading changes.
- **Circle lines**: every stop can be set, the first one too (trains carry on), so no end row. Moving one train works on Exact; on Simple the arrows keep their reason (`trainMove.circle`).
- **Lines with a loop at an end**, and ends where trains turn back: end row. Ends where trains carry on without reversing keep their stepper (R95).
- Waypoints: not touched, none has a stop time.

## Texts

| Key | Old | New |
|---|---|---|
| `schedulePanel.endStop` | (new, label left of the value) | Stop time |
| `schedulePanel.endStopRange` | (new, the value when it differs by train) | {from}-{to} |
| `schedulePanel.endStopWhy` | (new, sentence under it) | Stop time at the ends of the line can't be set manually. It's a result of the other stop times and the departures. |

- The sentence is Anita's own, shortened: "stop time" for "dwell time" (the window's word), "the ends of the line" for "terminal stations" (a terminal is a building in the game), and "the departures" added because they decide it too. No vehicle word, so trams need no variant.
- Add the three to `context.json`; other languages come with the release sweep. No other text changes.
- Changelog, area scheduling, `--fix`: "fixed the schedule window not showing a shift for trains that already left"; and, not a fix, "Exact schedules show how long trains stop at the ends of the line". None for the jump: it came with the plus and minus buttons on December 31 (97225f31f), which no player has yet.

## Tests
- `wasm/move_tests.rs` `a_train_that_ran_moved_reads_the_move_it_ran` (rename: `a_train_that_left_reads_the_timetable_as_set_now`). **Expectation changes**: the train with its move taken back reads `moved` 60 -> 0 and `by` 1 -> 0. Extend it: move a train that left an hour ago by 60 s; its row reads `dep + 60`, `moved` 60, no other row of its run changes, and `svc.trips` at that time still has it at the old time.
- Same test, second case: change the line's count after the train left, pick a past row of `line_trips`, `move_train` by 60: accepted, and that row moves (today it is refused as NoTrain or moves another).
- `move_tests.rs` row width 10 -> 9 and the doc comment; `exact_past_edits_show_the_stored_day` stays as is and must pass.
- `wasm/kept_tests.rs` t8373 uses `TrackApi::line_trips` to see which trains are *out*: switch its helper to `a.w.svc.line_trips`, same expectations. `blueprint_tests.rs` 586 and 774 should pass unchanged; if one needs what ran, switch it the same way.
- `move_train/tests.rs` `a_move_leaves_an_era_at_the_edit` must pass unchanged (the running train stays put; a second click counts from the first).
- `stopTime.test.ts`: `endStand` with equal stands, different stands, and a trip with no `next`.
- No new track test. Run `agent_cargo.py test`, then typecheck.

## Game check (one run, the typical save)
1. Open a running train line's schedule, switch to Exact. Pick the train just left of the time line in the chart. Press plus 3 times quickly. The thick line and its column move 3 min right; no other train moves; the train on the map doesn't jump.
2. Pick a middle stop. Press plus 4 times quickly on a stop time. It ends 20 s higher, the picked train is still picked, and the height of the `.sp-board` top and of the window, read every frame (`requestAnimationFrame`), has one value throughout.
3. Choose the last stop, then the first: the row and the sentence show. Compare one value with the timetable: arrival at the end against that train's next departure. Screenshot `T-8601-end-stop.png`.
4. Switch to Simple (confirm). Change the number of trains by one, pick a train left of the time line, press plus: the thick line moves 1 min. Screenshot.

## Docs
- `docs/ui-windows.md` "Departures, timetable and chart": the Simple sentence ("the value of a train that has left ... stay as it ran") becomes the rule above; Departures gains the end row.
- `docs/track-and-service.md` "Moved trains", "A train that has left": keeps running as it did, the window shows the timetable as set now.
- `wiki/scheduling.md` "Stop time": one sentence on the ends.

## Production files
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx`
- `trainworld/app/src/ui/inspector/stopTime.ts`
- `trainworld/app/src/ui/inspector/TrainTable.tsx`
- `trainworld/app/src/ui/inspector/lineTrips.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/sim/src/track/service.rs`
- `trainworld/sim/src/track/move_train.rs`
- `trainworld/sim/src/track/wasm/service.rs`

## Risks
- **Step 0 disagrees** (Exact fails too): T-8599 waits, the other two land.
- `range_on` also serves `clamp_moves` in `retime`. Without eras it reads less, so no edit gets slower. A stored move could be clamped differently for a line edited that day; the figures on the typical save should not change, and the landing's figure diff shows it.
- Derived state: only the stop time last asked for, in the component, dropped on the next answer. Trips and profiles can be one world version apart for a moment, so an end's value may lag one answer.
- Goals: none further away.
