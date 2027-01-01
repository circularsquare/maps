VERDICT: simplest

1. Simpler model: this deletes the Exact-vs-Simple branch in [wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L779-L786), drops the redundant 10th `set` column (`LINE_TRIP_STRIDE` 10 -> 9), drops the era search from `moved_info`, and folds `line_trips_on` into `line_trips`. T-8600 drops `reset = true` and `pickedTrain.value = null`; T-8601 reuses `lineTrips` + `arriveS` with no new WASM endpoint.
   rule: the schedule window shows the timetable as it is set now, and the arrows move the marked train in it, while trains already out finish their trip as they left; exceptions: none

2. edit time ok
   `range_on` (called by `clamp_moves`) switches from `line_trips_on` (with eras) to `line_trips_stored` (no eras, no shifts) in [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L131-L167), which does equal or less work.

3. derived state: local optimistic stop-time value in `StopTime` ([SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L291-L321)), cleared when `useStopTimes` answers at or past the post-edit `w.version` or on edit refusal; needed so rapid +/- clicks accumulate across async worker edits (same pattern as `pendingMoves` in [trainMove.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trainMove.ts#L78-L89)). End stand in T-8601 calls existing `arriveS` ([networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L191-L194)), matching `LineSvc::stand_left` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L639-L641)).

4. visible: as asked
   controls: none new

5. limits: ok

6. gaps: two minor fixes to include during build:
   - [mareyMeet.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/mareyMeet.test.ts#L42) builds a 10-element `Float64Array` for `lineTrips(...)`; trim it to 9 elements when `TRIP_STRIDE` becomes 9.
   - [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L156) currently gates `"schedulePanel.stopTime"` on `calls?.length`; on a 2-stop Exact line `calls` is empty, so gate the heading on `exact` (or `calls?.length || isEnd`) to keep `"Set stop time for"`.
   - Minor doc nit in plan Causes #3: `LineSvc::stand_left` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L640)) already includes the turnaround (`prof.duration` is arrival time); the plan's actual formula `next - dep - arriveS(net, p)` is exact.

   Hard-check answers:
   - **Marked vs moved train**: yes on both Simple and Exact, before/during/after departure and after an earlier edit. On Simple, `schedule_trips`, `range_on`, `group`, and `moved_info` all read `TripView::Stored` (current lattice + moves, no eras/shifts), so the drawn `t.dep` is the exact key `move_op` edits and `pickedOf` re-finds by `s.at === p.at` ([trainPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/trainPick.ts#L24)). On Exact, `schedule_trips` already reads `line_trips_stored`, `move_train` edits `DailySchedule` directly ([wasm/schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L151-L158)), and `movedTrip` tracks the shifted departure across `dep` changes ([trainMove.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trainMove.ts#L31-L44)).
   - **Readers of what ran**: nothing breaks. `TrackApi::trips` (map trains), `Service::trips` (boarding/crowding/delays), and `Service::line_trips` (`station_timetable`, `station_departure_counts`, `trip_day`, tests) stay on `TripView::Ran` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1598-L1650), [wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L141-L145), [wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L1154)). Only `TrackApi::line_trips` and `TrackApi::station_departures` call `schedule_trips`; `kept_tests.rs` `t8373` is already planned to switch to `a.w.svc.line_trips`.
   - **Saved state**: untouched. `line_trips_stored` is read-only; `clamp_moves` only updates runtime `Service::moves` (and on load eras/shifts are empty, so `Stored == Ran`); `Op::MoveTrain` and save format are unchanged.
   - **Jumping height cause**: yes, that is the whole cause. `useStopTimes` passes `reset = true` ([SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L288)), unmounting `.sp-exact` and flipping the heading to `"Departures"` while the worker answers, and `StopTime.set` clears `pickedTrain` ([SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L299)), collapsing the 30 px arrow band. All other queries in `SchedulePanel`, `Board`, and `TrainTable` (`daily`, `deps`, `gap`, `useColumns`, `useRelated`) already retain their previous answer across `w.version` changes.

## Goals

goals: none further away

CHECK: PASS WITH FIXES
