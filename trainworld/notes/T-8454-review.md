**Faults**
1. **The departures board still shows what ran.** `SchedulePanel.tsx:124` reads `station_departures`, which calls `svc.line_trips` (`sim/src/track/wasm/service.rs:272`, `:286`). The board sits beside the timetable in the Exact window and starts at the top of this hour. At 12:19, move the 12:05 tram to 12:40: the timetable shows only 12:40, the board shows 12:05 and 12:40. A removed 12:05 also stays on it. The plan exempts only the separate station window, so read `Stored` for this board.
2. **Remove or a second drag before the redraw uses the old second.** `TrainTable.tsx:843` sends `found.at` and `:871` the drawn `dep`, both from the old trips. Press +1 min, then Remove at once: "That tram is not in the timetable any more", while it is still drawn and stays. After a bigger step, `pickedOf` (`TrainTable.tsx:521-527`) can briefly match a neighbour, and Remove then takes that one out. The old 2 s search refused this too, but the new reason is untrue. Wait for the pending move, then use its landed second.
3. **Own weekends, stepping across midnight** (older fault, new untrue reason). `schedule.rs:139` takes the kind of day from `dep`, and `trainMove.ts:67` lets `dep` run into the next day. Friday 23:59 +1 min correctly stores weekday 0:00. A quick second +1 then looks in the weekend list: "not in the timetable any more", or it moves the weekend's own 0:00 tram. After a redraw, `TrainTable.tsx:837` can also leave a weekend tram picked. Wrap the stepped time within the train's own local day in both places.

**Minor**
4. + at 1,440 each way is now silent with no reason (`schedule.rs:732`). `DailyFull` is raised only by Add (`:628`).

**No fault found (by reading; nothing run):** other `line_trips` readers, whole seconds from typing, dragging and stepping, undo, fleet purchase against `moved_daily_fleet`, stop times through move, add and remove, tram or train wording, no-change silence, Simple moves. No 2 s search is left.
VERDICT: FIX 3
