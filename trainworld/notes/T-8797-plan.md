# T-8797 plan: the last train in takes the departure, the one waiting goes out of service

Track lead, 2027-01-02, read from master 70c67f652. Nothing was built; the change was tried on real trips inside the running game (below).
Build it after T-8234 has landed. The two don't touch the same file.

## Cause

When a line cuts its trains (after the rush, in the evening), two trains can be at a line's end for one departure. `Service::hand_over` (`sim/src/track/service.rs`) gives it to the one that came first, which then stands on the platform until it leaves,
on the big save often over 20 minutes. The second goes out of service, but first it has to come in, and the platform is taken. It stands outside, others queue behind it, and after 20 minutes the map drops it (`LATE_MAX_S`).

## The rule

**When two trains of a line could take the same departure, the one that came last takes it. The one before it goes out of service at the end of its own turnaround.**

So a train waits at a line's end only until another of its line can take over, and a train going out of service never waits for one that stands there for a later departure. Nothing is stored and nothing is added to what `hand_over` reads.
Nothing simpler works: making the map's guard let the second train in would draw two trains on one platform, and dropping it sooner is still a train that vanishes. Track rules: 0 added, 0 removed. Goals: none less true.

**Exception, kept as today: a train held across an edit.** When a player's edit changes a line while a train stands at its end, that train keeps its departure. The player is looking at it, and it would otherwise vanish at the click
(T-3645 was a report of that). The train after it can then wait outside once, for at most one departure.

## What changes, and where

`Service::hand_over`, only the branch for a train that has arrived:
- Today: if it can take the next departure and the queue has room (empty, or the train was itself held across an edit and there is a second place), it joins; else it leaves service.
- New: if it can take the next departure, has no room by that rule, and the train at the front was not held across an edit (`from` equals `ready`), the front one leaves the queue and the arrived one takes its place. Else as today.
- One train leaves the running count either way, at the same event. So whether the queue is empty at each departure, which departures run and the fleet count stay the same. The train that left keeps the `end` it has (its own turnaround) and no `next`.
- Pairing still uses the unmoved times (`ready`, unmoved departures), so moving a train by hand still brings none in or out.

Rewrite the function's doc comment, and in `docs/track-and-service.md`, "Trains on a running line", the sentence "A train that finds another already waiting, or no departure soon enough, leaves service at the end of its turnaround."

**Not in this task:** letting a train that goes out of service leave before its turnaround is over. Tried on the same trips: 31 to 24 vanished at 13:00. Too little for a second rule.

## Who reads it

Found with grep for `line_trips`, `line_trips_stored`, `ref_trips`, `svc.trips`, `.next` and `takes(`. `hand_over` stays the one owner; all of these read its result.

| Reader | Effect |
|---|---|
| `wasm/service.rs:141` `trips`, `:943` `trip_row`; in the app `nextTrip` (`profiles.ts:153`), `trainGuard.ts:997` and `:1106`, `trainFollow.ts:29`, `stationLife.ts:293`, `game/boarding.ts:393`, `TrainInspector.tsx:122` | the same rows with other ends and next trips; no change in code |
| `clockDemand.ts:279` `sliceTrips`, `terminalBays.ts:199` `assignBays` (places at the ends) | a train out of service frees its place at its own end; no change in code |
| `wasm/service.rs:169` `line_trips`, `:260`, `:778` (the timetable window) | its bars show the shorter stand of the train that leaves |
| `wasm/service.rs:1143` (departures at a station), `boarding.rs:981` | read departures, not ends: same |
| `move_train.rs:132`, `:151`, `:228` (how far a train can be moved) | reads which train takes a departure. Where two could, the one that came last has less time before it, so the range earlier gets smaller. Right: that train runs it |
| `timing.rs:887` `floor`, through `ref_trips` | **the one way a figure can change:** a departure the player moved earlier, at an hour when its line cuts trains. Its new train may be short of its stand, then it runs the plain timetable, as `floor` does for every moved train. Trains no move touches are skipped there |
| `service/tripkey.rs` | its key names what `hand_over` reads; nothing new is read |

Edit time: none. The same single pass over the same events, one comparison more. Derived state: none.

## Tests

All under "Trains on a running line" in `docs/track-and-service.md`; no track rule row is involved.

1. New, `service/handover_tests.rs`, on hand made trips like `a_stretch_change_uses_the_fleet_at_both_ends`, with a fleet cap. Three trains ready one after another before one departure: the last takes it and stands until it leaves, the two before it have no next trip and end at their own `ready`.
   The list of departures that run is written out in full, from the other end too. Check on master first that the same list comes out there: only who takes the departure may differ.
2. New, same file, on `corridor(6)` with `terminals_at_dead_ends` and `headway_line` at three different headways, as `t7412_one_trip_takes_each_train` builds it, over a whole day: no train goes out of service that could have taken a departure for which an earlier train of its line waits.
   It must fail on master. If no hour there has two trains waiting, make the evening headway longer; if it still doesn't fail after two tries, stop and report.
3. `two_trains_waiting_at_terminal_hand_over_in_fifo_order` is the exception above and must pass **unchanged**. So must `transition_tests.rs`, `move_train/tests.rs`, `gap_pass_tests.rs`, `t7409_each_trip_names_its_next` and the trip memo's tests.
   No expected result is approved to change. One that does: stop and report it with old and new.

Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` while building, once `test --full` before the report (the change moves no routes, but every line's trips pass through here), then `agent_cargo.py wasm` for the count.

## The count that shows it is done

One game run in the tree, big save (`checks/player-saves.json`), 1 core, about 4 minutes: `play.mjs start` with that save, then `play.mjs do --file artifacts/trainworld/scratch/track-lead/t8797/count.js --full --timeout 110`. It runs the map's own guard over the hour from 17:00.
On master 2027-01-02, before T-8234:

| 17:00, big save | Today (`before`) | Expected (`after`, tried by swapping the trips in the page) |
|---|---|---|
| Trains that could have been swapped (`swaps`) | 303 | 0 |
| Trains that vanish | 50 | 10 |
| Trains held back at any moment (`heldPerFrame`) | 38.8 | 9.6 |
| Waited over 5 minutes for a platform (`over5`) | 104 | 16 |

**Done: in the tree `swaps` is 0, and `before` comes out near the right column.** A `swaps` above 0 is explained train by train, or it isn't done. The other numbers are for the report, not a limit: T-8234 and the places at the ends, which the page couldn't work out again, move them a little.
`deps` (departures in the hour) must be the same as on master, in the same session if a master game is open; else test 1 and the landing's figure run carry that.

Other hours, tried the same way: big save 13:00, 104 to 31 vanished and 148 to 53 held; 18:00, 4 to 3. Typical save 10:00, 2 to 0. Typical 20:00, held 11.7 to 9.7, but vanished 1 to 2: that one (line row 34) stood between stations and not at an end. I didn't look further; T-8234 wasn't in.
Landing: the usual figure run on the typical save. Expected: no change. A change means the `floor` row above or a mistake: say which line.

**What stays:** 31 trains still vanish at 13:00. Of the 31 waits over 5 minutes for a platform left then, 18 are behind a train of another line that shares it. No task until someone looks.

## Player text and changelog

No strings. One raw changelog item, area `scheduling`, a fix: "trains going out of service no longer wait outside a full last station and vanish".

## Deletes

None: the rule is replaced in place. The old sentence in the doc and the function's comment go.

## Production files

- `trainworld/sim/src/track/service.rs#hand_over`
- `trainworld/sim/src/track/service/handover_tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/changelog/next.json`

Estimate: 60 minutes to landed. Builder: **Astra**. One function, the rule and the exception are settled, and the tests and the count catch a wrong answer. Opus isn't needed; the usual review after it.

VERDICT: simplest

## After the plan check (orchestrator, 01-02 05:00; these win over the text above)
Check: notes/T-8797-check.md, passed with fixes. Astra builds it, an Opus review follows (it changes which train runs what on every line that cuts trains).
- **One more reader:** `sim/src/track/gap_pass.rs` takes `t.next` and `t.takes` from `line_trips_plain` and works out how far a departure may shift (`room`). With the later train on the departure there is less room, so the 90 s gap and auto-spaced lines sharing track can move by seconds in hours when trains are cut. `timing::floor` reads those moves too, not only the player's. Read both; the landing's figure comparison names the lines that moved and why.
- In `hand_over` the waiting train is replaced in its place (`*wait.front_mut() = i`), never popped and pushed back, so a train held over an edit keeps its turn.
- `count.js` takes its ready time from the moved draw time, so a train the player moved can show up as a swap: explain those, don't chase them. On a busy computer its 8 s wait can run out before the hour's trips are there: wait for them.
