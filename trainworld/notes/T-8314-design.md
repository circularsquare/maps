## For Anita

**In Exact, you can set how long a line's trains stand at each stop. Stops you don't touch stay as they are now.**

Say a local leaves at 08:00 and an express at 08:06, and the express catches it near Kikuna. You open the local's schedule, find Kikuna and change its stop time from 30 seconds to 4 minutes. The local now stands on the passing track while the express goes by.

**Why only in Exact**

In Simple, you say how many trains run and the game picks the times. Change the number and every departure moves. Your 4 minutes would still be there, but the express might now come through at another time, and the local would stand at Kikuna for nothing.

In Exact, your departures stay where you put them when you press + or -. So a stop time you worked out keeps working.

| You change | In Simple today | In Exact today |
|---|---|---|
| The local's number of trains | All its departures move. The game works out the overtakes again | Your trains stay. + adds one in the widest gap, - takes one out where trains are closest |
| The express's number of trains | The same, for both lines | The express's trains stay too, if it is also in Exact |

For a fixed overtake, both lines should be in Exact. If the express is in Simple, changing its number of trains still moves it.

**What the game does with your stop time**

* It is a minimum. The game can still hold a local longer for an express.
* It can't be shorter than the normal stop time.
* It can be different in each direction.
* A longer stop makes the trip longer. The line might need another train, and you see that before you leave the panel.
* If you take the stop off the line, its stop time goes too.
* If you go back to Simple, your stop times are dropped along with your moved trains. The game already asks before it does that.

**What it doesn't do**

* It is the same for every train on the line. If an express catches only one local in three, the other two stand there as well. A stop time for each train could come later, if players ask.
* An added train might not line up with an express. You'd see that on the timetable chart.
* It doesn't fix overtaking in Simple. If the game gets one wrong there, that is a bug for us to fix.

**New text**

* Column in the schedule, in Exact: "Stop time"
* Trying to go below the normal time: "Trains need at least {time} here."
* Changelog: "In Exact, set how long trains stand at each stop."

--- for the orchestrator

**Status.** Design only. No task id yet. Read from code and docs on 12-29; nothing was run.

**One rule.** A stop's standing time is the larger of the train type's dwell and the player's stop time. Passing waits are added on top, as now.

**What exists** (paths relative to `trainworld/`)

* Dwell is one figure per line: `LineSvc.stand.dwell_s`, from the train type (`sim/src/track/params.rs`, `dwell_s`).
* Waits per stop already exist beside it: `Run.stop_holds`, per slot, added to the dwell in `profile_with_plan` (`sim/src/track/service/build.rs:870-877`). These are worked out by the passing plan, so the player's time must be stored apart from them.
* Exact's departures and count changes: `docs/track-and-service.md` "Exact daily trains"; `sim/src/track/daily.rs`.
* In Simple, a moved train is kept by its time of day and takes the nearest departure within half a gap after a count change; with none that near it waits, unused ("Moved trains" in the same doc). A stop time has no such key, which is the reason to leave Simple out.

**To settle in the plan**

* Where it is stored. `RunStop` (`sim/src/track/runs.rs:66`) goes with the stop through edits and is per direction, but Exact's data lives in `DailySchedule`. Pick one owner, and say what a reroute, a swap of ends and a loop visit twice do to it.
* Every reader of `stand.dwell_s` that means "time at this stop": `capacity.rs:461` (platform use), `build.rs:491` (`dwell_stops`), `build.rs:660` and `:775`. A long stop must fill its platform for as long as it stands.
* The passing plan caps a wait at the line's own headway minus the platform clearance, which includes the dwell (`sim/src/track/overtake.rs:565-569`). Check that a long stop time still leaves the game room to hold.
* Riders already on the train sit through the longer stop. Check that trip times pick it up through the profile with nothing added.
* An upper limit. Not chosen; it has to keep a train from blocking its platform for the next one.
* Stops and waypoints: a waypoint has no standing time, so it gets none. Buses and ferries are out.

**Order.** T-7791 (snap to a meeting in Exact) edits the same schedule window and chart. Do that first.

**Earlier decision this touches.** 2026-12-01 (T-4858): no per-station "Always hold locals here" switch. This is a time the player types in Exact, and Simple stays automatic, so that decision stands for Simple.
