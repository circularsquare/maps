## For Anita

**I'd add one thing to the timetable you have already. When you move a train, let it snap to a time when it can pass another train at a station.**

Say you have single track from Oxford to Worcester, with two tracks at Charlbury.

You open the schedule, choose Exact and look at the chart. You can see where the trains going opposite ways would meet. If it's between stations, one of them will have to wait.

Drag the train from Worcester until the two meet at Charlbury. The game works out when it needs to leave Worcester. Let go and that's its new departure time.

You can do the same for the next pair, or leave them as they are.

**What the game works out**

* Which stations have room for the trains to pass.
* When each train arrives and leaves, including the time riders take to board and disembark.
* The nearest departure time that lets both trains leave the station without waiting for each other.
* Whether moving that train would put it in another train's way elsewhere on single track.

You can still put a train wherever you like. Where two trains would get in each other's way, you can see it on the chart.

**Several lines on the same track**

You see the other lines' trains where they share your track, as you do now. You can time your train to meet one of theirs. Their departure times stay put.

At a station with just one track, trains can't pass. They have to meet somewhere else, even if both stop there.

If you take out a second track later, your trains still leave at the times you chose. You can see where they'll have to wait again. Adding a second track gives you another place to meet.

**Riders and trains**

Moving a departure can change how long riders wait, just as it does now. If two trains leave close together, riders have longer to wait for the next one.

You might need another train if the one you moved can't get back in time for its next departure.

I'd keep the same way of counting riders and trains for now. That means a wait you haven't sorted out on single track can still make a ride look quicker than it is.

**On the map**

At Charlbury you see the two trains come in on separate tracks, stand beside each other and carry on.

Where you haven't left room for them to pass, one waits before the single track, as it does today.

**New text**

* Chart hover: “Drag to meet another train at a station”
* While dragging: “Trains meet at Charlbury at 08:14”
* Where they can't pass: “These trains meet on single track.”

I'd start with this. You can work out a whole timetable yourself, and you can see what another passing place would buy you. We don't need to decide which of your trains the game is allowed to move.

--- for the orchestrator

**Verdict: simplest.** Store the departure once. A meeting is the consequence of those times. No saved pairs, station assignments, repair after track edits or second timetable.

**One invariant.** Offer a meet only when the two scheduled movements can clear each other's single track through a genuine passing place, without introducing another opposing conflict for the moved train.

**Evidence** (all paths relative to `trainworld/`)

* `TASKS.md:394–397`, `DECISIONS.md:285`, `docs/track-and-service.md:1484–1489` establish the task and the deliberate omission of meeting waits.
* `wiki/read/scheduling.md:19–25` covers existing moves but omits Exact. `docs/track-and-service.md:2456–2481` and `sim/src/track/daily.rs:23–34,261–271,415–450` establish the actual timetable and fleet model.
* `wiki/read/line-capacity.md:7,19`, `docs/track-and-service.md:1405–1410`, `sim/src/track/capacity.rs:1440–1452,1475–1479` establish occupancy and the existing capacity rule. Keep it.
* `sim/src/track/capacity/sections.rs:127–132`, `sim/src/track/net/stations.rs:782–790` distinguish a passing place from a one-track stop. A section boundary alone is insufficient.
* `wiki/read/waiting-and-changing.md:3–7`, `sim/src/track/span/gaps.rs:57–89,120–159,212–250` support retaining existing rider calculations. These approximate some waits. Don't promise exact individual boarding times.
* `docs/ui-map.md:788–803`, `app/src/map/trainGuard.ts:1445–1552,1557–1592` establish drawn holds, five seconds of clearance and separate tracks at a meet.

**Landings, estimates including focused checks**

1. 75 min. Expose genuine passing boundaries with existing single sections in `sim/src/track/wasm/service.rs:605–618`. Reuse the simulation's facts. Test one-track stops and junctions.
2. 90 min. Share scheduled entry and clearance calculations from `app/src/map/trainGuard.ts:1557–1592` with the chart. Test opposing and compatible movements, including other lines.
3. 90 min. Show conflicts and eligible meetings in `app/src/ui/inspector/MareyChart.tsx:226–261,292–296,372`. Read current timetable profiles, including stops and other lines. Check both kinds of day and midnight.
4. 90 min. Snap the drag preview and commit through `app/src/ui/inspector/MareyChart.tsx:407–454`, `app/src/ui/inspector/SchedulePanel.tsx:343–344`, `sim/src/track/wasm/schedule.rs:664–686`. Preserve free dragging and undo. Check the committed profile across period changes.
5. 60 min. Check a real game with several lines, remove the passing track, undo, reload and compare chart, drawn trains and fleet. Update `wiki/scheduling.md`, `docs/track-and-service.md` and `docs/ui-map.md`.

**T-8234.** `notes/T-8234-plan.md:22–32,88–92,137` owns admission through a reversal, including its exit. Land its movement rule first and share it. The chart checks scheduled times. The map still handles actual lateness. Neither repairs the other's timetable.

**On the edge.** I haven't verified that the chart receives enough information to identify every genuine passing opportunity or predict a changed departure's profile. The current export lists edges (`sim/src/track/wasm/service.rs:605–618`). If answering either requires reconstructing connectivity or simulating the timetable again in the chart, move that query to the existing simulation owner before proceeding.

**Save.** Existing Exact departure seconds, direction, weekday and optional weekend lists, with existing manual-edit marks. `docs/track-and-service.md:2465–2469,2480–2481`. No format change. Simple schedules and existing saves keep running.

Read-only review. No files changed or game tests run.
