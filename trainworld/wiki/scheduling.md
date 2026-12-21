# Scheduling

You tell a line how many trains to run, and the game works out the timetable.

**Three levels.** A line has a train count for high, medium and low demand. High runs in the morning peak, midday and evening peak, medium in the evening and low at night ([[rush-hours]]), every day, at the hours in the schedule window. A new line starts at none at every level, so you set each one. A line given trains at high alone stops running when high ends.

**Counts or headways.** A count is a whole number of trains on the whole line, both directions together. The game turns it into a gap between trains from the round trip: running time, dwell at the stops, the turnaround at the ends and any waiting. A line in headway mode keeps a gap instead, from one minute up to {{app/src/game/world.ts:HEADWAY_MAX_S/3600|0}} hours, and the game works out how many trains that takes. Zero means no trains.

If the round trip leaves time over, the extra trains wait at the ends, half at each. If the line asks for more trains than its track can carry, the extras wait at the ends too and the panel warns ([[line-capacity]]). Congestion lengthens the round trip, so the same count gives wider gaps.

**A loop** set to Both ways runs an even number of trains, half each way. New train loops start this way when the track allows it. On a line with an end loop, both groups of trains travel out and back along the shared track, spaced evenly so they don't arrive together. A loop set to one way runs them all around the way it was drawn. Closing a loop on track that lets trains around only one way sets it to one way.

**Weekends.** Weekends and public holidays run their own trains: a percent of the weekday ones, {{sim/src/track/params.rs:WEEKEND_SHARE_MIN}}% to {{sim/src/track/params.rs:WEEKEND_SHARE_MAX}}%, or counts you set by hand in the line's schedule window. A new line runs the same trains every day. At a percent, counts round up and a headway rounds down to a whole minute, and changing the weekday trains moves the weekend ones with them. Counts set by hand stay put. One button sets every line to the same percent. Bus and ferry lines have weekends too, in buses and boats. A line owns enough trains for its busier kind of day. Long holiday travel days run the weekday trains. Weekend riders stay the same whatever runs, so fewer trains are more crowded.

**Departures.** The first train leaves about half a run before the level starts and then one every gap, until half a run before it ends. A train belongs to the level in force when it reaches the middle of the line. So stops near the ends change service a little early or late. A line uses the local time of its first stop.

**Spacing between lines.** Lines that share track or a platform are set a little apart, so their trains don't arrive together. Two lines at one gap on one track leave half a gap apart.

**Nudging.** In a rail line's schedule window you can move a weekday row's departures earlier or later, up to half a gap either way. The game then keeps that row where you put it, and other lines are set around it. A line timed just behind it moves with it. Weekends follow the weekdays. Back at zero, the game sets the row again at the line's next change. Where lines share track and stops, their trains' spacing sets the wait there ([[waiting-and-changing]]), so a nudge that changes that wait by more than {{sim/src/track/span/gaps.rs:MOVE_S|0}} seconds calculates trips.

**Moving one train.** Click a train in the schedule window's timetable or chart, then use the arrows over its column to run it earlier or later, a minute a click. It can move as far as its train still makes its next departure with its own waits for faster trains, and stays a minute or more from the line's other trains. Earlier, it can go only as far as its train has arrived. A train starting or ending its day can move hours. A train can't be moved past midnight. Weekdays and weekends are moved apart. A train timed behind or ahead of it moves with it. "Reset" puts the moved trains back.

**Ninety seconds apart.** Where trains of different lines leave one platform for the same next one, the game keeps them at least {{sim/src/track/gap_pass.rs:MIN_GAP_S|0}} seconds apart, by moving one of them a little, the one on the line that runs less often. If a train can't move far enough, the pair stays closer. It never adds or removes a train, and you can't move a train of yours closer than that. The game never moves a train past midnight either.

**Spacing evenly.** A line can be set to space its trains evenly with other lines. Its trains then move to even out the gaps at the stops it shares, up to {{sim/src/track/gap_pass.rs:SHIFT_MAX_S/60|0}} minutes, as far as each train waits at the ends. A service period's first and last trains (and any train beside a pause of {{sim/src/track/gap_pass/auto.rs:GAP_CAP_S/60|0}} minutes or more) stay put so the service day does not shrink or grow. Trains on a line set by train count wait only to turn back, so they barely move. A line with only a short shared stretch barely moves. Trains you moved stay put, and a weekday train timed with a moved train moves with it even on another line. Both the {{sim/src/track/gap_pass.rs:MIN_GAP_S|0}} seconds and this are worked out again at every change, so they are never saved.

**Changing the count.** Trains join and leave at the ends. A new train enters at a terminal, and a removed one finishes its trip first. Trains already running carry on where they were. The edit takes effect a moment after you click, so old and new service swap on one frame.

**Cars.** Each line also sets its train length. A new line starts at {{app/src/workers/saveFile.ts:NEW_LINE_CARS|0}} cars, or at the length you set last. A platform shorter than the train caps it ([[full-trains]]).

Exact rule: `docs/track-and-service.md` "Scheduling", "Trains on a running line" and "Train length".
In the code: **main** `sim/src/track/service/build.rs` `build_line` `sim/src/shared/mod.rs` `PERIOD_ROW` `sim/src/track/params.rs` `WEEKEND_SHARE_MIN` `WEEKEND_SHARE_MAX` `sim/src/track/world/settle.rs` `weekend_counts` `settle_weekend` `sim/src/track/nudge.rs` `nudge_op` `sim/src/track/move_train.rs` `move_op`, `move_range` `sim/src/track/gap_pass.rs` `MIN_GAP_S` `sim/src/track/gap_pass/auto.rs` `app/src/game/world.ts` `HEADWAY_MAX_S` `app/src/workers/saveFile.ts` `NEW_LINE_CARS`
