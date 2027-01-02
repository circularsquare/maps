# Stop times and the round trip

A line's panel shows how long it takes to reach each stop, what sets the speed between stops, and where the round trip's minutes go.

**Stop order.** The stops list puts the north end on top, or the west end when a line runs roughly east to west. Loops keep the order they were built.

**Time from the top stop.** After each stop name sits how long a train, tram, bus or boat takes to reach it from the stop at the top, at the demand level running now. It includes running, slowing, braking and dwell at the stops along the way, plus any waiting at busy track or behind slower trains, so the times move as the day shifts between high, medium and low demand. On a line that runs out and loops back around an end, the stem lists each station once with its first pass's time and the loop's stations follow after it. When a row is too narrow for the name, time and transfer bullets together, the time hides so the row stays tidy.

**Speed hover on each stretch.** Hover a stop's time on a rail or tram line to see the top speed reached from the stop before and what held it back: the trains' own top speed (or the line's speed limit), the track's cap, curves, a ramp, or a track piece's speed limit ([[train-speed]]). When the stops are too close to reach that limit, the hover says so too.

**The round trip.** Below the stops sits the round trip at the demand level running now, split into its parts:

- **Running**: time moving between stops.
- **Dwell**: time standing at stops along the way. Each train type has a normal stop time ([[train-speed]]). In [[scheduling|Exact]] you can set a longer one for each visit. A bus stands its dwell at train stations and {{sim/src/track/bus.rs:STREET_DWELL_S|0}} seconds at street stops, or {{sim/src/track/bus.rs:STREET_DWELL_S+DOUBLE_BUS_STOP_EXTRA_S|0}} for a Double decker.
- **Turning at the ends** counts only the ends where trains turn back ({{sim/src/track/params.rs:TRAIN.turnaround_s/60|0}} minutes each, or {{sim/src/track/params.rs:TRAM.turnaround_s/60|0}} for a tram and {{sim/src/track/params.rs:CABIN.turnaround_s/60|0}} for a cable car). If they carry on around a loop, the stop counts toward **Dwell**. If they never turn back at either end, the turning row disappears. **Reversing** counts changes of direction partway along the line, at a stop or a bare track end.
- **Waiting**: up to four separate rows when present, each naming its biggest spots, three at most: waiting at busy track or busy single track ([[line-capacity]]), time spent behind slower trains, time waiting at passing tracks for faster trains, and extra time waiting at the ends of the line because of them ([[slower-trains]]).

A loop shows its **Lap** (once around, or the longer direction's lap when run both ways) in place of a round trip.

**Average speed.** The game adds up the distance the train travels on the way out and on the way back, even if it takes a longer route home. A one-way loop counts once around. Divide that distance by the round trip time minus the time spent turning back at the ends. Stops and waiting along the way count toward the time.

Exact rule: `docs/ui-inspectors.md` "Stops" and "The round trip" for what the line panel shows, and `docs/track-and-service.md` "Trains and lines" for stretch speeds and speed limits.
In the code: **main** `app/src/ui/inspector/LineInspector.tsx` `RoundTrip`, `stretchTip`, also `app/src/game/northUp.ts` `drawnReversed` `app/src/ui/inspector/schedule.tsx` `AverageSpeed` `sim/src/track/wasm/service.rs` `stop_times` `sim/src/track/wasm/money.rs` `line_stretch_speeds` `sim/src/track/params.rs` `TRAIN` `sim/src/track/bus.rs` `STREET_DWELL_S`
