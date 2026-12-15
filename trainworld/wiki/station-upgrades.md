# Station upgrades

A station has four things you can add, from the row of icons in its panel. You buy them with a blueprint station (they are built with it) or pay at once on a built one. Once built, each one's [[upkeep]] is {{sim/src/track/upgrades.rs:UPKEEP_SHARE*100}}% of its price a day, so a waiting room is US${{sim/src/track/upgrades.rs:WAITING_ROOM_COST*UPKEEP_SHARE*1000|0}}k a day. Taking one away refunds nothing.

**Terminal.** Trains turning here, at the end of a line or reversing partway, use both platforms. Without one they use a single platform, and the next train waits for the one there to leave. A line whose end platform you picked keeps to that one platform, terminal or not. It costs {{sim/src/track/upgrades.rs:TERMINAL_KM}} km of double track at the station's level, which is US${{sim/src/track/upgrades.rs:TERMINAL_KM*BASE_COST_PER_KM*LEVEL_MULT[5]|1}}M on the ground ([[levels-and-tunnels]]). See [[line-capacity]] for what it does to trains an hour.

**Passing tracks.** Adds one more track each way outside the station's tracks, with a platform on each. A slower line that stops here waits for faster ones to pass on the free track, so an express can overtake a local ([[slower-trains]]). At an end station they add two more platforms. Nothing overtakes there. On built track the new tracks go into the blueprint until you construct them, priced as track and platforms. Works at any station on two or more rail or off-street tram tracks (up to sixteen tracks). Passing tracks continue across ordinary joints and stop at a nearby branch or crossover. A station with more tracks than the line feeding it already has passing tracks, so a two-track station on a single-track line isn't offered them.

**Park and ride.** A drive to or from the station counts {{sim/src/shared/mod.rs:PARK_RIDE_MIN|0}} minutes less ([[walking-to-stations]]). It costs US${{sim/src/track/upgrades.rs:PARK_RIDE_COST|0}}M, or US${{sim/src/track/upgrades.rs:TRAM_PARK_RIDE_COST|0}}M at a tram stop, which gets a smaller lot. A P shows after the station's name.

**Waiting room.** Waiting for a train here counts {{sim/src/shared/mod.rs:WAITING_ROOM_WAIT}} of its minutes ([[waiting-and-changing]]). It costs US${{sim/src/track/upgrades.rs:WAITING_ROOM_COST|0}}M.

**Complexes.** Linked stations share park and ride and the waiting room. Building one in the complex view builds it at every station of the complex, at one price each. A station that joins later has none until you build it there.

**Passage.** A walkway between two stations so riders can change between them on foot. It costs US${{sim/src/track/upgrades.rs:PASSAGE_BASE|0}}M plus US${{sim/src/track/upgrades.rs:PASSAGE_PER_KM|0}}M a km of the straight line between them, and can be at most {{sim/src/track/upgrades.rs:PASSAGE_MAX_M|0}} m long. Its upkeep is the same share of its price, half at each end. Riders cross it at {{sim/src/shared/mod.rs:PASSAGE_MPS|0}} m/s, and at a BRT station it saves them {{sim/src/demand/network.rs:CONNECTION_MIN|0}} minute on each change. Bus stops can't have one. A drawn [[station-buildings|station building]] does a similar job for a whole cluster.

Exact rule: `docs/track-and-service.md` "Station upgrades"; for what riders feel, `docs/demand-kernel.md` "Access and station-to-station times".
In the code: **main** `sim/src/track/upgrades.rs` `price`, also `passage_price`, `upkeep`, `pooled_turn_s`, `sim/src/shared/mod.rs` `PARK_RIDE_MIN`, `WAITING_ROOM_WAIT`, `PASSAGE_MPS` `sim/src/demand/network.rs` `CONNECTION_MIN`
