# Station upgrades

A station has four things you can add, from the row of icons in its panel. You buy them with a blueprint station (they are built with it) or pay at once on a built one. Once built, each one's [upkeep](upkeep.md) is 0.2% of its price a day, so a waiting room is US$10k a day. Taking one away refunds nothing.

A [cable car](cable-cars.md) station takes park and ride and a waiting room. Its cabins go round to the other cable at the end of a line, so it has no terminal or passing tracks.

**Terminal.** Trains turning back at the end of a line can use several platforms. A line gets two, and you click more or fewer while you edit its stops. Without one they use a single platform, and the next train waits for the one there to leave. A train that reverses here partway along its line keeps to one platform, terminal or not. It costs 1 km of double track at the station's level, which is US$37.5M for train track on the ground ([levels and tunnels](levels-and-tunnels.md)). See [line capacity](line-capacity.md) for what it does to trains an hour.

**Passing tracks.** Adds one more track each way outside the station's tracks, with a platform on each. A slower line that stops here waits on its own track for faster ones to pass, so an express can overtake a local ([slower trains](slower-trains.md)). If an express and a local both stop here, the line with fewer stops per km keeps the inner track unless you pick a platform or trains of a slower line turn there. At an end station they add two more platforms. Nothing overtakes there. On built track the new tracks go into the blueprint until you construct them, priced as track and platforms. Works at any station on two or more train, monorail, rubber-tired metro, maglev or off-street tram tracks (up to sixteen tracks) or on one-way single track. Passing tracks continue across ordinary joints and crossovers, and join the line before a nearby branch. They run the whole platform where the track type changes along it. They can't be laid where a branch is too close to the platform for them to join the line, or where a track starts or ends beside the platform. A station with more tracks than the line feeding it already has passing tracks, so a two-track station on a single-track line isn't offered them.

**Park and ride.** A drive to or from the station counts 10 minutes less ([walking to stations](walking-to-stations.md)). It costs US$20M, or US$5M at a tram stop, which gets a smaller lot. A P shows after the station's name.

**Waiting room.** Waiting for a train here counts 0.8 of its minutes ([waiting and changing](waiting-and-changing.md)). It costs US$5M.

**Complexes.** Linked stations share park and ride and the waiting room. Building one in the complex view builds it at every station of the complex, at one price each. A station that joins later has none until you build it there.

**Passage.** A walkway between two stations so riders can change between them on foot. It costs US$10M plus US$90M a km of the straight line between them, and can be at most 1,000 m long. Its upkeep is the same share of its price, half at each end. Riders cross it at 2 m/s, and at a bus station it saves them 1 minute on each change. Bus stops can't have one. A drawn [station building](station-buildings.md) does a similar job for a whole cluster.

Exact rule: `docs/track-and-service.md` "Station upgrades"; for what riders feel, `docs/demand-rules.md` "Mode choice".
In the code: **main** `sim/src/track/upgrades.rs` `price`, also `passage_price`, `upkeep`, `pooled_turn_s`, `sim/src/shared/mod.rs` `PARK_RIDE_MIN`, `WAITING_ROOM_WAIT`, `PASSAGE_MPS` `sim/src/demand/network.rs` `CONNECTION_MIN`
