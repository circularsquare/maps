# Full trains

Every car has a rated load, and a most it holds when it's as packed as it gets. Both depend on the train type ([train length and cars](train-length-and-cars.md)).

A ride counts one minute a minute until the train is 70% of the way to its rated load. After that each minute feels longer. At the rated load a minute counts 3, and on a train as packed as it gets, 10.8. On a bus it starts later, at 85%. The extra is a curve that bends upward: take how far along the stretch from the start to the rated load the train is, multiply it by one plus itself, halve it, and scale it. It keeps climbing past the rated load and never flattens. So a crowded line pushes people to other lines, or back to the car.

Everyone in a [cable car](cable-cars.md) sits, so a full cabin only adds time waiting for one with room.

**Waiting for room.** If the train arriving has no space, the wait for one with room counts too, up to 60 minutes.

**No more riders than the trains can take.** People come to the platform and stay only if the trains due in the next 30 minutes have room for them. Everyone else goes by car or on foot and pays no fare. A line short of trains has full platforms and full trains all through the peak.

People already on board keep their places, so the squeeze falls on the stops down the line.

**How many can wait.** The crowd on a platform stops at 5,000 each way. A bus stop has no platform, only a bus's length of sidewalk, so its crowd stops at 200, and a BRT line's at a bus station stops at 667.

**Riders left behind.** A line's Riders left at platform (at the stop, for a bus or tram), and its crowding row in the issues list, count each person a full train left behind once, however many more trains they had to let go by. People turned away from a full platform aren't in it: they went another way.

How busy it gets depends on the hour: see [rush hours](rush-hours.md). This all feeds into [perceived minutes](perceived-minutes.md).

Exact rule: `docs/demand-rules.md` "Capacity and crowding"; how many wait, `docs/track-and-service.md` "6.6 Boarding: each train's load, each platform's crowd". These are train cars. A bus ([buses](buses.md)), a boat ([ferries](ferries.md)) or a cable car cabin ([cable cars](cable-cars.md)) holds its own number.
In the code: **main** `sim/src/demand/kernel/assign.rs` `crowd_factors`; also `sim/src/demand/kernel/stalls.rs` `left_behind`, `capacity_fit` `sim/src/demand/network.rs` `BUS_CROWD_START` `sim/src/shared/mod.rs` `RATED_PER_CAR`, `CRUSH_PER_CAR`, `WAIT_FOR_ROOM_S` `sim/src/track/service.rs` `waiting_cap`
