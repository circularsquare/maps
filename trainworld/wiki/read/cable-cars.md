# Cable cars

A cable car line is a cable with little cabins going round all day, one every few seconds. Nobody checks a timetable. The wait is half the gap between cabins.

**Building it.** Tick Cable car in the Modes window, then draw it like track. It is always two cables, one each way, up in the air. Towers stand at the ends and bends, and in between so that no two are more than 300 m apart. A km costs US$10M over flat ground, hills and water alike, towers included. It goes over roads, buildings and other track at another level. A station has two short platforms and costs US$10M at any height, even over water.

**One line a cable.** No branches, no second line on it, and it only joins other cable. At the end of a line the cabins go round to the other cable. A new cable car line starts with no cabins, so set how often they come on its panel.

**Slow, and that's fine.** Cabins go 21.6 km/h and stop for 30 seconds at each station. Hills and water add nothing to the price, so a short hop up a slope or over a river suits a cable well.

**Riders.** A cabin has 10 seats. Everyone sits. At most 300 cabins an hour go each way, so a cable carries up to 3,000 riders an hour each way. If a cabin is full, the next rider waits for one with room ([full trains](full-trains.md)). Boarding costs 1 minute and disembarking 1, less than a train ([waiting and changing](waiting-and-changing.md)). Fares follow the usual curve ([fares](fares.md)). Boats have fans ([ferries](ferries.md)), cable cars don't.

**What it costs to run.** A cabin is US$0.1M and costs US$0.3 a km to run in the US. Poorer countries pay less. A km of cable costs $10k a game day to maintain, and a station $2k plus $10 for each rider boarding or disembarking ([upkeep](upkeep.md)).

Exact rule: `docs/track-and-service.md` "Track settings" for building, "Trains and lines" for cabins. `docs/demand-rules.md` "Capacity and crowding" and "Mode choice" for riders.
In the code: **main** `sim/src/track/params.rs` `CABLE_TRACK`, also `CABIN`, `CABIN_PRICE`, `CABLE_COST_KM`, `TOWER_GAP_M` `sim/src/track/wasm/snapshot.rs` `cable_towers` `sim/src/demand/kernel.rs` `ends_min`
