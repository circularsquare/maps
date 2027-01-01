# Cable cars

A cable car line is a cable with little cabins going round all day, one every few seconds. Nobody checks a timetable. The wait is half the gap between cabins.

**Building it.** Tick Cable car in the Modes window, then draw it like track. It is always two cables, one each way, up in the air. Towers stand at the ends and bends, and in between so that no two are more than {{sim/src/track/params.rs:TOWER_GAP_M|0}} m apart. A km costs US${{sim/src/track/params.rs:CABLE_COST_KM}}M over flat ground, hills and water alike, towers included. It goes over roads, buildings and other track at another level. A station has two short platforms and costs US${{sim/src/track/params.rs:CABLE_STATION_COST}}M at any height, even over water.

**One line a cable.** No branches, no second line on it, and it only joins other cable. At the end of a line the cabins go round to the other cable. A new cable car line starts with no cabins, so set how often they come on its panel.

**Slow, and that's fine.** Cabins go {{sim/src/track/params.rs:CABIN.top_kmh|1}} km/h and stop for {{sim/src/track/params.rs:CABIN.dwell_s|0}} seconds at each station. Hills and water add nothing to the price, so a short hop up a slope or over a river suits a cable well.

**Riders.** A cabin has {{sim/src/track/params.rs:crate::shared::CRUSH_PER_CAR*CABIN.riders_scale|0}} seats. Everyone sits. At most {{sim/src/track/params.rs:3600/CABIN.min_gap_s|0}} cabins an hour go each way, so a cable carries up to {{sim/src/track/params.rs:3600/CABIN.min_gap_s*crate::shared::CRUSH_PER_CAR*CABIN.riders_scale|0}} riders an hour each way. If a cabin is full, the next rider waits for one with room ([[full-trains]]). Boarding costs {{sim/src/demand/kernel.rs:Params.cable_in_min|0}} minute and disembarking {{sim/src/demand/kernel.rs:Params.cable_out_min|0}}, less than a train ([[waiting-and-changing]]). Fares follow the usual curve ([[fares]]). Boats have fans ([[ferries]]), cable cars don't.

**What it costs to run.** A cabin is US${{sim/src/track/params.rs:CABIN_PRICE}}M and costs US${{sim/src/track/params.rs:CABIN.run_train_km}} a km to run in the US. Poorer countries pay less. A km of cable costs ${{sim/src/track/params.rs:(UPKEEP_VIADUCT_KM*CABLE_TRACK.upkeep-CABLE_TRACK.upkeep_cut)*ECONOMY/1000}}k a game day to maintain, and a station ${{sim/src/track/params.rs:UPKEEP_PORT*ECONOMY/1000|0}}k plus ${{sim/src/track/params.rs:UPKEEP_RATES.rider*ECONOMY|0}} for each rider boarding or disembarking ([[upkeep]]).

Exact rule: `docs/track-and-service.md` "Track settings" for building, "Trains and lines" for cabins. `docs/demand-rules.md` "Capacity and crowding" and "Mode choice" for riders.
In the code: **main** `sim/src/track/params.rs` `CABLE_TRACK`, also `CABIN`, `CABIN_PRICE`, `CABLE_COST_KM`, `TOWER_GAP_M` `sim/src/track/wasm/snapshot.rs` `cable_towers` `sim/src/demand/kernel.rs` `ends_min`
