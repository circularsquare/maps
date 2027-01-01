# T-7723 plan: main roads and highways are slower in the hills (2027-01-01, nothing built)

How it was chosen, every table and the rejected versions: `T-7723-evidence.md`. Its model part (slope / 15) is void; this file is the plan.

## Anita's words (01-01)
- "ok lets go with map classes" (10:17), at full strength, "after 0.6 fine yeah. itll be tunable anyways so we can reeconsider later if we need to" (09:20). Buses too, old saves included (a-2027-01-01-11).
- All bus changes come at once, in one bus update (12-31). This goes with it; its data is the last data pass.

## The rule, as a player would hear it
Main roads and highways take one and a half times as long in high hills and two and a half times as long in mountains, going by the ground the map shows round each end of the drive. Low hills change nothing. Where a town
already slows its main roads more than that, the town's speed stays.

Main roads 88, 59, 35 km/h; highways 110, 73, 44. Exceptions: the first and last 2 km (local streets) as today; a busway has its own road and keeps its speed.

## Model
**Invariant: every zone holds how much of its ground is high hills and how much is mountains, and every car and bus minute on a main road or highway comes from one function of the zone's density and those two shares.**
- Shares: of the map's four classes (`data/terrain-world-v2`, what the map draws and track is charged by) in the 2 km square round the zone's middle (the people-weighted centre, as measured).
- `hill = 1 + (HIGH_HILLS_X - 1) * high + (MOUNTAINS_X - 1) * mountains`, with **`HIGH_HILLS_X = 1.5` and `MOUNTAINS_X = 2.5` as named numbers** in `sim/src/shared/mod.rs` beside `CAR_FAR_KMH`, so both halves read them and a retune is
  one line and no data run. That is why the pack holds the two shares and not the finished factor.
- Minutes a km at an end: local as today; main = the larger of today's and `60 / CAR_FAR_KMH * hill`. Highway middle = `60 / CAR_OPEN_KMH` times the mean `hill` of both ends.
- Bus: the car's main-road and highway speed above goes into `bus_kmh_at` and the trunk functions in place of today's, and the bus's floor (25, BRT 35) comes after, as now. The floors are no higher than the car's slowest main road (35), so a
  bus doesn't pass a car because of them. A drawn trunk road is a highway and slows; a constructed busway doesn't.
Nothing simpler works: demand knows no terrain today, and the stored road lengths can't carry it (trip km, fares and buses would be wrong; evidence, Part 1).
Track rule rows: 0 added, 0 removed. Demand rows: one after M76, "Main roads and highways take 1.5 times as long in high hills and 2.5 times in mountains, by the ground round each end, unless the town is slower still." (29 words)

## Pipeline (world data's)
1. `zone_terrain.py` gets `shares(lon, lat)`: for many points at once, the shares of high hills and mountains in the 2 km square, from the blocks (sums per block; a square over a block's edge reads both). No data counts as flat.
2. `routes.py` gets a `hills` stage: it writes `zone_high` and `zone_mountain` (u8, share x 255) for finished packs, and every new build calls the same function. A pack with neither leaves both out.
3. `market_zones.py#build` writes the same two figures per market zone, people-weighted over its sites. They enter no trip total, so no rows pass is needed.
4. `pack.rs` ignores arrays it doesn't know, so the data can ship first. No commute solve: the balance reads kilometres only.
Cost: about 30 minutes on one core (the shares of all sampled zones took 25), plus rewriting the packs, freeze, gate and upload.

## Sim, two landings, both in the bus update (the trainworld orchestrator's)
**Demand.** `Zones` holds the shares; one function gives a zone's (local, main, highway) minutes a km from density and shares, and replaces the separate density-to-speed copies. `drive_min_f` takes the three figures per end.
Readers (grep 01-01, all in `sim/src/demand/`): kernel.rs:610, 620, 626 (the owner), 909, 938; kernel/mode.rs:354, 1001-1006 (written out by hand, hot path); kernel/subzones.rs:246, 289; kernel/effective_table.rs:59, 66 (flat by design);
trip.rs:208, 724; travel_time.rs:135, 142; everyday.rs:719, 987, 1419; cross.rs:219, 301; intercity/build.rs:697, 708; intercity/costs.rs:114. `intercity.rs` `ZoneRaw`, `ZoneIn`, `Streets` carry the market zone's figures; the 2 km zones
`ride_zones` makes take those of the market zone their sites are in. `checks/ceiling/t1056_ceiling.rs`, intercity/tests.rs:3047-3058 and kernel/tests.rs:3140-3153 call them too. `Zones { .. }` literals: kernel/gravity.rs, kernel/tests.rs, routes.rs.
Long trips (`drive_min`, costs.rs:85) use `routed_car`, which has its own slope rule, and don't change.
**Buses.** `StreetGrid` carries `hill` beside its speed. Readers: track/streets.rs (`car_main_kmh`, `bus_open_road_kmh`, `bus_trunk_kmh`, `bus_fast_kmh`, `CAR_TRUNK_KMH`), track/bus.rs:1578, 1644-1732 (`Pace`, `main_bus_kmh_at`, the highway middle),
net/store.rs:684, wasm/world_data.rs:178, app/src/workers/clockGround.ts:426-462. Callers of `add_pack_streets` and `StreetGrid::from_zones`: bin/frontier.rs, track/wasm/bus_tests.rs, track/wasm/streets_rework_tests.rs,
track/wasm/tests/util.rs, track/bus/tests.rs, track/streets/tests.rs. `road_speeds` (what the drawing tool weighs roads by) stays in town and flat, as its comment says.
If the two halves land apart inside the update, a bus is quicker than a car on steep main roads in between; that must not be published.

## Edit time and derived state
No new scan, cache or per-edit work. Hot path: the main-road figures already hold the rule; the highway middle needs one value per far end, in a spare slot of `dd[q][2]`, one addition and one multiplication per block of 8 trips.
Derived state: the two shares come from the terrain blocks; when those are made anew, the `hills` stage runs again (a line in docs/world-run.md).
Old saves: riders aren't saved as truth, so a save shows its last figures until its first solve. Nothing to convert.

## What the player will see
In high hills and mountains the trip explorer shows longer drives, and trains, trams, cable cars and ferries get more riders: Nepal about +39% on commutes of 5-60 km, Peru +20, Switzerland +13, Austria +12, Italy +9, China +6, Japan +3, US +2.
Big hilly cities hardly change (Hong Kong +2%, La Paz +5, Medellin +7). Bus lines on main roads there take longer and need more buses for the same frequency.
Known misses, told to Anita: mountain motorways with tunnels become too slow (around Hiroshima, Innsbruck, Trento); the very steepest long drives stay too fast; hill drives under 20 km are already slow and get slower.

## Not asked for
Nothing.

## Deletes
- The `density().map(place_min_per_km)` copies in kernel.rs, mode.rs, subzones.rs, cross.rs, everyday.rs, trip.rs and travel_time.rs, replaced by the one function.
- No old model stays: a pack without the arrays is flat.

## Production files
- `trainworld/pipeline/zone_terrain.py#shares` (new), `trainworld/pipeline/routes.py#hills#main` (`hills` new), `trainworld/pipeline/market_zones.py#build`, `trainworld/checks/pack_gate.py` (both arrays or neither, one per zone, adding to at most 255, with 1 for rounding)
- `trainworld/sim/src/shared/mod.rs#HIGH_HILLS_X#MOUNTAINS_X` (new)
- `trainworld/sim/src/demand/pack.rs#parse`, `trainworld/sim/src/demand/kernel/gravity.rs#Zones`, `trainworld/sim/src/demand/kernel.rs#place_min_per_km#drive_min#drive_min_f#NoRail`, `trainworld/sim/src/demand/kernel/mode.rs#*`,
  `trainworld/sim/src/demand/kernel/subzones.rs#access_options`, `trainworld/sim/src/demand/kernel/effective_table.rs#*`, `trainworld/sim/src/demand/trip.rs#*`, `trainworld/sim/src/demand/travel_time.rs#*`, `trainworld/sim/src/demand/everyday.rs#*`, `trainworld/sim/src/demand/cross.rs#*`,
  `trainworld/sim/src/demand/routes.rs#*`, `trainworld/sim/src/demand/intercity.rs#ZoneRaw#ZoneIn#Streets`, `trainworld/sim/src/demand/intercity/build.rs#zone_streets`, `trainworld/sim/src/demand/intercity/api.rs#ride_zones`,
  `trainworld/sim/src/demand/intercity/costs.rs#local_drive`, `trainworld/checks/ceiling/t1056_ceiling.rs#*`
- `trainworld/sim/src/track/streets.rs#*`, `trainworld/sim/src/track/bus.rs#Pace#main_bus_kmh_at`, `trainworld/sim/src/track/net/store.rs#car_kmh_at`, `trainworld/sim/src/track/wasm/world_data.rs#add_pack_streets`, `trainworld/sim/src/bin/frontier.rs#*`,
  `trainworld/app/src/workers/clockGround.ts#*`
- `trainworld/docs/demand-rules.md`, `trainworld/docs/country-data.md`, `trainworld/docs/world-run.md`, `trainworld/docs/track-and-service.md`, `trainworld/wiki/driving.md`. One changelog item. (The `#*` files are for the builder to narrow.)

## Done when
- Tests, citing demand-rules.md "Roads, water and parking" (M75, M76, the new row), the bus one docs/track-and-service.md: no shares give today's minutes to the bit; mountains slow main roads and highway and not the first 2 km; a dense mountain town
  keeps its main-road speed; the vector path and `drive_min_f` agree; the drive across a zone line uses it; car and bus figures agree.
- The bus half adds no new track test: it extends `the_car_speed_is_demands` and `main_roads_follow_the_local_streets_density` in track/streets/tests.rs, citing docs/track-and-service.md "Run", and runs
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand streets` (the full test run skips them when only track files change).
- In the game, by car (`scratch/t7723d/final.txt` and zc.py, within 2 minutes): Shimla - Solan 70, Darjeeling - Kurseong 61, Cusco - Pisac 49, Kobe - Arima 37, Rio - Petropolis 87; Hong Kong Central - Sha Tin 43, Kathmandu - Bhaktapur 25 and
  Innsbruck - Hall 16 as today.
- Bus half: `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `big`, no worse than master in the same run. It counts the track program only; for the demand half the Rust tests and the landing's figure diff are the evidence.
- Stop if a drive on flat ground or in low hills changes, or the two players' saves move on lines with no high hills or mountains near them.

## Estimate
Pipeline 60 minutes of work plus the run. Demand half about 100 (T-7840, a similar sim change, took 102 from start to landing). Buses about 90.

VERDICT: simplest
