# Upkeep

Built track and stations cost money every game day, whether trains run or not. A blueprint costs nothing until you build it.

A km of double track costs this much a game day:

| Track | Ground | Viaduct | Cut and cover | Bored tunnel |
|---|---|---|---|---|
| Train, monorail, rubber-tired metro | ${{sim/src/track/params.rs:(UPKEEP_GROUND_KM*REGULAR.upkeep-REGULAR.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_VIADUCT_KM*REGULAR.upkeep-REGULAR.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_CUT_KM*REGULAR.upkeep-REGULAR.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_BORED_KM*REGULAR.upkeep-REGULAR.upkeep_cut)*ECONOMY/1000}}k |
| High speed | ${{sim/src/track/params.rs:(UPKEEP_GROUND_KM*HIGH_SPEED_TRACK.upkeep-HIGH_SPEED_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_VIADUCT_KM*HIGH_SPEED_TRACK.upkeep-HIGH_SPEED_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_CUT_KM*HIGH_SPEED_TRACK.upkeep-HIGH_SPEED_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_BORED_KM*HIGH_SPEED_TRACK.upkeep-HIGH_SPEED_TRACK.upkeep_cut)*ECONOMY/1000}}k |
| Tram, off the street | ${{sim/src/track/params.rs:(UPKEEP_GROUND_KM*TRAM_TRACK.upkeep-TRAM_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_VIADUCT_KM*TRAM_TRACK.upkeep-TRAM_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_CUT_KM*TRAM_TRACK.upkeep-TRAM_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_BORED_KM*TRAM_TRACK.upkeep-TRAM_TRACK.upkeep_cut)*ECONOMY/1000}}k |
| Tram, on the street | ${{sim/src/track/params.rs:(UPKEEP_GROUND_KM*STREET_TRAM_TRACK.upkeep-STREET_TRAM_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_VIADUCT_KM*STREET_TRAM_TRACK.upkeep-STREET_TRAM_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_CUT_KM*STREET_TRAM_TRACK.upkeep-STREET_TRAM_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_BORED_KM*STREET_TRAM_TRACK.upkeep-STREET_TRAM_TRACK.upkeep_cut)*ECONOMY/1000}}k |
| Maglev | ${{sim/src/track/params.rs:(UPKEEP_GROUND_KM*MAGLEV_TRACK.upkeep-REGULAR.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_VIADUCT_KM*MAGLEV_TRACK.upkeep-REGULAR.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_CUT_KM*MAGLEV_TRACK.upkeep-REGULAR.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_BORED_KM*MAGLEV_TRACK.upkeep-REGULAR.upkeep_cut)*ECONOMY/1000}}k |
| Cable car | | ${{sim/src/track/params.rs:(UPKEEP_VIADUCT_KM*CABLE_TRACK.upkeep-CABLE_TRACK.upkeep_cut)*ECONOMY/1000}}k | | |
| Busway | ${{sim/src/track/params.rs:(UPKEEP_GROUND_KM*BUSWAY_TRACK.upkeep-BUSWAY_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_VIADUCT_KM*BUSWAY_TRACK.upkeep-BUSWAY_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_CUT_KM*BUSWAY_TRACK.upkeep-BUSWAY_TRACK.upkeep_cut)*ECONOMY/1000}}k | ${{sim/src/track/params.rs:(UPKEEP_BORED_KM*BUSWAY_TRACK.upkeep-BUSWAY_TRACK.upkeep_cut)*ECONOMY/1000}}k |

A piece's upkeep is its length times the rate for its kind and the dearest structure on it. Monorail stays at ground level or above and a cable stays up in the air, so neither pays a tunnel or underground station rate.

A piece of track pays the dearest thing it touches, so a ramp down into a tunnel makes the whole piece a tunnel. Upkeep follows the same rule as the price of [[tracks]]. Four tracks on one piece cost {{sim/src/track/params.rs:SINGLE_TRACK_COST + 3 * TRACK_SHARE_PER}} times as much to maintain as double track, whichever way the trains run.

**Trains pay the track too.** Every km a train runs adds US${{sim/src/track/params.rs:TRAIN.wear_train_km*ECONOMY|0}} to your upkeep, every km a tram runs US${{sim/src/track/params.rs:TRAM.wear_train_km*ECONOMY|0}} and every km a maglev runs US${{sim/src/track/params.rs:MAGLEV.wear_train_km*ECONOMY|0}}, however long it is. Buses, boats and cabins pay nothing.

**Stations** cost an amount a day, and an amount each time a rider boards or disembarks there, changes included:

| Station | A day | Each rider boarding or disembarking |
|---|---|---|
| Train, monorail, rubber-tired metro, maglev | ${{sim/src/track/params.rs:UPKEEP_STATION*ECONOMY/1000|0}}k | ${{sim/src/track/params.rs:UPKEEP_RATES.rider*ECONOMY|0}} |
| The same, underground | ${{sim/src/track/params.rs:UPKEEP_STATION_UNDER*ECONOMY/1000|0}}k | ${{sim/src/track/params.rs:UPKEEP_RATES.rider*ECONOMY|0}} |
| Tram stop | ${{sim/src/track/params.rs:UPKEEP_RATES.stop*ECONOMY/1000|0}}k | ${{sim/src/track/params.rs:UPKEEP_RATES.rider_stop*ECONOMY|0}} |
| Bus station | ${{sim/src/track/params.rs:UPKEEP_BRT_STATION*ECONOMY/1000|0}}k | ${{sim/src/track/params.rs:UPKEEP_RATES.rider_bus*ECONOMY|0}} |
| Port or cable car station | ${{sim/src/track/params.rs:UPKEEP_PORT*ECONOMY/1000|0}}k | ${{sim/src/track/params.rs:UPKEEP_RATES.rider*ECONOMY|0}} |
| Bus stop on the street | free | free |

A train, monorail, rubber-tired metro or maglev station with a platform on one track only (on one-way track, or on single track without a passing loop) pays {{sim/src/track/params.rs:UPKEEP_ONE_PLATFORM_SHARE*100|0}}% of its daily amount. Junctions and flyovers cost nothing on top.

What you buy on a station ([[station-upgrades]], passages and [[station-buildings]]) costs {{sim/src/track/upgrades.rs:UPKEEP_SHARE*100}}% of its price a day: US${{sim/src/track/upgrades.rs:WAITING_ROOM_COST*UPKEEP_SHARE*1000|0}}k for a waiting room, US${{sim/src/track/upgrades.rs:PARK_RIDE_COST*UPKEEP_SHARE*1000|0}}k for park and ride (US${{sim/src/track/upgrades.rs:TRAM_PARK_RIDE_COST*UPKEEP_SHARE*1000|0}}k at a tram stop). It counts with the station, so the lines stopping there share it.

A tunnel costs more to keep up as well as more to [[levels-and-tunnels|build]]. The prices here are France's. Upkeep is mostly wages, so it changes with the country, like the cost of running trains.

Your lines share the bill by how many trains they run on each stretch, and each line pays for its own riders and train km. On a [[brt|busway]], bus lines share it by how many buses they run each day. A line's profit already has its share taken out. [[terrain|Terrain]] and [[water]] don't change upkeep.

You can make a city inactive from the Cities panel. Nothing in it costs upkeep until you make it active again. Its people take no trips meanwhile, and any line that stops there or uses track there stays parked. Your trains wait for you, and a loan still wants its payments.

Exact rule: `docs/track-and-service.md` "Upkeep" "Station upkeep by riders" "Track upkeep by trains", which also have how it splits by line and region.
In the code: **main** `sim/src/track/cost.rs` `track_upkeep_km`, `tracks_share`, also `station_upkeep` `sim/src/track/wasm/money.rs` `edge_upkeep_km`, `upkeep`, `line_upkeep_periods` `sim/src/track/params.rs` `UPKEEP_GROUND_KM`, `UPKEEP_RATES`, `ECONOMY` `app/src/game/moneyRules.ts` `useByStop` `app/src/game/runningCost.ts` `wearShare` `app/src/game/income.ts` `upkeepScale`
