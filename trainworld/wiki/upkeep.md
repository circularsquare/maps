# Upkeep

Built track and stations cost money every game day, whether trains run or not. A blueprint costs nothing until you build it.

A km of double track costs this much a game day:

| Track | Upkeep a day |
|---|---|
| Ground | ${{sim/src/track/params.rs:UPKEEP_GROUND_KM*ECONOMY/1000|0}}k |
| Viaduct | ${{sim/src/track/params.rs:UPKEEP_VIADUCT_KM*ECONOMY/1000|0}}k |
| Cut and cover | ${{sim/src/track/params.rs:UPKEEP_CUT_KM*ECONOMY/1000|0}}k |
| Bored tunnel | ${{sim/src/track/params.rs:UPKEEP_BORED_KM*ECONOMY/1000|0}}k |

A piece's upkeep is its length, times the rate of the dearest structure on it, times the track kind's factor, scaled to game money.

A piece of track pays the dearest thing it touches, so a ramp down into a tunnel makes the whole piece a tunnel. High-speed track is {{sim/src/track/params.rs:HSR_COST}} times that. Track pays by its tracks: each pays half of double track where a track beside it runs the other way (or both ways), and {{sim/src/track/params.rs:SINGLE_TRACK_COST}} of it otherwise, so four tracks side by side pay twice what double track does.

A station costs ${{sim/src/track/params.rs:UPKEEP_STATION*ECONOMY/1000|0}}k a day at ground level or above, and ${{sim/src/track/params.rs:UPKEEP_STATION_UNDER*ECONOMY/1000|0}}k underground. A station with a platform on one track only (a one way station, or a stop on single track without a passing loop) pays {{sim/src/track/params.rs:UPKEEP_ONE_PLATFORM_SHARE*100|0}}% of that. Junctions and flyovers cost nothing on top.

What you buy on a station ([[station-upgrades]], passages and [[station-buildings]]) costs {{sim/src/track/upgrades.rs:UPKEEP_SHARE*100}}% of its price a day: US${{sim/src/track/upgrades.rs:WAITING_ROOM_COST*UPKEEP_SHARE*1000|0}}k for a waiting room, US${{sim/src/track/upgrades.rs:PARK_RIDE_COST*UPKEEP_SHARE*1000|0}}k for park and ride (US${{sim/src/track/upgrades.rs:TRAM_PARK_RIDE_COST*UPKEEP_SHARE*1000|0}}k at a tram stop). It counts with the station, so the lines stopping there share it.

A tunnel costs more to keep up as well as more to [[levels-and-tunnels|build]]. Upkeep is the same in every country. The cost of running trains changes with the country.

Your lines share the bill by how many trains they run on each stretch, so a line's profit already has its share taken out. [[terrain|Terrain]] and [[water]] don't change upkeep.

Exact rule: `docs/track-and-service.md` "Blueprint, trains and running costs", the Upkeep item, which also has how it splits by line and region.
In the code: **main** `sim/src/track/cost.rs` `track_upkeep_km`, also `station_upkeep` `sim/src/track/wasm.rs` `edge_upkeep_km` `sim/src/track/wasm/money.rs` `upkeep`, `line_upkeep` `sim/src/track/params.rs` `UPKEEP_GROUND_KM`, `ECONOMY`
