# Upkeep

Built track and stations cost money every game day, whether trains run or not. A blueprint costs nothing until you build it.

A km of double track costs this much a game day:

| Track | Upkeep a day |
|---|---|
| Ground | $35k |
| Viaduct | $50k |
| Cut and cover | $100k |
| Bored tunnel | $130k |

A piece's upkeep is its length, times the rate of the dearest structure on it, times the track kind's factor, scaled to game money.

A piece of track pays the dearest thing it touches, so a ramp down into a tunnel makes the whole piece a tunnel. High-speed track is 1.5 times that. Upkeep follows the same rule as the price of [tracks](tracks.md). Four tracks on one piece cost 1.8 times as much to maintain as double track, whichever way the trains run.

A station costs $50k a day at ground level or above, and $200k underground. A station with a platform on one track only (a station on one-way track, or a stop on single track without a passing loop) pays 60% of that. Junctions and flyovers cost nothing on top.

What you buy on a station ([station upgrades](station-upgrades.md), passages and [station buildings](station-buildings.md)) costs 0.2% of its price a day: US$10k for a waiting room, US$40k for park and ride (US$10k at a tram stop). It counts with the station, so the lines stopping there share it.

A tunnel costs more to keep up as well as more to [build](levels-and-tunnels.md). Upkeep is the same in every country. The cost of running trains changes with the country.

Your lines share the bill by how many trains they run on each stretch. On a [busway](brt.md), bus lines share it by how many buses they run each day. A line's profit already has its share taken out. [Terrain](terrain.md) and [water](water.md) don't change upkeep.

You can make a city inactive from the Cities panel. Nothing in it costs upkeep until you make it active again. Its people take no trips meanwhile, and any line that stops there or uses track there stays parked. Your trains wait for you, and a loan still wants its payments.

Exact rule: `docs/track-and-service.md` "Blueprint, trains and running costs", the Upkeep item, which also has how it splits by line and region.
In the code: **main** `sim/src/track/cost.rs` `track_upkeep_km`, `tracks_share`, also `station_upkeep` `sim/src/track/wasm/money.rs` `edge_upkeep_km`, `upkeep`, `line_upkeep` `sim/src/track/params.rs` `UPKEEP_GROUND_KM`, `ECONOMY`
