# Upkeep

Built track and stations cost money every game day, whether trains run or not. A blueprint costs nothing until you build it.

A km of double track costs this much a game day:

| Track | Ground | Viaduct | Cut and cover | Bored tunnel |
|---|---|---|---|---|
| Train, monorail, rubber-tired metro | $15k | $30k | $80k | $110k |
| High speed | $32.5k | $55k | $130k | $175k |
| Tram, off the street | $25k | $40k | $90k | $120k |
| Tram, on the street | $11k | $20k | $50k | $68k |
| Maglev | $85k | $130k | $280k | $370k |
| Cable car | | $10k | | |
| Busway | $35k | $50k | $100k | $130k |

A piece's upkeep is its length times the rate for its kind and the dearest structure on it. Monorail stays at ground level or above and a cable stays up in the air, so neither pays a tunnel or underground station rate.

A piece of track pays the dearest thing it touches, so a ramp down into a tunnel makes the whole piece a tunnel. Upkeep follows the same rule as the price of [tracks](tracks.md). Four tracks on one piece cost 1.8 times as much to maintain as double track, whichever way the trains run.

**Trains pay the track too.** Every km a train runs adds US$50 to your upkeep, every km a tram runs US$25 and every km a maglev runs US$10, however long it is. Buses, boats and cabins pay nothing.

**Stations** cost an amount a day, and an amount each time a rider boards or disembarks there, changes included:

| Station | A day | Each rider boarding or disembarking |
|---|---|---|
| Train, monorail, rubber-tired metro, maglev | $10k | $10 |
| The same, underground | $40k | $10 |
| Tram stop | $2k | $5 |
| Bus station | $1k | $2 |
| Port or cable car station | $2k | $10 |
| Bus stop on the street | free | free |

A train, monorail, rubber-tired metro or maglev station with a platform on one track only (on one-way track, or on single track without a passing loop) pays 60% of its daily amount. Junctions and flyovers cost nothing on top.

What you buy on a station ([station upgrades](station-upgrades.md), passages and [station buildings](station-buildings.md)) costs 0.2% of its price a day: US$10k for a waiting room, US$40k for park and ride (US$10k at a tram stop). It counts with the station, so the lines stopping there share it.

A tunnel costs more to keep up as well as more to [build](levels-and-tunnels.md). The prices here are France's. Upkeep is mostly wages, so it changes with the country, like the cost of running trains.

Your lines share the bill by how many trains they run on each stretch, and each line pays for its own riders and train km. On a [busway](brt.md), bus lines share it by how many buses they run each day. A line's profit already has its share taken out. [Terrain](terrain.md) and [water](water.md) don't change upkeep.

You can make a city inactive from the Cities panel. Nothing in it costs upkeep until you make it active again. Its people take no trips meanwhile, and any line that stops there or uses track there stays parked. Your trains wait for you, and a loan still wants its payments.

Exact rule: `docs/track-and-service.md` "Upkeep" "Station upkeep by riders" "Track upkeep by trains", which also have how it splits by line and region.
In the code: **main** `sim/src/track/cost.rs` `track_upkeep_km`, `tracks_share`, also `station_upkeep` `sim/src/track/wasm/money.rs` `edge_upkeep_km`, `upkeep`, `line_upkeep_periods` `sim/src/track/params.rs` `UPKEEP_GROUND_KM`, `UPKEEP_RATES`, `ECONOMY` `app/src/game/moneyRules.ts` `useByStop` `app/src/game/runningCost.ts` `wearShare` `app/src/game/income.ts` `upkeepScale`
