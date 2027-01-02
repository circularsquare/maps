# Levels and tunnels

Track can be built on several levels, from deep underground to a tall viaduct. Each level is {{sim/src/track/params.rs:LEVEL_H|0}} m above or below the last. Where you put it sets the price.

Double train track costs this much a km, in US$ millions:

| Level | Price a km |
|---|---|
| Up {{sim/src/track/params.rs:TABLE_REACH|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[10]|1}} |
| Up {{sim/src/track/params.rs:TABLE_REACH-1|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[9]|1}} |
| Up {{sim/src/track/params.rs:BASE_REACH|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[8]|1}} |
| Up {{sim/src/track/params.rs:BASE_REACH-1|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[7]|1}} |
| Viaduct, up {{sim/src/track/params.rs:BASE_REACH-2|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[6]|1}} |
| Ground | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[5]|1}} |
| Cut and cover, down {{sim/src/track/params.rs:BASE_REACH-2|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[4]|1}} |
| Bored tunnel, down {{sim/src/track/params.rs:BASE_REACH-1|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[3]|1}} |
| Deep tunnel, down {{sim/src/track/params.rs:BASE_REACH|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[2]|1}} |
| Down {{sim/src/track/params.rs:TABLE_REACH-1|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[1]|1}} |
| Down {{sim/src/track/params.rs:TABLE_REACH|0}} | {{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[0]|1}} |

Further up, each level adds {{sim/src/track/params.rs:BASE_COST_PER_KM*(LEVEL_MULT[10]-LEVEL_MULT[9])|1}} a km, and further down {{sim/src/track/params.rs:BASE_COST_PER_KM*(LEVEL_MULT[0]-LEVEL_MULT[1])|1}}.

The level buttons go from {{sim/src/track/params.rs:BASE_REACH|0}} up to {{sim/src/track/params.rs:BASE_REACH|0}} down. In Settings, **Track levels** can make that {{sim/src/track/params.rs:TABLE_REACH|0}} each way, or **Any level**: one level with an arrow down and an arrow up, as far as {{sim/src/track/params.rs:MAX_LEVEL|0}} up or {{sim/src/track/params.rs:MAX_LEVEL|0}} down. Track already built further up or down works the same whatever you pick.

Each stretch of an edge costs its length, times the base price a km, times its level's multiplier plus whatever the ground or water adds. Each kind of track has its own multipliers for level, ground and water. Long edges are cut into stretches wherever any of those change.

High-speed track is {{sim/src/track/params.rs:HSR_COST}} times the price of train track. For train, high-speed, tram, monorail, rubber-tired metro and maglev track, a piece with four tracks costs {{sim/src/track/params.rs:SINGLE_TRACK_COST + 3 * TRACK_SHARE_PER}} times as much as double track. Two separate doubles each cost the full double track price. Where train and high-speed tracks share a piece, each track pays its share at its own type's price. Single track costs {{sim/src/track/params.rs:SINGLE_TRACK_COST}} of that price.

**Other track.** Rubber-tired metro track is priced like train track. Monorail track costs a little more than train track on the ground, less above it, and the same as train track underground. Maglev track is US${{sim/src/track/params.rs:BASE_COST_PER_KM*LEVEL_MULT[5]*MAGLEV_TRACK.price_scale|1}}M a km on the ground, {{sim/src/track/params.rs:MAGLEV_TRACK.price_scale}} times the price of train track, on the ground and underground. A maglev viaduct costs only a little more than the ground. A [[cable-cars|cable]] is US${{sim/src/track/params.rs:CABLE_COST_KM}}M a km at any height.

**Ground isn't always cheap.** Ground-level track through a city has to knock things down, so it adds US${{sim/src/track/params.rs:ROAD_CROSSING_COST|0}}M for every road it crosses, more for a motorway. A viaduct or a tunnel goes past all of them, so past about {{sim/src/track/params.rs:BASE_COST_PER_KM*(LEVEL_MULT[6]-LEVEL_MULT[5])/ROAD_CROSSING_COST|1}} roads a km a viaduct is cheaper than the ground. Out in the country there's hardly a road to cross and the ground stays cheapest.

**Ramps.** Going up or down a level takes a ramp, and the ramp costs as much as the dearer of its two levels. At a target max speed of {{sim/src/track/params.rs:RAMP_PER_LEVEL*RAMP_KMH_PER_M|0}} km/h a ramp is {{sim/src/track/params.rs:RAMP_PER_LEVEL|0}} m a level. A higher target makes it longer where there is room, and where there isn't it can be as short as {{sim/src/track/params.rs:RAMP_FLOOR|0}} m on train track. Other track has its own shortest ramp ([[train-speed]]). A short ramp is steep and slows trains, like a tight bend ([[train-speed]]). Once laid, a ramp stays put when you add stations, crossovers or points beside it, or drag the track, as long as the track still has room for it.

**Changing track you've built.** Click a piece of track, or select a stretch, then choose a level or track type in the bar at the top of the map. You can choose Regular, High speed, Tram, Monorail, Rubber-tired metro or Maglev. The bar shows Regular and the types you've turned on or selected on the map. Press Rebuild to see the price. Shift+click another piece and the track in between is added too, unless the only way there is a long way round. Shift+click a piece again to take it out. Monorail, rubber-tired metro and maglev track each join only their own kind. To change to or from one of them, select all the track joined together, including branches. If any of it can't change, that whole stretch stays as it is. Track joined to a piece on both ends often holds its level. It is the same track and the same stations, so lines and station names carry on. You pay the full price of the new track, stations and any new trains you need and get nothing back for the old. Stations on the track go to the new level with it, even ones you didn't select. A station at the end of what you selected ramps on the track past it, just after the platform, and that bit is shown and paid for too. A piece with no room to ramp to the track beside it stays as it was, and shows in red before you confirm. The rest ramps to it. Rail rebuilt as tram turns its stations into tram stops, cutting long platforms down to a tram stop's longest, and lines that stop there into tram lines. A station can't be where tram track meets rail, so the track on both sides of a station changes together. Track under a line with no tram stop can't become tram, since trains can't run on it. Blueprint track changes type the same way, at once and for free. You can also pick just some of the tracks side by side and change them between Regular and High speed. The other tracks stay as they are.

**Single track to double, and back.** To add a second track beside single track, select it and press the + above or below the selection bar's picture of the tracks. The new track goes in as a blueprint beside the existing one and runs past stations without a platform ([[tracks]]). To take double track back to single, use the Delete tool's One track mode: it removes one track out to the next station or junction, leaving stations with their two tracks so trains can still pass there.

**Stations** are paid for on top of the track. A train, high-speed, monorail, rubber-tired metro or maglev station costs this much, in US$ millions, by level and platform length:

| Level | {{sim/src/track/params.rs:PLATFORM_MAX / 4|0}} m | {{sim/src/track/params.rs:PLATFORM_MAX / 2|0}} m | {{sim/src/track/params.rs:PLATFORM_MAX|0}} m |
|---|---|---|---|
| Viaduct | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[6]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 4 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[6]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 2 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[6]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 200)|1}} |
| Ground | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[5]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 4 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[5]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 2 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[5]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 200)|1}} |
| Cut and cover | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[4]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 4 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[4]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 2 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[4]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 200)|1}} |
| Bored tunnel | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[3]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 4 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[3]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 2 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[3]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 200)|1}} |
| Deep tunnel | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[2]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 4 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[2]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 2 / 200)|1}} | {{sim/src/track/params.rs:(STATION_FIXED_200 + STATION_LEVEL_200[2]) * (STATION_LENGTH_FIXED + (1 - STATION_LENGTH_FIXED) * PLATFORM_MAX / 200)|1}} |

Platforms run from {{sim/src/track/params.rs:PLATFORM_MIN}} to {{sim/src/track/params.rs:PLATFORM_MAX}} m on train track, and other modes have their own limits. A station with one track, or on a passing loop, costs {{sim/src/track/params.rs:SINGLE_TRACK_STATION * 100|0}}% of that. A station over water costs {{sim/src/track/params.rs:WATER_COST}} times as much.

- A tram stop is US${{sim/src/track/params.rs:TRAM_STOP_COST}}M on the ground whatever its length. Off the ground it is {{sim/src/track/params.rs:TRAM_STOP_SHARE * 100|0}}% of a {{sim/src/track/params.rs:PLATFORM_MAX / 2|0}} m train station at that level.
- A [[cable-cars|cable car]] station is US${{sim/src/track/params.rs:CABLE_STATION_COST}}M anywhere.
- A [[ferries|port]] is US${{sim/src/track/params.rs:PORT_COST}}M and a [[brt|bus station]] US${{sim/src/track/params.rs:BRT_STATION_COST}}M. A bus stop on the street is free.

What you can add to a station is in [[station-upgrades]].

What the ground is like adds more: see [[terrain]]. Water does too: see [[water]]. Then the track costs money every day: see [[upkeep]].

Exact rule: `docs/track-and-service.md` "Construction prices", and "Placing stations, curve speed and levels" for how levels and ramps fit, and "Rebuilding constructed track" for changing built track.
In the code: **main** `sim/src/track/cost.rs` `track_cost_parts_t`, `tracks_share`, also `station_cost`, `station_cost_k`, `track_upkeep` `sim/src/track/params.rs` `LEVEL_MULT`, `level_mult`, `at_level`, `ROAD_CROSSING_COST` `sim/src/track/roads.rs` `charge`, `sim/src/track/wasm/rebuild.rs` `rebuild_pieces`
