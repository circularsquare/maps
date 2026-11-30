# Levels and tunnels

Track can be built on several levels, from deep underground to a tall viaduct. Each level is 8 m above or below the last. Where you put it sets the price.

Double track costs this much a km, in US$ millions:

| Level | Price a km |
|---|---|
| Up 5 | 225.0 |
| Up 4 | 187.5 |
| Up 3 | 150.0 |
| Up 2 | 112.5 |
| Viaduct, up 1 | 75.0 |
| Ground | 37.5 |
| Cut and cover, down 1 | 75.0 |
| Bored tunnel, down 2 | 120.0 |
| Deep tunnel, down 3 | 150.0 |
| Down 4 | 180.0 |
| Down 5 | 210.0 |

Further up, each level adds 37.5 a km, and further down 30.0.

The level buttons go from 3 up to 3 down. In Settings, **Track levels** can make that 5 each way, or **Any level**: one level with an arrow down and an arrow up, as far as 30 up or 30 down. Track already built further up or down works the same whatever you pick.

**In between.** With Any level, Shift-click an arrow to move 0.2 of a level. That lets a climb pass junctions a little at a time. Between two levels the price is a mix of the two either side: at 0.4 it is 0.6 of the ground's price and 0.4 of the viaduct's. Over water, flat track needs a whole level to clear it, so 0.4 and 0.6 are refused there. Roads count as crossed under half a level, so 0.4 pays for them and 0.6 doesn't. Track crosses other track only a full level apart.

Each stretch of an edge costs its length, times the base price a km, times its level's multiplier plus whatever the ground or water adds, times a factor for the kind of track. Long edges are cut into stretches wherever any of those change.

High-speed track is 1.5 times that. Four tracks are two lots of double, and regular, high-speed and tram track can all have four. Single track costs 0.6 of double for every type.

**Ground isn't always cheap.** Ground-level track through a city has to knock things down, so it adds US$10M for every road it crosses, more for a motorway. A viaduct or a tunnel goes past all of them, so past about 3.8 roads a km a viaduct is cheaper than the ground. Out in the country there's hardly a road to cross and the ground stays cheapest.

**Ramps.** Going up or down a level takes a ramp, and the ramp costs as much as the dearer of its two levels. At a target max speed of 160 km/h a ramp is 200 m a level. A higher target makes it longer where there is room, and where there isn't it can be as short as 160 m. A short ramp is steep and slows trains, like a tight bend ([train speed](train-speed.md)).

**Changing track you've built.** Click a piece of track, or select a stretch, and the bar at the top of the map has its levels, Regular, High speed or Tram, and the single and double track icons. Pick one, then press Rebuild. Shift+click another piece and the track in between is added too, unless the only way there is a long way round; Shift+click a piece again to take it out. Everything selected is rebuilt together for one price. Track joined to a piece on both ends often holds its level. It is the same track and the same stations, so lines and station names carry on. You pay the full price of the new track and get nothing back for the old. Stations on the track go to the new level with it, even ones you didn't select. A station at the end of what you selected ramps on the track past it, just after the platform, and that bit is shown and paid for too. A piece with no room to ramp to the track beside it stays as it was, and shows in red before you confirm; the rest ramps to it. Rail rebuilt as tram turns its stations into tram stops, cutting long platforms down to a tram stop's longest, and lines that stop there into tram lines. A station can't be where tram track meets rail, so the track on both sides of a station changes together. Track under a line with no tram stop can't become tram, since trains can't run on it. Blueprint track switches between Regular, High speed and Tram the same way, at once and free.

**Single track to double, and back.** Select the track, pick the one-line or two-line icon (the same ones as when you lay track), then press Rebuild. The pieces and stations stay. Going double, the stations get platforms on both sides, and you pay the full price of double track and of the stations as double-track stations, nothing back for the single. Trains keep running and the stretch stops being shared between the two directions. Where the doubled stretch ends against single track, the two meet in a plain joint. Single track that runs one way stays single. Going single is free, and nothing is refunded either. The stations become single-track stations and the two directions share the track again. A station with passing tracks keeps its two tracks along the platform and a little past it, so it becomes the place where trains pass. On four tracks a second click picks one double, which can go single on its own. Track that needs both its tracks stays double, and the hover says why: a crossover, a flyover, a one-way track joined to one of its tracks. High-speed and tram track can go single too, and keep their type. Blueprint track changes either way at once, free, and can be undone.

What the ground is like adds more: see [terrain](terrain.md). Water does too: see [water](water.md). Then the track costs money every day: see [upkeep](upkeep.md).

Exact rule: `docs/track-and-service.md` "Construction prices", and "Placing stations, curve speed and levels" for how levels and ramps fit, and "Rebuilding constructed track" for changing built track.
In the code: **main** `sim/src/track/cost.rs` `track_cost_parts_t`, also `track_factor` `sim/src/track/params.rs` `LEVEL_MULT`, `level_mult`, `at_level`, `ROAD_CROSSING_COST` `sim/src/track/roads.rs` `charge`, `sim/src/track/wasm/rebuild.rs` `rebuild_pieces`
