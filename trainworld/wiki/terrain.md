# Terrain

Hills make track dearer. The map is cut into hexes and each one is flat, low hills, high hills or mountains.

Rough ground adds to the [[levels-and-tunnels|level's price multiplier]]:

| Ground | Added |
|---|---|
| Flat | nothing |
| Low hills | {{sim/src/track/params.rs:TERRAIN_SURCHARGE[1]}} |
| High hills | {{sim/src/track/params.rs:TERRAIN_SURCHARGE[2]}} |
| Mountains | {{sim/src/track/params.rs:TERRAIN_SURCHARGE[3]}} |

The stretch's price is its length, times the base price, times the level's multiplier plus that surcharge.

High-speed track adds {{sim/src/track/params.rs:HIGH_SPEED_TRACK.terrain_mult}} times as much, maglev track {{sim/src/track/params.rs:MAGLEV_TRACK.terrain_mult}} times, monorail track {{sim/src/track/params.rs:MONORAIL_TRACK.terrain_mult*100|0}}% of it from ground level up (the full amount underground), and tram and busway track {{sim/src/track/params.rs:TRAM_TERRAIN*100|0}}%. A [[cable-cars|cable]] pays nothing for hills.

A bored tunnel doesn't care. It costs the same under flat fields and under mountains. So in the mountains a tunnel is the cheapest way through, then ground track, then a viaduct.

Stations, junctions and crossings pay nothing extra for the ground, and [[upkeep]] doesn't change. Steep ground never refuses track, and trains don't slow for it.

Over [[water]] the ground underneath doesn't count: only the water does.

A hex that looks like hills on the map is charged as hills.

Exact rule: `docs/track-and-service.md` "Construction prices", the Terrain item, which also has how the hills are measured.
In the code: **main** `sim/src/track/cost.rs` `terrain_surcharge`, also `hex_centre`, `terrain_spans` `sim/src/track/params.rs` `TERRAIN_SURCHARGE`, `TERRAIN_MIN_LEVEL`
