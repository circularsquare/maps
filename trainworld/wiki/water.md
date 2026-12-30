# Water

You can draw track at ground level across up to {{sim/src/track/params.rs:SMALL_WATER_M|0}} m of unbroken water, measured along the track. You still pay the water price. Across wider water the game raises that stretch into a bridge for you, with ramps on either side. If there's no room for the ramps the track is refused. If you start or end in water, the game raises that new end even on a small lake.

Street tram track follows a street, so it can cross water of any width at ground level on the street's own bridge.

Over or under water, track adds {{sim/src/track/params.rs:WATER_SURCHARGE}} to its [[levels-and-tunnels|level's multiplier]], at any level. Street tram track adds {{sim/src/track/params.rs:STREET_TRAM_TRACK.water_mult*100|0}}% of that. High-speed track adds {{sim/src/track/params.rs:HIGH_SPEED_TRACK.water_mult}} times as much, and maglev track {{sim/src/track/params.rs:MAGLEV_TRACK.water_mult}} times. A [[cable-cars|cable]] adds nothing. Stations, junctions and crossings over water cost {{sim/src/track/params.rs:WATER_COST|0}} times as much, except a cable car station.

Water replaces [[terrain]]: what the ground would have been under it adds nothing.

Viaducts and cut and cover tunnels stop at {{sim/src/track/params.rs:WATER_SPAN_MAX/1000|0}} km of unbroken water. Bored tunnels have no limit, and a stretch of bored tunnel starts the count over.

A water stretch's price is the level's multiplier plus the water surcharge, in place of the ground's, times length and base price.

You pay the land price for small creeks and ditches that aren't on the water map.

The water map is coarser than the drawn coast, so the game gives the shore a little slack: a spot counts as water only when the water map has water on nearly all sides of it, which trims a few metres off each bank. Track along a quay or a beach stays on land.

Exact rule: `docs/track-and-service.md` "Water, bridges and ramps" for how a bridge gets made, "Construction prices" for the price and the longest span.
In the code: **main** `sim/src/track/bridge.rs` `over`, also `sim/src/track/cost.rs` `track_cost_parts_t` `sim/src/track/net/validate.rs` `water_through` `sim/src/track/params.rs` `SMALL_WATER_M`, `WATER_SURCHARGE`, `WATER_COST`, `WATER_SPAN_MAX`
