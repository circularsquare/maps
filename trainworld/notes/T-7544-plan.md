# T-7544 plan: a bus route's end stops stay at their stations

Written 2026-12-24 from the code; nothing was run. **The claim holds.** `served_stations` (`track/bus.rs:775`) works out both end stops on every plan from the stations within 200 m of
the route's ends. Where two train or tram stations are within 100 m along the road, `merged` keeps the one nearer the road. So a tram stop
on the street takes the end from a subway station 80 m off it. A loop's one end goes to the station nearest its closing point.
T-6490 left this out on purpose (notes/T-6490.md, last point of landing 2).

## Rule

A bus route drawn to a station keeps ending there, whatever is built nearer. Exceptions:

- **The station is deleted, or the route can't serve it** (moved more than 200 m away, or not constructed while the route is): the end
  is worked out as today. If the route can serve it again, the stop returns. Keep: there is nothing to stop at.
- **An end drawn to the street** is worked out as today, so a station built there later takes it. Keep: it is what T-6490 does for
  a street stop.

## What the player sees

A bus line's end stays at its station when another is built closer. The nearer station isn't an extra stop if it is within 100 m of
the end along the road, or past it; to end there, the player drags the route's end. No string is added or changed.
Goal T6 ("Anything you pick ... stays as you picked it through later edits") is then true for bus stops too, ends included.

## Model

Store each end's station once, when the route is drawn, as T-6490 does for the stops between:

`BusRoute::ends: [HandAt; 2]`, each `Near` (worked out as today) or `Station(node)`. A loop uses the first.

(Changing `merged` to prefer the station nearest the route's end stores nothing, but one built nearer the end would still win.)

**Code deleted: almost none.** Working an end out from what is nearby has to stay for street ends and for drawing. T-6490's three
loops over placed stops (deleting a station, copying, comparing services) become one shared list with the ends in it, so no
second copy of them is added.

## Steps

1. `bus.rs`: the field, and `BusRoute::stations_mut()` over the `HandAt` of `hand`, `hand_kept` and `ends`. `placed_at` counts the ends too.
   `net.rs` `same_service`, `world/ops.rs` (station deleted, undo puts it back) and `tests/util.rs` (copy) use it. `placed_mut` stays for
   `util.rs` and `save/frame.rs`, which move the points.
2. `served_stations` takes `ends`. A stored station's pass within 200 m of its end ranks before all others in `merged`, and passes
   beyond it are left out of the line's own stops. If it has no such pass, today's rule applies. A loop's anchor is its stored station
   if within reach, else `anchor_of`.
3. `bus::end_stations(net, route)`: the stations the plan gives the two ends, as `HandAt`. `set_bus_line` stores them.
4. `set_bus_route`: an end whose point is one of the old route's two end points keeps that end's station (so a route drawn the
   other way around keeps both). Any other end is stored afresh. `bus_quote` uses the same function, so the drawing tool shows the
   stops the edit will make.
5. Save: new block `LBY1`, per line its index and the two nodes plus one, 0 for none. **Right after `LBA1`**: `LAF1` and `LBO2` plan
   the stops while loading, and `LBO2` stores marks by stop position. Skip a node that is no station. Add
   `save-levels/T-7544.level` with `blocks: LBY1`, and `END_STATIONS_LEVEL` in `save.rs`: the level that file makes (113 if nothing else lands first).
6. Old saves: below that level, `end_stations` runs once per bus line in `wasm/saves.rs`, before `store_hand_stations`. The station stored is
   the one the end is at already, so no stop moves on load. The save can't tell an end drawn to a station from one that got it later;
   both are kept, as T-6490 did.
7. `docs/track-and-service.md`: the rule in "Stops by hand" and where a route's ends are described; the block list in `save.rs`.
About 80 lines to come and 10 to go, without tests. Edit time: no new pass; one comparison per station pass already in hand.

## Tests

In `wasm/bus_tests.rs` (needs no track rule row), beside T-6490's and with its helpers (`manual_beside_rail`, `station_at`, `stations_of`):

- A route drawn to a station 80 m off the street, on Auto and Manual. A tram stop on the street 40 m before the end, or past it: the end stays, saved and loaded.
- Delete the station: the tram stop takes the end. Undo gives it back. Build elsewhere on the reused node: the end doesn't follow.
- Redraw the middle: both ends stay. Drag one end to another station: that end changes, the other stays.
- A loop keeps its station when one is built nearer its closing point. A save from the level before loads with the same stops.
- A boarding-only mark on the end stop survives a save with two stations 40 m apart.

No existing expected result should change. Run `agent_cargo.py test --full`, then `node trainworld/checks/held-saves.mjs` against master's result (the load path changes). One game run: draw a bus line to a subway station, then build a tram stop nearer.

## Risks

- A bus station never merges with a train station, so the end's place in the order has to come from step 2's "beyond it", not from `merged`.
- Boarding marks are the quiet failure: a block in the wrong place puts a mark on the wrong stop. The last test covers it.

## Landing

One landing, after T-7653 (`wasm/tests/util.rs`), and not beside T-7662 (`wasm/bus.rs`).
Changelog: one fix, "fixed the end of a bus line moving to another station built nearby". T-6490's item is unreleased, so note it for folding.

## Production files

- trainworld/sim/src/track/bus.rs
- trainworld/sim/src/track/net.rs#same_service
- trainworld/sim/src/track/world/ops.rs
- trainworld/sim/src/track/wasm/bus.rs
- trainworld/sim/src/track/wasm/saves.rs
- trainworld/sim/src/track/wasm/tests/util.rs
- trainworld/sim/src/track/save.rs
- trainworld/sim/src/track/save/blocks/mid.rs
- trainworld/sim/save-levels/T-7544.level (new)
- trainworld/docs/track-and-service.md
