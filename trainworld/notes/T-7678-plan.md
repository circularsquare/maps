# T-7678 plan: a bus route redrawn to a blueprint station stays there

Written 12-28 by reading master b11793f8c. Nothing was run.

**Proposal: build, small.** No track rule row, no new text, no new refusal. One changelog item.

## Cause
- **The end isn't held.** `end_stations` (track/bus.rs) works out what a route's ends are at with the route's own `built`. For a constructed route that leaves out every station still in the blueprint. A new bus line starts unbuilt, so its first drawing stores a blueprint station. A redraw of a constructed line stores "street" for the same click.
- **The picture is wrong.** `TrackApi::bus_quote` already plans the route with blueprint stations and with the stored ends, and knows each stop's station. It doesn't send it. `routeMeets` (game/busLinks.ts) guesses again: the nearest station within 200 m. The two differ whenever an end is held at a station that isn't the nearest.

## The rule
**An end belongs to the station it was drawn to, constructed or not, and the drawing tool shows the station the simulation chose.**

The rest already works. `line_passes` holds a stored station only where the route can serve it, so until that station is constructed the line ends as it does today, and the construct edit rebuilds the line (`a_constructed_bus_line_waits_for_the_station_to_be_constructed`). Deleting the station already clears the stored end.

## Changes
1. **track/bus.rs `end_stations`** takes `built_only` instead of reading it from the route.
2. **wasm/bus.rs**: `set_bus_line` and `set_bus_route` ask with blueprint stations in. The `RestoreLine`/undo path stores whole line data and needs nothing.
3. **track/bus.rs `store_end_stations`** (saves from before ends were stored) keeps asking with the route's own `built`: such a save doesn't say what the player drew to, and its lines must not move later.
4. **wasm/bus.rs `bus_quote`**: per stop x, y, kind and its station's node, -1 for none, as `stops_flat` sends it.
5. **workers/clockDemand.ts `busQuoteLL`**, **map/busDraw.ts `parseQuote`** and `Stop`: the extra column.
6. **game/busLinks.ts `routeMeets`**: a station stop's station is the one with that `num`. The nearest-station loop and the app's own copy of `STATION_REACH_M` go.
7. **docs/track-and-service.md** "Stops place themselves": an end drawn to a blueprint station is stored too, and the route ends there once it is constructed.

## Readers
```
end_stations        track/bus.rs:886 (load), wasm/bus.rs:41 (new line), wasm/bus.rs:88 (redraw)
bus_quote           workers/clockDemand.ts:776 busQuoteLL; tests wasm/bus_tests.rs:222 :495 :1270 :1294 (first four numbers only), :2298 (reads x, y in threes)
busQuoteLL          workers/clockQueries.ts:109
query busQuote      map/busDraw.ts:451, :1188 (both through parseQuote)
routeMeets          map/busDraw.ts:443
STATION_REACH_M     game/busLinks.ts:369 (app), used at :395 only
```
Owner of "which station": `bus::plan_by`.

## Left out, on purpose
**A route under 400 m with one station near both ends** counts the station as its start. Nobody has reported it, the shortest bus route is 100 m, and mending it would move stops in saved games when they open. Drop it from the task.

## Stops and waypoints
Bus stops placed by hand already store a blueprint station the same way (`set_bus_stop_at`), so nothing changes for them. Rail stops and waypoints aren't touched.

## Test
Extend `a_redrawn_bus_route_keeps_the_ends_left_in_place` in wasm/bus_tests.rs: a constructed line redrawn to a blueprint station; a nearer stop is constructed, then the station; the line ends at the station drawn to, also after a save and load. The same test compares the quote with the line made: compare the stations too. On master the end stays at the nearer stop.

## What the player will see
Someone extends a running bus line to a train station they have only planned. Once the station is constructed the bus ends there, even if another stop was built nearer. While they draw, the station lit up and the dashed line are the ones the bus will really use.

Changelog: "fixed a bus line redrawn to a planned station ending at another stop once the station was built".

## Proof
`agent_cargo.py test bus` in the tree, typecheck, gates, and one game run: redraw a constructed bus with an end held at a station that isn't the nearest, one screenshot of the dashed link.

Edit time: no change (the same single plan). Derived state: none.

## Deletes
symbols: app/src/game/busLinks.ts STATION_REACH_M

## Production files
- `trainworld/sim/src/track/bus.rs#end_stations#store_end_stations`
- `trainworld/sim/src/track/wasm/bus.rs#set_bus_line#set_bus_route#bus_quote`
- `trainworld/sim/src/track/wasm/bus_tests.rs#a_redrawn_bus_route_keeps_the_ends_left_in_place`
- `trainworld/app/src/workers/clockDemand.ts#busQuoteLL`
- `trainworld/app/src/map/busDraw.ts#Stop#parseQuote`
- `trainworld/app/src/game/busLinks.ts#STATION_REACH_M#routeMeets`
- `trainworld/docs/track-and-service.md`

## Waits for
- **t8112** holds track/bus.rs (`passes`, `on_route_at`). Different functions, but start after it lands.
- t7795 edits track-and-service.md in other places. T-8072 edits another function of clockDemand.ts. t7781, t7302c and t6906: none of these files.

## Estimate
35 minutes, Sonnet: T-7544 is the pattern and the test tells whether it worked. Not Rust only (the picture is in the app), so not a cloud task.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked
