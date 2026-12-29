# T-8198: Shift click makes a bus stop serve one direction

**Call made (orchestrator, 12-28 23:30): Anita hit this again**, on a line whose two ways run about 20 m apart (Argyle Street, Hong Kong): "uh i still cant really place bus stops at different spots." A click makes a stop on every pass within 25 m, and any second stop within 50 m is refused with "Too close to another stop". So the spacing of placed stops counts only between stops that serve the same direction: with shift click, the stop for one way may stand anywhere beside the one for the other way, hover and click alike. A test row: two one-direction stops 20 m apart on opposite ways both stay; two for the same way 20 m apart are refused.

**After the check (T-8198-check.md; section 6 has the lines):**
- Saves: `read_laf1` and `read_lbo2` plan the route while reading, so the new `way` block is read before both, right after `LBY1`. A save with a chosen direction on a one-way loop, written and read back, is one test case.
- Direction at a corner: sum the two unit vectors, not the raw segments; at a closed loop's ends take the last and first segment. Use one boundary (cos > 0) in `HandRoute::places` and `route_stop_ways`.
- A road passed three times: gather the headings over every pass that stops there, never from `runs_at` alone.
- First and last stop always serve both ways, also with `first_off`; the app offers no shift click there.
- What the app is told: for each placed stop its stored direction (or none) and whether the bus passes there both ways. The tag and the next step follow from those two; one-way-only road means shift click does what a click does. The hovered point on the route gets the same yes or no.
- The stop list in `BusInspector.tsx` shows a one-direction stop's half dot as the train panel does (`oneWayClass`, `oneWayTip`), and its waiting time at stops (`2 * lap`) counts the runs that stop.
- With a finger: a held press in `busStops.ts` itself, with the click after it swallowed.
- If something doesn't reproduce in 2 runs, stop and report the shape you need.

By Astra; steps rewritten by the track lead, 12-28, after making the two calls it asked for. [R] = read on master, nothing run.

## The two calls
1. **One stored choice per placed stop, yes, and it is a direction on the road.** It is no second model beside the lines' runs: a bus line has none stored, only its route and its placed stops, so T-8055 and T-8065 don't touch it. **Trains stay as they are.** A train line's rows already say which way each stop and waypoint is used; a second record there would have to be kept equal to them.
   - `HandStop` gets `way: Option<heading>`, the plane heading the bus drives there; none is both ways. Storing "out" or "back" would have to be turned round by every edit that turns a route round or redraws it. A heading stays right by itself.
   - **More than two passes:** the direction decides. Each time the bus comes by, on either run, it stops if it drives within 90 degrees of the stored heading. So the first and a third pass the same way go together. If it never drives that way any more, the stop serves both ways.
   - **Reversing, redrawing, copying, one-way loop on or off:** the stop keeps its direction on the road.
   - **Waypoints:** a bus route has none, its road is the drawing itself. Train waypoints already belong to one direction.
2. **Separate return roads, and one way while drawing: not in this task.** They stay a design for Anita, `T-8198.md` "Later part".

## Now
- Anita wants to choose a direction on the shared road of a one-way loop, then flip it. The third click restoring both is the track lead's addition (`trainworld/notes/T-8198.md:3–14`, `trainworld/TASKS.md:233–235`).
- `HandStop` stores a point and what it snaps to. `HandRoute::places` makes a stop on every nearby pass. `hand_stops` orders them and enforces spacing (`trainworld/sim/src/track/bus.rs:195–197,722–731,909–929,984–1007`).
- `bus_stop_edit` adds one placement. Removal finds the placements responsible through `placed_as`. Redrawing reconstructs each surviving placement (`trainworld/sim/src/track/wasm/bus.rs:69–87,207–276`).
- `build_bus` builds both runs from the same plan. `BusRoute::only` governs boarding and alighting, not whether a bus stops (`trainworld/sim/src/track/service/build.rs:707–733`, `trainworld/sim/src/track/bus.rs:237–240`).
- `service_stop_ways` already reports one-way loop stops and suppresses opposite passes. Two-way buses return no headings (`trainworld/sim/src/track/wasm/lines.rs:853–861,1552–1592`).
- `lineTool` forwards Ctrl/Cmd alone. `BusStopMarkers` draws the existing half marker and sends add/remove (`trainworld/app/src/map/lineTool.ts:98–100`, `trainworld/app/src/map/busStops.ts:178–189,214,259–281`).
- [R] **The game already holds a stop that one run passes:** `Run.pass` (T-3332). The stop keeps its place in every list of both runs, so stop k of one is still n-1-k of the other. Riders (`span::line_span`), gaps (`gap_pass.rs`, `span/gaps.rs`) and overtakes read it. Trains fill it, buses don't yet.

## The rule
**A placed bus stop serves both ways, or the one way the player chose, wherever the bus comes by in that direction.** Shift click goes way out, way back, both. A plain click adds a stop both ways and takes any stop out, as today. Where the bus comes by one way only, shift click does what a click does. The line's first and last stop always serve both ways.

## Steps
1. `HandStop.way`, kept by redraw, copy and `hand_kept`. Saved in the placed stops' block by the convention at `save/blocks/mid.rs:231-251`, with its level and block registered; older saves have none.
2. **`bus.rs`:** one helper gives the direction of the road at a point of the route: across the point (the stretch before and the one after together), so that at a corner the way out and the way back are exact opposites. At the point where a route turns round there is none, and the stop is both ways. `route_stop_ways` uses the same helper: today it takes the stretch after the point, so two passes at a right-angled corner don't count as opposite [R].
   `HandRoute::places` returns with each place which runs stop there; `BusStop` carries it. A place no running run stops at is left out: the other pass of a one-way loop. It leaves before the spacing is applied.
3. **`service/build.rs` `build_bus`** sets `pass` from it. The run's times are worked out from the stops it makes, so a passed stop costs no time, and a passed stop gets the time the bus drives by. Trains do this in `run_profile_planned`, with the stops `with_ends` leaves out; share the part that fills the passed stops' times.
4. **Readers that don't know a bus can pass a stop:** `wasm/service.rs` `station_departures` and `for_station_departures` list a departure there; `service_stop_ways` returns nothing for a two-way bus. The builder goes through every use of `plan.stops` and `n - 1 - k` for buses and names in the report what each needed.
5. **The edit:** `bus_stop_edit` takes the next choice as one edit with the stop it adds. Its check for "nothing changed" compares only place and station, so a flip would be dropped [R]: it compares `way` too. The last stop between a loop's ends may change direction, though it can't be taken out.
6. **App:** `lineTool.ts` passes Shift on beside Ctrl. `busStops.ts` picks the action and the tag. With a finger, the held press that stands for Shift on a train line. The half marker is there already.

## Player text
Reused: `stopMarkers.shiftAddOneWay`, `shiftOneWay`, `shiftBothWays`, `oneWay`. New, on a stop that serves the way out: "Shift click to stop the other way". No shift line in the tag where there is only one way. Changelog, area as `docs/changelog-style.md` has it for buses: "shift click a bus stop to make it one way".

## Limits
- Riders: bus lines that share a stop are counted together only where every stop there is plain (`busmerge.rs` `places_ok`). A one-way stop turns that off at its place, as a boarding-only stop does today. No change.
- Edit time: same work per edit, nothing new per hover. Derived state: none.

## Tests
- `wasm/loop_tests.rs` near 139 and 277, one-way loop with a road driven both ways: shift gives one stop the way out, then one the way back with the opposite heading, then both. Master gives two at once. The same at a station, with the passes 10 m apart, and at a right-angled corner.
- An out-and-back line: a stop the way out only. Both runs keep the same number of stops, the way back passes it in less time than with the stop, nobody boards or gets off there on the way back, and its departures aren't listed.
- A route that comes by three times: the first and third pass go together.
- Redraw, route drawn the other way round, one-way loop off and on, copy, undo, save and load: same direction on the road.
- `busStops.test.ts` near 46 and 85: action and tag for each choice, Ctrl+Shift, a blocked spot, the last stop of a loop.
- One game run: a bus on each kind of line stopping one way and driving by the other way, with a picture of the marker.

If an expected result changes, stop and report it. **Stop and report** too if a reader in step 4 needs more than a check of `pass`.

## Production files
- `trainworld/sim/src/track/bus.rs#*`
- `trainworld/sim/src/track/wasm/bus.rs#*`
- `trainworld/sim/src/track/service/build.rs#build_bus#run_profile_planned`
- `trainworld/sim/src/track/wasm/lines.rs#service_stop_ways#route_stop_ways`
- `trainworld/sim/src/track/wasm/service.rs#station_departures#for_station_departures`
- `trainworld/sim/src/track/save.rs#*`
- `trainworld/sim/src/track/save/blocks/early.rs#read_lbh1`
- `trainworld/sim/src/track/save/blocks/mid.rs#*`
- `trainworld/sim/save-levels/T-8198.level#*`
- `trainworld/sim/src/track/wasm/loop_tests.rs#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`
- `trainworld/app/src/workers/protocolState.ts#*`
- `trainworld/app/src/workers/clockEdits.ts#*`
- `trainworld/app/src/workers/clockDemand.ts#busRow`
- `trainworld/app/src/ui/inspector/BusInspector.tsx#*`
- `trainworld/sim/src/track/bus/tests.rs#*`
- `trainworld/app/src/map/lineTool.ts#*`
- `trainworld/app/src/map/busStopPick.ts#*`
- `trainworld/app/src/map/busStops.ts#*`
- `trainworld/app/src/map/busStops.test.ts#*`
- `trainworld/app/src/i18n/messages/en.json#*`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/track-and-service.md`

VERDICT: simplest (one direction on the placed stop; the runs use the passed stops trains already have)
edit time: same
derived state: none
visible: as asked, with "both" as the third shift click
goals: none further away
