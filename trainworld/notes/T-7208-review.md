# Review of T-7208 and T-7215 (tree t7208)

The main design holds up. `bus::reach` is now the one place that decides, for each pass, whether a line can stop and why not. Stops, the panel note and the Manual tag all read that one list, and nothing new is stored. But one app-side check stops a Manual line from taking a stop on a station's second pass in the commonest layout, which is the whole point of T-7215. A smaller sim bug gives loops a false second pass. I read the code only; I ran nothing.

## Findings, most severe first

**1. PLAN CHANGE: in the app, a Manual line can't add a stop on a station's second pass when the two passes are less than 200 m apart on the ground.** `trainworld/app/src/map/busStops.ts:255`
- **What's wrong:** the "already a stop" check treats any stop at the same station within 200 m of the hovered pass's point as that pass's stop. That 200 m is the plan's own rule ("a stop at that station within 200 m of this pass's point", plan "Changes").
- **When it bites:** both passes are within 200 m of the station, so they are at most about 400 m apart and often closer. The usual layout is out on one street and back on a parallel one, with the station between. The new test `a_manual_bus_line_stops_at_a_station_on_each_pass` (`wasm/bus_tests.rs:1827-1866`) uses 150 m.
- **Failure:** add a stop at pass 1 (y=0), then hover pass 2 (y=150). `near` is pass 2, the pass-1 stop is 150 m from `near.p`, which is under 200, so `pick` returns null. The player sees no marker, no tag, and the click does nothing. The same happens in the other order.
- **Why the test passes:** it calls `set_bus_stop` directly and never goes through `pick`. The planned play.mjs run only checks the skip note.
- **Fix:** a station's stop sits exactly on its pass's route point. Both `BusStop.x/y` (`poly.at_road(s)`, `bus.rs:942`) and the reach row's route point (`at_road(&r.points, &plan.cum, e.s)`, `wasm/bus.rs:268`; `plan.cum` is `poly.road`) come from the same `s`. So the check can be "same point": `metres(s, near.p) < 1`.

**2. Closed Manual loops: a station near the closing point gets two reach entries for one physical pass.** `trainworld/sim/src/track/bus.rs:396-429` (`passes_within`), `:751` (`hand_stops` `same_pass`)
- **What's wrong:** the gap between passes is measured as straight road metres from the start, even on a loop. A loop's first and last stretches meet at the closing point, but they sit about `len` apart in road metres.
- **Failure:** take a Manual loop whose closing point is a right-angle corner, with station B 150 m off each leg (so 212 m from the corner, and not the anchor). `passes_within` returns runs at s≈150 and s≈len−150, more than 1 km apart, so B is listed twice even though the bus passes it once a lap, about 300 m apart through the corner.
  - The app then gets two snap points for B. A hand point about equally far from both legs (`near_passes` within 25 m) maps to both entries, so the line stops at B twice a lap.
  - The same thing happens for a second station within 200 m of the closing point beside the anchor.
  - Before this change B had one entry.
- **Related:** `bus.rs:811` (`kept.retain(... || (k.0 >= sep && len - k.0 >= sep))`) handles exactly this, but only for the anchor.
- **Fix (no new rule):** on a closed route, measure the gap around the loop, `min(d, len − d)`. Use it in `passes_within`'s merge, with one wrap check that merges the first and last entries, and in `same_pass`. The anchor line then becomes a plain "around-the-loop gap from 0 ≥ sep" check.
- This is a patch inside the plan's model, not a redo.

**3. On the edge: boarding-only and disembarking-only marks (T-4333) are shared by both passes of a station.**
- **Where:** station stops' marks are keyed by station node. Set at `wasm/lines.rs:568-581`, read via `resolve_only` and `service/build.rs:672` (matched by stop id, and both passes have id = node), cleared at `wasm/bus.rs:241-242`.
- **Effect with T-7215:** setting a mark on one pass's stop sets it on the other too, and taking either stop out clears both. Both passes are within 200 m of the same station, but they are separate stops at least 1 km apart along the road, often in opposite directions.
- **Why only "on the edge":** loop-back routes already share marks this way, and there both passes are one place.
- **Options:** say in track-and-service.md 6.7 that the mark is shared, or key station marks per pass. Keying per pass would mean storing pass identity, which the plan avoids on purpose. I'd document it.

## Checked and fine
- **`theirs` in `plan_by`:** `reach(net, &other, o, r.built, ∞)` filtered to why 0 gives what the old `reach(net, &other, r.built, r.brt)` gave. `net.is_brt(o)` is the same flag as `r.brt`, and a line with lanes in the blueprint still leaves BRT stations out of the stoppable list.
- **Auto and spaced lines:** `passes_within(200, ∞)` breaks ties the same way as the old nearest-pass projection. `near_passes` through `passes_within(best+25, 0)` behaves as before. The new `end_merged` condition matches the old one when each station has one entry.
- **`lines_touched`:** widening it to constructed lines that are on BRT or have lanes in the blueprint (`bus.rs:536`) only costs some extra replans. The new skip test covers it (no explicit replan before the `SKIP_STATION` assert).

## Focus areas
- **`bus::reach` as the one owner of stops and skips per pass:** stops, `Plan::reach`, `bus_stop_edit`'s start check (`wasm/bus.rs:209`) and the app all read it. Finding 2 aside, PASS.
- **Readers of the 6-number `bus_reach` row:** PASS.
  - `clockDemand.ts:702` (`k + 5 < len`, `k += 6`, `reachAt` keeps the station's own place)
  - `busStops.ts:145`
  - `BusInspector.tsx:303`
  - `wasm/bus_tests.rs:404` (`/6`) and `:1829`, `:1866` (`chunks_exact(6)`)
  - `ferryRow` sends `reach: []`
  - No reader in checks/
- **REPASS_M (1,000 m):** it comes from her 12-19 answer ("manual. idk 1km seems fine."), not from geometry. Any value up to about 400 m would change nothing, because two passes are already separate once the route leaves the 200 m circle and comes back. It is measured in road metres, so off-road stretches count at `ROAD_FACTOR`. It's her call, and it works as written. PASS.
- **Hand stops through undo, redraw and save:** hand points are stored as points and the plan is worked out again each time. The save format is unchanged, and the new test does a save and load with both passes kept. PASS.
- **SkippedStations and the stop-marker tag reading the why bits:** bits 1 and 2 are counted once per station (`BusInspector.tsx:303-305`), and the tag maps 1/2/3 to station/lanes/both (`busStops.ts:283-285`). The note shows only for constructed lines, because `built_only` is false on planned ones and only constructed routes have lanes in the blueprint. PASS.
- **Manual per-pass stop editing in the app:** FAIL (finding 1).

No "redo simpler": the per-pass list from one owner is the right model. Findings 1 and 2 are each a small fix inside it.

Ask Anita: should boarding-only and disembarking-only marks on a station stop apply to both passes of a Manual line that stops there twice (simplest, and how loop-back routes already work), or to each pass on its own?

VERDICT: FAIL. PLAN CHANGE: the app's "already a stop" check (200 m from the pass's point) stops a Manual line adding a stop on a station's second pass. Check for the same point instead. The loop closing-point double pass (`bus.rs:396`, `:751`) also needs fixing.
