Size: about 80 min, one landing

**Approved (her 12-13 17:10: "6427 looks good").** The plan check's fixes (notes/T-6427-check2.md section 5) are part of the plan.

# T-6427 plan: a bus line on a planned busway waits until it is built (revised 12-13 after her call)

Rewritten against master dbc328a73, read only, after Anita's 12-13 answer: Construct on a bus line builds the planned busway its route needs (as a rail line's Construct builds its planned track); a constructed line never stops because a busway was planned near it afterwards; "needs" must not catch a crossing or a few metres of closeness. The plan check's gaps (notes/T-6427-check.md section 5) are folded in where they still apply. Ferries are left out. Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `wiki/`.

## Simplest model and invariant
- **Invariant 1 (one owner of "can this line run", every mode):** a line runs exactly when `Network::line_constructed(l)` is true. For a bus line that is: its route is constructed, and every busway piece its route **was drawn along** is built.
- **Invariant 2 (one owner of "what this line needs built"):** `line_parts` lists the same busway pieces, so Construct on the line builds them and its quote prices them, as for a rail line's path.
- **"Drawn along" is stored, not guessed.** The bus tool's router already knows which stretches it routed over a busway: it adds busways to its road graph as their own road class (`busRoads.ts` `withBusways`, class 4 in `roadGraph.ts`). Each such stretch gets a new route-point bit, `bus::K_BUSWAY` (8), carried exactly like the trunk bit `K_TRUNK` (4). The sim then looks for busway pieces only under marked stretches.
- **Why stored and not geometry alone (her point 3):** any closeness test (today's 8 m and 30 degrees, or "along it for a whole 100 m step") also catches a bus line on a road beside a busway planned later, which breaks her point 2. With the bit, a route on a road is never marked, however close the busway; a crossing is never marked; a route that really runs on a busway for 20 m is marked for those 20 m, so it does need that piece. Thinning the route keeps every point where the bit changes, so a short busway stretch is never averaged away.
- **Speed is a separate rule and stays as it is:** any bus along a *built* busway gets busway speed (`Busways::on`, Anita 11-21 "off road every bus uses the busway"). So a road line beside a newly built median busway speeds up once it is built, and runs at road speed until then.
- **Today's second copy goes:** `build_bus` sets `ls.running = r.built` itself, and `line_constructed`'s bus branch returns `r.built`. Both become the one rule.

## Changes
- **app/src/map/roadGraph.ts:** the path's per-stretch flags gain "on a busway" (`emotor` 4) beside `fast`, from the same shortest-edge lookup as `edgeTrunk` (one helper returning the edge's class; `fastEdge` and the busway test read it). `thinFlagged` keeps every point where the busway flag changes.
- **app/src/map/busRoads.ts:** `Leg` carries the busway flags as it carries `fast` (path result, reversal, thinning).
- **app/src/map/busDraw.ts:** `K_BUSWAY = 8` beside `K_CORNER, K_ROAD, K_TRUNK`; written into `kinds` where `K_TRUNK` is; read back from saved kinds into legs as `fast` is; reversed with the leg.
- **bus.rs:** `pub const K_BUSWAY: u8 = 8` ("the stretch up to this point was routed along a busway"). New `route_busways(net, pts, kinds) -> Vec<u32>`: for each marked stretch, points every 10 m with the stretch's heading, matched to live busways (built or planned) by `Busways`; sorted, deduped edge ids.
- **bus/busway.rs `Busways`:** holds every live busway, each sampled stretch with its edge id and whether it counts as built (`built_busways()`'s test, so `with_busways_planned` keeps working). `on` reads only the built ones (speed unchanged). New `edges_on(...)` gives the matched edge ids of any state, sharing `on`'s distance and angle test. `build` computes its grid when only planned busways exist (today it returns early when no busway is built: check gap).
- **net/store.rs `busway_key`:** hashes every live busway and whether it counts as built.
- **net/paths.rs:** new `Network::bus_busways(l)` (the bus route's points and kinds into `bus::route_busways`; empty for other modes). `line_constructed` bus branch: `r.built` and every edge of `bus_busways(l)` built.
- **service/build.rs `build_bus`:** `ls.running = net.line_constructed(l)`. `plan_route(net, l, r, r.built)` stays as is.
- **wasm/links.rs `line_parts`:** a bus line's edges are `bus_busways(line)`; `construct_ops_with_plan` builds the unbuilt ones (disabled too, R81). Comment: "its route, its BRT lanes and the busways it was drawn along".
- **wasm/bus.rs `bus_quote`:** its cost adds `edge_cost` of each unbuilt edge of `route_busways` for the drawn points, so the "Bus line added: ..., $X to construct" note matches the Construct button.
- **app/src/map/busLayer.ts:** one helper for "draw and tag this bus line as constructed": `b.built && (b.ferry || st.status !== "planned")` (ferries left as they are). `busSource` and `busLineTip` both read it, so a held line draws as blueprint and its hover says "Not running yet" (check gap).
- **Docs:** docs/track-rules.md R56: "A line runs only when everything it uses is built: a rail line's track, stations and platforms, a bus line's route and the busways it was drawn along; until then it is planned." Owner `net/paths.rs` `line_constructed` first; test column adds the new test. docs/track-and-service.md 6.7 Busways: the bit, the need rule, Construct building them, speed unchanged; "Saves": `LBS2`'s kinds now include `K_BUSWAY` (no format change, the kinds are saved whole). wiki/brt.md "Busways." one sentence, then `python trainworld/tools/wiki_build.py`.

## Readers, from a search
- `line_constructed` (owner net/paths.rs:129): service/build.rs:413 (rail), :583 (ferry); rail-only tests (tests.rs:279-369, exact_tests.rs, oneway_tests.rs, polylines_tests.rs, station_join_tests.rs).
- Bus `ls.running` set at service/build.rs:535 (goes). Later readers follow `ls.running`: capacity.rs, money.rs:302/323/356, snapshot.rs:282/864, kept.rs:272/279, tripkey.rs:98, demand/network.rs:526; app clockSnapshot.ts:527 ("planned"), BusInspector.tsx:495 (Construct button, priced through links.rs:238 `line_build_cost` and money.rs:437 `line_train_cost`, which read `line_parts`).
- `line_parts` (owner wasm/links.rs:244): links.rs:238, :647 `construct_line`, money.rs:437.
- `Busways::on`: bus.rs:904. `Network::busways()`: bus.rs:896. `busway_key`: store.rs:260, :841 (`brt_key`). `built_busways`: busway.rs:27, store.rs:246.
- Route kinds bits: bus.rs:32-36 (consts), save/encode.rs:211-214, save/decode.rs:187-191 (whole u8, no mask), wasm/bus.rs:12 `points_from`; no equality tests on kinds anywhere (searched `== K_`).
- App per-stretch trunk flags (the path the busway flag copies): roadGraph.ts:191 `fastEdge`, :196 `edgeTrunk`, :546, :666-676, :893 `thinFlagged`; busRoads.ts:91 `Leg.fast`, :458, :469, :473; busDraw.ts:110, :248-251, :413, :1435.
- `BusSource.built`: busLayer.ts:527 (made), :653, :664, :669, :672, :679, :719, :819, :1225 (all fed by `busSource`); `busLineTip` :1354.
- Rebuild trigger: every busway edge write sets `touch.busways` (net/edit.rs:309), Construct and Disable included (edit.rs:269-270), and `bus::lines_touched` then rebuilds every bus line (bus.rs:435).

## Deletes
- `ls.running = r.built` in `build_bus`; the `return r.built;` bus branch of `line_constructed` (replaced).
- The early return in `Busways::build` when no busway is built.

## What the player will see
1. **Drawing a new bus line along a planned busway.** You draw the route as now; the bus tool follows the planned busway like a street. The note after drawing says what it costs to construct, now including those busway pieces.
2. **Before Construct.** The line is planned, as any new bus line: drawn as a blueprint, no buses, and its panel shows "Construct for $X", where $X is the route plus the busway pieces it was drawn along.
3. **Construct.** Pressing Construct on the line builds the route and those busway pieces together, as Construct on a train line builds its planned track. The buses start with the next departure at busway speed on the busway. Construct blueprints does the same; a busway piece you disabled is left out there and the line stays planned until you construct it.
4. **Redrawing a constructed bus line onto a planned busway.** Like a train line edited onto planned track: the line goes back to planned (blueprint look, hover says "Not running yet") and its panel shows "Construct for $X" with the busway's price. Until you press it, its buses stop.
5. **Planning a busway beside or across a line that already runs.** Nothing happens to that line: it keeps running at road speed, whether the busway runs alongside the road, crosses it, or touches it for a few metres. Once you construct the busway, a bus running along it on the road beside it gets busway speed, as today.
6. **Deleting or moving a busway a line was drawn along.** The line keeps running at road speed there, as today; it waits only for busway pieces that are still under its route.
7. **Lines drawn before this update** carry no busway marks, so they behave as today (running at road speed over a planned busway) until you redraw them.
No new strings: "Construct for {price}", "Not running yet" and the drawing note are reused.

## Edit time and derived state
No whole-world scan in a loop over stops, pairs or lines. `bus_busways` walks only a line's marked stretches (10 m samples), once per rebuilt bus line and once per Construct quote; each call reads the cached `Busways` (its key is an O(edges) hash, the same one `Pace::along` already pays per line). The app's flag rides the existing route search. Derived state: none new; `Busways` stays a keyed cache whose key now covers planned busways.

## Production files
- trainworld/sim/src/track/bus.rs#K_BUSWAY#route_busways
- trainworld/sim/src/track/bus/busway.rs#Busways#build#on#edges_on
- trainworld/sim/src/track/net/store.rs#busway_key
- trainworld/sim/src/track/net/paths.rs#line_constructed#bus_busways
- trainworld/sim/src/track/service/build.rs#build_bus
- trainworld/sim/src/track/wasm/links.rs#line_parts
- trainworld/sim/src/track/wasm/bus.rs#bus_quote
- trainworld/sim/src/track/wasm/bus_tests.rs#t6427_a_bus_line_needs_the_busway_it_was_drawn_along
- trainworld/app/src/map/roadGraph.ts#RoadGraph#thinFlagged
- trainworld/app/src/map/busRoads.ts#Leg#BusRoads
- trainworld/app/src/map/busDraw.ts#*  (K_BUSWAY beside the trunk bit at its three uses)
- trainworld/app/src/map/busLayer.ts#busSource#busLineTip
- trainworld/docs/track-rules.md (R56), trainworld/docs/track-and-service.md (6.7 Busways, Saves), trainworld/wiki/brt.md

## Tests and done command
- **Fixture:** `a_busway_costs_runs_buses_at_its_speed_and_saves` (wasm/bus_tests.rs), its busway and route layout. That test's lines are `K_CORNER | K_ROAD` only, so it passes unchanged (unmarked lines are never held, and their Construct builds no busway); if it fails, stop and report.
- **New test**, same layout:
  1. A bus line whose points carry `K_ROAD | K_BUSWAY` along the planned busway: `bus_quote`'s cost and `line_build_cost` both include the busway's blueprint price; before Construct it does not run.
  2. `construct_line` builds every busway edge, charges the quote, and the line runs at the busway time the fixture computes (`want`).
  3. A constructed unmarked line on a road 5 m beside where a second busway is then planned keeps running at road time; after Construct blueprints it runs at busway time.
  4. A marked line over a disabled planned busway: Construct blueprints leaves it not running; `construct_line` builds it and it runs.
  5. Save and load keep the `K_BUSWAY` bits.
- App: typecheck, then one game run on the agent's own Vite: draw a bus line along a planned busway, screenshot the panel's Construct price, press it, confirm buses run. Budget rows "Trip figures, sim" (no `--full`) and "App logic".
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the game run, `node trainworld/checks/gates.mjs --change fix`. No NYC figure diff needed if the save has no busway.
- Changelog, bus area, `--fix`: "Constructing a bus line also constructs the planned busway it runs on; until then the line waits."

## Estimate
About 80 production lines in the sim, 30 in the app, 60 of tests. T-6422 (fix, +64/-38) took 48 min launch to landing; this is about twice its size across two parts: **about 80 min, Claude Sonnet** (the brief settles every call; the app plumbing copies the trunk flag step by step).

VERDICT: simplest (the stored bit is the one thing geometry can't give: telling a route on a busway from a route on a road beside it)
