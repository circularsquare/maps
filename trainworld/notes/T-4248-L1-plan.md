# T-4248 L1 — Track across the 180th meridian, remaining sim work

Read-only review of master `c2edfaa91`, 2026-12-28. No edits, builds or tests run. The sim source matches the local `origin/master`. I cannot verify the live GitHub head.
Paths below are relative to `trainworld/sim/src/track/` unless given in full. **Read** means the cause is visible in the code. **Inferred** means I expect the stated consequence but have not reproduced it.

## The simplest model

Keep one stored position per node. Give each drawing, piece or short stretch of track one continuous copy of the plane while working on it. Bring other points into that copy when reading them.
A network-wide copy cannot represent a railway circling the Earth. A saved copy number on each piece would need maintaining through splits, joins and reversals. Neither is needed.
**Read.** `net/rail_end.rs:337-349` already assembles the vertices for laid, moved and rebuilt pieces. Put the existing unwrap there once. Three callers currently repeat it and another misses it.
**After L1**, stored Mercator nodes and exported independent points are in `[-W/2,W/2)`. Consecutive vertices of a continuous path take the short way. An operation comparing different paths uses a common copy before computing bounds, directions, distances or intersections.
Enforce this at the node write, vertex assembly, drawing inputs, path joins and spatial searches. Keep the geometry solvers ordinary plane maths. No new saved fields, repair pass, network scan or second switch.
`W = 40,030,228.884 m`, already rounded to the save grid. Reuse `trainworld/sim/src/shared/frame.rs:59-110,204-217`. Keep `SEAM_OPEN = cfg!(test)` and the 85-degree limit.

## Now

- **Read.** The November note's `frame.rs` has moved to `shared/`. `net/edit.rs:326-356` canonicalizes nodes. `net/validate.rs:278-283,501-504` checks the actual edge vertices and nodes. Keep both checks.
- **Read.** `net/store.rs:1020-1029`, `net/move_plan.rs:506-515` and `wasm/rebuild.rs:455-463` repeat vertex unwrapping. `world/join.rs:10-37` takes the unadjusted list and joins separately fitted pieces.
- **Read.** The December inventory misses decisions before fitting, comparisons between pieces, and searches that throw out candidates before measuring them. Fixing just the final distances would leave these broken.
- **Read.** The Bering test named in `trainworld/notes/T-4248.md:22-23` is absent. `merc_tests.rs:9-29` tests a clamped curve. No antimeridian track test turned up in the sim search.
- **Read.** Keep the precedence in `trainworld/docs/track-rules.md:7-18`. Relevant rows are R3–R7, R9–R11, R13, R25, R36–R37, R39, R53, R66, R77, R80, R85–R87, R90, R99, R102–R103, R115–R116. No rule change.

## Rule and steps

1. **Read — common coordinates.** Add a small frame helper for a point near an origin and for a sequence continuing from its previous x. Use the existing `near_x`, `wrap_dx` and `canon_x`. Leave non-Mercator metres alone. Use a translated view or shift an already owned list in place.
2. **Read — piece assembly.** Move the loop into `Network::line_points` after `shift_ends`. Remove the three caller loops above. Use the same sequence rule in `net/store.rs:48-50` before deciding ramps and `world/join.rs:21-37` before testing straightness or retaining radii. Preserve corner order, levels and millimetre rounding.
3. **Read — drawing.** In `wasm/route.rs:855-895,944-980`, choose the first end's copy before `branch_end`. Bring clicks, the other end, both directions of approach, and resolved or shifted ends into it. Reuse the same end reader for `resolve_plain_ends`. Include the quad's own ends at `1077-1093`.
4. **Read — choosing a rail.** A fresh node or edge read can reintroduce the opposite copy. Read relative to the point being compared in `wasm/draw.rs:187-191,253-260,1307-1369,1437-1498,1577-1669` and `wasm/end_join.rs:33-57,158`. Keep `leaving` and `stroke_fit.rs:32-61,81-116` planar. Match the test pick at `wasm/route.rs:1466-1515`.
5. **Read — traced routes.** Share the lon/lat input conversion at `wasm/draw.rs:523-525,611-635`. Continue each point from the last before thinning or sampling. Align the tram road reference with its stroke at `wasm/route.rs:1057-1059`. Otherwise `trace.rs:421-429` can sample a world-long chord.
6. **Read — reshape and move.** Compare old and new corners in the same copy before testing for a change. Move by the short delta and bring the far end and held corners near the moving end before rotating or choosing leads (`wasm/edits.rs:554-582,966-968,1206-1242`). Make both uses of `StraightJoint::leg` agree (`net/rail_end.rs:146-155,303-311`).
7. **Read — intersections.** Put `same_copy` at `cross.rs:162-175,225-232` inside the common intersection entry. Remove redundant preparation in `net/derive.rs:611-612` and `drawn.rs:273-274`. This covers the missed callers in `wasm/bridges.rs:221-226`, `wasm/beside.rs:743-747` and `wasm/flyover.rs:478-480`. Match the projection in `net/rail_end.rs:112-119`.
8. **Read — parallel track and flyovers.** Continue each reversed or forward piece into the previous piece's copy in `wasm/beside.rs:313-333`. Bring both clicks and projected nodes into that run (`42-89,252,364-376,550-553`). Leave `joined_circle:569-636` alone once its input is continuous.
9. **Read.** Use short node chords and nearby rail points in `wasm/crossings.rs:441-473`. In `wasm/flyover.rs:346-368,416-417,471-475,611` put probes, main, branch, J3 and its split point in J's copy before choosing the side or fitting either leg.
10. **Read — crossovers.** Compare the two rails in one copy in `net/xo_room.rs:948-962`. Bring B's rail and split joint near A before measuring the gap and fitting leads in `wasm/crossovers.rs:154-177`. Include the offered crossover's direction at `688` and the test point in `wasm/turns.rs:315-334`.
11. **Read — gaps.** In `wasm/gap.rs:308-324` move the query into each candidate piece's copy before the distance bound and projection. Use one short point-distance helper for `436,536,570-571,718,760-764,810`. Align the ray and candidate chord at `782-789`. Keep `496-509` planar because it already moves the second piece for the whole comparison.
12. **Read — joins and spread.** Use the same point comparison at `net/conns.rs:558-569`, `net/spread/parting.rs:291-303`, `net/stations.rs:213-218`, `wasm/joins.rs:30-37`, `wasm/platpic.rs:95-98` and `wasm/service.rs:302-312`. In `wasm/wedge.rs:176-186,207-208,236-238` build and test the box in the polygon's copy too.
13. **Read — stations and buildings.** In `building.rs:58-59,231-303,339-391` put the polygon, other footprint, platform and candidate bounds in the same copy before membership, clipping, overlap and price. In `complexes.rs:61-104,128-155` search across the boundary as well as comparing centres and platform lines. Keep the existing reach and scale.
14. **Read — stops and waypoints.** `vias.rs:129-148` needs a short midpoint only for the empty-piece fallback, then short distances for all three sides of the added-distance calculation. Also fix `perdir.rs:453-469` and the ordering axis at `wasm/order_table.rs:428-445`. Use one local copy for both choosing the axis and sorting on it. Leave routing scores and set stops alone.
15. **Read — edit comparisons.** Use the same physical position across copies in `world/reroute.rs:356-367,798-808`, `world/history.rs:1399-1407`, `net/move_plan.rs:259-263` and `invariants.rs:325-329,725-751`. Preserve all tolerances. A change of copy alone must neither move a station nor charge for a move nor fail I3.
16. **Read — emitted geometry.** Continue samples when appending pieces, before deduplication, midpoints and bend tests (`wasm/draw.rs:1036-1042`, `wasm/polylines.rs:66-78,453-455,1307-1315`, `wasm/service.rs:195-217,882-890`, `service/bends.rs:31-50`). Start afresh at a real break. Canonicalize independent tower and junction marks (`wasm/snapshot.rs:335-338`, `wasm/draw.rs:402-404`). Compare diamond marks across copies (`capacity.rs:826-840`).
17. **Read — related lines.** `wasm/related.rs:44-79` appends samples from separate pieces. Continue them in order. Compare the other route in the same copy before chunk rejection and nearest-point work (`related.rs:66-77,190-210,229-240`). It is not just a pass-through.
18. **Read — held layouts.** In `places/near.rs:214-249,333-354,384-409,445-458,481-535` keep strokes continuous, align meeting ends before sorting and easing, and translate each part when joining a chain. Include the opposite boundary in the endpoint search and segment grid (`823-918,961-996`). Preserve row order and direction independence.
19. **Read.** Align a chain with its neighbour's spine at `places/bundle.rs:1664-1673` and the slot and original drawing reads at `places/table.rs:411-424,787-808,880-892`. Leave smoothing and within-chain distances unchanged. **On the edge** whether every table read needs adjustment once the chain builder owns continuity. Remove any redundant shifts after tracing the resulting inputs.
20. **Read — water.** `cost.rs:69-96,146-156` projects pack corners through wrapped Mercator. Keep one small lattice around the pack origin, including the inverse projection. Move a query into that lattice's copy before the bounds test and mask read. Canonicalizing the query alone fails for a lattice extending past 180. Keep coarse world water and raster precedence.
21. **Read — arriving data.** Share a periodic box-overlap test for `net/edit.rs:821-825,855-877,894-902`. A successful grid lookup can still lose the edge at the raw piece box. Keep tile and terrain boxes local in `wasm/world_data.rs:95-109,208-216`. Repricing and terrain eviction must agree with a full derive.
22. **Read — roads.** Share the chord walk between `roads.rs:165-188,195-217`. Use signed, continuous tile columns. Wrap only the lookup key, retaining the unwrapped column for the tile origin. A tile arriving later must find exactly the same crossings and chainages.
23. **Read — time.** `localtime.rs:43-56` needs the short longitude difference for both ranking and reach, and canonical longitude for the nominal fallback. Preserve JavaScript rounding. Share the degree rule with pack projection where applicable. Keep legacy frame conversion unchanged.
24. **Read — bus and ferry sim only.** Continue submitted points once in `wasm/bus.rs:18-25` and `wasm/ferry.rs:9-13`. Cover routes read from saves through the same route construction path. Keep the existing outside-world checks (`bus.rs:740-743`, `ferry.rs:184-186`). Use short landing-to-berth distance at `ferry.rs:154-160`.
25. **Read.** `bus.rs:47-54,373-398,435-457,489-548,565-623,1048-1128` needs continuous route input and nearby queries, including box rejection, other routes and retained stops. Include `bus/keep.rs:37-63`, `wasm/bus.rs:306-321`, `wasm/keeps.rs:108-130`, `wasm/lines.rs:1556-1592`. Handle lane and busway grids like the station grid (`bus/lanes.rs:139-177`, `bus/busway.rs:56-98`). Align speed-grid coverage in `world/load.rs:953-966` and `streets.rs:162-171`. Leave both app routers for L6.

## What stays

- **Read.** `cost.rs:417-420,522-524,563-569,587-595` already wraps terrain keys and the longitude passed to `ClassGrid::at`. `params.rs:241` gives an integral number of hexes per world. Drop the proposed grid change.
- **Read.** Keep `cross.rs:214-232`'s metre-based grid copies, `net/paths.rs:470-485`, `net/derive.rs:474,582,605-648`, `net/aims.rs:14-16,327-360` and `net/costs.rs:552`. Projection, ranking, crossing positions and route estimates already use the short way.
- **Read.** Keep `net/spread.rs:1437-1500`, `net/spread/lanes.rs:108-127,217,390`, `net/spread/readers.rs:55`, `net/corridor.rs:366`, `net/detour.rs:124-126`, `world/ops.rs:996-997,1350`. Their comparisons already wrap.
- **Read.** Keep `wasm/edits.rs:731,756,779,1640`, `wasm/bridges.rs:286-289`, `wasm/stations.rs:602,1059`, `wasm/service.rs:838,1057-1085`, `capacity.rs:716` and `wasm/links.rs:145`. No separate twin work.

## Tests and changed results

Use `trainworld/docs/test-scenes.md:3-24` and `wasm/tests/scenes.rs:18-35,61-99,516-522`. Give the straight scene an optional translated start, or a named translated variant. Its present start is fixed at zero.
Lay through `TrackApi`, using the route tool, station templates, line clicks and Construct. Translate the same scene to `W/2` at y=0 and canonicalize the clicks. No raw network writes. Keep existing expectations.
- **R5/R36.** A curved extension through a clicked corner across 180 previews and lays the same short rail as the translated control. Reverse the drawing and check the same endpoints.
- **R11.** Extend `wasm/flyover_tests.rs:111-131` with the translated junction. Both legs still fly and the main stays put.
- **R13/R53.** On the translated double line, the same turnback fits and the same waypoint click chooses the same hop as at zero. Keep these as separate assertions of route choice in their existing tests.
- **R39.** Extend `wasm/places_tests.rs:218-260` with neighbouring strokes from opposite copies. Indexed and exhaustive searches must return the same neighbours, including reversed rows.
- **Ground.** Extend `wasm/regional_water_tests.rs:6-25`, `roads.rs:257-279`, `cost.rs:1023` and `localtime.rs:73` with one boundary case each. Prove local mask coverage, incremental road equality, terrain class equality and nearest-zone choice separately.
- **R103.** Save and reload a newly laid crossing line. Compare track, running line, crossings, waypoints and money. Check undo/redo separately under R102. Use existing cable, building, bus and ferry tests for translated point, footprint and route checks.
- Extend tests in place where possible. Name any new track test in an applicable rule row, maximum five checks per row (`trainworld/docs/track-rules.md:188-191`). No new standing browser check.

## Cost and old saves

**Inferred.** Ordinary networks should pay nothing measurable. Reuse owned buffers, preserve the original x when already near, shift whole pieces only when necessary, and visit additional grid cells only at the boundary. No unconditional modulo on hot coordinates, duplicate layouts or per-sample allocations.
**Inferred.** The main risks are a world-wide box, a long sampling loop, changed float ties, duplicate grid hits and pricing a tile twice. Ask the landing to compare ordinary edit work and figures on typical and big saves. No timing claim from this review.
**Read.** Current writes are TWT7 (`save.rs:221-229`), including millimetre corner deltas (`save/encode.rs:203-206`). Keep bytes, level, conversion and history format unchanged. Old saves test conversion only (`trainworld/CLAUDE.md:138-139`).
**Inferred.** Existing independent settlements either side of 180 could newly share stations, building membership or a time zone even while drawing stays shut. Compare old-load answers before accepting such changes. I am unsure whether either player save contains that case. Do not mend stored joins or reroute unrelated lines.

## Done when

Run `python trainworld/tools/agent_cargo.py test --full` and `node trainworld/checks/track-rules.mjs` from the repo root. Include the demand feature tests if shared projection changes. Report any unavailable cloud prerequisites.
Confirm the non-test build still refuses a crossing. No app, string, save-level or player-rule change. The landing owns benchmark and figure comparisons (`trainworld/CLAUDE.md:114-128`).

## Following landings

- L2 needs the same short degree difference, pack projection, station reach and tile-key rules in TypeScript. Check local demand coordinates before clustering. I have not established the shape of Fiji's pack data.
- L3 needs canonical independent points and continuous path samples, including previews and reversed runs. Preserve existing buffer layouts. L4 needs the same distinction for schematic regions, graph coordinates and water.
- L5 opens only after drawing, editing, picking, loading and the schematic work together. Add one `sim/save-levels/*.level` file (`trainworld/sim/build.rs:21-25`, `trainworld/app/vite.config.ts:267-270`), update the refusal text and world docs, and retain the latitude limit.
- **Inferred estimate.** 3–4 h for drawing and edits, 2–3 h for joins and searches, 2–3 h for layouts and outputs, 2–3 h for ground and time, 2–3 h for bus/ferry sim, 2–3 h for tests. **13–19 builder hours.** The scope's 4–6 h misses several independent input paths.

## Production files

Paths under `trainworld/sim/src/track/` unless given in full. `#*` covers the functions identified above within that file.

- `trainworld/sim/src/shared/frame.rs#*`
- `net/rail_end.rs#*`
- `net/store.rs#*`
- `net/move_plan.rs#*`
- `wasm/rebuild.rs#rebuild_vertices`
- `world/join.rs#concat_part_pis`
- `wasm/route.rs#route_op_as`
- `wasm/draw.rs#*`
- `wasm/end_join.rs#single_track_pick`
- `wasm/edits.rs#*`
- `cross.rs#intersect_alignments`
- `net/derive.rs#find_crossings`
- `drawn.rs#*`
- `wasm/beside.rs#*`
- `wasm/crossings.rs#*`
- `wasm/flyover.rs#lay_flyover`
- `net/xo_room.rs#spot_between`
- `wasm/crossovers.rs#*`
- `wasm/turns.rs#passes_through`
- `wasm/gap.rs#*`
- `net/conns.rs#ends_meet_at_point`
- `net/spread/parting.rs#joint_distance`
- `net/stations.rs#platform_one_way`
- `wasm/joins.rs#join_station`
- `wasm/platpic.rs#station_picture`
- `wasm/wedge.rs#has_track_between`
- `building.rs#*`
- `complexes.rs#*`
- `vias.rs#*`
- `perdir.rs#place_passed`
- `wasm/order_table.rs#axis`
- `world/reroute.rs#*`
- `world/history.rs#move_plan_adjust`
- `invariants.rs#*`
- `wasm/polylines.rs#*`
- `wasm/service.rs#*`
- `wasm/snapshot.rs#cable_towers`
- `capacity.rs#append_diamond_crossings_where`
- `wasm/related.rs#route_of`
- `related.rs#*`
- `places/near.rs#*`
- `places/bundle.rs#strays`
- `places/table.rs#*`
- `cost.rs#*`
- `net/edit.rs#*`
- `wasm/world_data.rs#*`
- `roads.rs#*`
- `localtime.rs#utc_offset_at`
- `bus.rs#*`
- `bus/keep.rs#*`
- `bus/lanes.rs#*`
- `bus/busway.rs#*`
- `wasm/bus.rs#*`
- `wasm/keeps.rs#connect_keep`
- `wasm/lines.rs#route_stop_ways`
- `wasm/ferry.rs#route_from`
- `ferry.rs#ground_m`
- `world/load.rs#rework_buses`
- `streets.rs#*`

VERDICT: simplest — one canonical node position, one continuous working copy per operation, and periodic searches only where separate copies meet.
