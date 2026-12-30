### Brief checks

- **Fault verified:** [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L68) sorts open zones by `z.place` (registry order) and [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L483) sets `anchor: groups.first().and_then(|g| g.frame)`. [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L219-L234) projects all stations and `bus_pts` into `self.m.anchor` (`Frame::from_lonlat`, where `Equirect` in [frame.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/frame.rs#L171-L174) scales east-west by `cos(lat0)` and north-south by `1`). The plan's table matches `cos(40.758°) / cos(lat)` (396 m at 0°, 343 m at 30°, 247 m at 51.5°, 198 m at 60° N). Catchments/access reproject into each group's own `g.frame` ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L412-L428), [market.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market.rs#L317-L324)) and app rules use `groundDist`/`metresBetween`.
- **Six places complete?** Yes, no other `IntercityApi` station-pair subtraction was missed (`busmerge.rs:525` `split` and `594` `near_share` are local `DemandApi` only; `busmerge.rs:617` `map_legs` goes through `nearest`; `network.rs:331,401,463` are synthetic/native-only). Three code snags inside those six places are listed in #6 below.
- **Old saves (merges/splits, lines, interchanges, names):** Saved stations, names, lines, complexes/passages, and local (`DemandApi`) demand do **not** change (`Plane` is `None` in `DemandApi`; track/app entities live in the track model). Only `IntercityApi`'s internal demand graph (`Service`) re-merges on load: `Fold::out_*` maps folded bus groups back to real route nodes, so no line or name changes, but intercity interchanges at latitudes far from the anchor do shift (e.g. at 60° N with NY open, 66–100 m east-west pairs merge into one demand station and 198–300 m rail / 99–150 m bus walks open; near the Equator, 100–132 m pairs split into two demand stations and 300–396 m rail / 150–198 m bus walks close).
- **Figures for world data:** Named in [T-8368-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8368-plan.md#L35) (builder: anchor latitude + walks/merges gained and lost by latitude band on `typical` and `big`; landing: `agent_cargo.py figures --player` against master for intercity riders and top-5 moving lines/stations, plus a >50° save with a southern first zone if neither player save covers it, >1% on most lines escalated to world data).

---

### Plan check

1.
VERDICT: simplest
- Passing `Plane` (`Option<lat0>`) on `Service`/`Network`/`Fold` and measuring pairs through `Plane::step` fixes all six places with no old-model fallback, no switch, and no save format change.
- rule: Every walk between stations and every station merge is measured in ground metres at that spot, regardless of latitude or which zones are open; exceptions: none.

2. edit time risk: widening the grid's cell size globally to "as wide as 300 m is drawn at the farthest latitude" in `StationGrid` ([access.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/access.rs#L39-L60)), `merge_stations` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L57)), and `walks_of` ([busmerge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/busmerge.rs#L81)) scales cells across the entire network (in both x and y for `StationGrid`) whenever a save has even one high-latitude station (up to 85° N per Goal Track 4 -> ~8.7× width, ~75× cell area with NY anchor), inflating candidate pairs in dense mid/low-latitude cities on every edit.
- Fix that cannot grow: keep cell size at `reach` (300/100/150 m) in both axes and query station `a` over `dx in -rx..=rx` where `rx = ceil(scale_x(y_a))` and `dy in -1..=1` (north-south is unstretched). Dense cities at `|lat| <= |lat0|` stay strictly 3×3 (`rx = 1`).

3. derived state: none
- `Plane` is a read-only projection parameter copied from `Market::anchor` into `Service`/`Network`/`Fold`, never mutated by edits; `rn_dx`/`rn_dy` are already recomputed in `build_graph`.

4. visible: as asked
- No UI, string, or unasked visual changes.

5. limits: ok
- No fixed speed or memory stop rules, no penalties/rules/test limits removed, and no track rule rows touched.

6. gaps: three code snags in the six places, plus a doc citation for the new test:
- **`rn_dx` reader at [search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L456-L458):** adds `rn_dx[r]` (which the plan converts to ground metres at line 325, claiming "its readers stay as they are") onto plane-metre `net.st_x[st]`, then subtracts `net.st_x[b]`. Mixing ground and plane metres (or double-scaling `rn_dx` if passed to `plane.step`) is wrong; compute `plane.step((st_x[st], st_y[st]), (st_x[b], st_y[b]))` minus `(rn_dx[r], rn_dy[r])`, or measure from `(stop_x[k], stop_y[k])` in plane coords.
- **`zone_near` at [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L202-L205):** callers pass `(x, y)` in `out_frame` ([demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L1160) uses `worldToMarket`), but `Market` ([intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L1007-L1045)) does not store `out_frame` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L63) drops it after projecting zones). To use `chord_km`, store `out_frame: Option<Frame>` on `Market` (add `intercity.rs` and `intercity/build.rs` to Production files) so `zone_near` converts `(x, y)` via `out_frame.to_lonlat` -> `unit` -> `chord_km` (falling back to plane distance when `None` in closed-world tests).
- **Name slip:** [subzones.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/subzones.rs#L135) is `LineSlots::new`, not `LineSlots::round`.
- **Tests & commands:** M102's test is `a_bus_stops_walks_are_shorter_and_slower_without_a_passage` ([kernel/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L1711)), M98's test is `walking_transfers_and_merged_stations` ([api/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/tests.rs#L1090)); the new `intercity/tests.rs` test should cite [demand-market.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-market.md#L269) "Distances and the regional API". Scripts `edit-work.mjs`, `figure-net.mjs`, and `agent_cargo.py figures --player` exist and are worker-allowed per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L89) and match the `Trip figures, sim` budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L121).

### Goals

- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L504).
- goals: none further away (with the per-station `dx` grid fix above, Performance 2 and Saves 1 stay intact; no Track/Lines/Demand goals are moved further away).

CHECK: PASS WITH FIXES
