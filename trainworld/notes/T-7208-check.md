VERDICT: simplest
Extending `bus::reach` to return per-pass `Reach { node, s, why }` via one walker `Poly::passes_within` (reused by `Poly::near_passes`, [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L378-L403)) and sending it through the existing `Plan::reach` -> `bus_reach` -> `ClockBus.reach` path keeps one owner for station reachability, pass splitting, and skip reasons. Combining T-7208 and T-7215 avoids reshaping that interface twice.

2. edit time ok
`reach` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L519-L554)) already scans stations in the route's bbox once per plan; `passes_within` is one linear segment pass per in-bbox station (same order as `project_passes`). Broadening `lines_touched` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L497-L501)) for constructed `brt_any` lines is per touched station, not whole-save. `busRow` ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L698-L730)) already calls `a.bus_reach(id)` for every bus line.

3. derived state: none
`why` is read from stored `station_built` and `BusRoute::brt` / `brt_bp` during `bus::reach`; `Plan::reach` is already recomputed on each edit, and `lines_touched` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L497-L501)) covers blueprint BRT station changes near constructed `brt_any` lines.

4. visible: as asked
The warning form wasn't specified in her 12-19 yes: the plan shows it as a `note muted` under Stops in [BusInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusInspector.tsx#L263-L297) and a line in the Manual hover tag in [busStops.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.ts#L276-L288). T-7215 is Manual-only, 1 km apart, matching her words; on old saves, a Manual stop already within 200 m of a station's second pass (>= 1 km away) snaps to that station under the existing 200 m rule.

4b. limits: ok
No fixed speed or memory number in any stop rule, no penalty/rule/test limit removed, and 0 track rule rows added or rewritten (`bus` and `wasm/bus_tests` are in `UNKEYED` at [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L151)).

5. gaps: two missed readers/checks
- **Breaking test missed in Readers and Changes:** [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L404) (`stops_by_hand_clear_the_automatic_ones_and_keep_through_undo_a_redraw_and_a_save`) asserts `a.bus_reach(b).len() / 3 == st.len()`. Changing `bus_reach` from 3 to 6 numbers per entry will fail this line—and the plan's own Stop rule tells the worker to stop if this test fails. Add [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L404) to Readers and Changes (update `/ 3` to `/ 6`).
- **Id-only station check in [busStops.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.ts#L167-L168):** `const place = (s) => (s.station >= 0 ? \`n${s.station}\` : ...); const lastOne = closed && new Set(between.map(place)).size === 1;`. On a closed Manual loop whose only two inner stops are two passes (>= 1 km apart) of the same station, `lastOne` will falsely mark both stops as unremovable `end`s on the map even though [wasm/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L233-L238) allows removing one. Key `place` by coordinates (as street stops already do) when not a loop-back.
- Done command, fixture ([bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L997)), pricing (none added), and settings (no off-by-default mode) are ok.

6. goals: none further away
Neither T-7208 nor T-7215 carries a goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L823-L828). No refusal, rollback, or undone edit is added, and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true.

CHECK: PASS WITH FIXES
