VERDICT: simplest
`FLEET_ROWS` in [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L644-L670) unifies `CAR_PRICES`, `BUS_FLEETS`, `BOAT_FLEETS`, [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L304) `VEHICLE`, `CarSpec.{price, run_train_km, run_car_km}` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L371-L377)), and the hand-written sum in `running_cost_with` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L346-L352)). Reading a line's car from `stops_family` + `FAMILY_CAR` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L108-L149)) avoids a `line_monorail` flag or save block, and `TrackSpec.quote_rows` replaces the chain in [costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L127-L128).

2. edit time ok
`stops_family` walks a line's stops just as `stops_tram` does ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L113-L115)), `running_cost_with` loops over 9 rows in place of 9 terms, and no scan, cache bypass, or slow path is added.

3. derived state: none
A line's car and family are read from its stops on demand, matching `line_tram` today; [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L297) already keys on `fleet_kind(n, l)` (and `(fleet_kind(n, l) as u64) << 1` fits 8).

4. visible: as asked
Nothing is reachable by players until T-4486; once monorail track can be laid, cars are US$3M in their own fleet, 80 km/h top speed, no high-speed option, running costs equal to rail (per orchestrator's call), and counted in the "new cars" quote row (noun "train", [T-4334.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4334.md#L240-L242)).

4b. limits: ok
Stop rule checks existing tests against unchanged results (no fixed speed or memory numbers), removes no penalty/rule/test limit, and adds or rewrites 0 track rule rows.

5. gaps: `bought_fleets: u8` overflows at `FLEETS = 9`
- **Fix required:** [wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L174) defines `bought_fleets: u8`, which is shifted by `1 << k` for `k in 0..FLEETS` in [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L220) (`pay_owed_step`) and [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L306) (`take_bought_vehicle`). At `FLEETS = 9`, `k = 8` evaluates `1u8 << 8`, which panics in debug/test builds (breaking [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L584) immediately and any `pay_owed_step` buying fleet 8) and wraps to bit 0 in release WASM. Widen `bought_fleets` to `u16` in [wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L174) and include `bought_fleets` under `wasm.rs` in Changes and Production files.
- All other readers of `CAR_PRICES`, `BUS_FLEETS`, `BOAT_FLEETS`, `VEHICLE`, `FLEETS`, `fleet_kind`, `CarSpec`, `stops_tram`/`tram_stop`/`line_tram`, `line_top`, `fit_kind`, and quote row codes match the plan's table (minor omissions of no consequence: [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L211) `[0; FLEETS]` follows `FLEETS` automatically, and in [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L90-L91) row 10 would read as `10 - 3 = 7` single tram rather than rail until T-4486 updates it, which is unreachable before T-4486). Done command, fixture ([fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L273)), and split to T-7298 are consistent.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L570-L572) carries no goal tag on T-4485. The only new refusal is `set_line_fast(id, true)` on a monorail line (`LineSchedule`, [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L506-L508)), matching tram lines; it is a line-schedule refusal, not track or station placement (T4/T9).

CHECK: PASS WITH FIXES
