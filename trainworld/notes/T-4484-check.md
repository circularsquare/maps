VERDICT: simplest
- Replacing `road_crossings` with `on_sight: bool` and storing `ramp_floor`/`ramp_aim` directly in `TRACK_SPECS` ([params.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/params.rs#L391-L573)) removes the `family != 0` "street-like" checks ([net/derive.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/net/derive.rs#L602), [capacity.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/capacity.rs#L803-L805), [wasm/route.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/wasm/route.rs#L1197), [params.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/params.rs#L613-L620)), deletes dead `ramps_over` and unread `roadCrossings` ([trackKinds.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/app/src/game/trackKinds.ts#L23-L39)), and reuses T-4483's `lowest_level` in `check_edge` for "never under" rather than duplicating it in `shaped`.

2. edit time ok
- Every changed site reads a static `TRACK_SPECS` field where it previously read `family` or a wrapper method; no new scan is added.
- In `route_op_ramped` ([wasm/route.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/wasm/route.rs#L1055-L1086)), monorail's rejected `Ramp::Second` ("under") try runs one `sketch` only when `Ramp::First` ("over") fails, matching rail's existing cost.

3. derived state: none
- `on_sight`, `ramp_floor`, and `ramp_aim` are compile-time constants in `TRACK_SPECS` ([params.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/params.rs#L439-L573)); no per-edit synced state is added.

4. visible: as asked
- Nothing changes for the player after T-4484 (no tool lays monorail until T-4486; rail, tram, and busway values are identical). Once drawable, flat crossings, ramping over (never under), not yielding to trams/busways, 135 m aim / 100 m floor ramps (keeping 80 km/h at `RAMP_KMH_PER_M = 0.8`, [params.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/params.rs#L126)), and ordinary lead-ins match her calls.

4b. limits: ok
- No stop rule uses a fixed speed or memory number; no penalty, rule, or test limit is removed.
- Zero track rule rows are added or rewritten ([docs/track-rules.md](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/docs/track-rules.md#L69) only adds the new test to R10's Check column).

5. gaps: none
- Verified all readers via `git grep`: `road_crossings` ([net/costs.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/net/costs.rs#L297), [net/derive.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/net/derive.rs#L133), [net/edit.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/net/edit.rs#L766), [net/edit.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/net/edit.rs#L844), [world/ops.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/world/ops.rs#L1055), [params.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/params.rs#L908)), `roadCrossings` (unread in [trackKinds.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/app/src/game/trackKinds.ts#L23-L39)), `ramps_over` (only [params.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/params.rs#L908)), `ramp_floor`/`ramp_aim_floor` ([geom.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/geom.rs#L511), [net/validate.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/net/validate.rs#L138), [wasm/bridges.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/wasm/bridges.rs#L289-L290), [wasm/flyover.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/wasm/flyover.rs#L472-L474), [wasm/rebuild.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t4335/trainworld/sim/src/track/wasm/rebuild.rs#L1355-L1360)), and every `.family` check in `sim/src/track/` (`upgrades.rs:66`, `draw.rs:413,425`, `stroke.rs:27,879`, `net/edit.rs:105-132` all behave rightly for `family == 3`, and `edge_barred` allows train lines on monorail for the `tram_tests.rs` test before T-4485).
- Done commands, copied test fixtures, and pricing are complete; no mode/setting starting off is added in this stage.

6. goals: none further away
- T-4484's head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L570) carries no goal tag. Checked against [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45): T4 has no new refusal (flat crossings allowed; below-ground refusal in `route_op_ramped` falls back internally to flat), and T8 adds 0 rule rows (R10 stands; per-kind values live in `docs/track-and-service.md`).

CHECK: PASS
