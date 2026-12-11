VERDICT: simplest
For Candidate A, replacing whole-`EdgeData` snapshots in [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L833) and [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1193-L1196) with a narrow `Op::Joins` (parallel to `Op::Conns` in [world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L85)) mutates only joins/end ids on the live piece instead of repairing overwritten state. Candidate B fixes the stray `Op::Laid` at its single writer; Candidate C stops for a re-plan.

2. edit time risk: adding `Op::Joins` (Candidate A) without adding it to `has_other_cost_op` breaks `trial_light`'s `partial_cost` gate on every crossover preview.
- [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1474-L1479): `has_other_cost_op` defaults `_ => true`; [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L257-L276) falls back from `partial_cost` to two whole-save `total_and_built_cost()` scans per preview when `has_other_cost_op` returns true. Fix: include `Op::Joins { .. }` in the `false` arm at [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1476).

3. derived state: none
Candidate A removes copied `EdgeData` snapshots; Candidate B removes a stray `Op::Laid`. Neither adds derived state.

4. visible: as asked
Fixes the 27.2 cm rail shift on crossover laying/preview; no new player text, and changelog only if the trace shows the real edit shifts it too.

4b. limits: ok
No fixed speed or memory stop rules; no penalty, rule, or test limit is removed (I3 stays untouched and `t6013_circle_on_turned_exact_line_picks_its_leg` is un-ignored). Step 1's stop rules ([T-6111-rest-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6111-rest-plan.md#L45-L59), [T-6111-rest-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6111-rest-plan.md#L116-L117)) are concrete: A is matched by piece 4's post-batch eases/offsets matching a pre-batch copy, B by piece 4's key in `Network::end_eases`' `owed`, and C (anything else, or any unexpected I3/I6 or post-I3 t6013 failure) stops and reports frame, op, and before/after records.

5. gaps: four Candidate A reader/caller omissions (all easy fixes to add to the plan):
- **Cost gate (preview pricing):** [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1476) `has_other_cost_op` is missing from Readers and Production files; add `Op::Joins { .. }` there so `trial_light` keeps `partial_cost`.
- **Impact / `Bridged` reader:** [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L108-L128) `op_info::walk` defaults `_ => {}`. Today `Op::Edge` on outer/host pieces pushes `*id` to `pieces` (used by `anchors_covering` at `:133`) and pushes `*id` to `info.laid` when `o.end[w] == 0 && n.end[w] != 0` (`:114-116`, used for `Why::Bridged` at `:241-247`). Add an `Op::Joins` arm in `impact.rs` matching those checks.
- **Test callers that rewrite `plan.ops` and read `plan.halves_data`:** [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L2522-L2531) (`lay_test_turnback`) and [oneleg_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneleg_tests.rs#L86-L99) (`pair_wide`, missing from the plan's Readers table) both read `plan.halves_data[stub_idx]` AND loop `if let Op::Edge { id, data: Some(ref mut d) } = op` on `plan.ops` to set the stub's ways to 3. Dropping `Op::Edge` for the halves silently makes those loops no-ops; update both helpers to set stub ways after the crossover ops (or via a separate op) before deleting `halves_data`.
- **`Network` setter for `Op::Joins`:** ensure `apply_raw` in [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L511) calls `note_ends(edge)` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L149-L151)) and `touch_edge(edge)` so `next_end` and derived state stay current.
- Fixture (`turn_tests::teardrop` in [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L2639)) and done commands (`t6013`, targeted suites, `agent_cargo.py test --full`, `gates.mjs --change fix`) are complete.

CHECK: PASS WITH FIXES
