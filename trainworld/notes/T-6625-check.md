VERDICT: simplest
Deletes dead conversion leftovers (`even_hold`/`held_push` in [parting.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/parting.rs#L171-L198), unreachable `Issue::StationCurve` in [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1044), test-only `EndFrame` in [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L30-L35)) and turns the existing repaired-stage print loop in [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L918-L932) into a 1 mm assertion. Code confirms master already loads old saves without moving rails after `TrackWorld::loaded`: `store_missing_ends` and `store_linked_ends` run inside `resettle` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L154-L160), [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L301-L331)), `Rail::ends` is only ever written by `Rail::moved_to` in [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L187), `drop_cross_pairs` only calls `set_conns` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L780-L794)), and `settle_old_joins` / `convert_node` only write `end[w]` ids and `node_conns` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L798-L860), [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L927-L963)).

2. edit time ok
Removes one `match` arm in `end_off` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L144-L152)) where every production caller already passes `EndFrame::Drawn`, plus dead code; adds no per-edit, trial, or preview work.

3. derived state: none
No new fields, caches, or post-edit repair steps are added.

4. visible: as asked
No load or edit behaviour changes. `Issue::StationCurve` has zero constructors anywhere in `sim/` (only definition at [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1044) and match arms at [copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L93) and [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L915)), so removing its UI entry ([issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L41)) and 32 i18n lines is invisible to players.

4b. limits: ok
No fixed speed or memory stop rules; step 1 runs master before edits (`--nocapture`) and stop rules in steps 1, 5, and 6 require reporting/asking rather than loosening assertions. No active penalty, rule, or test limit is removed (E29 was already removed in T-6576).

5. gaps: none
- Readers verified by `git grep`: every reference to `EndFrame`, `end_eases`, `end_ops`, `even_hold`, `held_push`, `Issue::StationCurve`, and `issues.stationCurve` across `sim/`, `app/`, `checks/`, `tools/`, `docs/`, and `wiki/` matches the plan's readers table (`WithPushes`/`ends_push_free`/`carry_spread_ops`/`carried_pushes`/`opened_spreads` are already gone on master).
- Done command covers the ignored held-save test (before and after), full Rust suite, app typecheck, `i18n.mjs --no-scan`, WASM build, `held-saves.mjs`, and `gates.mjs --change delete`. No new off-by-default mode or edit-pricing step is added.
- Minor note for the worker: in [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L912-L915), `assert_eq!(net.edge_recs[e].eases(), saved.edge_recs[e].eases())` assumes no split host piece in levels 87-93 carries eases (since `split_edge` slices eases at [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L753-L754)); the plan's stop rule for levels 87-93 already catches this if it occurs.

6. goal T1 still untrue: adding a track back at an island station still recomputes the station and moves placed rail 3 m, and passing tracks / four layouts are not yet checked in the edit table; held by T-6610, T-6606 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L851-L854), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L998)).
goals: none further away

CHECK: PASS
