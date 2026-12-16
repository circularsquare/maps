VERDICT: simplest
The plan fixes the fault at its source: `rekeyed_on(p, widened)` in [compile.rs:378-394](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L378-L394) skips the `entry_track` stub-leg refusal only for pieces widened from 1 track (which can hold no prior stub leg, per [stubturn.rs:186](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L186)), using the pre-edit `op_info` walk already in [impact.rs:88-113](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L88-L113). No batching, no shared loop builder, and no post-edit repair are added.

2. edit time ok
`op_info` ([impact.rs:88-113](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L88-L113)) already walks every `Op::Edge` and `Op::Split` and inspects `net.edge_recs[*id]`; `rekey_edges` ([reroute.rs:302-331](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L302-L331)) already visits each entry of affected lines. No whole-world scan, no skipped cache, and no per-preview work.

3. derived state: none
`widened` lives only inside a single edit's transient `OpInfo` ([impact.rs:85](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L85)) and is discarded after `apply_rerouted_inner`.

4. visible: as asked
Old saves recover their drawn passing loops (14 stations / 1,242.7 m on Polska) with no new UI or player text. In new games, widening a single under a running line keeps its path valid on the right track instead of breaking and rerouting it (`Why::Broken` in [impact.rs:232-233](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L232-L233)), matching Anita's rule that existing routes stay put.

4b. limits: ok
No stop rule uses a fixed speed or memory number (step 1b checks `track_of`/`entry_track`/`path_runs`; the unit test requires failing on master first), and no penalty, rule, or test limit is removed.

5. gaps: two minor fixes before launch (readers table, done command, fixture, tests that could move, off-by-default settings, and edit pricing are otherwise clean):
- **Step 1b must check both `line_path` and `line_back`** ([T-6617-plan.md:54-60](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6617-plan.md#L54-L60)): `check_line` validates both forward and stored return paths ([validate.rs:438](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L438)), and `rekey_edges` rekeys both ([reroute.rs:313-320](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L313-L320)). If the wrong-way entry is in `line_back`, logging only `line_path` would miss it and falsely trip the stop rule. (Minor label nit: piece 3588 is line 12's last lost plan and 2338 is line 53's 5th in [T-6617.md:14,34,62](file:///C:/Users/anita/projects/maps/.tw-trees/t6617/trainworld/notes/T-6617.md#L14), though both are valid single-cut lost plans.)
- **`op_info` chained splits** ([T-6617-plan.md:61-63](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6617-plan.md#L61-L63)): in `walk` ([impact.rs:89-113](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L89-L113)), track pieces cut from 1-track pieces in a local `singles` list and check `net.edge_ok(*edge) && net.edge_recs[*edge as usize].n() == 1 || singles.contains(edge)` on `Op::Split` so chained splits of a `new_edge` in the same batch are also caught.
- **Verified clean:** `git grep` confirms every reader of `rekeyed` (4 call sites), `rekey_edges` (2 call sites), `entry_track` (all untouched), and `OpInfo` matches the plan's readers table. The list of tests that could move (`passloop_tests`, `lanes_tests`, `offset_tests`, `rebuild_tests`, `addtrack_tests`, `conns_tests`, `edit_table_tests`) is accurate because lines on widened singles now stay valid (`Why::Bridged`/`Settle`) instead of hitting `Why::Broken` ([impact.rs:232-267](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L232-L267)). Done command (`--full`, `--ignored`, `wasm`, `held-saves.mjs`, `gates.mjs`), fixture, and no-pricing/no-new-setting checks are clean.

6. goals: none further away
`T-6617` has no `{goal:...}` tag in [TASKS.md:757](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L757). Nothing in the plan moves any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) further away.

CHECK: PASS WITH FIXES
