1.
VERDICT: simplest
- Making the inverse carry its own variant (`Op::RestoreLine` in [world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L54-L58), returned by `apply_raw` at [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L716-L717)) means every rollback, undo, redo, and unsketch path puts stored `LineData` back verbatim by construction, with no flag to thread across ~15 inverse call sites and matching `Op::Spread`'s existing pattern.
- Deletes the three symptom-patching helpers (`stops_from_runs`, `merges_back`, `stops_given`) and the unlanded `spot_past_split` tightening from tree `t6930`.

2. edit time ok
- No scan added and no cache skipped; restores skip `autofill` and `sync_stops` in [net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L454-L470), doing strictly less work than master.

3. derived state: none
- No new state is stored; `line_stops` and `line_runs` are written back as stored, and derived line views (`line_ones`, `line_plats`, `line_beside`) are still refreshed once after the batch by `update_line_views` in [net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L335).

4. visible: as asked
- Restores Helsinki L30 "Line 25" to its 588.9 m route on both held saves (fixing unreleased T-6889) and preserves stored stops on undo/rollback; no new UI, text, or changelog item.

4b. limits: ok
- No fixed speed or memory stop rules; no master penalty, rule, or test limit is removed (reverts only the unlanded `spot_past_split` change in tree `t6930` and restores R80's Check cell in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L164)).

5. gaps: none
- Verified all `Op::Line` and `set_line_with_service` readers on master via `git grep`: inverse readers (`sets_rates` at [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L140), `apply_raw` at [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L683)) and `op_info` ([world/impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L104)) are updated, and the hand-built inverse in `mend_one` ([wasm/mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L279)) becomes `RestoreLine`.
- All other `Op::Line` pattern matches (`last_line_mut`/`last_line` at [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L38-L53), `outer_plat_ops` at [world/reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L209), [wasm/money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L518), [wasm/edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L130), `onetrack.rs`, `platforms.rs`, `stations.rs`, `crossovers.rs`) only inspect forward ops; `_` arms (`op_lines`, `only_counts`, `has_other_cost_op`, `held_spreads`, `move_plan_before`, `apply_host_edit`, `op_names`) treat `RestoreLine` identically to `Line`.
- Done commands (`agent_cargo.py test --full`, `agent_cargo.py wasm`, `held-saves.mjs` on all 40 saves, `gates.mjs --change fix`) are complete; no new off-by-default setting and no post-edit pricing step added.

6. goals: none further away
- Neither [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L975) (`T-6930`) nor [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L987) (`T-6935`) carries a `GOALS.md` id in its head tag.
- No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made further away: no refusal or rollback is added, 0 track rules are added (T8), and undo fidelity (R102) is improved.

CHECK: PASS
