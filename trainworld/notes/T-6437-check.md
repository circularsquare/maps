VERDICT: simplest
- Lengthening already moves automatic built crossovers via `lengthen_op` and `reached_turnbacks` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1489-L1561)); pre-T-6340 saves simply lack bit 9 on built crossovers ([decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L1790-L1792)).
- Recovering the mark once on load for `level < AUTO_MARKS_LEVEL` in [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L245-L254) with a new `sim/save-levels/T-6437.level` file is the minimal change; moving ownership onto `EdgeData` would not recover old saves and `placed_turnbacks` already carries `TurnbackRecord` for `drop_turnback_ops` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L716)).

2. edit time ok
- One loop over live built edges inside `TrackApi::load` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L245-L254)), gated on `level < save::AUTO_MARKS_LEVEL`. Re-saving writes bit 9 via `auto_xos` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L393-L402)) at the new level so later loads skip it. Nothing runs per edit, preview, or lengthen.

3. derived state: none
- No new state is added; `TrackApi.placed_turnbacks` ([wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L100)) remains the single owner, populated at load as today.

4. visible: as asked
- Moving automatic crossovers on lengthen matches the task goal; the unavoidable old-save side effect (player-drawn built crossovers in pre-level-94 saves also moving, and reverting an adjacent two-way stub) is isolated in `## Not asked for` and explicitly gates launch on Anita's yes ([T-6437-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6437-plan.md#L102-L106)).

4b. limits: ok
- Step 1's stop rule checks crossover counts on her Niigata save, not a fixed speed or memory number; no penalty, rule, or test limit is removed.

5. gaps: minor
- Readers verified: `is_auto_turnback`, `is_blueprint_turnback`, `can_move_turnbacks`, and `placed_turnbacks` match the plan's table across [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1453-L1464), [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L245-L254), [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1503), and [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L159-L188). Pricing (`set_station_props` at [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1295-L1303) and `platform_cost` at [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1891-L1906)) already shares `lengthen_op` and `replacement_charge`.
- Minor fixture note: `terminus_line(true)` in [reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L125-L139) hardcodes `scenes::TEMPLATE_SIDE`, so Step 4's `t6437_old_save_built_crossover_moves` will need to build the island End station via `terminus_track` or a template parameter rather than calling `terminus_line(true)` as-is.
- Minor landing note: adding `sim/save-levels/T-6437.level` bumps both `save::LEVEL` and `SAVE_LEVEL` ([vite.config.ts](file:///C:/Users/anita/projects/maps/trainworld/app/vite.config.ts#L257)), so WASM will need a rebuild at/after landing to avoid the `TrackApi.save_level() !== SAVE_LEVEL` mismatch in [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L272).

CHECK: PASS
