VERDICT: simplest
- `lengthen_op` already drops reached crossovers, re-lays affected lines via `lay_line`, and charges replacements ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1524-L1588)). Removing the `is_auto_turnback` / `can_move_turnbacks` / `users.scissors` filters and gating on `turnbacks_enabled()` + `crossover_host_chain` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L641-L643)) removes code and needs no save level or load migration.

2. edit time ok
- `crossover_users` remains lazily initialized once via `OnceCell` per `set_station_props` / `platform_cost` call ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1295), [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1534), [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1893)), scanning `rail_lines()`'s stored runs once plus `line_scissors` only on Terminal ends ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L172-L186)). `crossover_host_chain` early-exits in O(1) for non-singles/non-links ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L656-L659)). Nothing runs at load or on stop edits.

3. derived state: none
- No new state is added; `placed_turnbacks` keeps its existing owner and other readers (`is_blueprint_turnback`, `save`, `drop_turnback_ops`), and lengthening stops reading it.

4. visible: as asked
- Moving all crossovers (including player-laid ones and Terminal scissors) in every save matches Anita's 12-13 instruction; the unused-crossover removal edge case is called out in the plan's "Not asked for" section ([T-6437-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6437-plan.md#L120-L124)).

4b. limits: ok
- Step 1's stop rule compares station refusal counts against master in the same run (no fixed speed or memory number). Reversed rules (E32's exceptions and `t6315_drawn_crossover_stays_put`, `t6315_terminal_scissors_stay_put`) are named in "Rule rows this reverses" ([T-6437-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6437-plan.md#L83-L88)).

5. gaps: two `docs/track-rules.md` gate failures in Step 6
- **E32 word count:** The proposed E32 sentence in [T-6437-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6437-plan.md#L69-L71) is 45 words, which exceeds `MAX_WORDS = 30` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8) (checked at [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L28-L29)) and will fail `gates.mjs`. Shorten E32 to <= 30 words.
- **E32 renamed Code symbol:** Step 2 renames `reached_turnbacks` to `reached_crossovers` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1489)), but Step 6 omits updating `reached_turnbacks` -> `reached_crossovers` in E32's Code column ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L179)), which will fail symbol resolution in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L62-L63).
- Readers, pricing, done command, and fixtures verified: `is_auto_turnback`, `can_move_turnbacks`, `CrossoverUsers`, `crossover_users`, and `reached_turnbacks` match the plan's table; `set_station_props` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1295-L1303)) and `platform_cost` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1891-L1906)) share `lengthen_op` and `replacement_charge` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L9-L11)); `load_real` and test helpers exist as cited ([cycle_price_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/cycle_price_tests.rs#L8), [util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L80-L99)).

CHECK: PASS WITH FIXES
