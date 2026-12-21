VERDICT: simplest
Lifting `step_from` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L843-L859)) into `Network::stretch_from(n, c, built_only)`, reusing `PathEntry` spans (`with_span`, [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1580), [derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L138-L160)) to delete `AltStep`, and storing the join once in `AltWay` instead of re-searching in [runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L66-L112) is the simplest model. L2's `planned_splits` helper in [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs) is a small temporary bridge for automatic crossovers only, deleted in T-7229.

2. edit time ok
`throat_walk_dfs` ([xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs#L400-L456)) stays bounded by `THROAT_MAX_M` and `WALK_LEGS`, and `blueprint_nodes()` is capped per piece; no whole-world scan over lines, stops, or pairs. Drawing a crossover drops its split, line pass, and owed train work; L2's `planned_splits` only runs when the game lays an automatic crossover (which already splits today).

3. derived state: none
`AltWay` lives inside `EndAlt`/`EndTurn` on `LineSvc` ([turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L19-L105)), rebuilt and discarded with service, with no cross-edit sync needed.

4. visible: as asked
L1 fixes a latent running-Terminal regression; L2 removes train rework when drawing a blueprint crossover on a running line with no new UI, text, price, or look change.

4b. limits: ok
No fixed speed or memory stop rules, no penalty or test limit removed, and 0 track rule rows added or rewritten (only the `check` column of D2, E30, and R13 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L76) / [#L145-L147](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L145-L147); all three rows are <= 27 words).

5. gaps: 4 minor implementation/file-list details
- `AltStep` is re-exported at [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1725) (`pub use turn_end::{AltStep, AltWay, EndAlt, EndTurn}`), so `net.rs` is missing from L1's Production files. (All other readers of deleted/changed items match our grep: `EndAlt::legs` is internal to [turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L78), `EndAlt::branch` readers in [spacing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/spacing.rs#L827) and [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1321) are listed, and `throat_*`/`crossover_*_info` callers in [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs) and [crossover_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs) are listed.)
- Anchor-station first step in `throat_walk`: `step_from` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L844)) calls `port_s(n, m << 1 | mw)`, which does not apply to an anchor station mid-piece; `throat_walk`'s first step starts from `(edge, start_s, fwd)` and must carry `path_part = blueprint_part(edge, start_s)` so `with_span` hits `dedges.windows` ([derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L138-L160)).
- Deleting `add_blueprint_crossover` in L2 requires updating its 3 existing callers in [answer_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L347) (`:347`, `:435-436`, `:545`) plus L1's new tests to draw through the crossover tool.
- In `lay_input` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L571-L626)), rollback checks `out.singles.len() > mark_closed[5]`, which will not roll back a `planned_splits`-only sketch (0 singles added); the L2 make-real helper must take back the split via its own `mark` if no single is laid. (Pricing/charging is unaffected: `Op::Split` is free and `Op::DeleteEdge` already cleans `blueprint_nodes` at [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L998-L1006).)

6. goal P1 still untrue: tail merges, automatic turnback crossovers, unbuilt stations, and Construct/New line still do whole-line/save work; held by T-7228, T-7229, T-7231, T-7236
goals: none further away
No new refusal or rollback is introduced (Track 4/9 unchanged), `built_only` preserves Track 3 for running lines, and twin checks on `line_run_rows`/`terminal_alt_ends` guard Lines 1-4.

CHECK: PASS WITH FIXES
