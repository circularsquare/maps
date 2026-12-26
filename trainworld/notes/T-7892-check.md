VERDICT: simplest

1. Filtering `unneeded_turnbacks` on `placed_turnbacks` inside `construct_blueprint_ops` ([links.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/links.rs#L420-L423)) and sharing one helper with `finalize_line_crossovers` step 1 ([crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/crossovers.rs#L1585-L1586)) fixes Construct all, its quote, and `blueprint_ground` in ~10 lines with no second model or post-edit id churn (cleaning on each stop click broke `t6827` in [T-7864.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/notes/T-7864.md#L282-L296)).
   - rule: Construct all builds switched-on blueprints, leaving out automatic crossovers no line uses or waits for; Construct builds a selected line, station, or piece either way.
   - exceptions: automatic crossovers no line uses or waits for are skipped by Construct all (keep — without it, Construct all while Edit stops is open builds and charges for a temporary stray that closing Edit stops would delete); selecting the spare and pressing Construct still builds it (keep — explicit player act).

2. edit time ok
   - `unneeded_turnbacks` -> `turnbacks_unwanted` ([turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/turns.rs#L1364-L1379)) gates on `is_blueprint_turnback(xo)` and returns immediately when empty (zero work when no blueprint auto-crossovers exist). When non-empty, `crossover_users` ([turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/turns.rs#L321-L348)) scans `rail_lines()` once (not inside a stop/pair/line loop), and `waits_for` ([turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/turns.rs#L1079-L1084)) routes only for running lines whose stored turn passes an unbuilt station. `blueprint_quote` ([money.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/money.rs#L421-L433)) already runs `trial_with_bill` right after.

3. derived state: none
   - Reads existing `placed_turnbacks` and `unneeded_turnbacks` on demand; adds no cache, table, or synced copy.

4. visible: as asked
   - No new UI or player text. `OffCost` ([Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L201-L205)) renders only when `off.edges + off.stations > 0`. The R81 rule wording already has an open ask (`a-2026-12-26-11`, [asks.json](file:///C:/Users/anita/projects/maps/trainworld/notes/asks.json#L41-L46)), and the plan holds the rule row and docs line for Anita's yes.

5. limits: ok
   - No fixed speed/memory stop rule, no removed penalty/limit/refusal. Rewritten R81 ([T-7892-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7892-plan.md#L28)) is 23 words (<= 30), 1 semicolon, 0 `when`/`if`/`unless` clauses ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L104-L110)).

6. gaps:
   - **Unnamed track test count will fail `checks/track-rules.mjs`**: the plan adds a new `#[test]` in `plats_tests.rs` ("1. New, in `plats_tests.rs`, beside `t5199`", [T-7892-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7892-plan.md#L34)) while leaving R81's 5 tests untouched ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L89)) and merging/deleting no test. That raises `unnamedTrackTests` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L156-L166)) by 1, which landing refuses. **Fix:** fold test 1 into `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/plats_tests.rs#L453)) or into one of R81's existing 5 tests (e.g., `t4864_off_group_and_off_blueprint_station_not_constructed`).
   - Minor note (not a blocker): all callers of `construct_blueprint_ops` (`construct_all_ops` -> `construct_all`, `blueprint_quote`, `blueprint_piece_costs` when `needs_clear`, and `blueprint_ground`) are accounted for, and empty `ops` returns `Err(Issue::NothingToConstruct)` ([links.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/links.rs#L302-L304)). In `blueprint_quote`'s refused-batch fallback ([money.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7864/trainworld/sim/src/track/wasm/money.rs#L436)), `Network::blueprint_cost_items` still reads `blueprint_edges()` directly. All cited paths, symbols, and `t5199` state in `.tw-trees/t7864` match the code; no custom commands outside `worker_allowlist.py` and no game run needed.

## Goals

- No goal tag in T-7892's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L704-L706)).
- goal Track 8 further away: [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L23) states *"an 'except' or 'unless' counts as its own rule"*. Adding `, except automatic crossovers no line uses` to R81 ([T-7892-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7892-plan.md#L28)) adds a rule. While `a-2026-12-26-11` ([asks.json](file:///C:/Users/anita/projects/maps/trainworld/notes/asks.json#L41-L46)) asks Anita about the R81 wording, it is unanswered and does not flag Track 8, and the plan neither names a follow-up task to close the gap (e.g., never laying the spare in `lay_far_end` so the exception can go, or `T-6334`) nor keeps the gap out of `docs/track-rules.md` as a rule.

CHECK: FAIL
