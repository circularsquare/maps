1. Simplest model:
VERDICT: simplest
   - Replaces `manual_xo: bool` and `OpInfo::new_edges` with `drawn_xos: Vec<u32>` and `OpInfo::built_up`, unifies `rederive_ops` ([impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L358)) and `Frozen::capture` ([impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L61)) on `View::of_built`, and uses existing `Tracks::is_crossover`, `is_auto_turnback`, and `built_tracks` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L414-L419)). No old path, fallback, or follow-up deletion remains.

2. edit time ok
   - Drawing skips running lines (fewer searches). Construct only runs `Bridged` searches for running lines on `built_up` pieces or using both tracks of a constructed `drawn_xos` entry. Dry runs/previews remain unchanged; no whole-world scan or whole-save work is added.

3. derived state: none
   - `drawn_xos` is a transient per-edit input taken in `apply_checked_core` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1531)) and cleared after commit; `built_up` is computed per-op in `OpInfo` and carried across splits by `OpInfo::follow_cuts` ([impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L129-L140)). Nothing persistent is derived or repaired.

4. visible: as asked
   - Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L657-L660): a running line stays running when a crossover or track is drawn and takes it on Construct; planned lines still take drawn crossovers at draw time. No new UI controls or in-game text; changelog area `track` with `--fix` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)).

5. limits: ok
   - No fixed speed/memory thresholds, no removed or loosened penalties/refusals/test limits, and 0 track rule rows added, removed, or reworded (only R33's Code column adds `construct_run_ops`; R33's rule text at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L158) is unchanged at 26 words, <= 30).

6. gaps: missing master baseline for `held-saves.mjs --landing`, out-of-budget game run/screenshot in step 5, plus minor Construct-quote and Production-file details.
   - **Readers:** All eight rows in section 4 match master via `git grep`, except `world/impact.rs:469` (`frozen_past` calls `Frozen::capture` with `false`, already listed in Production files) and Production files line 121 leaves the `world/load.rs` function unnamed — it is `TrackWorld::opened` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L31-L35)).
   - **Commands & budget:** Every command in section 7 is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L306) (`agent_cargo.py test --full`, `wasm`, `held-saves.mjs --landing --new ...`, `npm run check`, `gates.mjs --change fix`), and `--landing --new` are valid flags ([held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L429-L430)). However, step 5 ("One game run with one screenshot", [T-7337-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7337-plan.md#L111)) is outside the `"Trip figures, sim"` budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)); `held-saves.mjs --landing` is required because `world/load.rs` is touched ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L217-L218)).
   - **Master check result:** Section 7 ([T-7337-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7337-plan.md#L116)) omits master's result for the existing check `held-saves.mjs --landing` (e.g., citing master's current baseline such as T-7403's 10 saves, 382 running lines, 0 failures).
   - **Track tests & scenes:** New cases are plain helper functions called from `t7334_built_route_first_through_construct_and_delete` ([tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L1395), already one of R33's 5 named tests), so no new `#[test]` is added and [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L113-L173) passes. Tests 1–3 copy existing scenes ([tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L1628-L1645), [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L652)); test 4 includes the 2-try stop rule ([T-7337-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7337-plan.md#L104)).
   - **Pricing / Construct quote:** [T-7337-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7337-plan.md#L41) says the Construct quote is unaffected because a route change costs nothing. In fact, `construct_quote` -> `batch_quote` -> `trial_with_bill` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L600-L622)) computes `cars_needed` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L626-L647)). Because `trial` ignores `drawn_xos` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1531)), a `Construct all` that both shortens a running headway line via a drawn crossover and starts another line of the same fleet could quote slightly more new cars than actual spend. Note whether to accept that edge case or also wire `drawn_xos` in `construct_quote`.

## Goals

goal T2 still untrue: T-7337 fixes drawing a crossover or adding track moving a running line before Construct, but planned lines still move on draw (by design) and T-7337 is the only open task tagged `{goal:T2}` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L657); held by nobody (check with Anita after landing whether T2 is achieved or what remains).
goals: none further away

**Fixes before launch:**
1. Record master's result for `held-saves.mjs --landing` in [T-7337-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7337-plan.md#L116).
2. Remove step 5 (game run + screenshot) from section 7 to match the `"Trip figures, sim"` budget row (or get explicit approval).
3. Name `TrackWorld::opened` on the `world/load.rs` Production-files line, add `world/impact.rs:469` (`frozen_past`) to section 4, and state whether `construct_quote`'s dry-run `cars_needed` edge case is accepted or wired.

CHECK: PASS WITH FIXES
