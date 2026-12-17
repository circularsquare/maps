VERDICT: simplest
Anita already chose Option A in [T-6823-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6823-design.md#L76-L77) over rewriting all crossovers (Option B), and the plan shares the duplicated parts (`connected_targets`, `slide_spot`, `split_point_ok`, `assemble_crossover`) rather than copying them.

2. edit time ok
Runs only in [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L395-L424) (`lay_turn`) after the existing `spot_on_side_ex` search returns `None`, and only for `!facing && turn.is_none() && !need.is_terminal`. Walks at most `THROAT_MAX_M` (450 m) along the double and two singles through plain joints, with one projection onto B per anchor; no whole-world scan or per-edit work elsewhere.

3. derived state: none
No new fields on `TurnbackSpot`, `Network`, or saves; reuses `placed_turnbacks` keyed by `(single, single_end0)` and T-6822/T-6823's `stub_crossover` recognition.

4. visible: as asked
Automatic turnback crossover laid between two singles past a split instead of "No room for a turnback crossover", with no new controls, player text, or crossover mark.

4b. limits: ok
No fixed speed or memory stop rules; no penalty, rule, or test limit removed (both test stop rules forbid loosening clearances).

5. gaps: one missed reader chain in `apply_offer_inner`, plus one minor PI clarification
- **Offer path breaks (`apply_offer_inner` / `find_piece_for_spec`):** `lay_plan` ([turns.rs:257](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L257)) pushes a `CrossoverSpec` into `out.specs`. Whenever `lay_past_split` runs inside `plan_crossovers_for_edit_inner` ([crossovers.rs:2047-2074](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L2047-L2074) — reached when `auto_crossovers` is OFF, on via/detour edits at [vias.rs:85](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L85), [detour.rs:121](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L121), or on [platforms.rs:1078-1093](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1078-L1093)), it returns `PlacerOutcome::Offer`. Accepting or auto-applying that offer calls `apply_offer_inner` ([crossovers.rs:2118-2119](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L2118-L2119)), where `find_piece_for_spec` ([crossovers.rs:1901](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1901)) skips `edge_tracks < 2` pieces and then calls single-piece `plan_crossover_ex`, aborting with `Issue::LinePath`. Fix: let `apply_offer_inner` resolve a two-single `CrossoverSpec` via `plan_crossover_across` when `find_piece_for_spec` returns `None`.
- **Minor detail (`EdgeData.pis` vs `PlannedCrossover.verts`):** `crossover_s` ([crossovers.rs:642-662](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L642-L662)) returns 4 `Pi`s (both endpoints + 2 interior arc PIs) for `PlannedCrossover.verts`, whereas `EdgeData.pis` takes only the 2 interior PIs (endpoints are the split nodes `a` and `b`).
- All other readers (`connected_pair`, `spot_on_piece_ex`, `crossover_span_ex`, `plan_crossover_ex`, `PlannedCrossover.halves`/`.halves_data`, `lay_turn`), fixtures ([stubturn_tests.rs:82](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stubturn_tests.rs#L82), [mend_tests.rs:9](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L9)), pricing (`edge_cost`), and done command match master.

6. goals: none further away
[TASKS.md:885](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L885) carries no `{goal:...}` tag. No new refusal, rollback, or undone edit is added (once the `apply_offer_inner` gap above is fixed); Track 1, 2, 3, and 8 hold (0 track rules added).

CHECK: PASS WITH FIXES
