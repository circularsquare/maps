VERDICT: simplest
Computing the reversing distance in one function `Network::shunt_m` from both runs' already-stored own stops ([shunt.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/shunt.rs#L94-L96), [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L65-L76)) is simpler than storing a cached length per line (which would need refreshing on platform/run edits and does not exist for draft `CycleRuns`). Deleting `Proposal.shunt_m` ([net/propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L104)) removes the only duplicate copy, with no old path or fallback kept.

2. edit time ok
Passing both runs to `shunt_m` adds only a few `platform_len` lookups per route search/check/draw, with no whole-world scan, skipped cache, or whole-save work. Loops still compute `e` once outside the lap loop ([net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1405-L1424)).

3. derived state: none
No new cache or derived field is added; `Proposal.shunt_m` ([net/propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L104)) is deleted.

4. visible: as asked
Only fixes the routing refusal and overly long turnback when run 1 has the shortest platform; no new controls, panels, or in-game text. The stand-in train-length question is explicitly left out.

5. limits: ok
No fixed speed or memory stop rules, no penalties/rules/test limits removed or loosened, and 0 track rule rows added or rewritten.

6. gaps: missing master result for `held-saves.mjs` in the plan, and a minor inaccuracy about `rail_line` in `service/build.rs`.
- **Readers verified:** All 11 production callers and 12 test callers of `Network::shunt_m`, plus all 4 sites of `Proposal.shunt_m` ([net/propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L104), [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1428), [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1563), [wasm/turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L379)), match `git grep`.
- **Allowlist & budget:** Every Done command is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L290-L292) — including `node trainworld/checks/held-saves.mjs` (all `checks/*.mjs` except `agent-tree.mjs` and `smoke.mjs` are allowed, and it is not in `REFUSED_SCRIPTS` or `DENY_WORDS`). Budget matches `Trip figures, sim` + save check near load-path code ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188-L193), [world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L113-L149)). Changelog `--area track --fix` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L15)).
- **Master result for `held-saves.mjs` (fix):** The Done command runs `node trainworld/checks/held-saves.mjs` ([T-7438-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7438-plan.md#L125)), but the plan does not state master's current result for it (it only says nothing was run and master's run can go beside it at landing). Record master's current result before launch or move `held-saves.mjs` out of the worker's Done command to landing.
- **`rail_line` claim (fix):** [T-7438-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7438-plan.md#L37) claims `rail_line` sizes trains from a set that includes every own stop. In [service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L494-L496), `run_nodes_used` filters by `stops.contains(&rs.serves)`, so on an exact asymmetric line a return-only stop using a shorter stand-in platform is excluded from `run_nodes_used` (only its served station in `back_st` is passed to `cars_fit`). Note this corner case instead of claiming "never too short for the train".
- **Tests & fixtures:** R27 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L139) already has 5 tests (`MAX_TESTS = 5` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L11)), so placing the new scenes in a non-`#[test]` helper called from `t7435_a_run_shunts_onto_a_piece_ending_at_a_stop_it_skips` ([wasm/turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L1292)) passes `unnamedNewTests`. `jointed_double`, `draw_xo`, `t7359_shunt_before_an_unbuilt_station`, and `her_t5348_shunt_through_plain_joint` exist, and the 2-run stop rule is present ([T-7438-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7438-plan.md#L118)).

## Goals
No goal tag on `T-7438` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L688).
goals: none further away
No new refusal, rollback, track move, or rule row is introduced; all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L46) remain as true or closer.

CHECK: PASS WITH FIXES
