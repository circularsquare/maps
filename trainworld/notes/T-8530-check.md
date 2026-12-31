1.
VERDICT: simplest
rule: At a Terminal a line gets the crossovers its platforms need on the route its trains end up taking; exceptions: none.
- Extracts one small loop (`lay_end_turns`) in [turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/wasm/turns.rs#L1162-L1168) shared by `lay_line` and `plan_terminal_turns_ops` ([crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/wasm/crossovers.rs#L636-L643)); no old-save fallback or second model beside it.

2. edit time ok
- No extra work when no crossover is laid (`lay_line` keeps `lit_turns` first, and `lay_end_turns` only runs `write_cycle_runs` after `lay_lit_turns` actually lays a crossover, repeating only when stored paths change, bounded by `LAY_ROUNDS` = 32 at [turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/wasm/turns.rs#L80)).
- In `plan_terminal_turns_ops`, `write_cycle_runs` only runs for lines terminating at the upgraded station that got a crossover (lines `apply_rerouted_inner`/`rederive_ops` at [reroute.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/world/reroute.rs#L281) already reroute on commit); `lay_used` ([turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/wasm/turns.rs#L1215-L1218)) exits immediately when nothing is spare. Guarded by `edit-work.mjs` on `typical` and `big`.

3. derived state: none
- No new fields, caches, or tables; reuses `lay_lit_turns`, `write_cycle_runs`, `lay_used`, `View::of_built(was_built(l))` ([load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/world/load.rs#L64)), and existing pricing (`EditMode::priced(quoted, true)` in [upgrades.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/wasm/upgrades.rs#L106) and blueprint piece totals).

4. visible: as asked; controls: none new
- Sim-only fix plus one `track` changelog item; no UI or player-facing string changes.

5. limits: ok
- `edit-work.mjs` compares against master (no fixed speed/memory threshold); the "> 3 rounds" stop rule is a loop-convergence sanity check over the test suite, not a speed/memory limit.
- No penalty (`XO_TIE_S`), rule, refusal, or test limit removed or loosened. Row D1 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L152)) keeps its existing 27-word text (only the Code cell adds `lay_end_turns`).

6. gaps: two small fixes needed
- **Specify `ways` in `lay_end_turns`:** Step 1 ([T-8530-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8530-plan.md#L20)) calls `lay_lit_turns` ([turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/wasm/turns.rs#L1688)) without naming its `ways: View` argument. Specify `ways = View::of_built(view.built_only && built)` (matching `lit_turns` at [turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/wasm/turns.rs#L1081)): passing raw `view` when `view == View::AsBuilt` and `built == false` (running line with a blueprint Terminal or edit) would make `lay_lit_turns` fail to see the blueprint crossover it just laid and unlay it.
- **State master's `held-saves.mjs` result and relative WASM path:** [T-8530-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8530-plan.md#L48) asks the worker to run `node trainworld/checks/held-saves.mjs --new <tree's WASM folder>` ("only failures master doesn't have count") without recording master's current result. State master's result in the plan, and spell the path as `trainworld/app/src/wasm/track` so the worker does not pass `..` (refused by `_node_refusal` in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L688)).
- **Verified ok:** All callers of `lay_lit_turns` and `plan_terminal_turns_ops` ([upgrades.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8503/trainworld/sim/src/track/wasm/upgrades.rs#L101), [tests/util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L271)) work with `Op::Line` in `extra_ops` and preserve upgrade pricing; no new `#[test]` is added (extends D1's `turns_tests.rs#t6215_any_two_platforms_of_four_get_their_crossovers` and `real_finish.rs#new_lines_turn_on_both_platforms_of_a_terminal`, which already cites `docs/architecture.md "Real networks"`); uses `scenes::straight` with the 2-run stop instruction; all worker commands (`agent_cargo.py test --full`, `wasm`, `cargo build --bin realsave --features demand,track-api`, `edit-work.mjs`, `held-saves.mjs`) pass [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L309) and [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L411-L448); `f3.py`/`diff.py` exist in `artifacts/trainworld/scratch/t8515/`; `docs/track-and-service.md` line 522 and changelog area `track` exist as cited.

## Goals
- No goal id in T-8530's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L410)).
- goals: none further away

CHECK: PASS WITH FIXES
