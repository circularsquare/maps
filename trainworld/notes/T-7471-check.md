VERDICT: simplest

1. One shared cutting path (`cut_end` / `cut_ends` taking `XoCut::Real | XoCut::Planned`, calling `split_at` vs `cut_at`) and one joining path (`join_crossover`) replace all eight cut copies and three join copies, deleting `assemble_crossover`, `crossover_s`, `PlannedCrossover::halves`, and `halves_data` with no old path kept beside them ([T-7471-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7471-plan.md#L10-L14), [T-7471-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7471-plan.md#L67-L68)). Rejecting the `lay_join`-style "plan then split" option is backed by [T-7229-diagnosis3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7229-diagnosis3.md#L58-L70) (5 timing tests depend on piece-number tie-breaks).
rule: drawn crossovers on built track stay planned until constructed, while automatic crossovers cut track immediately; exceptions: none (internal refactor, no player-visible rule change).

2. edit time ok
No new scan or extra sketch: `join_crossover` sketches only when `cuts.split.is_some()` ([manual_crossover.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7229/trainworld/sim/src/track/wasm/manual_crossover.rs#L445)), matching master's single sketch on real splits ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L374), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L446)) and zero sketches on planned cuts ([manual_crossover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/manual_crossover.rs#L609)).

3. derived state: none
`XoCuts`, `XoMeet`, and `XoSingle` are transient per-plan structs discarded once `PlannedCrossover` is returned; no cache or table is kept across edits.

4. visible: as asked
Pure internal refactor (`Nothing a player sees` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L805)); no UI, text, or behavior changes.

5. limits: ok
No fixed speed/memory stop rule, no penalty/refusal/test limit removed or loosened, and no track rule rows added or rewritten.

6. gaps: Section 7 item 3 ([T-7471-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7471-plan.md#L102)) misstates master's `held-saves.mjs --landing` baseline and asks the worker for a fresh master comparison it cannot run.
- **Fix for Section 7 item 3:** `trainsworld-game-day-324.save` is not in `LANDING` ([held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L301-L312)); master has **0 failures** on `--landing` (the 5 day-324 lines are on the full 40-save run, [T-7350.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7350.md#L44)). Also, a worker cannot run `held-saves.mjs` against master's WASM because `_node_refusal` blocks `..` and paths outside the tree ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L686-L694)). Change item 3 to state master's `--landing` result is 0 failures and expect 0 failures.
- **Verified ok:** All readers of deleted symbols (`assemble_crossover` at [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L164), `:422`, `:516`; `crossover_s` at `:338`, `:421`; `.halves`/`halves_data` at `:52`, `:54`, `:1818`, `:1821`, [manual_crossover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/manual_crossover.rs#L685), [oneleg_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneleg_tests.rs#L61-L64)) and all callers in Section 5 match master. All 4 worker commands in Section 7 pass [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277-L302) (and `gates.mjs --change refactor` is valid per [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L20)) and fit the `sim` budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188-L193)). `net/edit.rs:329` refuses `d.a == d.b` as claimed ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L328-L330)). No new track tests, off-by-default modes, or post-edit pricing steps.

## Goals
No goal tag in `T-7471`'s head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L804)).
goals: none further away
No new refusal or rollback (`plan_crossover` keeps `crossover_span` and does not route through `plan_manual_crossover`'s extra checks, [T-7471-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7471-plan.md#L53)).

CHECK: PASS WITH FIXES
