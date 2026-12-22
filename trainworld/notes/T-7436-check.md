VERDICT: simplest

1. **Simplest model:**
   `VERDICT: simplest`
   One owner per fact: `stand_loss` in [profile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L286-L301) on `segment`, `own_platform_again` in [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L881-L913) moved out of [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L139-L159), and existing `run_turns`. Search, quote, and stored price (`cycle_cost` / `lap_price`) all share them; `build_run`'s copy and the bare line-speed quote are deleted with no fallback or switch kept.

2. **Edit time:**
   edit time ok
   Leg tracking lives on `Label` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L575-L583)), not `State` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L566-L571)), so search states do not multiply. `stand_loss` runs only at extra stands, `build_cands` / `cands` ([propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L211-L267)) stay line-independent and cached, and `rest` / `cycle_floor` lower bounds stay valid because `stand_loss >= 0`.

3. **Derived state:**
   derived state: none
   The leg lives on search labels and is discarded with the search; `extra_stands` is computed directly from the stored path in `cycle_cost` / `lap_price`.

4. **Visible:**
   visible: as asked
   No new UI controls, panels, tools, or player text. Pricing partway reversals with the same braking/starting seconds enforces existing R21 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L105)) and matches the timetable without adding a special case. One changelog fix item in area `track` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)).

5. **Limits:**
   limits: ok
   No fixed speed or memory stop rules (running times and `edit-work.mjs` compare against master). No penalty, refusal, or test tolerance loosened (`t5415_tie_break_15s_25s` keeps its 15 s / 25 s results, changing only its setup to `behind_e`; `t7404_a_turn_past_the_platform_costs_what_it_was_quoted` keeps 4 s). 0 track rule rows added or rewritten.

6. **Gaps:**
   gaps:
   - **New track test gating (`gates.mjs` will fail a new `fn t7436_*` in keyed track files):** [T-7436-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7436-plan.md#L130) says "Any new test names `docs/track-and-service.md` \"Reversals and loops\" above it" and [T-7436-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7436-plan.md#L144) lists `agent_cargo.py test t7436 --nocapture`. However, [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L185-L198) and [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154-L198) only accept doc-heading comments for files *outside* `sim/src/track/`. Any new `#[test]` in `wasm/turns_tests.rs` or `net/cycle_tests.rs` (neither is in `UNKEYED`) fails `unnamedNewTests`, and R21, R80, and D1 already have 5 tests each ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L105), [L138](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L138), [L144](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L144)). **Fix:** fold cases (a)–(d) into existing named tests (e.g. `t7404_a_turn_past_the_platform_costs_what_it_was_quoted` or `t6348_router_price_is_the_stored_price`) and update the failing-first command to that test name, or put `stand_loss` unit tests in `profile.rs` (which is in `UNKEYED`).
   - **Allowlist & scratch script copy ([T-7436-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7436-plan.md#L153)):** Confirmed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277-L292) and [L682-L696](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L682-L696) that `agent_cargo.py`, `held-saves.mjs`, `edit-work.mjs`, and `gates.mjs` are all allowed for workers. For [moved.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7404/moved.mjs#L1-L37), workers have no shell `cp` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L9)) and may only write/run scripts in their *own* tree's scratch folder (`artifacts/trainworld/scratch/<tree>`, [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L226-L229), [L693](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L693)), with no `..` in arguments ([L686](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L686)). **Fix:** instruct copying via `worker_copy.py` (or Read/Write) into the worker's own scratch folder `artifacts/trainworld/scratch/<tree>/moved.mjs` and running it by full path with absolute/tree-relative arguments.
   - *(Minor note, non-blocking)* `CycleInput` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L92)) and `CycleRuns` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L367)) already have a field named `exact: [Vec<RunStop>; 2]`, so the new boolean field will need a distinct name (e.g. `is_exact`). All readers, edit-pricing callers, fixture (`double()` in [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L17)), 2-run stop instruction, and budget row ("Trip figures, sim" + `edit-work.mjs`, [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)) check out.

## Goals
- T-7436 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L708).
- goals: none further away

CHECK: PASS WITH FIXES
