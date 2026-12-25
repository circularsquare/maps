VERDICT: simplest

1. **Simpler model & rule:** `Kept` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L126-L150)) already maintains exact `i128` (`Fx`) cost sums per edge and node, refreshed incrementally via `Kept::refresh` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L562)) and verified against `total_and_built_cost` by `kept_check` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L119-L182)). Using it to price edits removes the two whole-network `total_and_built_cost` scans in `commit_with` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1422-L1445)) without keeping an old-path fallback in the game (`apply` and `trial_with_bill` keep whole-sum/bill pricing because `TrackWorld`-only tests and itemized quotes have no `Kept`).
   - rule: Every edit prices only what it changed instead of re-summing the whole network, keeping the same prices, charges, and refusals; exceptions: none.

2. edit time ok
   - Removes two whole-world `total_and_built_cost` passes ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L346-L410)) per player edit and removes unused pricing in `make_again` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L270)). `Kept::refresh` and `other_cost_parts` ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L491-L506)) already run on the state read after each edit; only a money-refused edit refreshes `Kept` twice.

3. derived state: none
   - No new derived state is added. Existing `Kept` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L126)) gets one additional refresh point when `commit_edit` rolls back on a money refusal ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L130-L135)).

4. visible: as asked
   - Landing 1 changes no UI, strings, prices, charges, or refusals.

5. limits: ok
   - The stop rule ([T-7738-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7738-plan.md#L97-L99)) compares the tree against master in the same `edit-work.mjs` run with no fixed speed or memory number. No penalty, rule, test limit, or refusal is removed or loosened; 0 track-rule rows added or rewritten.

6. gaps: two small plan fixes needed before launch:
   - **Missing master result / budget row for `incremental-state-rows.mjs`:** The Done line ([T-7738-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7738-plan.md#L114)) asks the worker to run `node trainworld/checks/incremental-state-rows.mjs` "(master's result first)", but master's result is not in the plan (line 3 notes nothing was run). Also, `incremental-state-rows.mjs` is a standing check (not a save check), which the Edit speed budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118-L122) excludes from worker trees. Either drop it from the worker's Done line (the Rust suite already runs `kept_check` and the new whole-sum check on every edit) or record master's result in the plan.
   - **Wrong function name in `wasm/rebuild.rs`:** Lines 57, 74, and 108 of [T-7738-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7738-plan.md#L57) name `rebuild_pieces`, whereas `commit_edit` is actually called in `rebuild_parts` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L1924-L1943); `rebuild_pieces` at `:1918` is a 1-line wrapper).
   - **Checked and ok:** All readers of `total_and_built_cost`, `commit_recorded`, `commit_edit`, `EditResult` cost/rise/charge fields, `Kept::refresh`, and `Service::take_kept` match the plan (trials-only readers of `cost_before`/`cost_after`/`built_before`/`built_after` verified in [costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L113), [world_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world_tests.rs#L83), [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L182)). All Done commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L280-L296) (read directly; running Python is outside this reviewer's read-only command set). Zero new track tests (extends `kept_money_is_what_a_whole_rebuild_gives_after_each_edit` using `rail` in [kept_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept_tests.rs#L16-L41)).

## Goals

- No `GOALS.md` goal id is in T-7738's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L171)).
- goals: none further away — Landing 1 adds no refusal or rollback and changes no track, line, save, or demand behavior ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L55)).

CHECK: PASS WITH FIXES
