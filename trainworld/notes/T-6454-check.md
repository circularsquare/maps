VERDICT: simplest
L1 is a single `#[ignore]` test in [scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs) plus results in `trainworld/notes/T-6454.md`, calling existing entry points (`toggle_stop`, `order_table::with_order`, `dry`, `run`) with no production changes and nothing stored or repaired.

2. edit time ok
No production code changes; only an `#[ignore]` native test is added.

3. derived state: none
No production state is added or modified.

4. visible: as asked
Test-only measuring landing; nothing changes for the player.

4b. limits: ok
Both L1 stop rules compare parts within the same run (rest vs biggest named part; boblovespi train work vs NYC train work), and follow-up stop rules compare tree vs master back to back in one session. No penalty, rule, or test limit is removed.

5. gaps: four small fixes for the probe and done command (nothing moved/deleted; all 10 Readers table rows and `edit_bench.mjs` stop selection match master):
- **`gap_on` is `false` in `#[test]`:** [load.rs:17](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L17) initializes `gap_on: !cfg!(test)`. In [gap_pass.rs:434](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L434), [gap_pass.rs:486](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L486), [gap_pass.rs:590](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L590), and [auto.rs:362](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L362), `!self.gap_on` skips the entire shared-track gap pass. In the browser (`edit_bench`), `gap_on` is `true`. Set `a.w.gap_on = true` (and warm `gap_cache` once before timing, as load does in production) so boblovespi's interlined gap pass isn't omitted from `whole` and `train work`.
- **`HopTable` searches unreadable when dropped:** Plan line 62 asks `whole` to print `HopTable` searches, but `HopTable.searches` ([order_table.rs:26](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L26), [order_table.rs:135](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L135)) lives on `a.w.order_table`, which `note_model_change` sets to `None` whenever the dirty set has any edge or node ([kept.rs:489-490](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L489-L490)). Print `a.w.order_table.as_ref().map(|t| t.searches)` (showing `None` if dropped), or add a `#[cfg(test)]` counter in `order_table.rs` if the exact count after a drop is needed.
- **Done command `--save` path from a worktree:** [agent_cargo.py:876-881](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L876-L881) resolves `--save` via `Path(value).resolve()` against CWD and checks `shared` against `twpaths.scratch(TREE).parent` (`<maps>/artifacts/trainworld/scratch`). From a worker worktree (`.tw-trees/<name>`), the relative path `artifacts/trainworld/scratch/t6238/fetched/...` points inside `.tw-trees/<name>` instead of `<maps>/artifacts/...`; pass the path from `<maps>` (e.g. `../../artifacts/trainworld/scratch/t6238/fetched/trainsworld-new-york-boblovespi-day-511.save` or the absolute path).
- **Test-only invariants & add-back setup:** [invariants.rs:40](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L40) defaults `ON` to `cfg!(test)` (running `test_lines_clean` on edits and full `line_breaks` on every `Drop` in [invariants_tests.rs:27-36](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants_tests.rs#L27-L36), [invariants_tests.rs:55-72](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants_tests.rs#L55-L72)); call `a.allow_invariant_breaks()` if boblovespi's save has pre-existing breaks or to avoid test-only edit overhead. Also spell out that each add-back repeat removes the stop (untimed) on its fresh `load_real` before timing the add-back / `Op::Line`.

CHECK: PASS WITH FIXES
