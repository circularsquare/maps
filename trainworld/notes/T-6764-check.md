VERDICT: simplest
Reusing `line_broken` via a transient `Derived::checked` list and restoring the pre-trial `line_broken` copy in `roll_back` avoids a second per-line store (`Option<Issue>` would touch 62 files) and avoids recomputing `check_line` in `affected_lines`, `rederive_ops`, `check`, and rollback.

2. edit time ok
Removes 9 of 12 `check_line` calls per hover on the Asia trunk and skips rollback's `back_over` scan (`net/derive.rs:338-349`); cloning `line_broken` per trial matches what `dry` already does (`wasm/edits.rs:1258`). No whole-world scan added.

3. derived state: none
`line_broken` is already owned by `derive_with` (`net/derive.rs:347`); `Derived::checked` lives only for one edit pass, and `roll_back` restores the pre-trial `line_broken` snapshot (as `dry` already does at `wasm/edits.rs:1258,1266`).

4. visible: as asked
Only hover and click speed over busy track change (same verdicts, refusals, reasons, I4 intact); no new player text, one changelog item.

4b. limits: ok
The probe stop rule checks the exact algorithmic `check_line` count (3 vs master's 12), treats median ms as a sanity check only, and removes no penalty, rule, or test limit.

5. gaps: `wasm/edits.rs:1263-1266` (`dry`) cannot simply call `roll_back(inv, &saved_flags)` inside its `for inv in ...` loop and delete the post-loop restore line:
- When `dry.undo` has >1 inverse, iteration 1 undoes only the last commit and writes pre-dry `saved_flags` onto an intermediate state, where `roll_back`'s `#[cfg(test)]` assert will fire if an earlier commit changed any line's broken flag.
- When `dry.undo` is empty (e.g. `take_back()` emptied it, explicitly noted at `wasm/edits.rs:1273`), the loop runs 0 times and `line_broken` is never restored if the separate restore line is deleted.
- Fix: in `dry`, unsketch each inverse with `derive_kept` (e.g. `roll_back_many(invs, &saved_flags)`), then write `saved_flags` back and run the test-build assert once after the loop (even when `invs` is empty).
All other readers/callers (`line_broken` writers at `net/derive.rs:347`, `net/store.rs:517`, `wasm/edits.rs:1266`; all 13 `merge_derived` sites; all 4 `self.check` sites; all 7 edit-pass `check_line` sites; `derive_with` and `dry_apply` callers; `scenes::double_line`, `preview_station_pick`, `add_station_as`, `scans::count`/`take_steps`) match master.

6. goal P1 still untrue: station hover is faster on busy trunks, but other big-save edit waits remain (e.g. 15 s blueprint delay and 5-6 s pause wait on North America); held by T-6766, T-6767 (and other open `{goal:P1}` tasks).
goals: none further away

CHECK: PASS WITH FIXES
