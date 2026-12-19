1.
VERDICT: simplest
Storing the pin once on `RunStop::pin` ([runs.rs:35](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L35)) and gating `move_target` on `end_pin` ([platforms.rs:210-295](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L210-L295)), inserting right after a matched Pinned stop in `plan_click`, and swapping node checks for one platform-equality method on exact lines adds no repair step or second copy of state.

2.
edit time ok
`move_target` adds an O(1) `end_pin` check per candidate on one line, `plan_click` does one `insert` instead of running the add search when a Pinned stop matches, and `no_adj` / `add_exact_stop_after` / `drop_stops_where` replace a node comparison with a 3-field platform comparison. No scans, skipped caches, or whole-save work.

3.
derived state: none
`RunStop::pin` is already the single stored source of truth; no new derived fields or caches are added.

4.
visible: as asked
Matches Anita's 12-19 answer (`a-2026-12-19-40` in [asks-log.jsonl:2437](file:///C:/Users/anita/projects/maps/trainworld/notes/asks-log.jsonl#L2437)): clicking another platform of a chosen exact stop never moves it and adds a stop right after it; clicking the old one removes it; same station twice in a row on different platforms is allowed on exact lines; automatic stops still move; normal lines are unchanged; no stop-number dragging.

4b.
limits: ok
No fixed speed or memory numbers. Removes the adjacent-same-station (`StopTwice`) refusal for different platforms on exact lines and explains what it held up (normal-line station lists; exact lines already dedup `stops` in `sync_stops` at [runs.rs:1137](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1137) and group adjacent same-station visits in `own_rows` at [runs.rs:1199-1205](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1199-L1205), and T-7162 allows unrouted commits). New R67 is 30 words (`MAX_WORDS = 30` in [track-rules.mjs:8-10](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8-L10)), one semicolon, no `when/if/unless` conditions.

5.
gaps:
- **`plan_click` insert position for `(b)` and closed ring loops:**
  - In `move_target` branch `(b)` ([platforms.rs:274-287](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L274-L287)), `(0, 0)` is *already* the departing copy in run 0 (its twin in run 1 is the arriving copy at `runs[1].last()`), `(0, last0)` has its departing copy at `(1, 0)` only when `!d.runs[1].is_empty()`, and one-way open lines (`d.runs[1].is_empty()`) or one-way balloons (`was_closed && balloon`) have no `runs[1]`. Inserting "after the end's departing copy in the other run" unconditionally would be wrong for `(0, 0)` and panic when `d.runs[1].is_empty()`. Rule: insert after `(1, 0)` only for `(0, last0)` when `!d.runs[1].is_empty()`, otherwise after `(0, idx)` in run 0.
  - In branch `(a)` on a closed ring loop (`exact_closed(&d.runs[0]) && !balloon`), `leave_copy` ([platforms.rs:102-104](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L102-L104)) skips `(0, 0)` and matches the closing copy `(0, last0)`. Appending after `last0` leaves `runs[0][0]` (`p0`) != `runs[0][last]` (`p1`), breaking `exactRows`'s closing-copy merge ([exactRows.ts:40-43](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/exactRows.ts#L40-L43), which would merge `p1` into row 1). For a closed loop's closing copy `(r, last)` (`last > 0`), insert at index `1` (right after `(r, 0)`).
- **`no_adj` in `plan_click` must gate invariant 2 on `d.exact`:** Step 4 ([platforms.rs:1481-1485](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1481-L1485)) also runs for normal lines when `on_line` is true (e.g. adding the opposite side of a one-way stop). Keep the node comparison when `!d.exact` so normal lines still refuse adjacent stops at the same station.
- **Missed reader / test caller `runs_tests.rs:194`:** `t5416_autofill_promotes_end_and_drop_station_dedups` ([runs_tests.rs:194](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L194)) calls `drop_station(&mut r, |s| s.node != b)`. Adding `exact: bool` breaks it; add `runs_tests.rs` to Readers and Production files (pass `false` there).
- **Sequencing with T-7155 on `share_new_end`:** T-7155 (`taking`, lands before T-7152/T-7162/T-7165) deletes `runs.rs#share_new_end` and already preserves Pinned stops in `runs.rs#share_ends` ([T-7155-plan.md:27-31,50](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7155-plan.md#L27-L31)). Note that `share_new_end` will already be gone once T-7155 lands (keep the `stop_edit_tests.rs` test).
- **Test setup note (`t6017_exact_station_click_pins_and_breaks`, [exact_tests.rs:471-514](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L471-L514)):** Building `exact_id` on the other platforms from the start would also pin `B` on the other platform, losing the premise; instead have `pick_alt` on `exact_id` do the two-click switch (add `alt`, then click old `cur` off).

6.
goals: none further away
T-7165's head tag ([TASKS.md:995](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L995)) names no goal id. Across [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): Track 6 gets truer (chosen exact platforms stay put), Track 8 is neutral (R67 rewritten in place with 0 new rows or "except"/"unless" clauses), and no refusal, rollback, or undone edit is added.

CHECK: PASS WITH FIXES
