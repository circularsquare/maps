1. Simplest model: each fix removes or reuses existing machinery (`reset_moves_op` drops `ref_day_row`/`move_range`/`move_op` for `train_at`+`partners`; `clamped` reuses `run_deps_with`'s existing `row: Option<usize>` in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1264-L1275); `lattice` unifies the `cal` check in [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L687-L698)), with no old path or save change kept.
VERDICT: simplest
rule: a moved train belongs to its kind of day (weekday or weekend/holiday), stays within that day's room, and resetting a line's moved trains resets its timed partners too; exceptions: a partner no longer timed with it after a later edit stays moved (keep — remembering origin would need a save change); exact daily lines don't move as partners (keep — they use explicit departure lists).

2. edit time ok
   - `clamped` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L419-L427)) reads the same single-day window as today; `reset_moves_op` runs on one button press and does less work than today; `lattice` ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L687-L698)) adds one O(1) `self.moves.get(l)` check; `set_cal` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1056-L1071)) runs on day rollover/load, not on edits.

3. derived state: none
   - No new cache, table, or copy; Step 5 keeps existing `Service::note_changed` accurate for lines with moves when `set_cal` runs with `noted == false` ([wasm/boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/boarding.rs#L50)).

4. visible: as asked
   - Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L145-L147) and what [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2394-L2395) already states; no new UI or text.

5. limits: ok
   - No fixed speed/memory stop rules; no penalties, limits, or refusals loosened; 0 track rule rows added or rewritten.

6. gaps:
   - **Fix 1 (Step 3, partner weekend moves):** `train_at` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1138-L1142)) always queries `WEEKDAYS`. Step 3 ([T-6613-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6613-plan.md#L35-L40)) must filter partner moves to `m.row == WEEKDAYS as u8` (and `matches!(m.kind, MoveKind::Own | MoveKind::With)`) before matching with `train_at`, otherwise resetting a line deletes an unrelated weekend move on the partner line at the same time of day. Also filter the outer loop on `line` to `m.kind == MoveKind::Own && m.row == WEEKDAYS as u8`.
   - **Fix 2 (Step 5, `set_cal`):** specify checking `self.moves.get(l as usize).is_some_and(|m| !m.is_empty())` (same as `lattice.rs`, including `Gap`/`Auto` moves), not `stored_moves`.
   - **Minor (done command):** `cargo test` is right for the cloud builder, but [T-6613-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6613-plan.md#L113) also mentions "or Gemini Neon"; [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L22) refuses raw `cargo` for local workers (use `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` if run locally).
   - Readers, existing test names (`move_train/tests.rs:264`, `:315`, `gap_pass_tests.rs:502`, `:706`, `wasm/move_tests.rs:160`), 0 new test functions, and the 2-run stop rule all check out.

## Goals
- No goal id in T-6613's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L145)).
- goals: none further away (no new refusal, rollback, or regression against any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

## Extra questions

1. **Do the three faults exist today, can a player reach them, and what do they see?**
   - **`clamped` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L419-L427)):** **Yes.** `move_dep` ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L358-L372)) forces `Cal::all(day, m.row)`, then `move_range` reads `line_trips` with the real calendar. On a holiday (or Fri-Sat country) after an edit, `move_range` can return `Err(NoTrain)` (leaving `m.secs` unclamped) or clamp against the wrong day's moves. Reachable (rare): a player moves a train on a line with custom weekends, then makes an edit shrinking its room just before a holiday; the train runs past its limit until the era/holiday passes, and the 90 s gap pass spaces neighbours against the unclamped time.
   - **`reset_moves_op` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L353-L381)):** **Yes.** It resets partners by calling `move_range` + `move_op` on `line`'s `ref_day_row`. Any skip/refusal leaves the partner moved while line 378 still clears `line`: a holiday (`group` [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L210)), a partner edited more recently than `line` (so `line`'s `ref_day_row` lands in the partner's old era at `:223`), or a range/gap refusal on stepping back (`:296`, `:312` when partner's `rg.now != r.now`). Easily reachable: move a local (which moves its timed express), edit the express or hit a holiday, click Reset on the local; the local clears, but the express stays shifted with a non-zero moved-train count.
   - **`lattice` early return ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L687-L689)):** **Yes.** When `!net.rest_solved && !net.any_offset_rest(l)`, the line returns with `Cal::NONE` even if `self.moves[l]` is non-empty. Reachable: in a save with no custom weekend rates, any line with moves runs its weekday moves on a public holiday instead of its weekend moves; if one line has a held weekend offset and its shared-track neighbour does not, the two mix weekend and weekday moves on a weekday holiday and can leave a shared platform under 90 s apart.

2. **Step 3: can Reset take away a move the player set on purpose on a partner line unrelated to this line's trains?**
   - **Yes, in two ways:**
     - **Bug in Step 3 as written:** without checking `m.row == WEEKDAYS as u8` on the partner line's moves, `train_at` matches a **weekend** move on the partner line at the same time of day and deletes it, even though weekend trains are never timed partners. (Fix 1 above.)
     - **Same weekday train moved on its own (`MoveKind::Own`):** if the player moved the partner train independently (e.g. +60 s `Own`) and it is currently timed with `line`'s own moved weekday train, Step 3 deletes that `Own` move. This matches today's behavior ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L373) drops any partner move whose seconds changed via `moves.contains(x)`). Other trains on the partner line (not in `partners(me)`) are untouched.

3. **Steps 4 and 5: effect on cached timetable keys and edit time on a big network:**
   - **`gap_cache` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L959-L968)), `timing_keys` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L217-L227)), `LineSvc::timed` ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L47-L49)), and `span_key` ([span.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/span.rs#L299-L335)):** none of them read `lat.cal`, so **zero** effect.
   - **`TripMemo` ([tripkey.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/tripkey.rs#L45-L48), [trip_memo.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trip_memo.rs#L48)):** `trips_key` hashes `cal.day0` and `cal.rows`. On an edit, `self.cal` does not change, so **zero** extra misses or edit time. On a big save that already has any line with custom weekend rates (`net.rest_solved == true`), line 687 is already skipped on master so Steps 4–5 change nothing at all. Only when `!net.rest_solved` do lines with moves (including `Gap` moves) newly invalidate their 3 kept `TripMemo` hours once per game day when `syncRows` ([clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L96-L112)) advances `day0` inside a holiday window, and get noted by `set_cal` when a holiday enters/leaves that 10-day window.

4. **Full ~110-line plan vs. reset-only?**
   - **Build the full plan** (with Fix 1 & Fix 2). Reset alone is ~20 lines of code + ~15 of test, while the other two fixes add only ~20 lines of code total (~15 for `clamped`, ~5 for `lattice`+`set_cal`) and ~45 of test, share one invariant, have zero edit-time cost, and close T-6613 cleanly in one cloud run instead of leaving a ~20-line follow-up task.

5. **Does T-8059's branch (`origin/claude/exciting-mccarthy-omjkke`) touch anything here?**
   - **No code overlap.** T-8059 changes `net/service.rs`, `world.rs`, `world/history.rs`, `world/load.rs`, `world/settle.rs`, `wasm/scope_tests.rs`, and `wasm/tests/answer_tests.rs` — none of T-6613's Rust files. Both edit [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md), in separate sections (~25 lines apart: "On weekends" vs. "Moved trains").

CHECK: PASS WITH FIXES
