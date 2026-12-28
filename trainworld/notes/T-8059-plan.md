# T-8059 plan: a weekend value that isn't stored reads as the weekday one everywhere

Written against master 97a890a23, by reading only; nothing was run. Paths in prose are under `trainworld/sim/src/track/`.

**Wider than the task's wording.** `line_moved` can only go wrong after a second fault: an undo that puts weekend departures back wrongly. Both come from reading a missing weekend value as 0, so this plan fixes both in one landing.

## Is the fault real? Yes
- **The undo (easy to reach).** Setting the last weekend line back to its weekday trains empties the weekend lists.
  - `services_settle` undoes this with `put_phases` alone. `put_at` skips a value of 0 (split 0.5) when the list doesn't reach the line.
  - A line whose weekend offset was 0 and weekday offset wasn't then reads the weekday offset. Its weekend trains leave at other times than before the edit.
- **`line_moved` (rare, follows from that).** If the next edit places that line at 0 again, missing against 0 counts as "not moved". No era is kept, and its weekend trains under way jump once.
- With no such undo, `place_weekend` fills both lists whenever `rest_solved` is on, and a change of `rest_solved` already marks every line as moved.
- T-8020's Helsinki failure (day-99, line 29) is not shown to be this. Leave that task open.

## Simplest model
**Invariant:** a line's four departure values (weekday offset and split, weekend offset and split) are read through one function, where a missing weekend value is the weekday's. While weekends are settled on their own, the weekend lists reach every line; otherwise they are empty.
- **Changing `line_moved` alone is not enough.** `same_rates` uses it to choose which lines an undo records, while `LineRates` would still read 0. The two would disagree, and the undo fault would stay.
- **Storing only the lines with their own weekends** would drop the copies, but it changes placing, saving and loading. It isn't needed for this goal.
- Track rule rows: 0 added, 0 removed.

## Changes
1. **net/service.rs**
   - `LineSchedule` gets the four lists, filled in both `schedule` functions.
   - New `LineSchedule::phases_of` returns the four values with the fallback.
   - The four `Network` getters (`line_phase_of`, `line_split_of`, `line_phase_rest_of`, `line_split_rest_of`) read it, as `trains_of` does.
   - `line_moved` compares `phases_of` on both sides in place of its four separate comparisons.
2. **world.rs, world/history.rs:** both `line_rates_of` functions take `phases` from `phases_of`. Correct the `LineRates` comment about missing tables.
3. **world/history.rs `put_phases`:** put back all weekday values first. Then, if `rest_solved` is off, clear the weekend lists. If it is on, grow both to every line with weekday values and write the recorded weekend ones.
4. **Order:** `put_phases` now reads `rest_solved`, so `put_back_run` and `reslot` (world/load.rs) set it before calling. `services_begin` already does. `services_settle` drops its own clear after `put_phases`.
5. **world/history.rs `services_begin`:** where an undo changes `rest_solved`, note as changed every line that ran its own weekend before or after. Without this, a line whose weekend values equal its weekday ones is no longer recorded, so its weekend trains might not be drawn again.
6. **Linux test, only if it still fails with rustc 1.99.0** (the PC's; the cloud had 1.100.1; report which it was; no change if it passes). Use a comparison that is safe at 0. In `t6565_drawn_crossover_on_running_line_owes_nothing`, compare both `line_summary` pairs by length, then each value within 1e-12 relative. The approval names the failing pair; the second is the same comparison after Construct. All other asserts stay exact.

## Readers (git grep)
| Reader | Missing weekend value today | After |
|---|---|---|
| net/service.rs:76-77 `line_moved` | 0 / 0.5, wrong | `phases_of` |
| world.rs:241 `RunSnap::line_rates_of` | 0 / 0.5, wrong | `phases_of` |
| world/history.rs:1243 `line_rates_of` | 0 / 0.5, wrong | `phases_of` |
| world/history.rs:1286 `put_phases` | grows with 0 / 0.5, wrong | grows with weekday values |
| net/service.rs:773, 777 getters | weekday | `phases_of` |
| net/service.rs:753 `weekend_phase_of`; service/lattice.rs:654; boarding.rs:748; save/blocks/mid.rs:85 | weekday, through the getters | unchanged |
| world/load.rs:889-895 `place_weekend`; save/blocks/mid.rs:101-102 | fill with weekday values | unchanged |
| net/service.rs:480-481 `seed_slots`; world/history.rs:127, 131 `phases`, `set_phases` | touch stored rows or whole lists only | unchanged |
| world/load.rs:424; save/blocks/mid.rs:78 | ask only whether the list is empty | unchanged |

`line_tph_rest`, `line_offset_rest` and `line_hold_rest` have no weekday fallback in the timetable (0 or "not held"), so their comparisons are right.

**From the check, for step 5:** collect the lines that ran their own weekend before `put_rates(&set)` changes the rates, collect them again after
`self.net.rest_solved = solved`, and call `self.svc.note_changed` directly: an undo of weekends alone doesn't pass `settle.rs:302`.

## Tests
No new test functions. Extend `t7314b_weekend_elsewhere_stays` (wasm/scope_tests.rs), using its own `merge_and_apart` fixture:
- **`line_moved`:** with a nonzero weekday offset, a missing weekend entry against a stored copy of the weekday's is not moved; against a stored 0 it is. Master gives the opposite both times.
- **Undo:** give the second merge line a nonzero weekday offset and a weekend offset of 0. Set both weekend lines to the default in one edit, then undo. Every line's four values are as before. By reading, master fails this.
- **Redraw:** give the line apart its own weekend rate, with weekend values equal to nonzero weekday ones. After the same edit and undo it is among the changed lines.

`undo_express_stop_drop_restores_every_lines_departures` must pass unchanged. If the undo check passes on master, stop and report the values.

Done command: `cargo test` in `trainworld/sim`. Run it on untouched master first, on the same machine; a test failing the same way there isn't this task's.

## Deletes
- The four phase comparisons in `line_moved`, and the two copies of the default list in the `line_rates_of` functions.
- `put_at` for weekend offsets and splits, and the separate clear in `services_settle`.
- No old path stays, and the save format is unchanged.

## What the player will see
Undoing a weekend change puts every line's weekend departures back as they were. In the rare case after such an undo, weekend trains under way no longer jump. No new text or controls.

## Not asked for
Nothing visible. The undo fix goes beyond the task's wording and only restores what undo promises. The orchestrator may want one changelog item for it.

## Edit time and derived state
- **Edit time ok.** `line_moved` stays constant work per line. Growing the lists and noting own-weekend lines are each one pass over the lines, only on an undo or restarted run that needs it. Undos record fewer lines than now.
- **Derived state: none new.** The weekday copies already exist; `put_phases` now keeps them complete, as `place_weekend` does.
- **Goals:** no new refusal or rollback; none further away.

## Other trees
In service.rs this touches `LineTables::schedule`, `Network::schedule`, `LineSchedule`, `line_moved` and the four getters. t8017 and t8000 change only `line_tables` there. t7883 and t8034 show no change to service.rs against master. In history.rs, t8000 changes only `find_plan`; t7883 has a one-line change I did not open.

## Production files
trainworld/sim/src/track/net/service.rs#LineSchedule#schedule#phases_of (new)#line_moved#line_phase_of#line_split_of#line_phase_rest_of#line_split_rest_of
trainworld/sim/src/track/world.rs#LineRates#line_rates_of
trainworld/sim/src/track/world/history.rs#line_rates_of#put_phases#put_back_run#services_begin
trainworld/sim/src/track/world/load.rs#reslot
trainworld/sim/src/track/world/settle.rs#services_settle
trainworld/sim/src/track/wasm/scope_tests.rs#t7314b_weekend_elsewhere_stays
trainworld/sim/src/track/wasm/tests/answer_tests.rs#t6565_drawn_crossover_on_running_line_owes_nothing
trainworld/docs/track-and-service.md

## Doc change and estimate
- **Doc:** in track-and-service.md "On weekends" (T-3735), say that a line with no weekend offset or share stored uses its weekday ones, in the timetable, in undo and in finding which lines an edit moved.
- **Estimate:** 45-60 minutes, about 60 changed lines. The nearest figure I have is T-5833's L1a, 58 minutes for 229 lines; the full test run is likely the largest part here.
- **Builder:** Gemini Neon, or whichever worker the cloud machine runs. The design calls are settled above.

VERDICT: simplest
