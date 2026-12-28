# T-6613 plan: moved trains reset and hold their limits on the right day

For the cloud builder (plain cargo, Rust tests only), after T-8059 and T-8028 are in. Paths are under `trainworld/sim/src/track/` unless given in full.
Planned from reading; nothing was run.

## T-6613, moved trains on the right day: build

The findings, quoted from `t6569-code2.md`, since the cloud can't read `artifacts/`:
> 1. **a player's move held at its limit still depends on eras and the calendar.** (`move_train.rs:375`, `:96`) `clamped` picks its day with `ref_day_row` and reads the room there with the real calendar. The result goes into `moves_of`, which the pass reads and keys. Example: a line with its own weekend trains is edited late in a game, and its reference day is a holiday. `move_range` can find no such train, so the move runs unclamped and its neighbours are spaced against that.
>
> 2. **one shared holiday case isn't exact.** (`service/lattice.rs:660`) It happens when no line runs its own weekend rates, but one line has a held weekend offset. That line carries its calendar; the others return early without one, even if they have moves. On a weekday holiday the first line runs weekend moves and its neighbours run weekday moves, so some pairs can be under 90 s.

**All three faults are still there**

| Fault | Where today | Why |
|---|---|---|
| Limit not applied on a holiday | `move_train.rs:419-427` | `move_dep` finds the train as if the day were the move's kind. `move_range` then reads the real calendar, finds no train, and `Err` returns the seconds unclamped. |
| Reset leaves the partner moved | `move_train.rs:365-377` | Reset goes through `move_range` and `move_op`. Any refusal skips the partner: no train that day, a holiday (`group`, :210), the partner's old pattern before a recent edit (:223), or the 90 s gap (:312). |
| Pairs under 90 s on a holiday | `service/lattice.rs:687` | The early return gives a line with moves no calendar, so it runs weekday moves on the holiday. |

### Simplest model
**Invariant: a move belongs to a train on its own kind of day, and is read there, whatever date it is.**
- **Reset needs no date or range.** It only takes moves away, so asking whether each train may step back is the wrong question. `train_at` and `partners` already name trains from the weekday pattern alone.
- **Nothing simpler works for the limit.** Choosing a reference day that isn't a holiday would need a search that can fail within the calendar's 12 days.
- **Track rule rows:** 0 added, 0 removed.

### Changes
1. **`service.rs`**
   - `line_window_as` takes an optional kind of day and passes it to `run_deps_with`, which already accepts one.
   - New `line_trips_on` gives a line's trips with every day of that kind. `line_trips` is the same call with none.
2. **`move_train.rs`, `move_range` and `clamped`**
   - The body of `move_range` moves into a private `range_on` with an optional kind of day. It uses that kind for both trip reads and for the player's current seconds.
   - `move_range` passes none, so the player's arrows don't change. `clamped` passes the move's own kind.
   - Keep `ref_day_row` in `clamped`: its day is after the last edit, so old patterns and live shifts stay out.
3. **`move_train.rs`, `reset_moves_op`**
   - For each of the line's own weekday moves, get its train with `train_at` and its `partners`.
   - Take away a partner line's player move when `train_at` puts that move on one of those partners. Skip exact daily lines, as now.
   - Then clear the line's own player moves, as now.
   - A partner the player had also moved on its own goes back to its pattern too, as today.
   - Work out each partner line's trains once, not once per move.
4. **`service/lattice.rs`, `lattice`:** a line with moves carries its calendar at the early return too. Use one expression for both returns.
5. **`service.rs`, `set_cal`:** when `noted` is false, still note changed lines that have moves, since their departures now read the calendar.
   - Don't use "some line has a held weekend offset" as the condition in step 4. One line's offset would then change other lines' departures without marking them changed.
6. **`trainworld/docs/track-and-service.md`, "Moved trains":** seconds are clamped to the room on a day of the move's own kind. Reset takes a partner's move away without asking for room.

### Settled after the check (12-27)
- **Step 3, weekday moves only:** `train_at` always reads the weekday pattern. So the outer loop takes only the line's moves of kind `Own` with row `WEEKDAYS`, and a
  partner's move counts only with row `WEEKDAYS` and kind `Own` or `With`. Otherwise a reset on one line deletes a weekend move at the same time of day on the other.
  Put that case into the reset test: a weekend move on the partner line stays.
- **Step 5:** the condition in `set_cal` is the lattice's own, `self.moves.get(l as usize).is_some_and(|m| !m.is_empty())` (so `Gap` and `Auto` moves count too), not
  `stored_moves`.

### Readers, from a search

| Thing | Readers | Owner |
|---|---|---|
| `line_window_as` | service.rs:1491, :1511, :1519 | service.rs |
| `move_range` | move_train.rs:225, :233 stay. :367 goes. :423 uses `range_on`. Tests: daily.rs:971, gap_pass_tests.rs, move_train/tests.rs, timing/tests.rs, wasm/move_tests.rs | move_train.rs |
| `reset_moves_op` | wasm/schedule.rs:194 | move_train.rs |
| `ref_day_row` | service.rs:1107, :1127, :1182; world/load.rs:1085; move_train.rs:422 stay. :366 goes. | service.rs |
| `train_at`, `partners` | move_train.rs:213, :214, and now reset | service.rs |
| `set_cal` | wasm/boarding.rs:50, gap_pass_tests.rs:725, :748, tests.rs:1726, :1731 | service.rs |
| The lattice's calendar | lattice.rs:136, :142, :426; service/tripkey.rs:45-46. `timing_key` leaves it out. | lattice.rs |

### Tests
Extend three existing tests. Add no new test functions, because a landing can't raise the number of track tests that no rule names.

- **Limit:** `stored_seconds_run_clamped_and_a_move_with_no_train_waits`, on its `corridor(3)`.
  - Give the count line 50% weekends and assert `rest_on`.
  - Make an edit at day 3,684 with `before_edit` and `note_changes`. Make days 3,684 to 3,695 holidays, as `gap_moves_do_not_depend_on_calendar` does.
  - A stored 500 s move must run at the same limit as with no calendar. Master should run 500 s.
- **Reset:** `a_local_moves_the_express_timed_behind_it`.
  - Give both lines 50% weekends. Assert `rest_on` on both and that the pair is still timed.
  - Move a local 30 s with an edit at day 3,684, under the same holidays, then reset.
  - Neither line has a player move left, and one undo brings both back. Master should leave the express's move.
  - If the weekend share doesn't take, set headways with `Op::AutoTrains`, as `own_weekends_run_the_slot_timetable` does.
- **Holiday gap:** `weekend_gaps_are_worked_out_against_the_weekends_trains`, with a fresh `eleven_and_fourteen` world.
  - Hold a weekend offset on the 11-minute line only, turn the gap on, and make day 2 a holiday for both lines.
  - The least gap on day 2 (`stop_deps`) is at least 90 s. Master should be under.

If a shape doesn't fail on master within 2 runs, stop and report the shape needed. `moved_trains_reset_in_one_edit_and_a_weekend_move_is_the_weekends_only` and `gap_moves_do_not_depend_on_calendar` must pass unchanged.

**Done command:** `cargo test` in `trainworld/sim`, run first on the untouched base on the same machine. A test that fails the same way there isn't this task's.

### T-8028 and T-8059
- **T-8028:** T-6613 builds on none of its lines.
  - Its code change is in `timing.rs`: `floor`, now told which lines were searched, and the shared `end_gaps`. The rest is tests and docs. `move_train.rs` and the functions edited here sit at the same lines in both trees.
  - **Wait for it anyway,** since it is about to land. Its `floor` puts more late trains on the average timetable, and `partners` leaves those out, so the reset test should run on that behavior.
- **T-8059:** by its plan it edits `net/service.rs`, `world.rs`, `world/history.rs`, `world/load.rs` and `world/settle.rs`. None is edited here. Start from master once both are in.

## Deletes
- In `reset_moves_op`: the reference day, the range, the step back through `move_op`, and the comparison of its lists.
- In `clamped`: the read through the real calendar.
- No old path stays, and the save format is unchanged.

## What the player will see
"Reset moved trains" also puts back the trains that moved with them, even just after an edit or around a holiday. A train moved too far for its room stays at its limit around holidays. On a public holiday, a line's trains run their weekend moves, as the docs already say, and no longer their weekday ones.

Suggested changelog item, which the orchestrator adds at landing: "resetting a line's moved trains also puts back the trains timed with them".

## Not asked for
- If a moved train and its partner are no longer timed together (after a later edit, say), Reset still leaves the partner moved. This is true today, and T-8028 may make it a little more common. Should each partner's move remember which train it came from? It needs a save change, so I'd leave it until someone reports it.

## Edit time, derived state, goals
- **Edit time ok.** `clamped` reads the same trips as now. The lattice change is constant work per line. `set_cal` runs when the calendar is sent, not per edit. Reset is one button press and does less than before.
- **Derived state: none new.** Step 5 covers the one reader that must hear of a calendar change.
- **Goals:** no new refusal or rollback, and none further away.

## Production files

- `trainworld/sim/src/track/move_train.rs#*`
- `trainworld/sim/src/track/service.rs#*`
- `trainworld/sim/src/track/service/lattice.rs#lattice`
- `trainworld/sim/src/track/move_train/tests.rs`
- `trainworld/sim/src/track/gap_pass_tests.rs`
- `trainworld/docs/track-and-service.md`

## Estimate
- **About 45 minutes:** roughly 50 lines of code and 60 of test. Similar landings were T-6569 (60 lines added, 37 removed) and T-7412 (13 and 10). `landings.jsonl` gives no minutes for them, so the time is a guess from size.
- **Builder:** the cloud worker, or Gemini Neon. The design calls are settled above.

VERDICT: simplest
