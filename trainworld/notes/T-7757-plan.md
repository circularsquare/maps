# T-7757 plan: opening an old save stops copying every line's trains per hour

Worth doing. Three things differ from the task's text:
- There are **eight** copies, not seven (`route_broken_lines` got one on 2026-12-25, 353392551).
- One step still needs its rates kept: `one_way_old_loops`. It keeps them itself, for the loops it sets One way and no other line.
- The test the task describes shows nothing with "four or five schedule rows" on the loop. It needs a loop with **3 rows of its own in a game of 5** (below).

Written by reading only, against master e1cc0e054 and tree t7864. Paths are under `trainworld/sim/src/track/`.

**Order: T-7864 lands first, then this.** In `world/load.rs` it changes only `drop_no_track_stops`, and it moves `CycleInput::apply_runs` to the new `ring.rs`. The eight copies, `settle_lines` and `has_exact_blank` are the same in both trees. T-7694 is in other files (params.rs and the app), so either order works.

## 1. The model

**Invariant: storing a line again with the same service keeps its rates, so a load step copies no line's rates. The only step that changes a line's service, `one_way_old_loops`, keeps the rates of the lines it changes.**

Why it holds:
- `write_line_with_service` (net/edit.rs) writes `line_tph` from the rows only when `LineData::same_service` is false. `same_service` ignores stops, route, runs, waypoints and platforms. It compares `one_way` and `loop_kind`. This is newer than most of the copies.
- Trains and automatic counts come back from `line_data` as they were. Storing a line doesn't touch its phases, splits or end places.
- Nothing between a copy and its restore writes rates any other way. The writers are the schedule edits, the solve, the departure placing, the retime and the save decode, and in these steps all of them run before or after.

Why nothing simpler works:
- Deleting all eight with no fix breaks one case: a one-way loop where two of the slots it works read one row. Written back from its rows, the later slots take the first one's rate.
- Making `same_service` ignore `one_way` and `loop_kind` would change player edits (One way, closing a loop): `world/ops.rs` and `world/history.rs` use it to decide what an edit settles and undoes.
- Having `write_line` compare only the schedule given is the neatest rule, but it changes trains per hour after a One way edit in a game with mixed rows. That is not "opens the same".

One case is left, and it is accepted. A loop saved with no route and no loop kind gets its kind when the load routes it, so its rates come from its rows. It ran nothing in the save, and other load steps already do this to it on master. Section 9's comparison would show any.

Track-rule rows: 0 added, 0 removed.

## 2. Changes

- `wasm/mend.rs`: delete `SavedFleet` with `of` and `restore`, and its use in `mend_old_cycles`, `build_old_returns`, `relay_load_lines`, `route_broken_lines` and `one_way_old_loops`.
- `wasm/mend.rs#one_way_old_loops`: in the loop that stores the lines, take that line's `line_tph` before `set_line` and put it back after it. Its weekend rates need nothing: storing a line never writes `line_tph_rest`. One comment says why: One way is a change of service, and the rows can't hold rates that differ by slot.
- `world/load.rs#merge_old_stations`, `loops.rs#lay_old_loops`, `passing.rs#lay_old_passing`: delete the `rates` copy, the loop that puts it back and the comments about it, including the sentence in each doc comment.
- `world/load.rs#settle_lines`: one block instead of two for stop-by-stop (exact) lines the load can't vouch for. It sits inside the `!invariant_line(l)` branch. A line with no route is never an `invariant_line`, and the open-line block between the two skips exact lines, so the order of work doesn't change. The block:
  - takes the line's data and works out whether `sync_stops` would change its stop list (only where it has no route) or `fill_exact_blanks` would fill a platform;
  - if either would, stores the line once. `set_line` does both jobs itself;
  - only where the stop list changed, looks for a route as today and sets `line_broken` from the result. **Keep that condition.** Searching for every exact line without a route could start a line that stood still in the save.
  - then asks `invariant_line` again, and skips the rest only if it is still false. On master an exact line this block gives a route goes on to the platform settling and the `stops_off_path` step below, and it must still do so.
- `runs.rs`: delete `has_exact_blank`. `fill_exact_blanks` already returns whether it filled anything.
- `settle_lines` returns nothing: its one caller drops the answer. `any` goes with it.

Stop rule: if a test or held save differs from master's result in the same run, stop and report the save, the line and the step. Never put a copy back to make it pass.

## 3. Readers

```
SavedFleet      wasm/mend.rs:25,35,36 (def); :98 mend_old_cycles; :150 one_way_old_loops; :175 build_old_returns; :280 relay_load_lines; :314 route_broken_lines
rates copy      world/load.rs merge_old_stations (:587-589, :638, :653); loops.rs:657-658, :672-676; passing.rs:256, :293-297
settle_lines    world/load.rs:478 (def); :383 settle_net_of (drops the answer)
settle_net_of   world/load.rs:379 (def); :375; wasm/mend.rs:197
has_exact_blank runs.rs:29 (def); world/load.rs:536
```
One owner afterwards: `write_line_with_service` decides whether a stored line keeps its rates.

Docs: track-and-service.md:892 ("its lines keeping their rates"), :1109, :1302 and architecture.md:879 stay true. Change one only if it says the rates are put back.

## 4. Deletes

- `SavedFleet`, `SavedFleet::of`, `SavedFleet::restore` (wasm/mend.rs)
- the three `rates` copies (world/load.rs, loops.rs, passing.rs)
- the second exact-line block and the `any` result of `settle_lines` (world/load.rs)
- `has_exact_blank` (runs.rs)

## 5. What the player will see

Nothing. Old saves open with the same lines, trains and rates.

Not asked for: none.

## 6. Edit time

No edit or preview path changes. Opening a save does less: up to eight copies of every line's figures go.

## 7. Derived state

None.

## 8. Production files

- `trainworld/sim/src/track/wasm/mend.rs#SavedFleet#mend_old_cycles#one_way_old_loops#build_old_returns#relay_load_lines#route_broken_lines`
- `trainworld/sim/src/track/world/load.rs#merge_old_stations#settle_lines`
- `trainworld/sim/src/track/loops.rs#lay_old_loops`
- `trainworld/sim/src/track/passing.rs#lay_old_passing`
- `trainworld/sim/src/track/runs.rs#has_exact_blank`
- `trainworld/sim/src/track/wasm/loop_way_tests.rs#t7553_a_04_loop_on_one_way_track_loads_one_way`

## 9. Tests and done

**Step 1, before any deletion: the test.** Extend `t7553_a_04_loop_on_one_way_track_loads_one_way` (wasm/loop_way_tests.rs), which E26's row names, so no unnamed track test is added.
- Shape: its own `triangle()` loop on one-way track, `line_back` none, the game set to 5 rows (`set_game_periods(5)`), then the loop given 3 rows of its own and rates that differ by slot. Copy how `t4690_a_path_edit_keeps_rates_by_slot` (slot_tests.rs) sets those.
- Call `one_way_old_loops()` directly. A whole `load` works the rates out again afterwards, which could hide the fault.
- It must show: the loop is One way, and its `line_tph` equals the one from before the call, bit for bit.
- **On master it passes** (by reading: `SavedFleet` puts them back). With the copies deleted and the two kept lines left out, it must **fail**: slots that share a row take one rate. Run it once that way to prove it can fail, then add the two lines. If it doesn't fail in 2 runs, stop and report the rates before and after and the loop's rows.
- A loop with 5 rows of its own shows nothing: each slot then has its own row.

**Step 2: the existing tests** that cover the merged exact block, unchanged: `t7155_reload_syncs_and_routes_unjoined_line` (use T-7864's expected stops), `t7152_exact_unrouted_add_after_side2_fills_one_platform`, `t7152_exact_toggle_unrouted_and_stop_passed`, and the ignored `t7152_tashkent_load_fills_blank_exact_stop` and `t6299_old_save_end_without_room_runs` on their saves.

**Step 3: all 41 held saves.** `held-saves.mjs` compares track length, stops and routes. It does **not** compare trains per hour, so it can't judge this change alone. Add a one-off script in the builder's scratch folder (not in checks/): open each held save with master's WASM and with the tree's, save it again from each, and compare the bytes. Open and extract the way `held-saves.mjs` does. Print each save as it finishes. Expected: 41 equal. Any difference: stop, report the save, line and field.

**Master's result first.** This plan was made by reading, so it has no master figures for the two checks. Before the first edit, run `gates.mjs` in the fresh tree, and `held-saves.mjs --new` with the main tree's `app/src/wasm/track`. The tree must do no worse: a failure master has too isn't this task's.

Commands:
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs
```

Rule rows: none new. Goals: "Old saves keep their lines running" (Saves 1) stays as true as now. No refusal or rollback added.

## 10. Size, builder, time

- Production lines: about 95 out, about 12 in. Tests: about 15 in.
- Builder: Opus. The change is mechanical, but a wrong result in an old save would be quiet. Gemini Neon is fine if the orchestrator reads the byte comparison.
- About 60 minutes, of which about 20 are the full Rust run and the two passes over the held saves. This is an estimate: the landings ledger has line counts for similar deletions (T-7749, T-7752) but no build times.
- Overlap: T-7758 and T-7782 touch load.rs later. If the frozen-converter idea (notes/T-7745-b.md) is chosen first, this task isn't needed.

VERDICT: simplest
