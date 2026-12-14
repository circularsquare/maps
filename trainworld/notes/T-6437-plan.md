# T-6437 plan: lengthening a platform moves the automatic crossovers in its way

Written 12-13 against master 182f1b096 (T-6340 85321a532 and T-6410 f2f6a5d16 landed). Read-only: nothing was run.
Paths are under `trainworld/sim/src/track/` unless they say otherwise.

## Cause
- Lengthening already moves an automatic crossover in the way (E32): `lengthen_op` (wasm/stations.rs) asks
  `reached_turnbacks` for the crossovers at the junction the longer platform reaches, drops them, re-lays the
  affected lines (`lay_line`, the shared turnback search) and then resizes. A crossover counts only when
  `is_auto_turnback` (wasm/crossovers.rs) finds it in `placed_turnbacks`. Anything else at that node stays a junction,
  and `check_anchor` -> `room_issue` (net/stations.rs) refuses with "The platform would reach a junction."
- Until T-6340 (12-13 08:30) a save marked only **unbuilt** automatic crossovers (save bit 9: `TrackApi::save` filtered
  `is_blueprint_turnback`, and decode dropped built ones). Leaving Edit stops on built track builds them
  (`finalize_line_crossovers`), so after any reload every built automatic crossover came back unmarked, the same as
  one the player drew. T-6340 fixed the writer but bumped no level, so what was lost stays lost.
- Her Niigata world started 12-12 (`trainsworld-niigata-day-1.save` 12-12 18:24; day 5 at 12-13 10:19, header level
  93). Its turnback crossovers were built before T-6340, so they now load as player crossovers. `reached_turnbacks`
  skips them, and where no other automatic crossover is marked `can_move_turnbacks` is false and the move is never tried.
- Why 11 cars works: the turnback sits just over one car past the 10-car platform (turnout clearance), so +1 car still
  fits and +2 reaches its first node. Middle stations hit it too: a line extended past its old end leaves the old
  built turnback behind (cleanup removes only unbuilt ones, `sketch_cleanup_turnbacks`).
- On a build without T-6340 (the published 0.5.0.1 beta), built automatic crossovers never moved at all.
- So the brief's second guess is right in effect: her crossovers count as junctions because the game no longer knows
  they are its own. The refusal does not come before the move step, and the reach check already lets automatic
  crossovers through.
- Not fully proven: I could not decode her save. Step 1 checks it before any code.

## Simplest model and invariant
- **Invariant:** a crossover the game laid stays automatic for its whole life, through Construct, undo and every save.
  A save from before this landing's level lost that for built crossovers, so a load below that level counts every
  built crossover as automatic.
- Then E32 does the rest unchanged. A lengthen that reaches the game's crossover re-lays it with the shared turnback
  placement. A crossover the player drew in a new save, Terminal scissors (`users.scissors`) and a real junction
  still stop it.
- **Why nothing simpler works:** reordering the refusal or exempting crossovers from the reach check doesn't help: the
  check already exempts automatic ones, and what is missing is the fact itself. Storing the mark on the piece (an
  EdgeData flag) instead of in `placed_turnbacks` would be "store once", but it recovers nothing from old saves.
  T-6340-diag2 kept `placed_turnbacks` as the owner on purpose. Its key (piece id, end id) already survives undo and
  redo: entries are never removed, and end ids are never reused. So no storage change.
- **Old saves can't be told apart:** drawn and automatic crossovers have the same piece data (`crossover_single_data`,
  same joins, same day stamp). The only rule that fixes her save is the broad one below. Its side effect, drawn
  crossovers in old saves also moving, is the "Not asked for" question, and **this landing waits for her yes**.

## Steps
1. **Probe her save first (stop rule).** The orchestrator copies `C:\Users\anita\Downloads\trainsworld-niigata-day-5.save`
   to `artifacts/trainworld/scratch/t6437/` and lists it under "Her saves" in docs/test-scenes.md. An `#[ignore]` test
   `t6437_her_niigata_save_lengthens` loads it with `mend::mend_tests::load_real` and prints the count of live built
   crossover singles (`Network::is_crossover_single` and `edge_built`) and how many `is_auto_turnback` finds.
   **If any built one is already automatic, or there are none, stop and report**: the cause is something else.
2. **save.rs:** new `AUTO_MARKS_LEVEL`, the level this landing's file makes, with `const _: () = assert!(LEVEL >= AUTO_MARKS_LEVEL)`
   beside `LEGACY_LEVEL`'s. New file `trainworld/sim/save-levels/T-6437.level`: "T-6437: save bit 9 marks built
   automatic crossovers too; below this level a load counts every built crossover as automatic." No new block.
3. **wasm/saves.rs `load`:** where `placed_turnbacks` is filled from `net.auto_turnbacks`, at `level < AUTO_MARKS_LEVEL`
   also add every live built piece that `is_crossover_single` accepts, with `reconstruct_turnback_record`, the same as
   marked ones. One loop over the pieces, once per load.
4. **Tests,** in wasm/tests/reach_tests.rs, built the player's way (see Fixtures):
   - `t6437_old_save_built_crossover_moves`: `terminus_line(true)` with the End station island (`TEMPLATE_ISLAND`),
     then `finalize_line_crossovers`. Write the network with `save::encode_with_auto(&net, &[])` (built ones unmarked,
     as before T-6340) and load it into a fresh API with `set_load_level(AUTO_MARKS_LEVEL - 1)` and `set_fleet`, as
     the t6340 test's `reload` does. Lengthening End from 100 to 340 succeeds, the line's crossovers are all past
     344 m and automatic, `runs_join` holds, and the charge matches `platform_cost`. The same bytes loaded at `LEVEL`
     still refuse with `Junction`: unmarked means drawn there.
   - `t6437_middle_station_drops_the_old_turnback`: a double line with island stations A, B, C. The line first runs
     A-B and is finalized (a built turnback past B), then runs A-B-C and is finalized again. Lengthening B by 2 cars
     succeeds, the old turnback near B is gone, the line runs, and nothing is charged for a crossover nobody uses
     (the rise plus removed value is 0, `replacement_charge`). This runs master's path for a station that isn't an end.
5. **Docs:**
   - docs/track-rules.md E32: add "In a save from before T-6437's level, every built crossover counts as automatic",
     `wasm/saves.rs load` in Code, and both tests in Check.
   - docs/track-and-service.md, the lengthening paragraph (about line 100): the same sentence.
   - DECISIONS.md, Track: the old-save call and her answer.

## Deletes
- None. (The step 1 probe stays as the ignored test on her save. It is the fixture for this bug.)

## Readers, from a search
- **`is_auto_turnback`** (wasm/crossovers.rs:1457), owner `TrackApi.placed_turnbacks` (wasm.rs:100):
  wasm/crossovers.rs:1454 (`is_blueprint_turnback`), wasm/saves.rs:397 (`auto_xos`, the save writer),
  wasm/stations.rs:1503 (`reached_turnbacks`), wasm/turns.rs:168 (`crossover_users`). Each now sees old built
  crossovers. The save writer then marks them, so the next save is at the new level and stays right.
- **`is_blueprint_turnback`** (built pieces excluded, so unchanged): wasm/crossovers.rs:1790, :1982, :2363, :2380;
  wasm/turns.rs:202, :821.
- **`can_move_turnbacks`** (wasm/turns.rs:159): wasm/stations.rs:1528 (`lengthen_op`), :1899 (`platform_cost`).
- **`placed_turnbacks` writers:** wasm/crossovers.rs:1771, :2317; wasm/stations.rs:1305; wasm/upgrades.rs:75;
  wasm/saves.rs:245-251 (the fill this changes); wasm/world_data.rs:50; wasm/edits.rs:1223, :1230 (trial
  save and restore). Record reader: wasm/turns.rs:716 (`drop_turnback_ops`).
- **The reach check, unchanged.** `platform_walk_from` (net/stations.rs:1245): net/stations.rs:51, :1154, :1316,
  :1344, :1408, :1493, :1518; wasm/stations.rs:666, :884, :1001, :1493; wasm/draw.rs:1145; wasm/polylines.rs:498,
  :682. `room_issue`: net/stations.rs:1160, wasm/stations.rs:885. `reached_turnbacks`: wasm/stations.rs:1530, :1899.
  The loose-end junction refusal in `end_kept_op` (wasm/stations.rs:1451-1459) runs after the drops are sketched,
  so it also sees the moved crossover.
- **Save level:** `LEVEL` from save-levels/ (sim/build.rs; app `SAVE_LEVEL` through vite.config.ts). save/tests.rs
  `every_written_block_is_listed_and_counted_in_the_level` checks the file (no block line).

## What the player will see
In a game saved before this update, lengthening a platform up to a crossover the game built now moves the crossover
past the new end, charged as a new one (E32), instead of stopping one car later with "The platform would reach a
junction." Her Niigata stations lengthen. New games already behave this way since T-6340. No new text. One changelog
item: area track, `--fix`, "Lengthening a platform in an older game moves the game's crossovers in the way instead of
refusing" (`--note "fixes T-6340 for saves from before it"`).

## Not asked for
- **Old saves (gates this landing):** a save from before this update can't say which built crossovers the game laid
  and which the player drew. OK to count them all as the game's, so a lengthen also moves crossovers players drew in
  those saves (and turns a two-way stub just past one back to one way, as the game does for its own)? Without that,
  her Niigata stations and every save from a published release keep refusing. I'd say yes.
- Idea: let a lengthen move Terminal scissors too (E32 keeps them in place today, `t6315_terminal_scissors_stay_put`)?
- Idea: let a lengthen move a crossover the player drew past the new end too, toward "refusals basically 0"?
  It keeps what the crossover does. It would change the player-act row of the precedence rule.
- Idea: when a line is extended past its old end, remove the built turnback it left there (it stays forever today,
  `sketch_cleanup_turnbacks` takes only unbuilt ones), with or without a refund?

## Edit time and derived state
- **Edit time ok.** One pass over pieces at load, only for saves below the new level, plus one
  `reconstruct_turnback_record` per old built crossover, which a marked one already costs today. Nothing per edit,
  preview or lengthen.
- **Derived state:** `placed_turnbacks` stays the one owner, filled at load as now. The next save writes the new
  level, with bit 9 on these crossovers.

## Production files
- trainworld/sim/save-levels/T-6437.level (new)
- trainworld/sim/src/track/save.rs#AUTO_MARKS_LEVEL
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6437_old_save_built_crossover_moves#t6437_middle_station_drops_the_old_turnback#t6437_her_niigata_save_lengthens
- trainworld/docs/track-rules.md (E32), trainworld/docs/track-and-service.md (lengthening paragraph), trainworld/DECISIONS.md (Track)
- Read only: wasm/stations.rs, wasm/turns.rs, wasm/crossovers.rs, net/stations.rs, compile.rs.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6437 -- --ignored --nocapture` (her save: before
  the fix, built crossovers N and automatic 0; after it, lengthening one middle and one end station by 2 cars succeeds)
- `node trainworld/checks/gates.mjs --change fix`
- **Fixtures:** `terminus_line` and `terminus_track` (wasm/tests/reach_tests.rs), with `TEMPLATE_ISLAND` as in
  wasm/branch_tests.rs:537. The reload with `set_fleet` is from `t6340_built_automatic_crossover_moves_charged_as_new`.
  `set_load_level` is used as in wasm/bus_tests.rs:764. Her save goes through `mend_tests::load_real`, as in
  wasm/cycle_price_tests.rs:25.
- **Budget:** "Trip figures, sim", without `--full`. Routing is untouched, so no NYC figure diff. No WASM build and no
  game run.

## Estimate
- Similar work: T-6363 (a save level plus a load-time marking, +79/-34) and T-6340 (+157/-101).
- This one is about 25 production lines, 90 test lines and 10 doc lines: **60-75 min, Gemini Neon**, one landing.
- Launch after her answer on the old-save question. If she says no, close the task: new games already work since
  T-6340, and step 4's middle-station test alone isn't worth a landing.

VERDICT: simplest
edit time ok
derived state: placed_turnbacks, filled at load as now
visible: in older saves, lengthening moves the game's crossovers instead of refusing; gated on her yes on old saves
