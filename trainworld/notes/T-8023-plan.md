# T-8023 plan: the arrows count from the move that is stored

Read 12-27 on master, nothing run. No goal is made less true. Track rule rows: 0 added, 0 removed. Stops and waypoints: not touched.

**Still real.** The timetable starts an hour back, so a train on its way can be picked. Its trip runs what its era ran
(`service/eras.rs#Era`), so `Trip::moved` stays 0 after a click. `move_train.rs#move_range` takes that as the seconds it is moved now
(`cur = me.moved`), unless the line has a move made by the game; then it already reads the stored ones. So each click makes "0 + 1 min" again
as a new undo step, and `TrainMove.tsx` shows `trip.moved`, still 0.

**Rule:** the arrows step from, and show, the seconds this departure is moved from its next day on. How a train ran is only what its
column and its bullet's hover say.

1. `service.rs`: a small `Service::secs_now(net, moves, trip)`: `moves::secs` of `moves` for that trip's departure on the line's pattern now
   (`lattice`), `trip.moved` when the line has none. It is the body of the branch `move_range` has today.
2. `move_train.rs#move_range`: `cur` is always `secs_now` with the player's moves. The test for the game's own moves goes. For a train that
   hasn't left, both give the same number. Partners (`group`) are read through `move_range`, so they add up too.
3. `wasm/service.rs#line_trips`: one more number at the end of each trip, "the seconds its departure is moved now": `secs_now` with all the
   line's moves (`moves_of`) for a trip that left before the line's last era ended, else `t.moved`. `LINE_TRIP_STRIDE` 9 -> 10.
4. `lineTrips.ts`: `TRIP_STRIDE` 10, the new field `set`. `TrainTable.tsx`: `Col` carries it, and `TrainMove` gets `moved={found.set}`. The hover
   (`movedText`) and the dot keep `moved` and `by`.

Why in `line_trips` and not in `train_room`, which the stepper also asks: `movesSeen` drops the clicked value when the trips of that version
are in. A number from a second question could be a moment older and flash the old value.

**What the player sees:** click a train that is on its way, and the value goes 0 min, +1 min, +2 min. Its column stays; tomorrow's moves.
Undo takes one minute back per click. A train the game moved shows what it shows today.

**Edit time:** `clamp_moves` calls `move_range` once per stored move, at most three rounds. Each call now also copies that line's player moves
and makes its lattice, which `clamped` already makes for the same move, beside two reads of the line's trips. No scan of other lines.
**Derived state:** none. **Deletes:** the `derived()` branch in `move_range`.

**Tests, extended, none new:**
- `move_train/tests.rs#a_move_leaves_an_era_at_the_edit`: after its first edit, a second `move_op(early, 60.0)` gives a stored move of 120 s, and
  `move_range(early).now` is 120; `early` is still drawn where it was. Its last line (two stored moves) stays true.
- `wasm/move_tests.rs#a_train_that_ran_moved_reads_the_move_it_ran`: the new number is 0 there while `me[5]` stays 60. The file's `[f64; 9]` become 10.
- `npm run check --prefix trainworld/app`, then one game run on the typical save: pick a train that left within the hour, click later twice, read
  "+2 min", undo twice, read "0 min". Budget row: App logic plus the filtered Rust tests above.

**Docs:** one sentence each in `docs/track-and-service.md` "Moved trains" and `docs/ui-panels.md` "Moving a train". `clockQueries.ts` names the
constant only, no change. **Player text:** none. **Changelog:** one fix item, area as for the timetable: "clicks on the arrows of a train that already left add up".

**Stop if** `gap_pass_tests.rs` or `move_train/tests.rs` needs another expected value than the ones named here.

**Has to wait:** t7883 changes `move_train.rs`, `service.rs` and `wasm/service.rs`. Start after it lands, or rebase onto it. No clock worker file is touched.

## Production files

- `trainworld/sim/src/track/service.rs#secs_now`
- `trainworld/sim/src/track/move_train.rs#move_range`
- `trainworld/sim/src/track/wasm/service.rs#line_trips#LINE_TRIP_STRIDE`
- `trainworld/app/src/ui/inspector/lineTrips.ts#*`
- `trainworld/app/src/ui/inspector/TrainTable.tsx#Col#useColumns#TrainTable`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-panels.md`
