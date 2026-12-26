# T-7750: removing a crossover never changes a track's direction

Written 2026-12-26 by the track lead, from the code on master b075429d7. Nothing was run. T-7750-check.md's fixes are in (step 1's shape, old saves, how to count). One landing, Claude Sonnet, about 45 min. Goes before T-7760. It shares no function with T-7727 landing 2 or T-7760, so it needn't wait for either.

## What it is

Until 2026-12-04 (T-5420), laying an automatic crossover also made the track behind it two-way, and a `TurnbackRecord` kept the old directions so that removing the crossover could put them back. R12 ended that: no track's direction changes to let a train turn. Every record made since is empty (`lay_plan`, `lay_alongside` in `wasm/turns.rs`).

But opening a save still guesses a record for each automatic crossover from the directions it finds (`reconstruct_turnback_record`), and `drop_turnback_ops` still applies it. So a track **the player** made two-way beside an automatic crossover can go back to one way after a reload, when that crossover goes: the line is deleted, the crossover is dropped in the line's panel, or a longer station takes its place. By reading; T-7497's save check found the same.

## The rule

**Removing a crossover never changes a track's direction, nor which platforms a station has.** R12 says it already; no rule row is added or reworded. An automatic crossover is only remembered as one: a set of `(piece, end)`.

## The change (paths under `trainworld/sim/src/track/`)

1. **First the test, on today's code.** In `t7117_set_way_carries_past_a_crossover_end`'s file (`wasm/oneway_tests.rs`), called from that test, since R12 names it and has its five:
   a double track with a line that turns over an automatic blueprint crossover, and the piece past the crossover, up to the track's end or the next platform, with one track made two-way by `set_tracks_way`, while the piece between the crossover's ends keeps its one-way tracks. Then:
   - save, load, `remove_line`: the crossover is gone and the two-way track is still two-way;
   - the same without the reload: the same result;
   - the same with three tracks, where the guess also clears directions the player set on the other tracks.
   **Put a branch that is no crossover (a spur) at the crossover's end node**, on the side of the piece made two-way. Without it `set_tracks_way` carries on past the crossover (`track_trace`, `branch_through`), the middle piece turns two-way as well, and the guess is empty: that is why `reach_tests.rs` "1b" never tested anything there. Either draw the spur at the crossover's end, or let the crossover be laid at a branch's node (`lay_join`), as `T-7497-read-saves.md` item 1 describes. **Expected to fail on master after the reload.** If three shapes don't make it fail, go on with the deletion and say so in the report: the changelog item then goes.
2. `wasm/crossovers.rs`: `TurnbackRecord`, `mid_slot_for` and `reconstruct_turnback_record` go.
3. `wasm/turns.rs` `drop_turnback_ops`: the whole `if let Some(rec)` block goes, and `rec` with it. Unlinking, deleting and rejoining the halves stay as they are.
4. `placed_turnbacks` becomes a `HashSet<(u32, u32)>`, and every `Vec<((u32, u32), TurnbackRecord)>` a `Vec<(u32, u32)>`: `Laid`, `DryRun`, `CommitOutcome` and the functions listed below. `load` fills the set directly from `auto_turnbacks`.
5. `net/stations.rs`: `platforms_on_strict` has no caller left. It goes, and `platforms_on_with` folds into `platforms_on`.
6. `wasm/tests/reach_tests.rs`: part "1b" goes; it tests only the guess. No other expected result changes.
7. Comments that speak of restoring directions: `finalize_line_crossovers`' last one, `drop_turnback_ops`' first. (`net.rs` stays as it is: the comment on `auto_turnbacks` is still true.)

About 260 lines out, 10 in, plus the test.

## What changes for old saves

The save format doesn't change, and every save opens the same: the guess never changed anything on load, only later.
A save from before 12-04 can hold track the game itself made two-way. When its crossover goes, that track now stays two-way, and the split where the crossover stood may stay as a plain joint, since the two halves differ (`unjoin_near`). Trains run as before and the player can set the direction. Accepted.
That is TWT7 saves of body levels 4 to 17. In saves from 0.4, and others whose old round trips are mended on load (`mend_old_cycles`), the game adds crossovers without changing directions, so there the guess could only be wrong.
**Count it once**, before step 2: a temporary Rust test that loads every file in `artifacts/trainworld/held-saves/saves` with `load_real_bytes`, without the level filter of `t6518_held_saves_keep_station_pushes`, and prints how many guesses are not empty (`agent_cargo.py test <name> --nocapture`). Taken out again. In the report: the number of saves and crossovers. No limit on it.

## Production files

- trainworld/sim/src/track/wasm/crossovers.rs#TurnbackRecord#mid_slot_for#reconstruct_turnback_record#is_auto_turnback#note_placed_turnbacks#plan_terminal_scissors_ops#finalize_line_crossovers#use
- trainworld/sim/src/track/wasm/turns.rs#Laid#lay_plan#lay_alongside#drop_turnback_ops#use
- trainworld/sim/src/track/wasm/saves.rs#load#auto_xos
- trainworld/sim/src/track/wasm/edits.rs#DryRun#note_dry_placed#dry_single_op
- trainworld/sim/src/track/wasm/platforms.rs#CommitOutcome#commit_order_with
- trainworld/sim/src/track/wasm/upgrades.rs#set_station_upgrade
- trainworld/sim/src/track/wasm.rs#TrackApi#new
- trainworld/sim/src/track/net/stations.rs#platforms_on#platforms_on_strict#platforms_on_with
- trainworld/sim/src/track/wasm/oneway_tests.rs#t7117_set_way_carries_past_a_crossover_end
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t7329_reload_two_way_and_twice_and_between_ends
- trainworld/sim/src/track/wasm/turns_tests.rs#t6823_an_auto_crossover_across_singles_is_cleaned_up
- trainworld/sim/src/track/wasm/tram_tests.rs#t7337_running_line_takes_drawn_crossover_when_constructed
- trainworld/changelog/next.json

## Checks

- `agent_cargo.py test --full` once at the end (lines are routed again after a removal), `track-rules.mjs`. The held saves' check runs at the landing.
- No game run: nothing new to see. No benchmark: a hover copies a smaller set than before.
- Changelog, one item, only if step 1's test failed on master: `tools/changelog.py add "a track you set to both ways stays that way when an automatic crossover beside it goes" --area track --fix --task T-7750`.
- Goals: none less true. Player text: none.

**Stop** if any existing expected result changes besides part "1b", or if a line in the full suite takes another way.
