# T-8486 plan: a line laid new has new ends

Working and figures: `notes/diag-trains-line-ends-2026-12-30.md`. Sim only. No player text.

## Diagnosis
Since 35a29a950 (T-7911) trains turn back only on the platforms listed for a line's end (`RunStop::lit`). The list is filled by `pick_free_platforms`,
for ends that `EditFrom::gave_end` calls new. `gave_end` is false whenever `EditFrom::turned` is None, which means "no edit asked". Two paths lay a new line with None:
1. `wasm/mend.rs#cycle_line`, which `realsave` lays every line with: one platform at every Terminal, 15 trains an hour at most, 13.5 after `fit_trains`' 90%.
2. `wasm/turns.rs#relay_broken`, for a line that had no way until now (stations clicked first, the track joined after): 15.0 an hour, 26.7 before T-7911. Players can hit this one.

## Rule
A line without a way has turned back nowhere, so when it is laid both its ends are new and get their platforms as at a player's click (E30, and the
"new stop at a line's last station" bullet at the top of `docs/track-rules.md`). No new rule row.

## Steps
1. `cycle_line`: `Laid.from.turned = Some(vec![])`. Its line comes with a path, and `lay_line` picks platforms only after laying a crossover or for a
   line without a path, so also call `pick_free_platforms(id, Some(true), &mut laid)` before `lay_line`, as `lay_edit` does. Without it a second line at a
   Terminal that has its crossovers already keeps one platform. No `second_platforms` pass at the end is needed.
2. `relay_broken`, the branch for a line that isn't running: where `from.turned` is None and the line has no path, set `turned` to `Some(vec![])` and
   `trip_limit` to None for that line, and put both back to None after it (one `Laid` serves several lines, and the 60 s limit is per line).
3. Read `EditFrom::turned` in `net/paths.rs#edit_from`: for a line without a path it still lists the run ends as turned. If a stop edit on such a line
   shows the same fault, return an empty list there and let step 2 take it from `edit_from`, so the rule stands once. I haven't tested that case.
4. `tests.rs#lit_line` lights the ends by hand around `cycle_line`, which is what hid this. Drop that where step 1 makes it unneeded.

Both trial changes are in tree `trains28c` (uncommitted, 14 lines). Copy, don't merge.

## Tests
- `mend_tests.rs` `t8486_a_line_laid_whole_turns_on_both_platforms`: two Terminals on double track, one line through `cycle_line`, then a second over the
  same track. Both platforms listed at all four ends, turn 120 s a train. Red on master.
- `crossover_tests.rs` `t8486_a_line_laid_before_its_track_joins_turns_on_both_platforms`: Terminals and line first, the middle track after. Red on master.
- Existing, must stay green: `t6901_any_marks_the_platforms_it_uses`, `t7908_a_switch_leaves_ends_open`, `t7006_scissors_on_the_outer_tracks_past_a_fan`,
  `t8078_*`, `real_finish.rs` tests, `capacity/tests.rs`, `turns_tests.rs` (two tests call `cycle_line` themselves).
- Fixtures made with `cycle_line` that end at a Terminal can get a second platform and other figures. I haven't run the suite. List each changed
  expected result, old and new. If more than a handful move, stop and ask rather than making the change for `realsave` only.

## Done when
- `realsave` on the shipped inputs (`artifacts/trainworld/scratch/trains28/run.py <realsave.exe> <tag>`, about 15 s): trains within 2% of 232 (Mexico City)
  and 2,346 (Tokyo), and `track-lead/sides/lit.mjs` shows two platforms at 28 of 28 and at least 259 of 260 ends.
- `scratch/trains28/byhand.mjs <wasm dir>`: the "gap in the track closed after the line" case is back at 26.7 an hour, the other cases unchanged.
- Rust tests with `--full`, as the change moves capacity.

## Cost and timing
Edit speed: `cycle_line` isn't in the game's WASM. Step 2 adds up to three route searches per new end, only for an edit that gives a broken line its way.
One `edit-work.mjs --saves typical` count is enough.
Before the next update: yes. Step 1 is needed before any real network is rebuilt; step 2 is a loss players would meet first in that update.
World data: rebuild with the fixed code. The 63 saves made so far are fine as they are.

## Changelog
None: v0.5.2.1 has neither fault.

## Production files
- `trainworld/sim/src/track/wasm/mend.rs#cycle_line`
- `trainworld/sim/src/track/wasm/turns.rs#relay_broken`
- `trainworld/sim/src/track/net/paths.rs#edit_from`
- `trainworld/sim/src/track/tests.rs`
- `trainworld/sim/src/track/wasm/mend_tests.rs`
- `trainworld/sim/src/track/wasm/crossover_tests.rs`
- `trainworld/docs/track-and-service.md`
