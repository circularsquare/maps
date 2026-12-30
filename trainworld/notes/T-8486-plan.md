# T-8486 plan: a line laid new has new ends

Working and figures: `notes/diag-trains-line-ends-2026-12-30.md`. Sim only. No player text. The code below is written, tests and doc line included, in the
agent tree `trains28c` (branched at 48e9ac02c, uncommitted) and passes `agent_cargo.py check`. **No figure or test has run on it yet: see "Trial".**
## Diagnosis
Since 35a29a950 (T-7911) trains turn back only on the platforms listed for a line's end (`RunStop::lit`). `pick_free_platforms` fills the list, for ends that
`EditFrom::gave_end` calls new. Two ways of laying a new line never call its ends new:
1. `wasm/mend.rs#cycle_line`, which `realsave` lays every line with: one platform at every Terminal, 13.5 trains an hour at most where two give 27.
2. Stops clicked first, the track joined after (`turns.rs#relay_station_ops`, its `cut_off` lines): 15.0 an hour, 26.7 before T-7911 (measured, also
   where the crossovers are there already). Players can hit this one.
## Rule
**A line that is broken or has no way has turned back nowhere, so both its ends are new when it gets one.** Said once, in `Network::edit_from`, and read before
the edit is sketched, so a line that ran before the edit is never taken for new. A picked platform and an end with a list stay as they are (`gave_end`).
It is the bullet "a new stop at a line's last station" at the top of `docs/track-rules.md`, with E30. No rule row changes.
## Steps
1. `net/cycle.rs`: `EditFrom::new_line()` (`turned: Some(vec![])`). `net/paths.rs#edit_from` returns it for a broken or pathless line too, where it listed the run ends.
2. `turns.rs#relay_station_ops`: read `edit_from` of each `cut_off` line before the sketch; give `laid.from` that value and `laid.trip_limit` None before each
   one's `relay_broken`; call it also where `line_cycle_closes` is true (it then lays nothing, but picks the platforms). `relay_broken` itself is unchanged, and
   so are its calls for running lines (`lengthen_op`, `construct_batch`, the `broken` list), which keep `turned: None`.
3. `mend.rs`: `cycle_line` reads `edit_from(id)` before it sketches. `cycle_new_line`, for `realsave` only, passes `new_line()`: `realsave` stores every line
   before it lays the first, so a line can have a way by then. Both share `cycle_line_from`, which calls `pick_free_platforms` before `lay_line` for a line
   with a path, as `lay_edit` does.
4. `docs/track-and-service.md`, "Free platforms for a new end": both ends, when an edit gives a line without a way its first one.
## Tests
- `real_finish.rs` `new_lines_turn_on_both_platforms_of_a_terminal` (new, outside `sim/src/track/`, so outside the track test budget): two lines stored, then laid
  over the same track with `cycle_new_line`; two platforms at all four ends.
- `wasm/plats_tests.rs` `a_line_laid_before_its_track_joins_has_new_ends`, a part of `t6901_any_marks_the_platforms_it_uses` (row R93): the gap closed after the
  line, without crossovers and with another line's there already; two platforms at both ends.
- **A running line whose platform is lengthened keeps its platforms**: added to `t7339_lengthened_terminal_builds_its_leg_again_beside_a_drawn_one` in
  `wasm/tram_tests.rs`, a part of `t7334_built_route_first_through_construct_and_delete`. A second line makes the other platform freer; both run ends are compared
  before and after. It guards against step 2 done inside `relay_broken`.
- The track suite's count stays, no test is replaced, no row changes. The first two should be red on master and the third green there. Not run yet.
- Fixtures made with `cycle_line` that end at a Terminal can get a second platform and other figures. The suite hasn't run: list each changed expected
  result, old and new; if more than a handful move, stop and ask.
## Done when
The builder: the three tests, then `agent_cargo.py test --full`, as capacity moves. The orchestrator, whose scripts these are (a worker can't run them):
- `scratch/trains28/run.py <realsave.exe> <tag>` (15 s): trains within 2% of 232 (Mexico City) and 2,346 (Tokyo); `track-lead/sides/lit.mjs`: two platforms at 28 of 28
  and at least 259 of 260 ends.
- `scratch/trains28/byhand.mjs <wasm dir>` (needs the tree's WASM): both "gap closed" cases at 26.7 an hour, the others unchanged.
- `edit-work.mjs <tree> --saves typical` once. Step 2 adds up to three route searches per new end, only when drawing connects a line that had no way.
## Trial
RESULTS STILL TO COME: `trains28c` waits for a core. This part is replaced with the figures for the three "Done when" scripts except `edit-work.mjs`.
## Settled after the check
- Right, and changed: the rule in one place; running lines could get other platforms; crossovers there already; `edit_line`; who runs which script; tests and budget; doc step.
- One point differs: `realsave` can't read `edit_from`, as its lines are all stored first. Hence `cycle_new_line`.
- Open: a broken line that gets its way without its stops having been in separate parts of the track (say a crossover drawn by hand) isn't in `cut_off`, so
  its ends stay on one platform until clicked. Read, not tried. Leave it.

Before the next update: yes. Real networks laid since 35a29a950 are rebuilt with the fix. Changelog: none, v0.5.2.1 has neither fault.

## Production files
- `trainworld/sim/src/track/net/cycle.rs#EditFrom`
- `trainworld/sim/src/track/net/paths.rs#edit_from`
- `trainworld/sim/src/track/wasm/turns.rs#relay_station_ops`
- `trainworld/sim/src/track/wasm/mend.rs#cycle_line`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/track/mod.rs` (its test module becomes `pub(crate)`)
- `trainworld/sim/src/bin/realsave.rs`
- `trainworld/docs/track-and-service.md`
