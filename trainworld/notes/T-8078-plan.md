# T-8078 plan: a line keeps running when single track across its turn is built

Cloud builder, 2026-12-28, on the branch at 5bd5aae9 (T-8074 in). Step 1 only: nothing is fixed. The cause was read in the code and
followed with temporary prints. The rule was then tried once in throwaway code, which is taken out again. Paths are under
`trainworld/sim/src/track/`.

## What happens today

Built double, a branch joining it at 2,000 m, line B to a stop at 2,500 m. Its trains turn at the stop and run back to the join against
the track's direction. Then something is put on the double at about 2,250 m and constructed.

| Put there | Automatic crossovers | Line running on built track | Planned line, made first |
|---|---|---|---|
| crossover | on or off | **stops, nothing said** | Construct refused, `LinePath` |
| single branch | on or off | **stops, nothing said** | Construct refused, `LinePath` |
| station | on | keeps running | runs |
| station | off | **stops, nothing said** | Construct refused, `LinePath` |

- So it isn't only crossovers: **any single track joined there does it**, and with automatic crossovers off a station does too.
- If only the new piece is constructed and not everything, a planned line breaks without a word as well.
- Construct can't be undone (`EditMode::charged_with` is `Final`). With automatic crossovers on, setting the line's stops again mends it.
- T-8074 covers only a line made after the crossover is drawn.

## 1. Why the line keeps its turn, and what takes it away

- **While drawn.** `stub_walk` marks the turn as going past the crossover (`StubTurns.past`), but a running line is routed with
  `View::AsBuilt`, which ignores what isn't built. That is R33 and right.
- **Once built.** The piece is cut at the crossover's junctions, and `turn_step_clear` refuses a turn against the direction past a single
  that is built. The turn is gone. `rederive_ops` looks for another way, finds none, and never lays a crossover. The line is broken.
- **Why a station doesn't do this.** Placing one goes through `commit_station_relay`: it lays a planned crossover at the join, the line
  waits for it (`waits_for`), and Construct brings it along (`turned_past`, `sketch_act`). Single track skips all three:
  - `add_route` never calls the relay;
  - `waited_ends` drops every mark that isn't a station's (a single's mark is `None`);
  - `turned_past` collects only stations.

## 2. Why nobody is told

`check` (`world/reroute.rs`) looks only at lines the edit itself sets. Construct sets none, so its list is empty, though the line is
among those the edit touched and is already flagged broken. The edit does note it (`Impact::Broken`, given out by `edit_impact`), but I
found nothing in `app/src` that reads that.

**The refusal with a planned join is luck.** `check` also adds the lines stopping at any one-track station the edit builds (T-3332,
meant for something else). Stop B is on the single branch, so when it is built in the same Construct the line gets looked at. Construct
the crossover alone and the same planned line breaks silently.

## 3. The rule

**Whatever is put across a line's turn, station or single track, goes the same way: the crossover the line will need is laid when it is
drawn and brought along when it is constructed, and an edit that constructs something is refused if it would stop a line.**

1. **Marks say what they are.** `Passed` becomes "station n" or "single e" in place of `Option<u32>`; `single_links` gives the single.
2. **Drawing.** `add_route` commits single track through `commit_station_relay`, with the pieces its ends stand on. Same switch as for
   stations. Running lines keep their route; planned lines move at once.
3. **Waiting.** `waited_ends` counts singles too, but not the game's own planned crossovers. Otherwise a crossover it laid looks needed
   because of itself and stays when its station is deleted (T-7487 met this; the trial's first version failed two t7319 tests on it).
   `needed_crossovers` no longer switches `crossovers_in_way` off itself: `waits_for` turns it on only where a player's single is passed.
4. **Construct.** `turned_past` also takes the singles being built. `sketch_act` must look at these lines with the double cut at the new
   junctions, as the real edit cuts it. Its sketch doesn't today, so it thinks the turn is still there and brings nothing. `apply_plan(op, true)`
   cuts; it has to be taken back the way its comment says, and the station clearing after it still needs the whole piece.
5. **The refusal.** In `apply_checked_core`, where the edit builds track or a station, the lines it newly broke join the list `check`
   gets. Lines broken before are let off, as now. This doesn't depend on 1-4, so it also catches causes nobody has thought of.

**Tried:** crossover, single branch and station; planned and running line; Construct all and the new piece alone; automatic crossovers on
and off. With them on every line runs, on built track if it did before; with them off Construct is refused. Of 57 existing tests picked
by the rules touched (R33, D1, R63), two change, below. **The full suite was not run on the trial.**

## Two decisions before building

1. **Refuse, or build and stop the line?** Two tests expect Construct to go through and the line to stop, where no crossover fits:
   `t7002_no_room_leaves_the_line_broken` and `t7002_refused_relay_falls_back_to_station_alone`. Part 5 refuses there. I'd refuse: planned
   lines already are, and Construct can't be undone. The price is that one such line holds up Construct all. Placing the station stays
   allowed (goal Track 9). If no, leave out part 5 and have the app show the `Broken` row instead.
2. **What it says.** `LinePath` reads "No track joins these stations in this order." and names no line. `NeedCrossovers` reads "Line 4 can't
   reach that track without a crossover." I'd have Construct answer with that one, for planned lines too; no new text.

## 4. The extra crossover by the stop: another cause

The search promises that a crossover by the stop saves 58 s (519.3 to 461.7), so it is laid. The trip then takes 515.6 s, and `lay_input`
keeps it, because the first crossover of a round only has to save 0.001 s, not D1's 20 s. Why the promise is 54 s off wasn't traced. Own task.

## Production files

- `trainworld/sim/src/track/pair_walk.rs#single_links`
- `trainworld/sim/src/track/pair_walk.rs#turn_step_clear_with`
- `trainworld/sim/src/track/stubturn.rs#stub_walk`
- `trainworld/sim/src/track/stubturn.rs#stub_move_passed`
- `trainworld/sim/src/track/stubturn.rs#stub_past`
- `trainworld/sim/src/track/net/cycle.rs#for_each_past_step`
- `trainworld/sim/src/track/wasm/turns.rs#waited_ends`
- `trainworld/sim/src/track/wasm/turns.rs#waits_for`
- `trainworld/sim/src/track/wasm/turns.rs#needed_crossovers`
- `trainworld/sim/src/track/wasm/draw.rs#add_route`
- `trainworld/sim/src/track/wasm/links.rs#turned_past`
- `trainworld/sim/src/track/wasm/links.rs#sketch_act`
- `trainworld/sim/src/track/wasm/links.rs#construct_run_ops`
- `trainworld/sim/src/track/world/impact.rs#op_info`
- `trainworld/sim/src/track/world/history.rs#apply_checked_core`

R33 in `docs/track-rules.md` gets the rule's words and `add_route` in its code column. The trial was about 60 lines in, 20 out.

## Tests

- One table test in `wasm/crossover_tests.rs`, beside `t7401_line_through_a_one_way_join_gets_its_crossover`: the cases tried above, both
  hands for the crossover. After drawing: a running line's route is unchanged and one crossover is planned at the join. After Construct: it runs on
  built track, or Construct is refused, names the line, and nothing is built or paid. On today's code it fails for crossover and branch, and for a station with the switch off.
- Undo of the drawing takes the laid crossover with it; deleting the drawn single removes the laid one; save and load keep both.
- `turns_tests.rs` compares a mark with a station number in one place: same check, new type.
- The two t7002 tests change only if decision 1 is yes. Any other changed result: stop and report.
- Both full test builds here; `edit-work.mjs` and one look in the game on the PC.

## What an edit costs more (read in the code, not timed)

- **Drawing single track onto a line's track:** one sketch and its undo, and two checks for each line over that piece. A search only for a
  line whose turn passes the new track, or that no longer joins up. The trial sketched twice; once should do.
- **Constructing single track:** the same checks for the lines on the pieces it joins; for a line whose turn it crosses, the sketch and up
  to two searches, plus one for each crossover found if there are several. The Construct quote does the same work.
- **Every other edit:** nothing beyond reading a flag, except that `waits_for` walks a line's turn twice.
- Nothing new is saved or kept between edits.
