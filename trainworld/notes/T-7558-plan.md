# T-7558 landing 2: loading finds the missing crossover beside a platform

Landing 1 (2fdff544d) is on master: the update card names a line whose missing return became a detour. The first version of this
plan guessed that no crossover is offered at C19 L19 and L42 because the place is a stop. That is wrong: the junctions are not
stops, and the room count refuses them. Trace: notes/T-7558-trace.md.

## The rule
When loading an old save tries a line for the last time, the crossover that ends at a junction may stand 1.5 m from a platform where 5 m doesn't fit.

- D1 today: "The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s (a load's
  last try: also 5%)." **The row's text stays.** It says when a crossover is laid; this only finds a spot it missed. Add
  `join_room` to its code column and the new test to its test column.
- R63 today: "A crossover removed from a line's proposals is never laid again for that line through the same spot." Unchanged.
- Drawn lines stay as they are (T-7406 is that question).

## Why this is the simplest
- **Try 5 m, then 1.5 m (chosen).** Every junction where a crossover fits today keeps the same spot, length and estimated time. Only
  refused places change. Other automatic crossovers already try the two in this order (`Fit::ORDER`).
- **Always 1.5 m on the last try.** Saves one line of code, but the room also sets a crossover's length and its estimated time, so
  crossovers laid today would move or grow, and the survey would mix those with the new ones.

## What it fixes
| Line | Junction | Room at 5 m | At 1.5 m | Needed |
|---|---|---|---|---|
| C19 L42 (21.4 km out, 52.6 back) | n1257 | 19.1 m | 22.6 m | 19.6 m |
| C15 L70 (4.2 out, 6.2 back) | n11694 | 16.6 m | 20.1 m | 19.6 m |

**Worked out, not run:** these room figures, from the code's constants and measured lengths; that the last try then lays both; and
that C15 L70 gets shorter at all.
**Run:** with L42's platform cut to 100 m, a 21 m crossover drawn there in memory gave 21.4 km back and a round trip of 3,974 s, from 5,806 s.
**Read, not run:** that these lines reach the last try (old-saves-0.5.md, causes 3 and 4).
**Not fixed:** C19 L19 (its piece of track is 23.4 m long), S29 L29 (20 m free, 28 needed), S35 L62, S13 L2, S18 L3, and saves already
converted, which don't get a last try again.

## What a player sees
Opening the v0.4 save, the line is listed under "# lines got free crossovers" (`toolNotes.changesCrossovers`) and leaves the longer
route row. No new text.

## The change: about 20 to 40 lines
- `net/xo_room.rs` `join_room`: takes a `Fit` and passes it to `busy_spans` in place of `Fit::Normal`.
- `net/propose.rs` `Candidates`: a `tight_joins` flag, also copied where `without` builds one by hand. `join_cands` and `build_joins`: when
  5 m gives less than `xo_least` and the flag is set, ask again at 1.5 m.
- `net/cycle.rs` `Pass.join_room`: the kept answers are per fit too.
- `wasm/turns.rs` `lay_input`: sets the flag for `MidRun::LastTry` only. `lay_candidate` and `lay_join`: use the first fit whose whole room
  is enough, and pass it to `plan_manual_crossover`. A drawn line is only offered places that fit at 5 m, so it keeps 5 m.

## The one test
`t7558_a_last_try_fits_a_join_crossover_beside_a_platform` in `wasm/crossover_tests.rs`, on T-7401's `Fork` scene: track, branch, stations and
line placed with the player's tools, the save opened as a v0.4 one (`set_load_level(OLD_CYCLES)`).
- First stop at x = 2082 with its 120 m platform, so it starts 22 m past the junction: 17 m of room at 5 m, 20.5 m at 1.5 m.
- Editing the line today: still no route and no crossover. Opening the old save: the line runs over one crossover at the junction and
  `load_changes` lists it as kind 4. With the flag off it stays broken.

## Counting the effect
1. `node trainworld/tools/old-save-survey.mjs --before <master WASM> --after <new WASM> --folder artifacts/trainworld/scratch/t7491` (its saves.json has the 157).
   Run C19 and C15 first from a small saves.json: if neither line gets shorter, stop there. C01 took over 11 minutes to open on a full machine.
2. Report: lines shortened (km and seconds), lines whose round trip grew and by how much, lines that stopped or started, crossovers
   added per save. Expect some growth: with L19's crossover built in the trace, three neighbours gained 2,725 s and one lost 900 s,
   because trips round up to a whole gap between trains.
3. **Drop it if** a line that ran now stops, or if the round trips that grew add up to more seconds than those that shrank.
4. `node trainworld/checks/held-saves.mjs --landing`, on master first and then on the change. A route that differs between the two must be
   a line that gained a crossover here and got shorter; its pin is then updated with that reason.

## Production files
- `trainworld/sim/src/track/net/xo_room.rs`, `trainworld/sim/src/track/net/propose.rs`, `trainworld/sim/src/track/net/cycle.rs`
- `trainworld/sim/src/track/wasm/turns.rs`, `trainworld/sim/src/track/wasm/crossover_tests.rs`
- `trainworld/docs/track-rules.md` (D1's code and test columns)
- `trainworld/notes/old-saves-0.5.md`
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)
