# T-7911 landing 6 and the held saves (track lead, 2026-12-29)

Read on stack94 (without landing 6) and stack95 (with it), opening each save on both. Scripts: `artifacts/trainworld/scratch/track-lead/term1229/h1.mjs` to `h12.mjs`.

## No track is lost

Without crossovers, all three saves have the same rail on both builds, to 0.1 m. The crossovers that differ are laid by the game on opening; none is in a file.

| Save | Rail in the file | stack94 | stack95 |
|---|---|---|---|
| helsinki day 99 | 429500.0 | 429506.6 | 429500.0 |
| helsinki day 121 | 546524.5 | 546556.9 | 546524.5 |
| world sandbox day 73 (level 41) | 1093338.7 | 1095339.8 | 1095188.1 |

(The file read with its repairs skipped, `set_load_level(129)`.) The sandbox's L16 keeps its stops; its way back is 46.9 km where it was 69.5, the round trip 6,070 s where it was 8,507. The old way was the detour.

## What does break: old saves lose trains

On the typical save five lines fall to one platform at both Terminals, and their trains an hour with them: line 48 24.6 to 15 (59 trains to 36), 46 24.5 to 15, 5 28.7 to 15, 44 and 45 about 21 to 15. For good: opening writes
the lower number down, and lighting the second platform again, crossovers built, leaves it at 15. World sandbox's line 6 falls from 7.8 to 7.5. 392 lines in 15 saves compared; the rest of the held saves are to do.

That is also the "79% less work" in `next-stop-rows`: the check takes the line with the most trains, and that is now a loop line, which has no stop orders to search. No function was lost.

**Cause.** `turns.rs` `lit_turns` returns at once in a load repair (added after landing 6's review, because an old end names every platform until `light_old_ends`). The old rule laid the Terminal's pair there. Then `light_old_ends` finds
no way to the second platform and drops it, and `rebuild_service` cuts the trains.

## The change

In a load repair, `lit_turns` runs, and an old end that names every platform asks only for its own platform and the paired one (`end_pair`), as `light_old_ends` will give it. As at an edit, a crossover is laid only where trains lack a way, one
at a time, and stays only if it opens one. It is built and free, as all load repairs are. An end the player set a platform at asks for that one alone. The test `a_load_repair_lays_nothing_for_an_old_list` becomes: lays what the pair lacks, nothing for the others.

## Done when

- `h8.mjs` and `h9.mjs` over every held save and both player saves: no line has fewer trains an hour than on stack94, by more than 2%.
- The rail the held check still calls lost is only crossovers that aren't in the file. Those and L16 are approved with this note as the reason.
- `edit-work.mjs` names the same busiest line on both builds.

The held check looks at ways and rail, so it could not see the trains. Worth a line in it: trains an hour per running line, against the reference.

## Second look, on eccba051a (tree t7911l6), 2026-12-29: not yet

All 38 saves compared with stack94, 1,575 running lines (`h15.mjs`). The mend brings back lines 5, 44 and 45 and one end each of 46 and 48. Still open:

- **Two lines still lose trains** on the typical save: 46 (24.5 to 15 an hour, 47 trains to 29) and 48 (24.6 to 15, 59 to 36). One end has both platforms again, the other hasn't.
- **Three more on united Korea:** 48 (22.8 to 15, 20 trains to 14; platform 0 of station 4367), 26 (6.9 to 6.1) and 27 (9.9 to 8.9), both at platform 0 of station 2460. No click tried there (the save takes 6 minutes to open).
- **20 lines have one Terminal platform fewer** at one end than on stack94, those five among them: 3 on united Korea, 11 on the typical save (3, 10, 12, 15, 17, 20, 21, 34, 46, 47, 48), 1 on game day 212, 5 times Helsinki's Line 27. The other 15 keep their trains for now, but adding trains later would hit the limit sooner.

**What is missing is one leg.** At each of the 11 ends on the typical save a click on the lost platform lays one crossover and it works. Looked at closely for four of them (48, 46, 17, 20), it is the other leg of a crossover that opening laid itself, on the same spot.
Line 48 at station 2041: opening leaves `117,-348 > 143,-415` (m from the station), the click adds `143,-415 > 117,-348`. 9 of the 11 ends are the line's first stop.
So laying the pair stops one leg early. I didn't find where. A click can do it and opening can't, so look first at what `load_repair` forbids in `lay_turn` (`turns.rs` 779, 824, 859), and at whether `lit_turns` still runs after the last crossover of the round trip is laid (`lay_line`, `picked || moved`).

**Helsinki's Line 27** (station 698, platform 3) is another case: the click lays nothing, the way is there already, and still opening left the platform out. So `light_old_ends` judged it before the way existed, or by something else than the way.

**My answer on builder A's case was too short.** A line that isn't laid again stays as it is only where stack94 leaves it on one platform too. The measure is the comparison: no Terminal end has fewer platforms than on stack94.

## What may be approved once that holds

- Sandbox L16: yes. Same 17 stops, whole way 45.0 km where it was 71.7, round trip 6,016 s where it was 8,507, trains 9 to 11.
- Helsinki day 121: 546,524.5 m, exactly the file. Yes.
- Helsinki day 99: 429,474.2 m, 25.8 under the file. The file's 58 m crossover at (2752659, 8262783) goes and a 32 m one that line 32 uses comes. No line used the old one, and master takes it off too. Yes.
- Sandbox line 6, 1,385 to 1,419 s (2.5%): accepted. Same stops, same length, both platforms; its trains cross over on another leg.
