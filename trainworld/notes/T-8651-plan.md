# T-8651 plan: a wait behind one faster line is counted once

Track lead, 2027-01-01. Same as asked. Nothing built or run in the game: counted with a script copy of `capacity::stretches`, `overtake::plan` and `Plan::best` on the
saves' own runs (`artifacts/trainworld/scratch/plan2241/`: `lib.mjs`, `over.mjs`, `sumup.mjs`). On the pairs looked at, the copy gives the game's own waits closely (Korea L75: 20.8 min against 21.4).

## Cause, confirmed
`stretches` follows a slower run along a faster one. Where the two part, it looks up to 8 pieces or 5 km ahead for where they meet again. If they meet with no stop of the slower run
in between (two tracks side by side for 300 m, a crossover), it does not stop there: it goes on to a later piece both use, past a stop on the track they share. The
stretch then jumps over shared track. A new stretch for the same pair starts inside the jump, because only a stretch that is not in a jump blocks a new one. Both run on to the same end,
so every station after that is in both, and its wait is added once for each.

Korea, L75 behind L33, run 1 (km along L75):

| | Stretches | Waits at the last three stations |
|---|---|---|
| Now | 0.2-12.1, 14.3-33.6, 17.1-33.6, 20.0-33.6, 22.0-33.6 | counted 4 times |
| Fixed | 0.2-9.9, 22.0-33.6 | counted once |

The wrong jumps also make passing stations out of stops on track both lines share, where nothing can pass (against T-7185). All 15 stations the fix drops in six saves are of that kind;
none is a real passing station. The jumps can also hide a real one: on x2ym5zcd L80 one direction's wait was missing.

## Rule
**A wait belongs to one slower train passing at one station. So two stretches of the same pair of runs never cover the same track.**
A stretch ends its look ahead at the first piece both runs use again. With a stop of the slower run before it and within the lengths allowed today, the stretch goes on from there. Otherwise it
closes at the parting, and a new one starts where they meet.

Turned down: blocking a new stretch inside a jump (the false passing stations stay); joining across every meeting (longer stretches on lines that are right today);
taking the largest wait for a station afterwards (repairs the sum and leaves the faster line's loss wrong).

## The change
1. In `stretches`, second search (`'detour`): at the first match of the two runs, leave both loops, with or without a find. One `break` moves and gets the label. Comment: the rule above.
2. Nothing else. `build_follow` is the only caller. Waits, the faster line's loss, placement and the trains' timetable all read the plans it makes.

Track rule rows: 0 added, 0 removed. Goals: none less true. `## Deletes`: nothing.
Edit time: no more work than now (the search ends earlier, fewer plans). Derived state: none new.

## Test
`capacity/tests.rs`, new `t8651_one_stretch_per_pair_over_shared_track`, heading "Waiting for faster trains". Copy the drawn siding world of `overtake/tests.rs`
`t4858_hand_drawn_separate_siding_overtakes_as_drawn`, and before its siding add:
- a second track of about 400 m beside the main line with no station, which the express uses and the local does not;
- then, within 5 km, a station on the shared track where the local stops and the express does not;
- then a second passing siding with a local stop within 8 pieces of where the two first parted.
Check, for each direction: at most one wait resource (wire kind 13) for the express at each station; none at the station on shared track; still one at each siding.
It must fail on master. If it does not in 2 tries, stop and report the shape. To make room, merge `passing_tracks_where_express_never_catches_local_change_nothing` only if the track test count refuses the landing.
Done: `agent_cargo.py test --full` passes.

## Who sees what
Counted on 49 of the 65 saves that have such waits (591 waiting lines, busiest hours; all six saves T-2241 flagged are in). 23 lines in 10 saves move, 4 of them by over 1%, none by 10%.

| Line | Round trip | Trains |
|---|---|---|
| Korea L75, Line 1 express | 106.5 min, 7.9 less (7.4%) | about half a train of 8 |
| z6mm3cm3 L12 | 164.8 min, 7.9 less (4.8%) | 0.3 of 6 |
| Helsinki day 105 L7 | 9.8 min, 0.3 less (3.3%) | none |
| x2ym5zcd L80, an express | 45.2 min, 3.0 more (6.6%) | 0.1 of 2 |

The other 19 move by under 1%. The typical and big saves have none.
Riders: the trip time moves over 1% on those four lines only, so riders should move by over 1% only there, if anywhere. **Not run** (needs a build).
The landing's figure diff should show no line changed on the typical and big saves.

**What the player will see:** in an old save with an express that weaves between shared and own track, a slower line's trip time and round trip drop a little (rarely, rise) and it may need
one train fewer. Nothing moves on the map but the train times. Not asked for: nothing.

## Production files
trainworld/sim/src/track/capacity.rs#stretches
trainworld/sim/src/track/capacity/tests.rs#t8651_one_stretch_per_pair_over_shared_track (new)

## Estimate
90 minutes for a Gemini Neon builder, most of it the test world. Similar landings: T-7185 (7 lines added, 18 removed) took about 3 hours from launch to landing. Land it before T-8652.

## From the check (wins over the text above)
- A stop at the very piece where the two meet again counts as a stop before it: today `stopped` is set after the look for a rejoin, so a real passing station there would be lost. Set it first, and give it a case in the test.
- A run that uses the same piece twice (loop, figure of eight) can still start two stretches. Count how many of the saves' lines that is; if none shows a wait twice, leave it and say so.
- The test: give the express a waypoint on the side track, since both lines take the straight main line by themselves. One passing siding is enough (the one at 28-32 km of `t4858`'s scene); the second is not needed.
