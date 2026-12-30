# T-8370: a train backing out of a platform runs straight over crossovers (track lead, 2026-12-29)

Cause 2 of `T-7911-terminal-diagnosis.md`, read that first. Builder: Opus, Opus review. Base: master after T-7911 landing 6.

**The rule that should hold: laying or building a crossover never takes a way away from a train that turns back within 450 m.** Today a turning train may run against
its track's way only to the nearest crossover, so each new one cuts the turns that pass it.

## What a player sees

At a station with many platforms a line uses the crossover that is there, and one crossover before the tracks widen serves them all. Building a planned crossover
never leaves a line without a route.

## Change

1. `stubturn.rs` `stub_walk` goes on straight past a single track that links to the track it is on, built or planned. A walk that has passed one ends, as at a fork, once it is over
   `THROAT_MAX_M` (450 m) long: the existing `forked` flag, set there too. A walk that passes none keeps today's reach. "Straight" is the step the walk already works out (`next`),
   never onto the crossover.
2. Where the walk passes a single within 450 m, that single is no obstacle, so it is not recorded in `passed`. `Passed::Single` stays only for longer walks.
3. `turn_end.rs`: `turn_ways` finds ways by the same table, so it needs no copy of the rule. Take out what landing 6 added only because of the nearest crossover:
   `straight_start`'s "the one trains run against its way first", and `own_turn_end`, where the tests stay green without them. Say in the report what stayed and why.
4. `docs/track-and-service.md` and the module comment of `stubturn.rs` say the new rule. No row of `track-rules.md` changes: R27 (a train length past a branch), R73 (40 km/h past 450 m) and R80 hold as written.

## What can go wrong

- **Running against a track's way from one crossover to another without turning.** The tables hold pairs of steps, so a walk entered at one crossover can share steps with one
  that leaves at another. Today the first crossover ends both. With two stations under 900 m apart, both could pass the same crossovers. No trip may do that: a wrong-way stretch starts or ends at a
  turn. Hold it where a path is checked (`steps_on`) and in the search, by one function. Test: two stations 400 m apart, two crossovers between them, one-way double track.
- **More steps to search.** Each crossover within 450 m of a platform gets its own walk. Bounded by the crossovers in one throat; count the table's size on the big save.
- **Running lines.** Opening a save keeps every stored way (T-7847, R33). Only an edited line may take a new, quicker one.
- **Trams**, with stops under 450 m apart: the walk still ends at the first station, so nothing reaches past a stop.

## Step 1, before the rest: count

On the typical save, the big save and Anita's (`artifacts/trainworld/scratch/track-lead/term1229/ny.save`), with only change 1 made: table rows before and after, lines whose way changes on opening (must be 0), and the
rows of `b3.mjs` and `b14.mjs`. **Stop and ask the track lead** if the table grows over 10% on the big save, or if any trip runs between two crossovers without turning.

## Tests

- Her throat, copied small: two tracks to seven, one X before the widening, a pair of crossovers between two of the platform tracks. Each platform alone, and all seven, turn back at the station.
- The same line, then each crossover built one at a time: the way never changes and `line_issue` stays empty.
- The one with two stations 400 m apart, above.
- Existing results that change: list each, old and new, and stop before changing one that isn't a train now using a nearer or quicker crossover.

## Done when

The last section of `T-7911-terminal-diagnosis.md` holds on her save, except the signs (T-8371). `edit-work.mjs` typical, then big.
