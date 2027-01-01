# T-8308: trains on a loop carry the riders who stay on past the first stop

It still happens, and the emptied train is the small part. **On lines whose trains carry riders on past an end (circles, and ends where trains go round without reversing), every train
is shown with too few riders, all day.** Suggested title: "Trains on loop lines show too few riders". I'd raise it from P4 to P2. No player has reported it.

**What a player sees.** On a circle line the trains on the map, the train and line panels, the load by hour, Average load and the crowded stretches are too low. At one or two stops
in each direction a fairly full train drops to nobody and fills again. Trips, fares and money are right: they come from demand, not from this account.

**Counted** (typical save, one weekday of 13,200 trains; its riders solved once in node, commutes and everyday trips, without the trips between cities):
113 trains go from over 20% of the rated load to empty at a stop that isn't an end; 8 of them rightly. The three worst stops:

| Line, stop, period | Trains | Fullest | Really get off |
|---|---|---|---|
| Line 1 in New York, Theater District, midday | 44 | 1,289 | 88% |
| The same line the other way, morning peak | 36 | 1,387 | 92% |
| The same line, Theater District, evening peak | 17 | 1,207 | 87% |

The 8 right ones are Tokaido Shinkansen trains at Shin-Yokohama (99% really get off). Which period a train reaches a stop in is approximate, so the counts can be off by a few.

**Riders aboard**, added up over every stretch, the account against demand: Yamanote 66%, Meijo 74%, Line 1 85%, Line 1a 96%, the 46 other lines together 100%.
With the fix the four come to 100% (worked out by hand with no limit of room, `fix.py`).

**Cause.** `alight_shares` in `sim/src/track/boarding.rs`. Each stop lets off demand's alightings divided by the riders arriving. The riders arriving are added up from boardings and alightings,
which can't say how many were aboard at the first stop. For a run fed by the run before, the code takes the fewest that keeps the sum from going below zero. So at the lowest stop the sum is
exactly zero and everyone gets off, and at every other stop the share is too high. Yamanote in the morning peak: demand has 36,639 aboard at the first stop one way.
The same rule run by hand with the guess gives 0.66, 0.74, 0.85 and 0.97, which is what the account shows. Demand knows the true number: `LineDemand.loads`. It is never sent.

**Rule.** A stop lets off demand's alightings over the riders demand has arriving there, those who stayed on from the run before included. (`docs/track-and-service.md` 6.6 says this already.)

**Change.**
1. `app/src/game/boarding.ts` `packRiders`: after `n0, n1`, per period, the riders aboard as each run reaches its first stop: `loads` on the run's first stretch, minus the boardings there, plus the
   alightings there, at least 0. Run 0's first stretch is `loads[p][0]`, run 1's `loads[p][n0 - 1]` (`stretchIndex`). Ten numbers a line.
2. `boarding.rs`: `LineRiders` holds them, `set_riders_day` reads them, `alight_shares` starts a fed run from them. The loop that looks for the lowest sum goes. A run that isn't fed still starts at 0.
Nothing else changes: `ride_km` and `line_alight` read the same shares, and the second pass over fed runs stays.

**What else moves.** Only loop lines: loads, crowded stretches, waits and riders left behind go up where trains are full. Platforms' alighting figures in hovers follow. No trip, fare or cost.

**Old saves.** Nothing of this is saved. An old save shows the right loads after its first solve.

**Cases.** A circle; a circle run one way; an open line with one end carrying on (only the fed run reads its number); a line with its own return stops (`backCount`); an edit's first figures,
where `demandSteps.ts` scales loads, boardings and alightings together; a kind of day with no riders yet; loads that don't fit the stops (`figuresFit` false: send 0, as a new line).

**Tests.** The test packers of `set_riders` get the ten numbers (0, or the true ones in the two loop tests `a_circle_carries_its_riders_round_through_the_first_stop` and `t6855_...`);
no expected result should change, and one that does is a question. New: a circle that is never empty (riders 4 to 1 and 0 to 5): loads equal demand's at every stop. It fails today.
Then the typical save once: `node count.mjs typical x` in `artifacts/trainworld/scratch/t8625p` reads the saved riders and prints both tables (25 s; give `tail2.mjs`'s packed riders the ten numbers first). Goal: the four lines at 0.97 or more, and only Shin-Yokohama left.

**Worth it:** yes. Circle lines are common, and the fix is small and removes a guess. Opus builds or reviews it: the packing changes on both sides, so app and WASM land together.
Changelog, for Anita to see: "fixed trains on loop lines showing fewer riders than they carry". Docs: one clause in 6.6, that demand also gives the riders aboard at a run's first stop.

**January 1 by about 15:00:** safe if a builder starts in the morning and the full Rust run gets its turn. If the queue is long it waits: nothing breaks without it.

## Production files
- trainworld/sim/src/track/boarding.rs: small
- trainworld/app/src/game/boarding.ts: small
- trainworld/sim/src/track/boarding/tests.rs: packers and one new test
- trainworld/sim/src/track/wasm/crowding.rs, trainworld/sim/src/track/wasm/trip_memo.rs, trainworld/sim/src/track/wasm/ferry_tests.rs, trainworld/sim/src/track/wasm/bus_tests.rs: test packers only
- trainworld/docs/track-and-service.md: one clause
- trainworld/changelog/next.json: one item
