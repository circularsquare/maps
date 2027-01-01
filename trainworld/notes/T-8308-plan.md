# T-8308: trains on loop lines carry the riders who stay on past the first stop

On lines whose trains carry riders on past an end (circles, and ends where trains go round without reversing), every train is shown with too few riders, all day. For 0.6.

**What a player sees.** On a circle line the trains on the map, the train and line panels, the load by hour, Average load and the crowded stretches are too low. At one or two stops in each direction a fairly full train drops to nobody and fills again. Trips, fares and money are right: they come from demand, not from this account.

**Counted** (typical save, one weekday of 13,200 trains; riders solved once in node, commutes and everyday trips, without trips between cities):
113 trains go from over 20% of the rated load to empty at a stop that isn't an end, 8 of them rightly (Tokaido Shinkansen at Shin-Yokohama, where 99% get off). The worst three: New York's Line 1 at
Theater District, 44 trains at midday (88% really get off), 36 the other way in the morning peak (92%), 17 in the evening peak (87%). The counts can be off by a few.
**Riders aboard**, over every stretch, against demand: Yamanote 66%, Meijo 74%, Line 1 85%, Line 1a 96%, the 46 other lines together 100%.

**Cause.** `alight_shares` in `boarding.rs`. Each stop lets off demand's alightings over the riders arriving, and those are added up from boardings and alightings, which can't say how many were aboard
at the first stop. For a run fed by the run before, the code takes the fewest that keeps the sum from going below zero. So everyone gets off at the lowest stop, and at every other stop the share is too
high. Demand knows the number (`LineDemand.loads`); it is never sent.

**Rule.** A stop lets off demand's alightings over the riders demand has arriving there, those who stayed on from the run before included. Trains on a loop run as on any other day: nobody starts it empty.

**Change.**
1. `app/src/game/boarding.ts` `packRiders`: after `n0, n1`, per period, the riders aboard as each run reaches its first stop: `loads` on its first stretch (`loads[p][0]`, and `loads[p][n0 - 1]` for run 1)
   minus the boardings there plus the alightings there, at least 0. Ten numbers a line. All 0 unless `figuresFit` holds **and** `loads` has as many periods as `board`.
2. `boarding.rs`: `LineRiders` gets `aboard`, `set_riders_day` reads it, `alight_shares` starts a fed run from it. The loop that looks for the lowest sum goes.
3. `simulate_line_pass`: the first pass of a fed run no longer starts from nobody. `carry_in` becomes an `Option`. None (the first pass) means not known yet: the period's `aboard` is added to the first stop's
   arrivals, spread over the period in the shape its own riders come in. Some (the second pass) is the riders the run before really brought, as now. The second pass runs for every fed run, also when
   nobody was brought, since the first pass's riders were only a stand-in.

**Why the stand-in.** Two passes from nobody miss S of the riders aboard at the first stop, S being the share who stay aboard a whole lap. With riders from 4 to 1 and 0 to 5 on a six-stop circle S is 0.25,
and the loads come out 17.5, 8.75, 18.75, 9.375 for 20, 10, 20, 10. With the stand-in the first pass hands on all 10, and the second is exact. What is left of a wrong time of arrival is S of it.
Typical's loops hide this: S is at most 0.7% in any period (0.4% on Yamanote), which two passes turn into at most 0.03% of the load. That is why the sum by hand said 100%. A short or quiet loop, such as a bus circle, can have a large S.
Repeating the pass instead needs a stopping rule and more work: at least one pass more for each fed run to see that nothing changes, and three or four at S = 0.25.
**Cost on the big save**, from a packed network of it (331 lines, 6 of them loops, 12 fed runs, 224 of 6,320 stops): the stand-in adds no pass; repeating adds at least 12, about 3% of the account's work.
Both double where a queue lasts the night, as today.

**What else moves**, on loop lines unless it says so. No trip, fare, cost or achievement.
- Loads, crowded stretches, the crowding panel, waits and riders left behind go up where trains are full.
- **The Issues list** can gain a crowding row (3% of riders left behind, or a quarter of the trains full). On typical: **none today, none after**. Line 1 leaves about 3,960 behind for 2,660, of 1.6 million.
  Loop trains over the rated load somewhere: 12 of 2,356, before and after. Crowded stretches marked on the map: 3 for 1. (`issues.mjs`: today's build, given riders that come to the same loads.)
- Riders in the past 24 hours can go down on a loop so full that more are turned away. That is right: they didn't board.
- On connecting lines, the crowd changing from a loop train is shared over its trains by their loads, so its timing within the hour shifts. Its size doesn't.
- The one rider shown for a train, and the alighting figures in hovers, read the new shares.

**Old saves.** Nothing of this is saved. An old save shows the right loads after its first solve.

**Cases.** A circle; a circle run one way; one end carrying on (the fed run alone reads its number); both ends carrying on; a loop where nobody rides past the first stop; a line with its own return stops
(`backCount`); an edit's first figures (`demandSteps.ts` scales loads and riders together); a kind of day with no riders yet; a loop's opening day, where the first trains may carry up to S of a few riders nobody boarded; accepted.

**Tests.** Packers of `set_riders` get the ten numbers: 0, or the true ones in `a_circle_carries_its_riders_round_through_the_first_stop` and `t6855_...`. The `LineRiders` literal and the direct `simulate_with` call near line 756 of
`boarding/tests.rs` change shape. No expected result should change; one that does is a question. New: the circle above, never empty, its loads equal to demand's 20, 10, 20, 10 at every stop, within 2%. It fails today.
Then typical once (25 s): `count.mjs` in `artifacts/trainworld/scratch/t8625p`, with the ten numbers added to its saved riders in `tail2.mjs` (`make2.py` writes it again). Goal: the four lines at 97% or more, only Shin-Yokohama left.

**Build.** Opus builds or reviews. The packing changes on both sides, so app and WASM land together, by about 15:00 on January 1 if the full Rust run gets its turn. Docs: 6.6 says where the riders aboard at a run's
first stop come from, and what the two passes start from. Also the comment on `set_riders` in `wasm/boarding.rs`. Changelog, for Anita to see: "fixed trains on loop lines showing fewer riders than they carry".

## Production files
- trainworld/sim/src/track/boarding.rs: small
- trainworld/sim/src/track/wasm/boarding.rs: a comment
- trainworld/app/src/game/boarding.ts: small
- trainworld/sim/src/track/boarding/tests.rs: packers and one new test
- trainworld/sim/src/track/wasm/crowding.rs, trainworld/sim/src/track/wasm/trip_memo.rs, trainworld/sim/src/track/wasm/ferry_tests.rs, trainworld/sim/src/track/wasm/bus_tests.rs: test packers only
- trainworld/docs/track-and-service.md: one clause
- trainworld/changelog/next.json: one item

## After the review (January 1, settled by the orchestrator)
Step 3's "as now" is wrong on a cold day: riders a fed run takes from the run before must wrap round the day as a platform's
own arrivals do. Brought after `t0 + DAY`, they join the same clock time at the start of the day. Without it every train leaving
the first stop within one lap after 3:00 drops all who ride on (until 7:00 on a 4-hour loop). The warm rerun stays as it is.
Test, in the circle case: the first train after 3:00 leaves stop 0 with about demand's load. If this takes more than about
15 lines of production code, leave it out, land what is built, and file it.
