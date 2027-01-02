# T-8665 plan: lines that wait are timed fastest first

Plan, 2027-01-01, against tree t8651 as of 09:10 (it lands first). [M] = counted today with a script, [R] = read in the code.
**Worth building:** no new rule or figure, only another order.
## Rule
**A line's waits are worked out after those of every faster line it waits for, so it sees their trains as they really run.**
`docs/track-and-service.md` "Waiting for faster trains" already promises this ("the faster trains as they really run"); only the order breaks it.
Track-rules row: none covers waits at passing stations, and none is needed, since no behaviour we state changes. Nothing for Anita.
## Why it happens [R]
`fit` (timing.rs) calls `passing_waits` once for every slower run and installs the results after the last one. So `stations_of` reads a middle line on its
average waits, or on `lead_in`'s times, which the install then replaces. `floor`, which puts a run back on its average waits, comes later still.
## How often [M]
47 of 149 saves have a line that waits and is waited for; the typical save has none. One weekday, slower trains leaving just ahead of a faster one that then catches them
(`artifacts/trainworld/scratch/plan-slowest/`: `count.mjs` on the trains as built, `order.mjs` a script copy of the waits in both orders):

| | As built | Script, order of today | Script, fastest first | Trains too late for their next departure |
|---|---|---|---|---|
| Big save, 5,326 trains | 807 | 775 on 485 trains | 169 on 145 | 336 -> 323 |
| Korea, 4,056 | 1,700 | 2,156 on 677 | 257 on 97 | 89 -> 87 |
| Community 2zx44bbq, 4,777 | not counted | 122 on 112 | 0 | 157 -> 179 |
| Community 54wwcscq, 936 | not counted | 271 on 60 | 8 on 5 | 13 -> 12 |

- Behind a faster line that never waits it is 21 (big) and 36 (Korea) as built, so the middle lines are the cause.
- The mean wait a trip stays the same (within 1 s on all four).
- The sim file I ran was built at 07:33, before the last review's mends. Big and Korea keep their size, not their exact numbers.

**What is left: rings**, and trains whose own later waits aren't counted in their time to the next passing station (found when built; the script counts them out too, so it missed them). Two runs can each wait for the other on different stretches (10 of the big save's 81 waiting runs, 15 of Korea's 72). One of them has to go first and reads
the other on its averages, as today. Timing the rings again made the big save worse (169 -> 725) and Korea a little better (257 -> 198), so: one pass. The goal's "no train" holds outside rings and later waits.
## What changes (timing.rs)
1. New `faster_first(cap, by)`: the keys of `wait_resources_of` in the order to time them. Depth first from each key in map order: first the runs it waits for
   (`plans_of(w).first().fast`), then itself; one already visited is skipped, which also ends a ring. By run, not line: by line there are far more rings.
2. `passing_waits` takes one run and its resources instead of looping over all. `fit` loops over `faster_first`: time the run, `install`, `floor` its line.
3. `floor` takes the lines and the runs to check, and `owed` in place of `found` (it only asks whether the line is being searched). `fit` calls it once for both runs of all redone lines right after
   `lead_in`'s install, then for the one run as in 2. Each new timetable is checked once: after single trains are dropped, a second check averages over the rest and could clear the run. `search_end_k` comes after the loop and then reads faster lines as they run too.
4. Unchanged: `train_waits`, `behind_gap`, `following`, `tail_follow`, the figures (`Plan::sweep`), capacity.
5. `docs/track-and-service.md`, same paragraph, one sentence: lines are timed fastest first; of two that wait for each other, one reads the other's average waits.

## What a player sees
- **Before:** with three speeds on one track, the slowest train sets off a minute or so before the middle one comes, which then crawls behind it to the next passing station. In the timetable chart their lines cross between stations.
- **After:** the slowest train lets it by first. Round trips, trains needed, costs and riders' times stay, except where a stored wait at a line's end changes at the next edit.
- No strings. One changelog item: "Where three speeds share a track, the slowest train lets the middle one pass too."
## What could go wrong
- **More trains miss a departure** on some saves (2zx44bbq: 22 of 4,777). Count it; over 1% fewer trips run on any of the three saves goes to the orchestrator before landing.
- **Stored end waits** can be a gap off in a save made between T-8651 and this. Only if an update went out with T-8651 and without this: raise `END_GAPS_LEVEL` with `save-levels/T-8665.level`. Otherwise no level.
- **Edit time:** the same work in another order; `floor` runs twice on few lines. `beside_moved` walks all pairs at each call: give it the line, so it walks only what it needs.
- It does not settle T-8671 (waits added up over a trip): the cap on a wait is untouched.
## Tests
- Part of `every_local_waits_for_its_express` (no unnamed test may be added): the Shinkansen world with a third line stopping at A, C, D, E and G, passing tracks at B to F, headways local 10, middle 12,
  express 8 min. `bad_passes(local, middle)` and `bad_passes(local, express)` are empty. Show it failing in today's order first; if it doesn't, change the headways, not the assert.
  **Corrected when built (notes/T-8665.md):** order alone isn't enough for this shape. The local's own later waits for the express still let the middle catch it, and the track can't carry
  10 / 12 / 8. As built: headways 15 / 15 / 10, the test asserts `bad_passes(local, express)`, and the rule itself: the local's waits worked out again from the trains as they
  run give the timetables it has, and worked out before the middle line's waits (the old order) they don't. The `bad_passes(local, middle)` goes to the task on later waits (T-8750).
- No changed expected results foreseen. One that moves is listed, old and new.
- `agent_cargo.py test --full`, `edit-work.mjs` typical, then big.
## Done when
That test passes, and a temporary count on typical, big and Korea shows the same trains on typical, and on the other two at least two thirds of these cases gone and trips run within 1%.

**Estimate:** 90 minutes, a third of it the full test run and the counts.

## Production files
trainworld/sim/src/track/timing.rs
trainworld/sim/src/track/timing/tests.rs
trainworld/docs/track-and-service.md

## From the orchestrator (01-01)
- Also in this task: the two wiki sentences of `T-8666-plan.md` on skipped departures (T-8666 is closed with them).
- It goes out in the same update as T-8651, so no save level of its own. Over 1% fewer trips run on any of the three saves: stop and report.
