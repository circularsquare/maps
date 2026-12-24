# T-7658: a train turning back at a station isn't passing it

Written by the orchestrator from the reading of T-7631's builder (nothing run). Found while counting T-7631 on the biggest player
save, player-big (notes/T-7631.md).

## The fault

An express's stop moves to an outer track, and the express waits there, for a "passing" train that is a local which ended at that
station, turned back beyond it and ran out again. HSR5 at Banha and Shibin El-Kawm and HSR2 at Asyut moved for no gain; HSR5 needs a
fourth train. The choice (`outer_plat_ops`) is in 0.5.1 too; T-7631 only brought it more stations.

## Rule

A line never passes the station where it ends, wherever its trams or trains turn back. One exception: the router's own
lean in `plat_uses` (step 4), which stays as it is.

"The train goes on in the same direction" doesn't work as the test: T1C stops at Banha, turns beyond it, then runs back through the
way HSR5 runs. The stored fact both sides can use is the first and last stop in `line_runs`: one new function
`Network::ends_at(line, station)`, false on circles.

## Steps

1. `ends_at` in platgoal.rs, beside what reads `line_runs` there.
   **Changed after the code review of 12-24 (orchestrator 23; it replaces step 2's ranking below):** a line that ends at the station ranks after every line that
   goes on, so it is never the reason another line's stop moves out, and its own stop may move out for an express. It stays in the list. `ends_at` compares
   the stop node, not the station; on separate pieces the faster run's end is looked for among its own nodes in that station. Both runs' ends count.

2. `outer_plat_ops` (passing.rs) ranks a line that ends at the station as one that stops there. Dropping it from the list instead could
   move HSR5 as "the only line there".
3. `plan` (overtake.rs): no passing point at a station where the faster line ends. Three places there set `passing`; the test goes
   on all three, by the stop's node, also where the two are separate pieces of one complex.
4. `plat_uses` stays as it is: a lean of at most 1.5 s, and changing it moves routes.
5. One sentence in docs/track-and-service.md, in "Waiting for faster trains", and the sentence there that states
   which line `outer_plat_ops` counts as passing.

## Production files

- trainworld/sim/src/track/platgoal.rs
- trainworld/sim/src/track/passing.rs
- trainworld/sim/src/track/overtake.rs
- trainworld/sim/src/track/overtake/tests.rs
- trainworld/docs/track-and-service.md

**Budget row:** Trip figures, sim, with the full suite.

## What a player sees

Trains stop waiting for a train that only turns back there, so some round trips get shorter. No new text or control. Changelog: a fix.

## Saves whose stop already moved

The wait goes in all of them, since waits are worked out on opening. The stop stays on the outer track (about 65 s a round trip on HSR5,
a guess) until the player picks the other platform; editing the line moves it
back only where the inner track saves more than the tie the router allows. No repair step on opening. No count of
the stops affected in the tree.

## Proof, and when it is done

The player-big figures are a helper's, right after the landing (artifacts/trainworld/scratch/t7631/open_save.mjs and cmp_open.py); the
builder does the last two points. At peak on player-big, against the build with T-7631:

- HSR5 on track 2 at Banha and 1 at Shibin El-Kawm, HSR2 on track 2 at Asyut, when the choice is made afresh; no wait at any.
- HSR5 within 1% of 4,952 s with 3 trains; HSR2 within 1% of 25,562 s with 17.
- T1A's waits of 52 s and 42 s gone. T1C, T2G and Desert Rail within 1% of 4,884, 5,344 and 37,721 s, no extra train.
- West Bank at Asyut and Line 10 at Medina still move: there a train really passes.
- One test in overtake/tests.rs, with a line that really runs through as the control; start from `shinkansen()`
  there. If the fault doesn't show in two runs, stop and report the shape needed.
- held-saves --landing with 0 failures (T-7631: 11 saves, 407 lines).

## Simpler models looked at

One fact read from the stored runs, used by both sides, replaces two separate ideas of "passing". Storing a "passes here" mark per line
and station would be a second copy of `line_runs`.
