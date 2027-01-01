# T-8699: how long a line waits for faster trains (design, for Anita's yes)

Track lead, 2027-01-01. Read from the code, this morning's stored counts and a small script; nothing built, no game opened. Anita, 01-01: "maybe we just let players set like 'this line should be highest
priority' or like 'this line can wait up to this long' idk. and have it automatically go rather than setting each stop manually".
**Her yes to part 2, 01-01 about 10:48**, on the picture: "yeah limit longest wait looks nice. tho there should be a little padding". For part 2's plan: in the game today the Limit button and the Speed limit stepper below it are about 3 px apart too, as the row with the button is left out of `.rows > li`'s 28 px. Both pairs (Longest wait and Wait limit, Top speed and Speed limit) share `.top-speed`: give its rows the 28 px, and 4 px above the first, as under the schedule table. Part 1 is the orchestrator's yes, after the count.
Picture: `C:\Users\anita\projects\maps\artifacts\trainworld\review\t8699-wait-limit.png`.

## The design, two parts
1. **Automatic waits stop being silly (no setting).** Today a slow train waits for any express that would come within the safe distance before the next passing place, even if the express would lose
   seconds. New rule: **a slow train waits only if the wait is at most 5 times what it saves the faster train.**
2. **One limit per line.** Under "Waiting for faster trains" in the line's panel: a row "Longest wait" with a "Limit" button, like "Top speed" has. On, a "Wait limit" row with a stepper, 1 min a click, from 0. It holds
   at every station. It starts at the longest wait now, rounded up, so turning it on changes nothing. Off is how every line starts.

Part 1 first: it gives most of what she asked for ("have it automatically go"), and the limit is then for taste. Each can land without the other.

## Her questions and the orchestrator's
- **Would anyone set it higher than the game does now?** No, so it only goes lower. The game stops at the line's own gap between trains minus the time to clear the platform (longer blocks its next train), or one gap of the
  express plus the minute or two to follow it (the next express catches it just the same). Waiting for more expresses in a row: local every 20 min, express every 5, 8 stops, the local
  waits 10 min more and the express gains 0.6. Her "up to 10 minutes" is already allowed where both lines run every 12 min or less often. Longer waits also made lines with few trains never settle (T-3238).
- **Highest priority?** Not a setting of its own. The faster line always goes first already; a slower line that should wait for nobody is a limit of 0. At equal speed no train catches another, so there is nothing to
  decide (under 30 s apart counts as equal). One thing it could still do is weigh the express more when the game places departures: see T-8692 first.
- **One station apart?** Left out. She turned down a per-station "Always hold locals here" on 12-01 (T-4858), and Exact already sets a longer stop at one station. Add it only if players with a line limit ask.
- **Where does a line wait, for whom, how long?** The panel has it: round trip, "Waiting for faster trains", the three biggest stations and the express at each. It lacks the longest single wait (the rest are averages,
  both ways added), so that is the new row. The schedule window's chart draws the waits already. Nothing new there.

## What a limit costs
Below about 3 minutes almost nothing can pass (the express has to arrive, go by and get clear), so a low limit works like 0. Local and express every 10 min, 20 stops, three passing places, one way
(the express takes 15 min with a clear track):

| Limit | Local waits | Express loses |
|---|---|---|
| none | 11.3 min | 0 |
| 4 min | 5.8 | 4.5 |
| 0 to 2 min | 0 | 16.8 |

The express's panel shows it under "Behind slower trains", naming the local. No warning is added.

## Why part 1
Same line, both every 15 min: today the local waits 21.2 min one way and the express loses 0.1. With the rule, 3.1 and 0.2. Cause: an express that would be 20 s too close at the next passing place makes the local
wait 9 min, and the next express does the same again. `overtake.rs` `sweep` and `train_waits` both have the test.
36 made-up cases (3 lines, 12 pairs of headways), minutes lost an hour by all trains: 2,241 today; 1,905 at 5 times, 1,845 at 3, 1,840 at 2. I take 5: at 3, a local every 10 min with one passing place stops letting an express past,
which loses 1.7 min, and "express stuck behind a local" is what players do report. No case got worse at 5 by over half a minute for the express.
**Not known: how much it moves real lines.** Count before building, with cores free (step 1 below).

## Who meets it
149 saves: lines wait for faster trains in 73, 872 of 13,139 running lines. Averages per train in the busiest hours counted: half wait under 2.2 min a round trip, a tenth over 14.5; 20 lines spend over a fifth of the round trip waiting. At one
station, 58 lines average over 4 min. In the player reports I had at hand nobody asks for a limit or a priority; they report expresses stuck behind locals. So: P2 for part 1, P3 for part 2.

## Strings (part 2; she reviews)
| String | Where |
|---|---|
| Longest wait | new, row label |
| Limit | reused from Top speed |
| Wait limit | new, row label |

Part 1 has none. A changelog item each. Wiki `slower-trains.md` and "Waiting for faster trains" in `docs/track-and-service.md` change with each part.

## For the plan, after her yes
1. **Done 01-01: 21% fewer minutes lost, but 4 of 1,445 express runs lose over 1 min more (`T-8699-plan.md`).** **Count first** (a script, no build): the 49 saves dumped in `scratch/plan2241/`, today's rule against 5 times: waits, express loss, round trips, trains needed. Go on if total minutes lost fall and no express
   loses over 1 min more one way; otherwise it comes back to me.
2. Part 1 is one shared function that says whether a wait is worth it, called by `sweep` and `train_waits`, so figures and trains keep one rule. It changes figures, so the landing's figure diff will show it and tests with a passing place may need new
   expected values, each listed.
3. Part 2 is one number per line beside the speed limit (`line_limit`: saved, undone, copied with the schedule as that is), taken as a further minimum in the same two places, and in the two keys that remember results (`Plan::outcome`'s and
   `key_into`). The longest wait has to come from the trains' own timetables, not the averages. Trams too; buses and ferries never wait this way.
4. Order: after T-8651 and T-8652 (same code). T-8683 caps the waits at the ends; part 1 should make them rarer, so count its lines again. T-8692 chooses placement by the same costs: plan it with part 1 in, or its numbers will move.
   T-8671 (waits added up over a trip) stays its own task: the limit is per station.

Track rule rows: none. Goals: none less true. Scripts: `artifacts/trainworld/scratch/track-lead/t8699/` (`limit.mjs`, `phase.mjs`, `worth.mjs`, `one.mjs`, `dist.mjs`). They use a script copy of the sweep from `plan2241/lib.mjs`.
