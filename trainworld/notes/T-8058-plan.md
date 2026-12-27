# T-8058 plan: count how long the trip workers wait for each other on a load

First step only: a count, no change to the game. Helium. The save is T-7519's (notes/T-7519.md: 50 lines, 690 stations), then New York.

1. From the code, name each point where a demand worker waits for the others between rounds of a save's first calculation
   (`trainworld/app/src/workers/`, notes/T-7518-plan.md has the list as of 12-24; check it against master).
2. Load each save once from the published 0.5.2.1 build with 2 workers, and read per worker and round: time calculating, time
   waiting. Use counters the game already logs; if there are none, a temporary print in your own tree, taken out before the report.
3. Report a table (worker, round, calculating, waiting) and one figure per save: waiting as a share of the first calculation on the
   slowest worker.

**Decides:** over 5% on the middle save, the report proposes the smallest change that drops the wait, with what it would do to trip
figures (they may not change). At 5% or under, say so and the task closes.

Not in it: skipping quiet rounds (it changes figures and needs Anita's yes), T-7916's card, T-7919's early colors.

## Production files

- `trainworld/notes/T-8058.md`

## Checks

One load per save, at most 15 minutes of game time together; seconds are rough on this shared computer, shares are what counts.
