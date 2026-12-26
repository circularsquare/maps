# Loading card: a simpler time left (plan, 2026-12-26)

Anita agreed the approach on 12-26. Planning only: nothing is built, and no task id yet.

## What is wrong now
The card learns something real only when one of three passes over the whole network ends (`passesLeft`). Between them it
counts down from a guess, and once the guess is spent it shows a fifth of the time since the last pass (`leftOf`). So it
sits near 20 s, then jumps back to minutes. Logged on player-big.save (card up 465 s): 54 s shown with 135 s left, then
116 s shown with 120 s left.

## Her decisions (12-26)
- A time left from the start of the load.
- The bar never goes back.
- The bar does not pass half while the time left is still an estimate (T-4264's rule stays).
- Not based on how long things took last time: cities can be switched off between loads.
- The starting number must use the player's own setup (network and computer).

## Design
Time left = work still to run x this load's speed. One rule, corrected as pieces finish.
1. First seconds: the size of the work from the save as it is now (active cities, the share of each the network reaches,
   lines, stops, the trips between cities), the cores in use, and this browser's speed from its last load. On a first
   load, a typical speed for that number of cores.
2. While city data opens: the same size, with the speed measured from that opening, if step A shows it predicts well.
3. Once pieces finish: their real times replace their guesses and correct the speed for what has not run. Passes 2 and 3
   use this load's own times for the same city and period.
- A round waits for its slowest worker, so a round's time left is its busiest worker's.
- A piece running past its expected time holds the time left or raises it; it never runs down to a floor.
- The bar is time gone / (time gone + time left), never back. When the estimate grows it slows or waits.
- The bar stops at half until the time left is measured: everything still to run has been timed once in this load, which
  is when pass 1 has ended. That was 210 s into the 465 s card on player-big and 61 s into 98 s on New York.
- Count only the work the card waits for: through the round it goes at, and only the zone in view's cluster when that is
  solved ahead.

Goes: the fitted model (`SOLVE_FIT`), each save's remembered wait as the card's figure (Settings still reads it),
`later` and `lateRate`, `passesLeft`. `GUESS_TOP` stays. Edits keep `editLeft.ts` for now; they could move to this rule later.

## Step A, before any game code: test the starting number on logs
- Which mix of city size, reach, lines and stops predicts a city's pass time, and the trips between cities? The latter is
  the hard part: about 75% of the work on player-big, about a third on New York.
- Does the speed of opening city data predict the speed of calculating? If not, drop stage 2.
- Loads: New York, player-big, player-big with some cities off, a save opened for the first time, and one worker.
- Good enough: the starting number within 2x; within about 25% once pass 1 is done; never under 30 s shown with over a
  minute left.

## What the replays showed (two loads, one run each; other work was running on the machine)
Mean miss over the calculation, seconds:

| | card now | stored times per city | this load's own times, all cities alike at first |
|---|---|---|---|
| player-big | 93 | 37 | 50 |
| boblovespi-nyc-day489 | 15 | 4 | 13 |

- Stored times are out: with the between-city time 3x off, player-big's miss was 107 s.
- With own times, the outside figure stops mattering about 150 s into player-big: the answers are the same without it.
- Biggest rise on player-big with cities alike at first: 174 s, early in pass 1. Better sizes are what should cut that.
- The replays knew each worker's list of passes and assumed each pass takes 0.9 of the one before, a value picked after
  seeing these two loads.

Logs and scripts: `artifacts/trainworld/load-time-left/` (`replay5.mjs <log> none 1 30` prints the table by time;
`vite.loadlog2.config.mjs` serves the game with the logging added, live reload off, since landings reload the page).
