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

## Step A, 12-27
**Result: all seven judged loads meet "good enough"; in the middle of pass 1 it can still be 40% low.** One run per load, on Anita's computer,
always beside other builds (8 to 13 of 16 cores busy), always a fresh browser. Seconds; x = shown / real. Clock: from the save's
stations being read to the card going.

| judged load | workers | real | start | today's first figure | end of pass 1: left, rule, today | under 30 s with over 60 s left |
|---|---|---|---|---|---|---|
| New York (boblovespi-nyc-day489) | 3 | 66 | 1.01x | 1.77x, after 12 s | 30, 0.97x, 2.37x | 0 |
| player-big | 3 | 405 | 0.86x | 1.56x, after 34 s | 243, 0.84x, 0.63x | 0 (today 3) |
| player-big, Egypt's 68 cities off | 3 | 115 | 0.96x | 2.30x, after 22 s | 55, 0.99x, 3.19x | 0 |
| New York, one worker | 1 | 146 | 1.00x | 1.46x, after 11 s | 75, 1.07x, 0.95x | 0 |
| player-big, 6 cities off (blind) | 3 | 124 | 1.21x | 2.89x, after 23 s | 60, 0.95x, 0.83x | 0 |
| 13 zones, first opening (blind) | 3 | 105 | 0.91x | 1.39x, after 11 s | 53, 1.22x, 0.92x | 0 |
| Belgrade, first opening (blind) | 3 | 510 | 1.72x | 2.52x, after 9 s | 299, 0.86x, 0.81x | 0 |

- Fitted on: typical, Sao Paulo, Shanghai, Delhi, game-324, world-73, Osaka, Vienna, na383. Never fitted on: the seven above. The
  first four were looked at while choosing the rule's form; the three "blind" ones were run after it was frozen.
- **It took a second try.** Fitted on the first eight (nine cities at most), the start on na383 (92 cities, first opening) was 0.42x. I then
  counted connected groups of cities apart, gave opening a time per city and put na383 in the fit (0.67x there, no longer a test).
- Beside player-big ran a smoke check, beside Egypt off, one worker, na383 and Belgrade the 8800 build. player-big was not repeated: its
  card took 385 s, against 413 s on 12-26. "6 cities off" is player-big again, so 13 zones and Belgrade are the cleaner tests.
- Outside the limits, fit loads: Shanghai 1.54x after pass 1 (28 s left, 43 shown); Vienna 2.07x at the start (14 s real).
- **Weakest in the middle of pass 1**: player-big 188 s shown with 313 left; na383 36 with 74. Then it climbs: 36 s on player-big,
  64 on Belgrade (today 97 and 50). After pass 1 the mean miss is 3 to 18% (today 21 to 60%).

**1. Sizes.** A city's pass: its stations x the route stops of the lines serving it (2.8 us each) + its stations x the root of the
trips they can serve, in millions (5.5 ms each). Between cities: per connected group, stations x route stops (2.7 us each). Stations
x stops alone was 0.06 to 2.2x on left-out loads, with served trips 0.2 to 1.6x. Over a whole first pass the real work was 0.46 to 1.63x the size, so sizes alone are rough. The
between-city part is the worst: Belgrade took a quarter of its size, na383 1.7x. It is 5 to 78% of pass 1.
**2. Opening speed: no use, drop stage 2.** Over 16 loads the ms per MB opened and the calculating speed have a correlation of -0.43,
the wrong way. One computer only, so a slow computer isn't tested. One worker or three made no
difference to the time per piece (New York 57 and 58 s of work).
**4. The rule**
1. Every piece (city or group, period, commute or everyday) gets a time from its size; the opening is 2 s + 0.32 s per city + 6 s per 1,000 stops.
2. Time left = for each pass still to come, its busiest worker's pieces; plus what is left of the opening.
3. As pieces finish, cities and between-city trips each get this load's own speed: time taken / size done.
4. A piece that has run counts at its own last time in later passes, scaled by how the current pass goes against the last one.
5. Once a period's pass is in, the calculation says if its next pass has work (nothing crowded, or riders moved under 3%: none); until
   then passes 2 and 3 count as 0.77 and 0.57 of the first.
- Line 5 needs a new small answer from the sim; the replay took it from the logs. Without it player-big is 0.66x after pass 1 and the
  other six stay within 0.80 to 1.05x.
- The start needs each line's stops with the save's station list, and the plan of who calculates what before the network arrives.

By time: really left / rule / today's card (- = no figure yet, * = pass 1 done)

| at | New York | at | player-big | at | Egypt off | at | one worker | at | Belgrade |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 66/67/- | 0 | 405/349/- | 0 | 115/110/- | 0 | 146/147/- | 0 | 510/875/- |
| 15 | 51/49/93 | 80 | 325/200/535 | 30 | 85/69/206 | 40 | 106/114/168 | 80 | 430/393/1190 |
| 30 | 36/39/78 | 160 | 245/194/455 | 45 | 70/53/191 | 60 | 86/97/148 | 160 | 350/290/1110 |
| 45* | 21/22/22 | 240* | 165/143/75 | 75* | 40/40/32 | 80* | 66/58/63 | 280* | 230/194/173 |
| 60* | 6/7/10 | 320* | 85/93/93 | 90* | 25/29/16 | 120* | 26/27/39 | 400* | 110/106/104 |

- 13 zones: 0 105/95/-, 30 75/54/112, 60* 45/55/41, 90* 15/15/37. Six off: 0 124/151/-, 30 94/83/286, 60 64/55/256, 90* 34/37/24.
- Correction to the plan: "card up 465 s" and "98 s" held the harness's time before the save; the save's own card was 413 and 73 s.
- Skipped: player-big on one worker (about 20 min). The master behind the logs moved during the night (T-7927 landed in between).
- Scripts, in `artifacts/trainworld/load-time-left/`: `loadtwo.mjs` with `vite.loadlog3.config.mjs` (loadlog2 still fits master) logs a load;
  `fitrule.mjs` -> `rule2.json`; `replay6.mjs rule2.json 15 <log>` prints a table by time; `worst.mjs`, `opens.mjs`.
