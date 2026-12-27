# T-7995: what the new train numbers do to two players' games

New modes, landing 6 (notes/T-7581-plan.md). A measurement: nothing lands on master but its notes file. After T-7930. Written 12-27 by reading, nothing run, not checked yet.

Hers, 12-24: the new train and high-speed numbers are measured on the two player saves first ("yes"); "we could probably raise running costs a bit", judged on these figures. Her yes on the figures lets landing 7 put the numbers in, under the next rules only. The final numbers are settled later, on the new long trips (landing 19).

## The question

How many riders and how much profit do the typical and the big player save gain or lose, and which lines, when trains and high speed take the new rows? And how do upkeep by use (landing 14) and dearer running change that?

## The three runs a save, in one tree

| Run | Address | Rows |
|---|---|---|
| today | no query | published play |
| next | `?channel=next` | the next rules as on master: Metro and Intercity exist, trams carry 0.75, boats start faster, tighter ramps and curves, upkeep by country |
| new | `?channel=next` | the same, with the tree's change below |

New against next is landing 7 alone; next against today is what is in already. The tree's change, params.rs `NEXT_TRAIN_TYPES` only, never landed from here:
- Train: `top_kmh` 140, `riders_scale` 0.9375 (150 / 225 a car)
- High speed: `accel` 0.8, `dwell_s` 60, `riders_scale` 0.875 (140 / 210 a car)

The tram stop's new price ($4M) changes no running game, so it isn't measured.

## Steps

1. A tree; the two rows; `write_track_specs`; the tree's WASM (`agent_cargo.py wasm`). Runs "today" and "next" are made first, on the unchanged tree, then "new".
2. One probe file in the scratch folder for `play.mjs do --file`, which reads and writes one JSON a run. It imports the page's own modules (`import('/src/game/...')`, as checks/l10n-shots.mjs does), so every figure is the one a player would see:
   - rides a day; for each line: riders, `lineRunningADay`, fares (`incomeByDay`), `st.upkeep` times `lineUpkeepFactor`, type, cars, trains at each demand level, average speed, round trip, train-km a day;
   - `dayProfit`, and the network's fares, running and upkeep on their own;
   - each pool's owned and needed cars and the price of the shortfall (game/fleets.ts `fleetStock`);
   - trains held out of service by full track, a line (`line_held`, game/capacityKinds.ts);
   - boardings and alightings a day at each station, its kind and level, and its country; built track-km by kind, level, tracks and country, for step 4.
3. For each save and run: `play.mjs start <save> --port <yours>` (with `--query channel=next`), the clock stopped, `do 'wait.final()'` until it answers, then the probe. The big save's load and trips are long: start it in the background, ask again when a wait times out, at most the cores the ledger gives. Two saves by three runs, one after another.
4. **Worked out from the JSON, no more runs**, on "next" and "new":
   - running costs at 1.5 and 2 times (riders don't depend on them);
   - upkeep by use, by the plan's figures under "Upkeep by use": the flat rates cut, $10 a boarding or disembarking ($5 at tram stops, $2 at bus stations), $50 a train-km ($25 a tram), all times the country's factor. Stations by riders (T-7996) and track by trains (T-7997) each on their own, then both.
5. notes/T-7995.md: one table a save (rides, fares, running, upkeep, profit in the three runs, then profit with each of step 4's changes); the 10 lines whose profit falls most and the 10 that lose most riders from next to new, with type, trains a day and country; the cars short and their price; lines whose trains are newly held at stations (a 60 s stop holds a platform longer); how many lines make a loss in each.
   And **what upkeep does to an old game on the day of the change** (T-7996 and T-7997 point here): a row each for stations and track with the day's upkeep before and after, by country; the 10 lines that pay most more and the 10 that save most, with riders and trains a day; how many lines go from profit to loss and back; and whether the network's day goes from profit to loss.

Before trusting it: the "today" run's rides and profit against what the save's own Money tab says, and the sum of the lines' fares against the network's.

## Limits

Trips are master's, before the long trips switch, so this is a first reading. A loaded game buys no cars, so lines run by a headway are counted as if the missing cars were bought (`fleetsNeeded`), and the shortfall's price is reported beside the profit.

## Done when

The two tables answer the question above, with a two-line proposal for Anita: put landing 7's numbers in under the next rules, yes or no, and what running costs should do. The tree is dropped.

A benchmark worker's job: about 40 minutes of work, plus the big save's machine time three times. No production files.
