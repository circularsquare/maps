# T-7995: what the new train numbers do to two players' games

New modes, landing 6 (notes/T-7581-plan.md). A measurement: nothing lands on master but its notes file. After T-7930. Written 12-27 by reading, nothing run. Checked 12-27 (notes/T-7995-check.md): the simplest way, with fixes; they are folded in.

Hers, 12-24: the new train and high-speed numbers are measured on the two player saves first ("yes"); "we could probably raise running costs a bit", judged on these figures. Her yes on the figures lets landing 7 put the numbers in, under the next rules only. The final numbers are settled later, on the new long trips (landing 19).

## The question

How many riders and how much profit do the typical and the big player save gain or lose, and which lines, when trains and high speed take the new rows? And how do upkeep by use (landing 14) and dearer running change that?

## The three runs a save, in one tree

| Run | Address | Rows |
|---|---|---|
| today | no query | published play |
| next | `?channel=next` | the next rules as on master: trams carry 0.75, boats start faster, upkeep by country. Its tighter ramps and curves change no track that is laid, and no line of these saves is a Metro or Intercity |
| new | `?channel=next` | the same, with the tree's change below |

New against next is landing 7 alone; next against today is what is in already. The tree's change, params.rs `NEXT_TRAIN_TYPES` only, never landed from here:
- Train: `top_kmh` 140, `riders_scale` 0.9375 (150 / 225 a car)
- High speed: `accel` 0.8, `dwell_s` 60, `riders_scale` 0.875 (140 / 210 a car)

The tram stop's new price ($4M) changes no running game, so it isn't measured.

## Steps

1. **A tree.** Runs "today" and "next" are made first, on the unchanged tree. Then the two rows, `agent_cargo.py test write_track_specs --ignored`, `agent_cargo.py wasm`, Vite started again (`node trainworld/checks/dev-nowatch.mjs <port>`), and the "new" runs. Before the first of those, read `TRAIN_TYPES.train.topKmh` on the page: 140, or the page still has the old files.
2. **The six runs**, one after another, each a game of its own:
   - `play.mjs start <save> --port <port> --timeout 170`, with `--query channel=next` for "next" and "new", and no `--run`, so the clock stands. The saves: `C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/player-typical.save` and `player-big.save`. If one opens with a "since opening" banner, `start` wants `--banner-task` with an open task: ask the orchestrator which.
   - `do 'wait.final()' --timeout 170`, asked again until it answers. On the ledger's 3 cores the big save takes 10 to 18 minutes a run.
   - the probe (step 3), then `play.mjs stop`: one browser at a time.
   The big save keeps its "today" run: Anita compares with what players have now.
3. **The probe**, one file in the scratch folder for `do --file`. It imports the page's own modules (`import('/src/game/...')`, as checks/l10n-shots.mjs does) and writes its JSON to the scratch folder itself, since the answer is cut at 3,000 characters.

   **It waits first.** `wait.final()` doesn't wait for the countries: until their borders are in and the clock has been told each one's prices, upkeep under the next rules reads at world prices, which looks fine and is wrong. Wait until `zonesLoaded` has stopped rising, `marketDue` is false, `incomeByDay[0]` belongs to the version of `demandByDay[0].view`, and **the upkeep adds up**: `edgeUpkeepHere` over the edges, `nodeUpkeepHere` over the built stations and ports and `busUpkeepHere` over the bus lines (ferries have none) come to `m.upkeep.total` within 0.1%.

   **Everything is an ordinary weekday's**: `demandByDay.value[0].view`, `incomeByDay.value[0]`, `lineRunningADay`, `dayProfit(w, incomeByDay.value[0], m)`. Not `demandView` and not `state.trips()`, which give the average day.
   - The network: rides, fares, running, upkeep, profit, cash; each pool's cars owned and needed and the price of the shortfall (`fleetStock`).
   - Each line: name, country, type, status, cars, trains at each demand level, whether its trains are set by a headway or by hand (`l.auto`), average speed, round trip, riders, fares, `lineRunningADay`, upkeep (`st.upkeep` times `lineUpkeepFactor`), its `run` and `ride` shares by region, trains held (`tw.client.query({ what: "lineHeld", line: l.num })`, `heldTrains`).
   - Each line's **train-km a day** from its running cost: `l.runCost` for the weekday's five periods, each times its hours, over `(run_train_km + cars x run_car_km) x 100`. That has the night and the last trains' way home in it; the three demand levels don't.
   - Each line's boardings and disembarkings at each stop, with the stop's kind, level, one platform or two, region, and whether its city is active. Each edge's `edgeUpkeepHere`, kind, height that sets its rate, and region.
4. **Worked out from the JSON, no more runs**, on "next" and "new":
   - Running costs at 1.5 and 2 times (riders don't depend on them).
   - Upkeep by use, by T-7996's and T-7997's plans, each on its own and then both. Prices by country are **`upkeepScale(country)`**, never `runScale(country)`, which is 0.74 of it. In an inactive city everything is free.
     - Track, flat: each edge's `edgeUpkeepHere` times (1 - cut / (rate x the kind's factor)), the rate `upkeepRateAt`'s, the cut 200 (trams 100, busways 0) in the same real US$. Written so, the share of single track, of a partly built piece, of a height between two levels and of the country is already in it.
     - Track, trains: train-km times $50 (a tram $25), by `upkeepScale` over the line's `run` shares. Rail lines only.
     - Stations, flat: T-7996's table by kind, two levels blended as today, times 0.6 with one platform, times the country's scale. What upgrades and bus routes cost stays as it is.
     - Stations, riders: each line's boardings plus disembarkings at a stop, times that stop's rate, times its country's scale. Summed line by line, never from a station's own total, which has its bus riders: a bus's riders pay at bus stations alone.
5. notes/T-7995.md: one table a save (rides, fares, running, upkeep, profit in the three runs, then profit with each of step 4's changes); the 10 lines whose profit falls most and the 10 that lose most riders from next to new, with type, trains a day and country; the cars short and their price; lines whose trains are newly held at stations (a 60 s stop holds a platform longer); how many lines make a loss in each.
   Also **lines that stop running** in any run (status), by name and why. For the lines that fall most, whether their trains are set by a headway or by hand: slower trains cost a headway line more trains, and a line set by hand its frequency. And the save's cash beside the price of the cars short: could the player pay it.
   And **what upkeep does to an old game on the day of the change** (T-7996 and T-7997 point here): a row each for stations and track with the day's upkeep before and after, by country; the 10 lines that pay most more and the 10 that save most, with riders and trains a day; how many lines go from profit to loss and back; and whether the network's day goes from profit to loss.

Before trusting it: the lines' fares minus their running costs minus `m.upkeep.total` is `dayProfit`, and step 3's upkeep sum holds in all six runs. Not against the Money tab, whose days are past ones, perhaps a weekend, with loans, trains and construction in them.

## Limits

Trips are master's, before the long trips switch, so this is a first reading. A loaded game buys no cars, so lines run by a headway are counted as if the missing cars were bought (`fleetsNeeded`), and the shortfall's price is reported beside the profit.

## Done when

The two tables answer the question above, with a two-line proposal for Anita: put landing 7's numbers in under the next rules, yes or no, and what running costs should do. The orchestrator drops the tree.

A benchmark worker's job: about 40 minutes of work, plus 30 to 55 minutes of machine time for the big save's three runs. No production files.
