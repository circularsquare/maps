# Is 0.6 easier than 0.5.2.1? (2026-12-31)

Anita: "is the game too easy now? ... did average person gain too much?" And: "i didnt realize stations and track got cheaper. they did?"

**No. Most companies earn less in 0.6 and building costs the same, so growth is about a tenth slower. Cities whose jobs moved to the
center (Korea, Spain, Thailand tried) are the exception: 5-11% more profit.** Only the daily upkeep of track and stations got cheaper, never their build price.

Scripts and outputs: `artifacts/trainworld/scratch/easy06/` (`runs.sh`, `first.sh`, `built.mjs`, `pay.py`). 0.5.2.1 is its published build, 0.6 is
8800's (53eb28e4a, its own world data). Each save was opened in 0.5.2.1, saved there, and that file opened in 0.6.

## How the figures were read

- **Measured:** fares, running cost and upkeep of a weekday, from the game's own rates with trips final. On two saves (Leeds, Manila) the clock also ran a
  whole day in both versions: the ledger gave the same four figures to 0.1.
- **Measured:** build prices, from each version's own price function on the same network (`built_cost`), and what Construct charged in a new game.
- **Estimated:** T-8606 (up to 10% off running cost; on master, not in this build), worked out per line from the speed its trains reach, averaged by stop
  distance. It gives back 2-9% of running cost. All 0.6 profits below have it, but for the column that says without.
- **Estimated:** the split of upkeep into flat, riders and train-km (the sum is measured).
- **Not covered:** maglev at 1.5x (no save has it), elevation tiles and road crossings (blocked in the page, same in both).

## Build prices (US$M, the same in every country in both versions)

| | 0.5.2.1 | 0.6 | |
|---|---|---|---|
| Double track a km: ground, +1, -1, -2 | 37.5, 75, 75, 120 | 37.5, 75, 75, 120 | same |
| High-speed, tram, street tram, busway, monorail track | | | same |
| Train station, 200 m: ground, +1, -1, -2 | 75, 90, 125, 150 | 75, 90, 125, 150 | same |
| Tram stop: ground, +1, -1 | 2, 2.4, 3.3 | 4, 18, 25 | **up** |
| Terminal, park and ride, waiting room, passage | | | same |
| Cars: train 2.5, high-speed 3.75, tram 2 | | | same |
| Starting money | 10,000 | 10,000 | same |

- A 130-160 km line on the ground costs 1% less: water under about 100 m wide no longer needs a bridge (read from the code, not taken apart).
- There is no country factor on building or trains in either version. Running cost has had one since before 0.5.2.1; upkeep gets one in 0.6.

## Upkeep (US$k a game day, at France's prices; US 1.35x, Korea 0.85x, India 0.23x; 0.5.2.1 charged one price everywhere)

| | 0.5.2.1 | 0.6 |
|---|---|---|
| Double track a km: ground, viaduct, cut and cover, bored | 35, 50, 100, 130 | 15, 30, 80, 110 |
| Station, underground station | 50, 200 | 10, 40 |
| Each rider boarding or disembarking at a train station | 0 | US$10 |
| Each train-km | 0 | US$50 |

## Young companies, one weekday (US$M)

| Save | Fares | Running (with T-8606) | Upkeep (0.6: flat + riders + train-km) | Profit | Profit without T-8606 | Build + trains | Payback, days |
|---|---|---|---|---|---|---|---|
| Leeds, day 8 | 25.9 -> 25.0 | 5.9 -> 6.2 | 2.9 -> 4.3 (1.5 + 2.6 + 0.2) | 17.1 -> 14.6 (-15%) | 14.3 | 5,219 -> 5,274 | 304 -> 362 |
| Seoul, day 26 | 446 -> 517 | 52.7 -> 59.0 | 8.4 -> 39.3 (2.6 + 35.2 + 1.5) | 385 -> 419 (+9%) | 414 | 11,741 -> 11,666 | 30 -> 28 |
| Manila ("world"), day 66 | 343 -> 351 | 20.7 -> 23.8 | 7.8 -> 33.6 (0.8 + 32.0 + 0.7) | 315 -> 294 (-7%) | 292 | 11,586, same | 37 -> 39 |
| Seoul, day 113 | 641 -> 750 | 146 -> 169 | 22.0 -> 62.1 (7.8 + 50.2 + 4.1) | 473 -> 519 (+10%) | 512 | 32,206, same | 68 -> 62 |
| Hong Kong, Pearl River, day 199 | 2,667 -> 2,665 | 428 -> 475 | 113 -> 497 (60 + 426 + 11) | 2,127 -> 1,693 (-20%) | 1,667 | 142,236 -> 143,300 | 67 -> 85 |
| New York, day 239 | 2,552 -> 2,548 | 688 -> 757 | 209 -> 570 (139 + 411 + 19) | 1,655 -> 1,222 (-26%) | 1,151 | 239,333, same | 145 -> 196 |
| Sydney, day 3 | 200.5 -> 200.9 | 19.0 -> 21.9 | 4.0 -> 15.9 (2.2 + 12.9 + 0.9) | 177 -> 163 (-8%) | 162 | 7,562, same | 43 -> 46 |
| New Delhi, day 244 | 584 -> 576 | 46.3 -> 53.1 | 19.8 -> 56.9 (1.9 + 53.9 + 1.2) | 518 -> 466 (-10%) | 464 | 31,474 -> 31,455 | 61 -> 68 |
| Helsinki, day 5 (ferries, loses in both) | 78.4 -> 79.2 | 163 -> 164 | 3.4 -> 5.5 (1.4 + 3.6 + 0.5) | -87.9 -> -90.3 | -90.9 | 4,353 -> 4,494 | none |

- Median of the eight that make money: profit -9%.
- Riders (boardings) where traced: Seoul day 26, work trips +16%, the other kinds within about 4%. Manila, work +7%, most others down 3-7%, airport up. Long trips are under 1% of riders in both.
- Networks with trams would cost 1-4% more to build (Leeds 1%, Helsinki 4%, San Francisco 2%), from the dearer stops.

## One plain first line, new Normal game (8 km, 6 stations, double track, Train with 5 cars, 7 trains at the peak; US$M)

| City | Level | Build + trains, both versions | Fares | Profit a weekday | Payback, days |
|---|---|---|---|---|---|
| New York (rich, dense) | ground | 903 | 235 -> 229 | 227 -> 201 (-12%) | 4.0 -> 4.5 |
| | -1 | 1,544 | 235 -> 229 | 226 -> 200 (-12%) | 6.8 -> 7.7 |
| Houston (rich, spread out) | ground | 873 | 23.3 -> 24.0 | 15.7 -> 13.5 (-13%) | 56 -> 64 |
| | -1 | 1,509 | 23.3 -> 24.0 | 14.2 -> 12.6 (-12%) | 106 -> 120 |
| Mexico City (middle) | ground | 876 | 24.8 -> 24.8 | 21.5 -> 19.4 (-9%) | 41 -> 45 |
| | -1 | 1,515 | 24.8 -> 24.8 | 20.1 -> 19.1 (-5%) | 76 -> 80 |
| Dhaka (poor) | -1 | 1,670 | 45.1 -> 43.9 | 41.9 -> 38.6 (-8%) | 40 -> 43 |
| *Jobs moved to the center in 0.6:* Seoul | -1 | 2,251 | 41.5 -> 48.7 | 35.0 -> 38.7 (+11%) | 64 -> 58 |
| Madrid | -1 | 1,608 | 80.2 -> 91.2 | 73.4 -> 77.1 (+5%) | 22 -> 21 |
| Bangkok | -1 | 1,520 | 40.1 -> 45.0 | 36.0 -> 38.3 (+6%) | 42 -> 40 |

- Dhaka on the ground has no comparison: 0.5.2.1 refused a station beside water in both places tried. The first line drawn there is not in the table.
- The same line with Metro picked in 0.6 makes 3% more than with Train (New York 205, Dhaka 39.6, before T-8606).
- No Chinese city was measured: Guangzhou's trips were not in when its figures were read, with the computer full of other work. China's big cities had their jobs moved too, so they
  probably behave like Seoul and Bangkok.
- **Long lines:** one lone line with 3 stations, New York to Philadelphia and New Delhi to Agra, loses money in both versions (-20 -> -21, -13 -> -5).

## Which rule does it

1. **US$10 per rider boarding or disembarking** is the biggest: 6-16% of fares. It is 411 of the 504 New York loses before T-8606, and as much as
   the whole drop or more in Manila and New Delhi. It weighs most where riders change trains a lot (New York, Hong Kong).
2. **Running cost** up 50 cents a car-km: 1-6% of fares; T-8606 gives back a quarter to a half of the rise.
3. **Lower flat upkeep** gives back 1-6% of fares, most in poor countries (New Delhi 19.8 to 1.9).
4. **Denser centers (T-791)**: +12-17% fares in Seoul, Madrid and Bangkok. This is the one thing that makes 0.6 easier. (Inferred: work trips
   are what grew and only these cities' packs changed this way; no run with the old jobs in 0.6.) Cities whose pack changed this way hold
   about 29% of the world's city trips: most of China, Korea, the Philippines, Thailand, Vietnam, Spain, half of Indonesia.

## The two late companies, with T-8606

San Francisco -42% becomes about -38% (23 a day back), the typical save -11% becomes about -9% (35 a day back).

## Recommendation

Nothing to bring back: no case has a payback over 25% shorter; the largest drop is 10% (Seoul). What stays true in both versions is that a first line in Manhattan pays back in 4-5 days
and late companies sit on cash; that is as it was in 0.5.
