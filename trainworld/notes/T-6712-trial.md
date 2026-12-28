# T-6712 trial: would another holiday list, or holiday trips that fade less, fix New York - Florida? (12-27)

**No. Miami's total is about half of real, and New York is not worse than Miami's other partners.** Trips past about 500 km are low in the whole US.
None of a to e changes that. Recommended: leave the list and the fade as they are, and look at the number of trips past 500 km as its own task.

All figures: trips on the average day, both ways, in thousands, master's rows of 12-27, each zone's own weekend factor. The setup gives T-6712.md's five "now" figures exactly.
**Real**: "tickets + cars" = airline tickets (DB1B, April-June 2024, 10% sample) + car trips in NextGen 2022. "NextGen" = its air, rail and car trips. Japan: the trunk survey, fiscal 2015.
NextGen's pair table only has pairs of 1,000 a day and more, so cars, and "real" with them, are a floor.

## 1. The totals, unscaled, over 700 km

| | Game | Flyers alone | Tickets + cars | NextGen | Game / tickets + cars |
|---|---|---|---|---|---|
| Miami (with Fort Lauderdale, Palm Beach) | 105 | 134 | 204 | 205 | **0.51** |
| Orlando | 66 | 118 | 167 | 140 | 0.39 |
| Tampa | 40 | 62 | 90 | 67 | 0.44 |
| Las Vegas | 42 | 84 | 104 | 85 | 0.41 |
| Lee County / Sarasota / Escambia | 30 / 11 / 15 | 30 / 17 / 20 | 47 / 23 / 24 | 39 / 10 / 11 | 0.64 / 0.50 / 0.60 |
| New Orleans / Honolulu / Hawaii County / Kauai | 19 / 15 / 8 / 2 | 29 / 27 / 17 / 6 | 38 / 27 / 17 / 6 | 24 / 7 / 5 / - | 0.50 / 0.55 / 0.50 / 0.40 |
| Missoula / Atlantic County | 15 / 9 | 12 / 3 | 14 / 3 | 5 / 3 | 1.09 / 2.67 (its people fly from Philadelphia) |
| **Florida, five places** | 252 | 360 | 531 | 462 | **0.47** |
| 26 biggest places not on the list | 1,581 | 1,818 | 2,539 | 2,402 | 0.62; middle one 0.54 |
| the same without New York, Los Angeles, Chicago | 948 | 1,341 | 1,813 | 1,680 | 0.52 |
| New York / Los Angeles / Chicago | 355 / 154 / 124 | 204 / 147 / 125 | 338 / 184 / 204 | 333 / 147 / 242 | 1.05 / 0.84 / 0.61 |
| Atlanta / Denver / Nashville | 69 / 49 / 22 | 88 / 106 / 47 | 139 / 143 / 68 | 187 / 171 / 51 | 0.50 / 0.34 / 0.33 |

**Whole US** (each trip once; flyers are every airport pair in the country): over 300 km 4,407 against 3,414, over 500 km 2,099 / 2,439 (0.86), over 700 km 1,568 / 2,051 (0.76), over 1,000 km 1,204 / 1,677 (0.72), over 1,500 km 740 / 1,143 (0.65).
- So far trips are low nearly everywhere and Florida only a little lower than other big cities. A bigger Florida share takes from Atlanta, Denver and Chicago, also low.
- **Why it was missed**: the country is fitted to all trips over 300 km together (4.9 a person a year, NextGen 5.2, NHTS 3.7). On counted pairs of 300-500 km the game has 1.2 to 1.4 times real, past 500 km half.
- **"7.7M / 11.3M / 12.6M visits" is not a comparison with a count.** Listed places were sized to get the share of real that ordinary pairs get, 0.335 (`s3/final/a.txt` line 3). Miami's 42 counted pairs over 500 km: 71 against 191 (0.37); New York alone 0.34, and no trend with distance (0.41, 0.35, 0.35, 0.47 from near to far).

## 2. A line New York - Philadelphia - Baltimore - Washington - Richmond - Savannah - Jacksonville - Orlando - Miami
| Pairs | Game | Real | |
|---|---|---|---|
| under 300 km (10 pairs) | 1,127 | 1,578 (NextGen, all lengths) | real has commuters in it, the game's figure doesn't (commuting is separate). Orlando - Miami, 297 km: 25 against 45-48 |
| 300 km and up (26 pairs, 6 not in NextGen's table) | 125 | 211 (tickets + cars + rail; NextGen 220) | 0.59; without New York - Washington (54 against 65) 0.49 |
| of these, over 700 km | 48 | 131 | 0.36 |
| of these, Miami's own | 30 | 82 | 0.37 |

## 3. The options
Every place makes as many faraway trips as now. US and Japanese sizes solved again by `solve.py`'s rule. c: the extra visitors' fall with distance (people's stays 1.4).

| | Real | a. now | b. more places | c. 1.1 / 0.8 / 0.5 / 0.2 | d. b + 0.8 | e. list at 1.0 |
|---|---|---|---|---|---|---|
| New York - Miami | 51.9 | 17.9 | 18.2 | 17.6 / 17.3 / 16.9 / 16.3 | 17.3 | 18.7 |
| New York - Tampa | 12.3 | 6.7 | 6.8 | 6.7 / 6.6 / 6.5 / 6.4 | 6.6 | 7.1 |
| New York - Orlando | 25.7 | 10.5 | 10.9 | 10.5 / 10.4 / 10.2 / 9.8 | 10.7 | 12.0 |
| New York - Chicago | 21.4 | 25.2 | 23.2 | 24.9 / 24.5 / 24.0 / 23.4 | 22.4 | 24.5 |
| New York - Los Angeles | 18.8 | 13.9 | 12.8 | 13.7 / 13.4 / 13.0 / 12.4 | 12.2 | 13.6 |
| Chicago - Miami / Orlando | 11.5 / 8.4 | 3.3 / 2.1 | 3.3 / 2.2 | 3.2 / 2.1 at 0.8 | 3.3 / 2.2 | 3.4 / 2.4 |
| New York - Las Vegas | 7.5 | 3.2 | 3.2 | 3.7 / 4.2 / 4.9 / 5.6 | 4.4 | 3.3 |
| New York - Atlanta | 20.1 | 12.7 | 11.8 | 12.8 / 12.8 / 12.8 / 12.6 | 11.8 | 12.2 |
| Tokyo - Osaka | 138.5 | 112.4 | 109.9 | 112.6 at 0.8 | 110.2 | 110.3 |
| Tokyo - Okinawa / Sapporo | 15.3 / 25.2 | 9.9 / 18.1 | 10.2 / 18.5 | 10.4 / 18.1 at 0.8 | 10.7 / 18.4 | 11.8 / 18.9 |
| Madrid - Barcelona / Beijing - Shanghai | 38.3 / about 50 | 23.7 / 22.1 | same | 24.0 / 22.0 at 0.8 | 24.0 / 22.0 | 23.1 / 22.0 |
| Miami / Orlando over 700 km | 204 / 167 | 105 / 66 | 112 / 71 | 106 / 69 at 0.8 | 112 / 73 | 112 / 77 |
| US miss, unused half: ordinary / listed | | 2.45 / 3.37 | 2.36 / 3.16 | 2.47 / 3.39 at 0.8 | 2.38 / 3.19 | 2.52 / 3.10 |
| Japan miss, unused half: ordinary / listed | | 1.52 / 1.71 | 1.51 / 1.68 | 1.52 / 1.73 at 0.8 | 1.52 / 1.70 | 1.55 / 1.54 |
| Unlisted places lose, US / Japan | | | 7.3% / 2.9% | 0.6% / 0.1% at 0.8 | 8.5% / 2.9% | 2.7% / 2.8% |

Miss: how many times off a typical pair is, against tickets + cars (500 km up; Japan 400), sizes from half of the pairs, judged on the other half, five splits. Set as "listed": today's list.
- **b** adds Hamilton County (Chattanooga), Hartford, Denver, Cass County (Fargo), Salt Lake City, Buffalo, Hinds County (Jackson), Nashville, Nagasaki, Kagoshima: counted trips at least 1.35 times what ordinary pairs lead one to expect, 3 pairs or more. Few are holiday places. Denver and Salt Lake City were left out before as places where people change planes, and tickets show them high too. The 353 US pairs with neither kind of place get worse: 2.13 to 2.25, 0.65 to 0.60 of real. Not worth it.
- **c** moves New York - Las Vegas and nothing in Florida, which goes down: Las Vegas and Hawaii take New York's trips. No value beats today's on unused pairs.
- **Visits a year, M (a / b / c 0.8 / d / e)**: Miami 11.2 / 12.5 / 11.2 / 12.4 / 12.6, Orlando 11.0 / 11.9 / 11.0 / 11.9 / 13.3, Tampa 4.8 / 5.3 / 4.8 / 5.2 / 5.5, Las Vegas 11.4 / 12.1 / 11.2 / 11.9 / 12.4, Lee 3.9 / 4.4 / 4.1 / 4.6 / 4.8, New Orleans 3.1 / 3.3 / 3.2 / 3.5 / 3.4, Escambia 2.4 / 2.6 / 2.9 / 3.1 / 2.9, Missoula 2.1 / 2.0 / 3.2 / 3.1 / 2.6, Atlantic 1.8 / 1.9 / 1.7 / 1.8 / 2.2, Sarasota 0.9 / 1.2 / 0.9 / 1.2 / 1.0; Okinawa 3.5 / 3.7 / 3.5 / 3.6 / 4.5, Sapporo 3.1 / 3.2 / 3.2 / 3.3 / 3.4. No count splits visitors from residents there. Counted visitors: Honolulu 1.3 / 1.3 / 1.4 / 1.4 / 1.7 of 3.3, Hawaii County 1.1 / 1.2 / 1.2 / 1.2 / 1.5 of 3.1, Kauai 0.4 / 0.4 / 0.4 / 0.4 / 0.5 of 1.1.

## 4. What would move the total (for scale, neither was asked for)
| | Miami / Orlando over 700 km | New York - Miami | What it costs |
|---|---|---|---|
| US list sized to 0.53 of counts in place of 0.335, still at 70% | 163 / 106 | 24.5 | unlisted US places lose 12.7%; New York - Atlanta 12.7 to 10.3 (20.1), Los Angeles 13.9 to 12.2 (18.8); miss, unused half: ordinary 2.44 to 2.76, listed 3.27 to 2.25 |
| every place makes 1.3 times the faraway trips | 136 / 86 | 23.2 | US over 300 km 5.6 a person a year (real 3.7 to 5.2), New York - Chicago 32.7 (21.4). Better in both countries: all-pairs miss US 2.70 to 2.20, Japan 1.54 to 1.35; Tokyo - Osaka 131 (138.5) |

The second one treats the cause but needs fewer 300-500 km trips to keep country totals: a refit of `far_w` with the nearby kind's reach, judged by distance band and not on "over 300 km" alone, in all countries with such counts. Not tried here.
How it would be made: the list = the `faraway` column of `holiday_places.csv`, then `market_zones.py --holidays <ids>`, then rows. The fade = one new number in `longhaul.json`, used in the rows run, the sim and the app, with the holiday part kept apart. `far_w` = one number, then rows. Then freeze and sync; no zone sums again unless the nearby kind changes.

## 5. Uncertain
- NextGen counts its air trips up to twice where people change planes, and some of its long car trips may be flights (`research/us-long-trips-nhts-vs-nextgen.md`). Flyers alone is the safest floor: Miami's game total, all ways of travelling, is 0.78 of it.
- April to June isn't Florida's peak. Airports serve people from smaller places around them, so big cities' real figures are somewhat high; NextGen, which goes by home, gives Miami the same 205.
- Pairs under 1,000 a day aren't in the tables, so the misses lean towards "too few". The raw NextGen file is no longer on disk. Places are at their centres. c was run for the US, Japan, Spain and China only.

Scripts and output: `artifacts/trainworld/scratch/t6712-trial/` (`base.py`, `counts.py`, `totals.py`, `trial.py`, `split.py`, `line.py`, `scale.py`).
