# Are the default country fares badly set? (2027-01-01)

Anita: "was playing in syria and like lowering the country fares increased profit a lot i think. im wondering if like the country fare mults are like clearly suboptimal".

**No. The countries are right against each other. In every country a city line earns most at about 2.5 to 4 times the default fare, and at 3 times the default every city line
tried earns at least 98% of its best. Lowering Syria's fares from the default loses money: 20% lower costs 18-20% of the profit, 40% lower costs 42-44%.** The default is under the
profit best everywhere on purpose (notes/T-2668.md section 4). Nothing to change.

Scripts and outputs: `artifacts/trainworld/scratch/fares0101/` (`city.sh`, `save.sh`, `table.py`, `short.py`, `model.py`, `real.py`). Build: 8800's of 12-31 (myce3tro).

## 1. How it is set

- **Default fare** (`app/src/game/income.ts` `incomeScale` line 87, `defaultScale` 105): the US fare (US$2.50 plus about US$0.20 a km) times (GDP a head over the US's)^0.5. GDP is the World Bank's
  at market rates (`countryIncome.json` `usd`), never under 2% of the US's. Syria is at that floor: US$0.35 plus US$0.0275 a km.
- **Running cost** (`runScale` line 47) and **upkeep** (`upkeepScale` line 53) follow the same power: Syria 0.14x the US's, Mexico 0.39x, Korea 0.63x.
- **What a fare weighs** (`fareWeight` line 80, demand rule M66): a dollar is 4.4 minutes in the US and (income)^-0.5 times that elsewhere, 31 in Syria. The two powers cancel, so the default base
  fare is about 11 minutes to a rider in every country, and fares, costs and riders' patience all scale together.
- **What they compare it with** (M55-M82, `sim/src/demand/kernel.rs` `car_choice` 774, `ratio_share` 746, `park_parts` 667): walking, and driving (time, 7 minutes to park, US$2.10 a trip plus US$0.1365 a km at 3 minutes a dollar
  in every country, paid parking by density). Everyone can drive; car ownership is not by country. Nobody stays home because of a fare, except where there is no way across.
- **The one thing in a city trip that does follow income** is paid parking: times (income / US$35,000)^0.5 below that income, so 0.23x in Syria. Driving downtown is easier in a poor country, so its best fare is a bit lower.

## 2. Profit a weekday by fare multiple

**Measured** in the game (its own rates, trips final at each fare): new Normal game, 8 km, 6 stations, double track one level down, 7 trains of 5 cars at the peak, the same trains at every fare. US$M.
T-8606 (up to 10% off running cost) is worked in by formula, as in notes/easy-0.6.md.

| City | GDP a head | 0.4 | 0.6 | 0.8 | **1** | 1.25 | 1.5 | 2 | 2.5 | 3 | 4 | 5 | Default earns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Damascus | 1,801 (floor) | 0.9 | 2.0 | 2.9 | **3.6** | 4.3 | 4.8 | 5.4 | 5.6 | 5.5 | 4.9 | 3.9 | 65% of best |
| Aleppo | 1,801 (floor) | 1.3 | 2.5 | 3.6 | **4.4** | 5.1 | 5.7 | 6.2 | 6.4 | 6.3 | 5.6 | 4.4 | 68% |
| Lahore | 1,801 (floor) | 3.0 | 5.2 | 7.0 | **8.5** | 9.9 | 10.9 | 12.2 | 12.7 | 12.7 | 11.9 | 10.4 | 67% |
| Dhaka | 2,597 | 14.1 | 23.0 | 31.2 | **38.6** | 46.6 | 53.5 | 64.0 | 70.3 | 72.9 | 70.8 | 65.5 | 53% |
| Cairo | 3,086 | 3.1 | 5.6 | 7.6 | **9.3** | 10.9 | 12.2 | 13.7 | 14.3 | 14.4 | 13.6 | 12.2 | 65% |
| Mexico City | 13,889 | 6.3 | 11.4 | 15.6 | **19.1** | 22.5 | 25.1 | 28.3 | 29.8 | 30.1 | 28.8 | 26.2 | 63% |
| Warsaw | 28,420 | 3.4 | 7.7 | 11.2 | **14.0** | 16.8 | 18.7 | 21.1 | 21.9 | 21.7 | 19.6 | 16.4 | 64% |
| Seoul | 36,227 | 12.4 | 22.4 | 31.1 | **38.8** | 46.8 | 53.4 | 62.9 | 68.7 | 71.8 | 73.1 | 70.7 | 53% |
| Houston | 90,027 | 0.0 | 4.9 | 9.1 | **12.6** | 16.2 | 19.1 | 23.0 | 25.0 | 25.8 | 24.8 | 22.2 | 49% |
| New York | 90,027 | 71.7 | 118.5 | 161.4 | **199.8** | 242.5 | 278.6 | 332.9 | 364.2 | 375.5 | 366.2 | 340.9 | 53% |

**Measured, players' saves** (whole networks, times what the save charges now):

| Save | 0.6 | **1** | 1.5 | 2 | 3 | Now earns |
|---|---|---|---|---|---|---|
| New Delhi, day 244 (11 lines) | 276 | **466** | 619 | 693 | 693 | 67% of the best tried |
| Manila, day 66 | 167 | **291** | 410 | 489 | 555 | 52% |
| Seoul, day 26 | 245 | **419** | 570 | 660 | 715 | 59% |
| Leeds, day 8 | 6.6 | **14.6** | 21.0 | 24.6 | 27.0 | 54% |

**Measured, longer lines** (sandbox, a lone line on the ground):

| Line | 0.4 | 0.6 | 0.8 | **1** | 1.25 | 1.5 | 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Across Damascus, 28 km, 8 stations | -1.5 | -0.7 | 0.0 | **0.6** | 1.1 | 1.4 | 1.8 | 1.9 | 1.8 | 1.1 |
| Homs to Hama, 46 km, 4 stations | -3.8 | -3.4 | -3.0 | **-2.7** | -2.5 | -2.3 | -2.2 | -2.4 | -2.6 | -3.2 |
| Damascus to Homs, 140 km, 2 stations | -5.7 | -5.2 | -4.8 | **-4.4** | -4.0 | -3.7 | -3.4 | | -3.9 | -5.0 |
| Philadelphia to New York, 130 km, 2 stations | -36.3 | -33.4 | -32.1 | **-31.8** | -32.5 | -33.7 | -36.7 | | -41.4 | -43.8 |

**Estimated** (`model.py`, one trip by the demand rules, 6 km): the best multiple by income and density of homes and jobs.

| | Syria | Bangladesh | Egypt | Mexico | Poland | Korea | US |
|---|---|---|---|---|---|---|---|
| Dense center (25k homes, 40k jobs a km2) | 2.15 | 2.25 | 2.3 | 2.85 | 3.2 | 3.25 | 3.25 |
| Middling (10k, 12k) | 1.75 | 1.75 | 1.8 | 2.05 | 2.3 | 2.35 | 2.35 |
| Spread out (3k, 4k) | 1.45 | 1.45 | 1.45 | 1.45 | 1.5 | 1.5 | 1.5 |

## 3. The pattern

- **Income**: small. The best is about 2.5x in Syria and 3-4x in Seoul and the US. At 3x everywhere no city line loses more than 2%, so a country-by-country correction is worth about 2%.
- **Density** matters as much: what the default earns is 53% in Dhaka (poor, very dense) and 64% in Warsaw. **Car ownership** isn't in the rules by country.
- **The top is flat**: from 2x to 4x every city line earns 86% or more of its best.
- **Leaving the default alone** costs a third to a half of the possible profit in every country, rich ones most, and carries 1.5-2.4 times the riders of the profit-best fare.

## 4. Why lowering could still have paid for Anita

Lowering pays only from above about 2.5x Syria's default. Measured on the Damascus line: from 4x to 2.5x +13%, from 5x to 2.5x +43%, from 7.25x (Syria at US fares, which is what "1.00x" means when the
reference country is the US) to the default 2.4 times the profit. So either the curve or Syria's multiple was high, or something else changed at the same time. Her save wasn't in Downloads, so this wasn't checked.

## 5. Change anything? No

- Raising all defaults to 1.5x would add 33-44% profit to the four saves above and lose 12-17% of their riders: a much easier game than the 0.6 she is happy with. A save keeps its own curve, so a higher start curve would touch new games only;
  a new income rule would move fares in old saves, in each country but the one they started in. (Read from the code, not run.)
- Real fares (`notes/T-2668/fares.csv`, 46 rail fares, Iran and Uzbekistan left out) are already below the default for a 5 km ride: the median real fare is 0.38 of the default under US$6k a head (11 systems),
  0.45 at US$6-20k (16), 0.70 above (19). Lahore 0.19, Cairo 0.25, Dhaka 0.41, Mexico City 0.19, New York 0.83. Real systems are subsidized; a move toward the profit best goes away from them, most of all in poor countries.

## Limits

One line a city, nothing feeding it. The trains stay the same at every fare: fewer riders could run with fewer trains, which would push the best fare up a little. Multi-country trips, buses, high-speed and maglev lines weren't tried.
