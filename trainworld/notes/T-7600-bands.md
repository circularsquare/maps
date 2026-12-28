# T-7600: domestic long trips by distance, and what would fix it (12-27, for Anita's talk about T-6712)

Asked by world data after `T-6712-trial.md`. **Anita, 12-27: "yeah maybe later. its a known issue i guess. but it seems not that extremely off."** Not scheduled. Nothing is built, nothing changes for 0.6. Trips per 1,000 residents on the average day, master's rows of 12-27, places at their centres.

**In short.** The game makes too many trips of 300-500 km and somewhat too few of the longest, in the US and in Japan. The cause is the nearby kind, which falls too slowly with distance: at 300-500 km it is 6.6 of the US's 7.1.
Fixing it is one retune of two world numbers. It is worth doing some time after 0.6, and it does **not** fix New York - Miami (18 to 20-23 thousand of 52).

## 1. By distance
| | 300-500 km | 500-700 | 700+ | Source of real |
|---|---|---|---|---|
| US, game (nearby + faraway) | **7.1** (6.6 + 0.5) | 1.6 (0.5 + 1.1) | 4.8 (all faraway) | |
| US, real: diary survey | **5.0** | 1.5 | 5.0 | NHTS 2017, all trips, route miles / 1.2; 5.3 / 1.7 / 5.0 at 1.15, 4.4 / 1.3 / 4.7 at 1.3 |
| US, real: tickets + the diary's cars | - | 1.3 | 5.8 | DB1B 2024 Q2 for air |
| Japan, game | **3.4** (2.6 + 0.8) | 0.76 | 0.96 | |
| Japan, real | **2.6** | 0.85 | 1.32 | MLIT 2015, every pair counted |
| China, game / real | 4.9 / 3.1 at 300-700 km | | 1.9 / 2.2 | rail charts and air; car a guess |
- **How low the US's far trips are depends on the source.** Over 700 km the game has 0.96 of the diary, 0.83 of tickets + diary cars, 0.76 of tickets + NextGen's cars (T-6712-trial). NextGen has 2.3 times the diary's ground trips over 300 miles, and some look like
  misread flights (`research/us-long-trips-nhts-vs-nextgen.md`). Over 1,500 km: 1.09, 0.71, 0.65. Air alone is a count, so the longest trips are low for certain (US 1,500 km up: 2.3 against 2.8 flyers alone).
- **Europe: nobody here has a count by distance.** Its totals over 300 km are right or high (France 8.1 of 8.0, Germany 6.5 of 6.3, Spain 9.5 of 7.0) and its six counted big pairs are at 0.63 (Madrid - Barcelona 25 of 38 thousand).
- **The other half is who gets the trips.** The 30 US cities with the most flyers (45% of people) have 58% of the game's trips over 700 km and 73% of tickets. The truth is between: people from small places fly from those airports. In Japan at 300-500 km all pairs
  are 1.28 of real together and the counted big ones 1.04; in the US 1.43 and 1.24. So small pairs have too many everywhere.

## 2. Was it seen when the model was fitted
Yes, and it was left. `T-7600.md`, "The same in fine distance steps" (12-24): Japan and the US are over at 150-500 km, "that points at how fast the shorter kind falls with distance (too slowly)". Steepening it was the next test on the list (`T-7600-state.md`, 12-24 15:35). Then the
split form came, and the test was not picked up again. The fit judges a country on 100-300 and over 300 km only, which can't see it: too many at 300-500 km fill the total, so the faraway level came out low. The low pairs were in the plan ("the middle US pair past 500 km at 44%", New York -
Miami 14,400 of 58,400), without this reason.

## 3. What was tried (`grid.py`, `levers.py`)
Off by = how many times off, over the bands above; US real = mean of the two sources.
| | US off by | Japan off by | Totals over 300 km, 19 countries | US pairs 700+ | Japan pairs 700+ | Europe's six | New York - Miami (52) | - Chicago (21-27) | San Francisco - LA (41) | Sydney - Melbourne (17) |
|---|---|---|---|---|---|---|---|---|---|---|
| now | 1.18 | 1.25 | 1.43 | 0.45 | 0.69 | 0.63 | 18 | 26 | 46 | 27 |
| faraway x1.3 alone | 1.27 | 1.17 | 1.51 | 0.58 | 0.89 | 0.72 | 23 | 34 | 59 | 35 |
| nearby steeper past 150 km (power +0.4) | 1.08 | 1.19 | 1.40 | 0.45 | 0.69 | 0.54 | 18 | 26 | 45 | 27 |
| **steeper, faraway x1.15** | **1.06** | **1.10** | **1.39** | 0.51 | 0.79 | 0.58 | 20 | 30 | 51 | 31 |
| steeper, faraway x1.3 | 1.16 | 1.06 | 1.41 | 0.58 | 0.89 | 0.63 | 23 | 34 | 58 | 35 |
- **The 300-700 km handover isn't it.** Handing over at 300-500 km instead brings the US closer (5.7 at 300-500), but Japan's 300-500 goes up (3.5) and Tokyo - Osaka to 172 thousand (138). A flatter fall of the faraway kind (1.0) moves the bands little and puts New York - Los Angeles at 22 (19).
- **More draw for dense places** (power +0.25 to +0.5) brings the 30 cities to 61-64% and New York - Miami to 23-29 at today's level, but New York - Chicago goes to 32-38. No.
- Trips of 100-300 km: 5-7% fewer in the US and Japan, 3-4% in Germany and France; typical miss a little better (1.58 to 1.51, rough, at centre distances).
- What it doesn't fix: Europe's big pairs stay low (Madrid - Valencia loses some), and the pairs that are too high already (San Francisco - Los Angeles, Sydney - Melbourne, New York - Chicago) go up by 11-15%.

## 4. Worth it?
**After 0.6, as one step, if at all.** For: both countries with a real count by distance get clearly closer, no country is touched alone, no new rule. Against: the nearby curve's power (`A` 2.37) is shared with trips abroad, so every zone's sums, the border numbers and all rows are made again;
players see 25-30% fewer trips of 300-500 km in the US (15-20% in Japan) and about 15% more past 700.
Not tested: the real change of `A` (here only the part past 150 km was steepened, on finished rows, without new sums), and the holiday list solved again on top.
"Done when", if it is picked up: US and Japan within 1.1 by band, country totals over 300 km no worse than 1.43, 100-300 km no worse than now.

Weak spots: the diary has about 2,100 sampled trips past 500 km and is from 2016-17; two countries decide the shape; Japan has no weekend or holiday split.
Scripts and output: `artifacts/trainworld/scratch/t7600/bands6712/` (`model`, `nhts`, `levers`, `grid`; one core, read only).
