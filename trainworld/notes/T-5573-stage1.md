# T-5573 stage 1: long trips on the times-dearer curve, measured (2026-12-07)

Measuring only: no game change. Her 12-06 pick: long trips (visits, business, leisure, 25 km and more) use the
same curve as city trips, written for any number of options: each option weighs 1 / (its cost)^power, and its
share is its weight over all the weights. Long trips get their own power. This note shows what powers 3, 4, 5, 6,
8 and 10 do, next to today's rule.

**Recommendation: power 8.** It is the only power that lands her own guess for a slow line (60 km/h: about 5%);
it fits the ten published corridors about as well as today (and better than powers 3-6); it softens today's cliff
between rail and the plane; and it moves her bus line from under 1% to about 4%. Power 10 is the closest
alternative. Powers 3-5 make the plane far too strong on short corridors (New York - Washington: a quarter of all
trips fly, against 5% in life).

## How it was measured

- **Today's rule**: a long trip's train, car and plane are scored by the gap in minutes, at a scale that softens
  with the drive's length. A 16-minute gap on a 160-minute drive cuts the odds about 2.7 times.
- **The new rule**: the same costs (in perceived minutes: time plus fare at each income group's minutes a
  dollar), split by 1 / cost^power. The plane-or-car split that the game stores per pair of places follows the same rule.
- **Corridors**: the game's own long-trip solve on the real places (their market data, income groups and car
  costs as the game gives them), with one lone line between the two main stations at the real best train time, 2
  trains an hour, the starting fares (high-speed lines at 1.5 times above the base), midday. Every zone pair's
  costs were recorded once and every power worked out from them. Today's column matches the solve's own rail trips
  exactly on every corridor.
- Shares are **of all trips between the two places**, most of which have no station near them on a lone line
  (between 20% and 65% have one). So "rail of rail + plane" here is lower than a city with a full network would show.

## The ten corridors

Rail / plane / car, % of all trips between the two places; then rail's share of rail + plane.

| Corridor (published rail of rail + plane) | today | power 3 | 4 | 5 | 6 | **8** | 10 |
|---|---|---|---|---|---|---|---|
| Shanghai - Beijing (86%) | 40/60/0, 40% | 28/55/17, 34% | 32/57/12, 36% | 34/58/8, 37% | 36/59/6, 38% | **38/60/3, 39%** | 39/60/2, 39% |
| Beijing - Guangzhou (about 25%) | 34/66/0, 34% | 22/70/8, 24% | 24/72/4, 25% | 26/72/2, 27% | 27/72/1, 28% | **29/70/0, 30%** | 31/69/0, 31% |
| Tokyo - Osaka (85%) | 24/4/72, 85% | 15/32/53, 32% | 17/28/55, 37% | 18/25/57, 42% | 19/22/59, 47% | **21/17/62, 55%** | 22/13/65, 63% |
| Tokyo - Fukuoka (11%) | 28/72/0, 28% | 18/64/18, 22% | 20/68/12, 23% | 22/70/8, 24% | 23/72/6, 24% | **25/73/2, 25%** | 26/73/1, 26% |
| Paris - Lyon (about 92%) | 63/12/24, 84% | 45/26/29, 63% | 50/23/27, 69% | 54/21/25, 73% | 57/19/24, 75% | **61/17/23, 78%** | 62/15/23, 80% |
| Paris - Marseille (73-82%) | 61/39/0, 61% | 42/43/15, 49% | 47/43/10, 53% | 51/42/7, 55% | 54/42/5, 56% | **57/41/2, 58%** | 59/40/1, 60% |
| Madrid - Barcelona (78%) | 64/14/22, 82% | 43/27/30, 61% | 48/24/28, 67% | 52/22/26, 71% | 56/20/24, 74% | **60/18/23, 77%** | 62/16/22, 79% |
| London - Edinburgh (45%) | 50/43/8, 54% | 30/41/29, 42% | 33/41/26, 44% | 36/41/23, 47% | 38/41/21, 48% | **42/41/17, 51%** | 45/41/14, 52% |
| New York - Washington (79%; plane 5% of all) | 5/1/94, 84% | 6/26/68, 20% | 6/21/73, 23% | 6/16/78, 27% | 6/13/81, 32% | **6/8/87, 42%** | 5/5/90, 53% |
| New York - Boston (53%; plane 4% of all) | 2/0/98, 92% | 6/20/74, 22% | 5/14/81, 25% | 4/10/86, 29% | 4/7/89, 34% | **3/3/94, 46%** | 2/2/96, 59% |
| Gap from published (lower is better) | 0.86 | 1.39 | 1.25 | 1.15 | 1.07 | **0.92** | 0.84 |

The gap is the average distance between the game's and the published rail share, measured in odds
(the measure T-1431 and T-1546 used).

## The stored plane-or-car split

The plane's share of the trips not taken by train, per pair of places:

| Corridor | today | 3 | 4 | 5 | 6 | **8** | 10 |
|---|---|---|---|---|---|---|---|
| Shanghai - Beijing | 100% | 76% | 83% | 87% | 91% | **95%** | 98% |
| Beijing - Guangzhou | 100% | 90% | 95% | 97% | 99% | **100%** | 100% |
| Tokyo - Osaka | 5% | 38% | 34% | 30% | 27% | **21%** | 17% |
| Tokyo - Fukuoka | 100% | 78% | 85% | 89% | 93% | **97%** | 98% |
| Paris - Lyon | 33% | 47% | 46% | 45% | 44% | **42%** | 40% |
| Paris - Marseille | 100% | 75% | 81% | 86% | 90% | **95%** | 97% |
| Madrid - Barcelona | 38% | 47% | 46% | 45% | 45% | **43%** | 42% |
| London - Edinburgh | 84% | 58% | 61% | 63% | 66% | **70%** | 74% |
| New York - Washington | 1% | 28% | 22% | 17% | 14% | **8%** | 5% |
| New York - Boston | 0% | 21% | 15% | 11% | 7% | **3%** | 2% |

Today it is nearly all-or-nothing: far pairs fly 100%, the Northeast almost never. Every power softens that.

## Rail against the plane by hours on the train

Two places 790 km apart, both with airports, a train every 10 minutes. Rail's share of rail + plane:

| Hours on the train | today | 3 | 4 | 5 | 6 | **8** | 10 |
|---|---|---|---|---|---|---|---|
| 2 | 86% | 64% | 68% | 72% | 75% | **79%** | 82% |
| 3 | 73% | 58% | 60% | 62% | 64% | **67%** | 70% |
| 4 | 57% | 51% | 52% | 52% | 52% | **53%** | 54% |
| 5 | 34% | 45% | 44% | 42% | 41% | **39%** | 37% |
| 6 | 12% | 40% | 37% | 34% | 31% | **27%** | 23% |
| 7 | 3% | 35% | 30% | 26% | 23% | **17%** | 13% |

Today rail falls from 86% to 3% between 2 and 7 hours. At power 8 it falls from 79% to 17%: a slow train still
keeps some riders, and a fast one gives a few to the plane.

## New York - Philadelphia and the single pairs

Rail's share of all trips between New York and Philadelphia, then rail's share of the trips between the
stations' own areas (both ends within 6 km of a different station: Philadelphia 30th St, Trenton, Penn Station).
The lines stop at all three.

| Line | today | 3 | 4 | 5 | 6 | **8** | 10 |
|---|---|---|---|---|---|---|---|
| Lone high-speed line, 33 min | 2.8% / 61% | 5.5% / 55% | 4.6% / 56% | 4.0% / 57% | 3.6% / 58% | **3.1% / 60%** | 2.9% / 61% |
| Conventional train, 78 min | 1.2% / 33% | 4.1% / 41% | 3.0% / 39% | 2.4% / 37% | 2.0% / 36% | **1.5% / 34%** | 1.3% / 33% |
| Her guess: 120 km/h line (74 min), "50-70% between the places it serves" | 1.4% / 38% | 4.2% / 43% | 3.2% / 41% | 2.5% / 40% | 2.1% / 39% | **1.7% / 38%** | 1.4% / 37% |
| Her guess: 60 km/h line (147 min), "about 5%" | 0.1% / 2.2% | 2.3% / 22% | 1.3% / 17% | 0.8% / 12% | 0.5% / 9% | **0.2% / 5.0%** | 0.1% / 2.8% |

One pair against the car alone (no plane under 250 km):

| Pair | today | 3 | 4 | 5 | 6 | **8** | 10 |
|---|---|---|---|---|---|---|---|
| Her NYC - Philadelphia bus (bus 240, car 160 perceived minutes, T-5565) | 0.7% | 22.9% | 16.5% | 11.6% | 8.1% | **3.8%** | 1.7% |
| A 100 km hourly coach between two US towns (coach 151, car 116) | 7.4% | 31% | 26% | 21% | 17% | **11%** | 6.7% |

What these say:
- **The lone high-speed line is about 3% today, not 1%,** and power 3 only doubles it (5.5%), not the 22% Fable
  feared. Three quarters of the trips between the two places have no station near them; between the stations'
  own areas it already takes about 60% at every power. Carbon's review was right on this.
- **No power gets her 120 km/h line to 50-70%.** It sits at 37-43% between the stations' own areas at every power.
  What holds it there is the cost of reaching the station, the wait and the fare, not the curve's steepness.
- **Her 60 km/h guess (about 5%) is hit exactly at power 8.** Power 6 gives 9%, power 10 under 3%.

## What I did not measure

- **The real New York game's totals**: the one comparison of the whole New York game at today's rule and at
  power 8 was not run. The two commands it needs were refused here (listed in notes/T-5573.md).
- Crowding (one solve at midday) and every other period.
- The coach row is my own arithmetic (T-5565's model gave its 100 km coach 2.6% today, with its own costs).
