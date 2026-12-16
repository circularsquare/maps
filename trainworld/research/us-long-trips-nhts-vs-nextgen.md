# US long trips: NHTS 2017 against NextGen NHTS OD 2022

2026-12-16, for T-5960 (long trips). The question: the per-country fit found the game at a median 0.26 of NextGen's
counts on 794 US pair votes (pairs 400 km+ apart, NextGen 1,000 a day+, trips over 150 route miles). Is the game
making a quarter of America's long trips, or are the two sources counting different things?

Short answer: **nationally the two sources agree, and the game is close to both.** The factor of 4 lives in the pair
comparison, mostly in NextGen's air counts and in which pairs were picked, plus a real shape problem in where the game
sends its long trips. It is not a level gap of 4.

Scripts and dumps: `artifacts/trainworld/scratch/nhts-vs-nextgen/` (sum_nextgen.py, nhts_long.py, votes.py,
airshare.py, dotpairs.py; method2020.txt is the methodology text).

## What each source counts

| | NHTS 2017 (diary) | NextGen NHTS OD 2022 | The game |
|---|---|---|---|
| A trip | one-way trip between two stops; every activity stop ends one (meal, fuel, shop); changes of transport joined (T-6652) | linked one-way trip. On a long-distance tour (a day the phone is 50+ miles from home) a trip runs between primary stops: home, a stay of 24 h+, or a 2 h+ stay with local trips from it. Shorter stops (meals, fuel, likely a motel night) don't end it | one-way trip from a home place to a destination place |
| Return legs | counted, each direction its own trip | counted, each direction its own trip | counted (both ways together in pair rows) |
| Who | residents 5+ in households | phones with an imputed US home, expanded to the ACS population (2015-19 control totals); professional drivers removed. Foreign visitors have no home, so they're out | residents |
| Purposes | all, commutes in | all, commutes in (work / non-work split) | all |
| Time | one travel day per person, April 2016 - April 2017, /365 | every day of 2022, annual total | average day |
| Distance | shortest network route between stop ends | vehicle and rail: route along the phone's track; air: airport to airport straight line | straight line between place centres |
| Calibration | survey weights | **not independent**: vehicle trips scaled to NHTS 2017 x the VMT trend by census division, time of day and distance band; rail to NHTS x NTD; air to T-100 departures by state pair and distance band | fitted to NHTS 2017 bands and FR24 (T-376) |

The pair converter (`pipeline/pair_counts.py`, t5960p tree) does what the game needs: each zone pair's trips in the
150-300 and 300+ mile bands, both directions summed, /365, zones joined to the place holding most of their people.
That part is right.

## National rates on one footing

One-way trips per resident (all ages) a year. NHTS from `data/raw/nhts2017/csv.zip`, T-6652's way (5+ rates x the 0.9388
all-ages share). NextGen summed from the 2022 annual file over 333.3M people (the whole file: 363 billion trips, 2.99
a resident a day, against NHTS's 3.13).

| Route miles | NHTS 2017 | NextGen 2022 | NextGen / NHTS |
|---|---:|---:|---:|
| over 50 | 27.7 | 27.7 | 1.00 |
| over 75 | 16.9 | 16.0 | 0.95 |
| over 100 | 11.8 | 12.1 | 1.02 |
| over 150 | 7.0 | 8.3 | 1.19 |
| over 300 | 2.85 | 4.76 | 1.67 |
| of which air, over 300 | 1.62 | 1.92 | 1.19 |
| of which ground, over 300 | 1.23 | 2.84 | 2.31 |

By band NextGen has fewer trips at 75-300 miles (11.3 a year against 14.0) and more over 300, with the same total
over 50. A long drive that NHTS splits at a lunch or fuel stop into two 200-mile trips is one 400-mile trip in
NextGen.

**The game** (longtrip_fit's national rates, `artifacts/trainworld/t5960/table.md`: residents' legs to market places,
the average day): 300+ km straight line, about 240+ route miles, **4.2 a year** (0.01146 a day). NHTS there is 3.7
(the survey_targets floor 0.0102 a day). NextGen is about 5.5 (4.76 over 300 miles plus about a fifth of its 150-300
band, split the way NHTS's band splits). For 100-300 km straight (81-242 route miles) the game makes 12.9 a year, NHTS
11.7, NextGen about 9.6.

So the game makes about 0.76 of NextGen's long trips nationally, and 1.1x NHTS's. Not a quarter.

Older surveys for scale (they count round trips, so one-way legs are about twice): the 1995 American Travel Survey,
1.0 billion round trips to places 100+ miles from home, about 3.8 a person a year (about 7.6 legs); the 2001 NHTS
long-distance file, 2.6 billion round trips to places 50+ miles away, about 9 a person (about 18 legs). Both sit below
the 2017 and 2022 figures. They count trips from home to the farthest destination only, so stopover legs and long
commutes don't add.

## Where the factor of 4 comes from

Game / NextGen summed over the US pair rows, by centre distance (`votes.py`, `airshare.py`):

| Centre km | Rows | NextGen air share | Game / count, summed | With NextGen's air halved |
|---|---:|---:|---:|---:|
| 250-400 | 307 | low | 1.28 | |
| 400-700 | 245 | 0.35 | 0.65 | 0.79 |
| 700-1,000 | 148 | 0.56 | 0.25 | 0.35 |
| 1,000-1,500 | 150 | 0.65 | 0.32 | 0.48 |
| 1,500-2,500 | 162 | 0.68 | 0.33 | 0.51 |
| 2,500+ | 89 | 0.75 | 0.80 | 1.27 |
| the 794 votes | | | 0.46 (median 0.26) | 0.64 (median 0.37) |

1. **NextGen's air pairs are about twice the airlines' ticket counts.** Against DOT's Domestic Airline Fares Consumer
   Report, Q1 2022 (passengers a day, both ways, from the DB1B ticket sample): New York - Miami air 33,700 a day in
   NextGen against 17,800; New York - Orlando 16,800 / 10,100; Los Angeles - San Francisco 25,300 / 11,300; Chicago -
   New York 12,600 / 5,400; Atlanta - New York 15,000 / 5,500; Los Angeles - New York 9,600 / 9,600. Worst at hub
   pairs: Atlanta - Miami 14,600 / 4,100, Dallas - San Antonio 3,800 / 800. Nationally NextGen's 731 million air trips
   equal 97% of 2022's 751 million domestic enplanements, which count every leg of a connection. That fits its air
   being scaled to T-100 departures by state: connecting passengers land on the hub's pairs. NHTS's air over 300
   miles (1.62 a year) is about where linked ticket counts would put it. Pairs past 700 km are 55-75% air in
   NextGen, so this alone takes the summed ratio from 0.46 to 0.64.
2. **Some long ground trips look like misread flights.** Chicago - New York has 5,400 rail trips a day in NextGen;
   the one daily train carries well under 1,000 a day over its whole route. New York - Miami has 23,000 car trips a
   day, and Los Angeles - New York 3,900.
3. **The votes are picked on the count.** Only pairs where NextGen has 1,000 a day or more vote, so pairs where the
   game is high and NextGen low never enter. That pulls the median down for any model whose pairs scatter.
4. **The rest is real, and it is shape, not level.** The game puts its long trips in different places: Los Angeles -
   New York at 2.8x NextGen (4x the airline count) and Chicago - New York at 1.15x, but New York - Miami at 0.26,
   New York - Orlando 0.21, Atlanta - Miami 0.09. In the votes the game puts about 30% of its 300+ km trips on pairs
   NextGen counts at 1,000 a day or more; NextGen puts about half of its own long trips on them. Leisure places
   (Florida) and hubs draw more than the game's rule gives them, and big far pairs between the coasts draw less.

## Which the game should match

- **The national level: NHTS 2017 up to about 150 miles, and NextGen's linked level beyond 250 miles if anything.**
  The two agree on trips over 50 and 100 miles. Past 300 miles NextGen's way of joining a drive's stops is the game's
  idea of a trip (home place to destination place). With its air brought to ticket counts NextGen is about 5.1 a year
  over 240 route miles, so the game (4.2) would rise about 1.2x, not 4x.
- **Pairs: NextGen as published should not anchor pairs past about 700 km.** There it is mostly air at about 2x the
  ticket counts, worst at hubs. For those pairs DB1B (the DOT report's full table, every market over 10 a day) gives
  air O&D; NextGen's vehicle column plus DB1B would be a fairer all-mode row. NextGen pairs at 250-700 km, mostly
  ground, are usable as they are, and there the game is at 0.65-1.3.
- **The real finding for the game** is the spread across destinations: too much on far coast-to-coast pairs, too
  little on Florida and hub pairs. A per-country gamma can't fix that, which is why the US median didn't move from
  gamma 0 to 3.

## Not checked

- Whether NextGen's vehicle calibration bands reach past 100 miles. Its documents give distance bands but not their
  edges; if the top band is wide, NextGen's 300+ ground figure carries little NHTS control.
- The DOT figures are Q1 2022 (Florida's peak season, January's Omicron dip elsewhere); a full year is about the same
  to 15% higher on most pairs.
- A full join of DOT's table to the NextGen zone pairs (this note checks 9 pairs).

## Sources

- NextGen NHTS OD 2022 annual passenger file and data dictionary (`artifacts/trainworld/scratch/pairs-research/fetched/americas/2022_Passenger_OD_Annual.zip`).
- NextGen NHTS Passenger OD Data Methodology (2020), sections 3.1.3 (long-distance trips), 3.3 (linking), 4.1.2
  (calibration): https://nhts.ornl.gov/od/assets/doc/2020_NextGen_NHTS_Passenger_OD_Data_Methodology_v2.pdf ; the
  2022 addendum changes only privacy masking: https://nhts.ornl.gov/od/assets/doc/2022_NextGen_NHTS_Passenger_OD_Data_Methodology_Addendum.pdf
- NextGen NHTS OD Quick Start Guide (2023), mode and distance definitions (`fetched/americas/nhts_od_quickstart.txt`).
- NHTS 2017 public files (`trainworld/data/raw/nhts2017/csv.zip`); method in notes/T-6652.md.
- BTS, Full Year 2022 U.S. Airline Traffic Data: https://www.bts.gov/newsroom/full-year-2022-us-airline-traffic-data
- DOT Domestic Airline Fares Consumer Report, Q1 2022, Table 1: https://rosap.ntl.bts.gov/view/dot/75798/dot_75798_DS1.pdf
- BTS, 1995 American Travel Survey, long-distance travel: https://www.bts.gov/archive/publications/national_transportation_statistics/2001/table_01_33
- BTS, 2001 NHTS long-distance travel: https://www.bts.gov/archive/publications/transportation_statistics_annual_report/2004/chapter_02/long_distance_passenger_travel
