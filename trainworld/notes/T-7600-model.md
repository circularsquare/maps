# Long trips: the new model, on one page

The one place for T-7600: what the model is, what each thing is called, what is decided and what is open. Kept current;
anything here that disagrees with another T-7600 file wins. How each figure was reached: `T-7600.md`. Not in the game
yet, not settled for building.

Picture: `artifacts/trainworld/scratch/t7600/s2/all-trips.png` (from the maps folder).

## The model

Every long trip, by any way of travelling, is one of four kinds.

| | Domestic | Abroad |
|---|---|---|
| **Nearby** (25 km up, fades out 300-700 km) | The pot shrinks where many of the people around you are foreign. Closer and bigger places get more. | As in the game today |
| **Faraway** (fades in 300-700 km) | The more of the country is far away, the more trips. That pot is then shared among the faraway places: bigger, denser, holiday and closer ones get more (twice as far, about 60% fewer). | As in the game today |

- **Domestic and abroad have separate pots, for both kinds.** Neither takes trips from the other, so either's number of
  trips can be retuned without moving the other. Not so the constants both are built from (income, how trips fall with
  distance, the draw of dense places, the border numbers): one that changes for one kind only needs a value of its own first.
- **Geography sizes the domestic pot.** Nearby: a full pot (the same for everyone, by income) x the share of the people around
  you who are in your country; closer people count more, people across a border less (people behind a
  closed one too: Armenia loses 4% by it). Dutch 72%, Swiss 61%, Luxembourg 11%, US and North Korea 99%. Faraway: how much of the country is far away.
- How much people across a border count in that share is to be a setting of its own (one stored number with trips abroad until T-6730's landing F), starting at today's border numbers. It is
  not the border number trips abroad use, and does not move when that is retuned.
- So with today's trips abroad, a person's total of long trips does not depend on the size of the country.
- Richer countries make more long trips, dampened: half the income is about 60% of the trips. The US level is the top.
- No number is set per country, and no country total is worked out and then spread over places.
- Trips are worked out first. Then each one picks train, car or plane.

## Terms (agreed 12-24)

| Say | It means | Not |
|---|---|---|
| nearby trips, faraway trips | the two distance kinds | shorter kind, far kind, ground, tail |
| domestic, abroad | where the trip goes | inside, at home, stay home |
| attractions | museums, parks and the like, part of everyday trips | sights |
| pot | how many trips a person has to give out | budget, normaliser |
| density boost | dense places draw more faraway trips (people in them do not make more). Dense = many people in the same hexagon of about 250 square km | crowding (that is full trains), big-city pull |
| resort boost | holiday places draw more faraway trips; in the game today for most countries, more later | |
| income factor | trips by income, dampened | |
| country level | the number per country in the game today, gone in the new model | knob, multiplier, patch |
| trips per person per year | the unit, one-way | per 1,000 people a day |

## Decided (her words are in the table at the top of `T-7600.md`)

- This model (12-24). Fit to country totals, never to single pairs. Over and under real weigh the same.
- **Rich places make trips, dense places draw trips.** Income to the power 0.7 (twice the income, 1.6x the trips), density to the power
  0.75 on where faraway trips go (twice as dense, 1.7x the draw). Both are today's numbers and match the US survey and Japan's table.
- Nothing per country, no caps, no guards. No rule meant for a whole country may land on a few pairs.
- Trips abroad stay exactly as they are; they are their own project (T-6730).
- Today's resort boost stays. Better holiday places (Las Vegas, Jeju, Florida) come later.

## For the holiday work

- **Her earlier calls (12-17, T-6730.md lines 127-163, task T-6846) come first:** visitors are ADDED to a place's draw and do
  not multiply its people ("the number of people a tourist town attracts is basically coompletely separate from its
  actual population"), for nearby and faraway alike; each place has a share of visitors from abroad. Whether that still
  stands was put to her 12-24. Where the lines below say multiply, that was me not having read it.
- Data on hand: the hotel sweep she chose is done (data/work/osm_hotels, 405 files; code in tree t6846), scaled by Japan's 79
  resort towns with real counts.
- Trips abroad: visitors go inside the sum (moves trips, adds none); the border fit is rerun after, which is minutes and not
  a second tuning, so either order works. Cheapest: holiday places in before the big data run of the trips abroad plan.
- Same shape as the density boost: a place's draw x a holiday number, for nearby and faraway, domestic and (weaker or not,
  open) abroad. It moves trips, adds none.
- **The six countries with no resort boost (US, Japan, Britain, Korea, Russia, Turkey) are a leftover**, not a choice about
  resorts: the switch was made for the old big-city pull (T-3240: the first four's pairs fitted without it, Russia and
  Turkey were already over), and the resort boost kept using it when that pull was dropped (T-6732). Turn them on then.
- `pipeline/market_resorts.json` is the list of resort towns; `market_tourism.json` is Japan's own.

- **Today's sizes rest on no visitor counts.** A list of 1,506 towns that Wikidata or Wikipedia calls a resort; a place gets
  the full boost (about 2.5x domestic, 1.45x abroad) when 10% of its people live in one, less below. 73 of 319 places are
  at the full boost, all alike. The 1.5 and 10% were picked by hand (T-3240 6.7). Las Vegas, Orlando and Jeju get none: not
  on the list (the list's Las Vegas is in Uruguay). Japan alone has real visitor counts (from its prefectures and towns).
- Sizes should come from visitors against residents. Leads, unchecked: airport passengers per resident (the game holds each
  airport's), hotel rooms or nights (Eurostat by region), attraction visits (attractions.json). The trips abroad session was
  asked 12-24 how it would do holidays abroad.

- **Counting hotels does not work as T-6846 has it** (map 8800/tourists, scratch t7600/s2/tourists/check.md, 12-24): Paris, London, New York, Las
  Vegas, Benidorm, Macau and Reykjavik get 0 visitors (only hotels above the country's usual number per resident count), Bali 1.0M a day (real about 45,000
  from abroad), Innsbruck 0.86M. On Japan's towns it misses by 1.9x, worse than one figure for all (1.7x). Better on trial: rooms in place of hotels,
  staying visitors, no country average taken off: Las Vegas 38,000, Innsbruck 102,000, miss 1.5x. No hotel data for Jordan, Syria, Lebanon.

- **Rooms, her call (12-24), tried on the map (8800/tourists, "Rooms"):** each country's hotel guests shared over its hotels by rooms (untagged ones filled by
  type and neighbourhood). A day: New York 142,000, Paris 81,000, Las Vegas 74,000, London 64,000, Bali 36,000, Innsbruck 33,000; world 15.3M. Per town in Japan
  1.55x off (1.71 for one figure everywhere): the gain is in the country totals. Still wrong: Goa and Leh high, small Chinese towns high,
  Las Vegas and Orlando low, holiday homes missing (Croatia's coast). **Licence:** the country totals come from UN Tourism's 2019 tables, which the
  trips abroad session holds to be off limits for a public project: fine to look at, another source needed to ship.

- **Coverage of the hotel sweep (her questions on Brazil and St Louis, 12-24):** half of Brazil (97 places, 100M people: Fortaleza, Porto Alegre, Recife,
  Brasilia, Salvador) has no hotels at all, a hole in our sweep and not in the map, and its guests are piled onto Sao Paulo and Rio. Also none for Syria, Jordan,
  Lebanon. Thin in OSM: India (1.6 hotels per 100,000), Pakistan, Bangladesh, Nigeria, China, Egypt. Rooms found against official: Brazil 19%, Peru 34%,
  Colombia 37%, Mexico 40%; Germany, France, the US, Spain 94-107%; China 3.2x (untagged inns get 180 rooms).
- Country totals are uneven too: hotel guests per resident per year, US 3.5 (a fit, not official), Mexico 0.7 (official, partly counted). St Louis 20,000 a
  day against Mexico City 23,000 comes from that. The US needs a real figure, Mexico a full one.

- National totals (her 12-24: "do we have national figures taht we think might be more reliable? ... we might be able to scale up/down every country"): the rooms
  map already scales every country to a national guest count, but counting rules differ (US estimated, Mexico partial). Steadier: official hotel rooms x one
  occupancy (about 0.45 guests a room a day, middle of the well-counted countries). St Louis 20,000 to 16,000, Mexico City 23,000 to 37,000, Brazil and
  Colombia 2-3x up. Not for China and India, whose official room counts hold only registered hotels.

## For income by region (step 2 of the switch: its plan is `T-7600-income.md`)

- What it does: richer regions make more faraway trips (income to the power 0.7), poorer ones fewer, averaged inside each country, so country
  totals stay. Residents' income, never GDP (output where people work). Research: scratch t7600/s2/income2/report.md (12-24).
- **Source proposed: the World Bank's Subnational Poverty and Inequality Database** (Sept 2026; household surveys, 141 economies, about 2,200 regions,
  CC BY 4.0; 17.6 MB and shapes of 104 MB), with national figures for China (must: the database has it whole), the EU, Britain, the US, Japan and
  Korea. Its own regional values are not checked yet. Not usable: Global Data Lab and the grid built on it (non-commercial).
- Income / country, official: Beijing 2.08, Shanghai 2.16, London 1.41, Mississippi 0.70, Moscow 2.23, Jakarta 1.60, Okinawa 0.76. Trips at 0.7: Beijing 1.67x, London 1.27x.
- **Tested 12-24** (scratch s2/income2: place_income.csv, income.png, report.md part 2; share_inc.py on the split form): 4,590 of 4,944 places, 95% of people; 51
  countries have no regions (Algeria, Saudi Arabia, Taiwan, Norway, New Zealand among them). Faraway makers only, power 0.7: country totals unchanged (1.62), US pairs past 500 km 2.83 to 2.64,
  the rest past 400 km 1.89 to 1.77. Beijing - Shanghai 9 to 16 thousand a day (about 50), Tokyo - Osaka 112 to 118 (138), Madrid - Barcelona 23 to 26 (38); San Francisco - Los Angeles 41 to 56 (41), over.
  On nearby makers too it gets worse: faraway only. Before building: about 25 Chinese cities carry their province's average (Suzhou, Nanjing, Wuhan, Chengdu, Xi'an);
  the World Bank's figures run low for the richest cities (Delhi 1.40 against 1.69, Moscow 1.59 against 2.23). Capped at 0.5 to 2.2.

## How close it is (exact count, 126 countries; s2/short/final2.txt, split 1.4)

| Typical country is off by | Today | New model |
|---|---|---|
| Trips over 300 km | 1.96x | 1.58x |
| Trips of 100-300 km | 1.41x | 1.50x |

Known misses: Norway, Sweden and Finland make about half the real trips over 300 km; Russia and Brazil about twice too many or
near it. At 100-300 km the Netherlands and Switzerland are at about half, Turkey, India and Brazil at more than double. Beijing to
Shanghai falls well under real.

## Where the kinds differ, and why (her question 12-24, late)

The same for nearby and faraway, domestic: a pot sized by income and geography, then shared, bigger and closer places first; abroad has a pot of its own.

| Differs | Nearby | Faraway | Keep? |
|---|---|---|---|
| geography that sizes the pot | share of the people around you in your country | share of your country far away | yes: copying either to the other breaks it |
| fall with distance (twice as far) | about 80% fewer | about 60% fewer | yes, measured |
| dense places draw | no | yes, 0.75 | yes: Japan's table, 100-300 km density power -0.1 to -0.3, over 300 km +0.3 (jpfit2.py) |
| income by region (next step) | no | yes | yes: tested on nearby, pairs got worse |
| holiday places | not yet | yes | no: nearby gets them with the holiday work |

Abroad keeps today's rule until its own project. To match then: density only draws and adds no trips (her call), holiday places as visitors, closer places as strongly as
faraway domestic (0.703 today against 1.4), people within reach for nearby abroad.

## Open

1. The build plan and its check (being drafted 12-24, night). 2. Her go.

## When it is built

This page ends. What is true then goes to the wiki page `wiki/between-cities.md` (plain words) and `docs/regional.md`
(the rule and its numbers), and the picture can go with the wiki page.
