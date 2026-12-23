# T-6730 plan: trips abroad from a no-border budget, one factor per border, one visitors count per place

Rewritten 12-23 (planner t6730-plan) for her 12-23 find (Cairo to Tokyo 7,200 a day, Dhaka to China) and her yes to
"work the budget out as if there were no borders, then apply the border"; revised the same day for the plan check, the
three reads (notes/T-6730-check.md, T-6730-read-undo.md, -saves.md, -readers.md) and her answers, and again for how
each pair's target is set (GTMD decides much less; the flat 17% is gone). Her calls are in the table at the top of
notes/T-6730.md; her 12-17 answers still hold. The old plan's L1 is in (T-6845: `pipeline/border_fit.py`,
`border_factors.json`); nothing in the game reads it yet. Prototype scripts and outputs:
artifacts/trainworld/scratch/t6730-plan. The final run is the seventh, r2_neigh7-final.txt (every
pair in r2_final_pairs7.csv), made by r2_neigh.py, which holds the rules in code. curve.txt has the surveys, live.txt the live
check. The proto files predate the 12-23 find and overcount. Field level at the place centres, legs on the average day;
no solve was run.

**Decided 12-23 (nothing open; the multiplier is 1.2, her last call; the rules under "How a pair's target is set" are her
standing best attempt, approved as a set on 12-23: "yeah i approve this proposal"; the similar pair and the lift by
income have their own yes, below, and the neighbours' share for touching pairs came after the first)**
- Trips at home stay exactly as today; the no-border budget is used for trips abroad only (world data orchestrator,
  told to Anita). Using it at home too would move home trips in 100 of 126 countries by over 10% (median -26%, Laos
  -83%, Canada -22%) and need far levels of 3.8 (US), 9.0 (Japan), 12.6 (France).
- The fix lands together with the per-border factors; visitors come later as a pass of their own (world data
  orchestrator, told to Anita). The fix alone with today's income factors is not a release state: it about halves
  world trips abroad, and countries under 40% of US income come out at 1% to 23% of the real figures.
- The level (Anita): a share of the gap to no border, then every pair times one multiplier ("i do want 5% rule. i want
  like 5% and then times 1.2 or something"). The share now rises mildly with the origin's income ("okay, yeah. we could
  do a mild shift."): 5% on the world's average, more for rich countries and less for poor ones. All stored numbers, never
  solved for again. The multiplier came last ("its just a final tune") and is 1.2: "ok idk i think we can do 1.2x
  multiple." (12-23, with the table in front of her: 16.04M long trips abroad a day, 17% under today's 19.34M and 14%
  under the live game's 18.7M; France at about 0.49 of today's trips abroad, Japan 0.46, the US 1.55, China 3.7, India
  2.8.) One stored number, easy to change. Figures below are at 1.2.
- Nothing is hard tied to real travel (Anita): "i'm not really a fan of the 10 times limit ... we deliberately dont
  hard tie anything to "real"". A result that is a high multiple of real is not a fault in itself. The yardstick is
  real plus the 5%: "i think the issue is if we produce numbers that are high multiples of real + 5% no border". So
  India to China at about 80,000 a day "is fine in principle yeah" (48,000 now, 4,548 real).
- Long trips stay defined by distance (25 km and up). Each of our long legs is counted by the share likely to be
  overnight at its distance (her option e), in the fit only.
- Eurostat wherever it has a count, touching or not; a neighbour with only a GTMD figure never above its no-border
  trips. Standing, her 12-23: "probably fine as our current standing best attempt".
- The 17% for neighbours with no overnight count is gone ("clearly wrong").
- Hotspots may go above the no-border limit ("maybe allow exceptions for cases where we expect them to be hotspots").
  The way ("hotspots: okay", 12-23): an official count of the pair's visitors replaces GTMD and lifts the limit. Each is
  checked for like against like first ("make sure that we're comparing like to liek for each one"). Andorra, Monaco and
  the like have no zone of their own, so nothing is done for them.
- A pair with no real figure takes one from a similar pair, never above no border, in place of the crossings fill and the
  typical factor ("ok soure we can use similar country held to no border for all the pairs. seems like improvement ya").
- Eurostat is scaled up for children ("ok sure"). Flights stay a floor ("flights staying floor is finee").
- Closed borders: a tenth of the open figure. Jumps at land borders stay. One factor per directed pair.

**Found 12-23, changes every total quoted before it:** the fit's unit legs counted the ground formula's normaliser
terms as trips. The normaliser sums a x d^-2.37 over the whole world, but the trips' own curve fades that formula out
between 300 and 700 km (`Rule::ground`, `marketRule.ts` `ground`), so 54% of its terms abroad make no trip. Today's
game sends 19.3M legs a day abroad, not 25.8M (6.5M were such terms; a place-to-place count from the rows gives
19.4M). T-6845's `border_fit.py` has the same slip in `Inputs` (its factors would under-deliver), and so had the
12-17 design round and this file's earlier tables. Landing A fixes it: unit legs use the trips' curves.

**Goals:** none made less true (Demand 1 to 5; Performance 2: a table lookup replaces a power, nothing per edit).
Track rules: 0 rows added, 0 removed. An ack is due for the second normaliser (a complicating factor in demand).

## The fault, checked in code

`market_zones.Field._sum_parts` weighs every foreign cell by the border weight (0.26 x income^1.503, or 0.5 inside the
open area) inside the two normalisers, and `build.rs` sets each zone's rates as budget / normaliser (`zz.g`, `zz.t`).
`marketRule.ts` `directed` and `Market::directed_by` then multiply a foreign pair by the same weight. Where nearly all
of a place's destinations are abroad the weight cancels: the place spends its whole budget abroad whatever the border
factor is. Dhaka: factor 0.0098, today's normaliser is 0.0098 of the no-border one, 5.5 far legs a day per 1,000
people, 1% at home. The ground part has the same fault (Singapore: ratio 0.26, 120 ground legs per 1,000, all abroad).
Live 0.4.7.4 (tag v0.4.7.4) has the same weight in the same normaliser and the same budget: Bangladesh to China
105,000 there against 112,000 on master, Cairo-Tokyo 7,000 both ways against 7,200, world legs abroad 18.7M against
19.4M (live.txt's totals with each near pair counted once; the file itself lists them twice). So any drop against
master is the same drop against live.

## Simplest model and the invariant

**Invariant:** a border's trips are its stored factor times what would cross it with no border, and "no border" is a
share of the person's budget: the shares to every cell in the world add up to 1. A trip a border stops is not made;
it never moves to another country. Trips at home and every other border's trips stay put when a factor changes.

    budget(p)     as today (income, density): ground R x s, far Rt x s x u^THo / u_mean
    at home:      trips(p > q) = budget x level(country) x w(q, d) / N_home(p)      today's rule, untouched
    abroad:       trips(p > q) = budget x factor(A > B)  x w(q, d) / N_world(p)
    N_home  = sum over home cells of w + sum over foreign cells of (today's border weight x w)   (today's normaliser)
    N_world = sum over every cell of w                                                            (new, stored once)
    factor(A > B) = m x (target + s(A) x max(0, A's domestic level - target)), in units of the no-border share;
                    s(A) = 0.07526 x inc(A)^0.5, the lift; m the multiplier, applied last; a closed border takes a tenth

- Stored once per zone and part: the world normaliser (`zone_wg`, `zone_wt`), beside today's (`zone_ng`, `zone_nt`).
  The sim keeps two more rates per zone and place (`g_ab`, `t_ab` = budget / world normaliser) for pairs abroad.
- The world sum adds each cell's term with no weight (it is not today's term divided by its weight). Cells with no
  country count in it and get no trips abroad.
- The factor is T-6845's table, one per directed country pair; the targets are set as in "How a pair's
  target is set". The income rule, the open-area factor and `border_floors` leave the trip side. Today's border weight stays in the pipeline only (longhaul.json), as the weight places abroad compete at for trips
  at home, so trips at home don't move.
- Nothing simpler works: one normaliser for both sides moves trips at home (above); today's normaliser leaves "no
  border" meaningless (Bangladesh to China 22M a day, more than its whole budget), so a flat 5% of it was 388,705.

## How a pair's target is set

**Words used here.** *Long trips*: 25 km and up, day trips included. *Everyday trips*: outings to shops, friends,
school and the like, short, from the everyday layer. *All visits*: GTMD 2.0's 2019 figure for the pair, same-day visits
included, or an official count of all visitors where one is used. *Overnight count*: trips with a night away, counted by
a survey or at the border. *Day-trip multiple*: all our long legs over a border divided by those likely to be part of a
trip with a night away; it turns an overnight count into all long trips. *Touching*: a land border, a bridge or a tunnel.
*Real figure*: a count, or a direction GTMD has itself. Where GTMD lacks a direction it can be filled in from the pair's
crossings; those fills are not real figures and are no longer used as targets. *Open area*: the 32 countries the game
treats as having open borders (the EU, Britain, Norway, Iceland, Switzerland, Liechtenstein).

**The curve** behind the multiple is the share of long legs that belong to a trip with a night away, by straight-line
distance: 1 / (1 + (146 km / d)^1.60), so 7% at 30 km, 35% at 100, 62% at 200, 88% at 500. It joins two surveys on disk,
France's EMP 2019 (voyages in France, 80 km up) and the US NHTS 2017 (25 to 280 km). Commutes are left out of both; the
US bands from 280 km up are left out because they stay flat near 60%, which can't be right. A pair whose legs are short
gets a big multiple. On the 116 touching pairs with an overnight count it runs 1.14 (Finland to Norway) to 3.89
(Singapore to Malaysia), median 1.78, quartiles 1.53 to 2.11. It assumes trips abroad mix like trips at home at the same
distance: in EMP that holds from 140 km up, and abroad is lower under it (30% to 37%, on under 50 voyages a band).

**The rules**, the first that applies. All in legs on the average day by residents of the first country.

| | Pairs | Target |
|---|---|---|
| Hand table | the 5 written guesses in `border_targets.json` | the guess, as today |
| Official count | the pairs in the table of official counts below | kind *overnight*: count x the pair's day-trip multiple, never above all visits, never under the count. Kind *all visitors*: the count as it stands. No limit at no border |
| Rule 1 | a survey's overnight count (Eurostat, StatCan, INEGI), touching or not | the same as an official overnight count |
| Rule 2 | touching, only GTMD's own figure | the lower of all visits and the pair's no-border legs |
| GTMD | don't touch, only GTMD's own figure | all visits, no limit |
| Neighbours' share | touching, no real figure | the middle of target / no border over the first country's other neighbours that have a real figure, times this pair's no-border legs, never above no border. It needs at least two such neighbours |
| Similar pair | don't touch, no real figure | the first country's real figure for a destination like this one, scaled (below), never above no border |
| None of these | | 0, and the lift does the work |

- **Flights are a floor** on every pair that doesn't touch (her 12-16 and 12-23): where the pair's flights figure is
  higher than its target, the target is the flights figure.
- **Then the lift**: s0 x inc^0.5 of the gap to no border, then one multiplier on every pair. A closed border takes a
  tenth, last. inc is the origin's income as the game holds it: GDP per head at PPP over the US's, at most 1. s0 is
  0.07526, set once so the world's lift adds up to a flat 5%'s.

  | US | Germany | France | Japan | China | Egypt | India | Bangladesh | all 143 origins |
  |---|---|---|---|---|---|---|---|---|
  | 7.53% | 6.80% | 6.37% | 5.96% | 4.30% | 3.57% | 2.72% | 2.53% | 1.20% to 7.53% |

  Why (r2_income.md): on 11,608 pairs with a real figure, poor origins make 6% of their no-border trips, middle ones 15%
  and rich ones 22%. The slope of that share on origin income is about 0.5 to 1. Today's game has income in its border
  rule (0.26 x inc^1.503), which a flat 5% dropped. The slope rests on GTMD: the counted pairs alone can't confirm it.
- **Similar pair**, approved 12-23 ("ok soure we can use similar country held to no border for all the pairs"). Take the
  10 destinations nearest this one that don't touch the first country, have a real GTMD figure from it and a UN Tourism
  count of visitors by region. Scale each by the two destinations' visitors from the first country's part of the world.
  Leave out those that need more than 6 times scaling, where two or more are left. Use the middle one (the lower of two).
  A destination with no count by region uses its total arrivals. 12,614 pairs have a similar pair. 6,832 have none: 278 of
  those take their flights figure and 6,554 get 0.
- **Flights between two countries are split** between their residents by the two directions' real figures, a missing one
  by its similar pair. The old split, by GTMD with its crossings fill, stays where there is no similar pair and between a
  territory and its own country (37 pairs from Natural Earth, the run's section 5).
- **Eurostat's counts are scaled for children.** The survey covers residents aged 15 and over (its metadata, 3.6), so
  each origin's counts are multiplied by 1 / (1 - its share aged 0-14), World Bank SP.POP.0014.TO.ZS, 2019: 1.15
  (Italy) to 1.26 (Ireland). Not applied to StatCan, INEGI or the official counts (Georgia's is raised in the file).
- **Rule 1** sets 95 touching pairs (93 from Eurostat). On the 482 Eurostat pairs that don't touch, the counts come to
  1.04M legs a day against GTMD's 1.72M (Netherlands to Austria 7,621 against 52,731). Flights are above the count on 192
  of them and lift the total to 1.27M. With the official counts, 13 touching pairs are held to all visits; Ireland to
  Britain is held up at its count.
- **The neighbours' share** sets 41 pairs. 16 have fewer than two such neighbours and get 0, since one neighbour would
  just be copied. In the build only neighbours with an open border count (the run used closed ones too).
- **Macau counts as touching China.** It is missing from the land list today.
- **Every country in the field is fitted.** Syria, Jordan and Lebanon are missing from `border_factors.json`.
- **Nothing about everyday trips enters the fit.** The earlier ceiling, all visits less our everyday trips, is gone: it
  gave Russia to China a target of 0.

**Official counts.** Tourism ministries', statistics offices' and border surveys' own figures for one pair, checked one by
one for like against like (her 12-23). Of 49 pairs with a figure 30 passed, 22 as overnight counts and 8 as all visitors.
Two of those are Andorra's, which has no zone of its own, so 28 are used. Reasons, sources and the counts turned down are
in r8_counts_verdict.md; the set is r8_official.json. Visits a year:

| Pair | Used as | Overnight | All visitors | Year | What it counts | Read | Target, legs a day |
|---|---|---|---|---|---|---|---|
| US to Mexico | overnight | 36.90M | none | 2018 | US travellers, one night or more; GTMD is the cap | at source | 352,636 |
| Hong Kong to China | overnight | 27.83M | 58.36M | 2017 | trips by people living in Hong Kong | at source | 311,380 |
| China to Hong Kong | overnight | 16.20M | 43.77M | 2019 | visitors from the mainland | **on a copy** | 239,800 |
| China to Macau | overnight | 13.23M | 27.92M | 2019 | by papers | at source | 152,964 |
| US to Canada | overnight | 15.00M | 25.00M | 2019 | trips by US residents | at source | 128,921 |
| Macau to China | overnight | 6.11M | 26.79M | 2019 | entries on Macau papers, people living in Zhuhai included | **on a copy** | 99,142 |
| Singapore to Malaysia | overnight | 10.16M | 17.03M | 2019 | visitors by passport | at source | 90,047 |
| Britain to France | overnight | 9.73M | 10.35M | 2019 | visits by UK residents | at source | 54,259 |
| Saudi Arabia to Bahrain | all visitors | none | 9.73M | 2019 | 88% (press) of Bahrain's official total | **worked out** | 51,371 |
| Malaysia to Thailand | overnight | 4.27M | none | 2019 | tourists by passport; GTMD is the cap | at source | 43,698 |
| Britain to Ireland | overnight | 4.45M | none | 2019 | visits by UK residents; GTMD is the cap | at source | 39,854 |
| China to Vietnam | all visitors | none | 5.81M | 2019 | visitors, papers or home not stated; same as GTMD | at source | 31,808 |
| Norway to Sweden | all visitors | 1.75M | 5.51M | 2014 | Sweden's border survey, by home country | at source | 27,898 |
| Algeria to Tunisia | overnight | 2.93M | none | 2019 | arrivals by passport; GTMD is the cap | at source | 24,634 |
| Iran to Iraq | all visitors | none | 4.23M | 2017 | trips by Iranians, over half on pilgrimage | **on a copy** | 21,873 |
| Indonesia to Malaysia | overnight | 3.62M | 3.88M | 2019 | visitors by passport | at source | 20,384 |
| Ukraine to Poland | overnight | 2.60M | 11.56M | 2019 | visits by people living in Ukraine | at source | 19,386 |
| Laos to Thailand | overnight | 1.86M | none | 2019 | tourists by passport; GTMD is the cap | at source | 16,844 |
| Argentina to Brazil | overnight | 1.95M | none | 2019 | tourists by home country; GTMD is the cap | at source | 13,381 |
| Argentina to Chile | overnight | 1.58M | 2.49M | 2019 | tourists by home country | at source | 12,141 |
| Argentina to Paraguay | overnight | 1.19M | none | 2017 | tourists, migration records; GTMD is the cap | **on a copy** | 12,062 |
| Thailand to Malaysia | overnight | 1.88M | 2.22M | 2019 | visitors by passport | at source | 12,035 |
| Belarus to Poland | overnight | 0.80M | 4.09M | 2019 | visits by people living in Belarus | at source | 7,297 |
| Serbia to Hungary | overnight | 0.70M | 4.14M | 2019 | border survey; Montenegro in the same row | at source | 7,279 |
| Serbia to Montenegro | overnight | 0.40M | none | 2019 | registered guests by home country, so a floor; GTMD is the cap | at source | 4,160 |
| Bulgaria to Serbia | all visitors | none | 0.52M | 2019 | trips by Bulgarians, twelve months added up | at source | 3,052 |
| Georgia to Armenia | all visitors | none | 0.33M | 2019 | Georgia's survey of its residents, three quarters scaled to a year, raised for children | **worked out** | 1,575 |
| China to Pakistan | all visitors | none | 0.11M | 2019 | arrivals by passport | at source | 595 |

- Six were not read at their source: four on a copy, two worked out. The build reads them again; one that still can't be
  read at source keeps that mark in the file.
- **No "upper limit only" kind** ("yes we can drop the upper limit only kinds of counts i guess", 12-23). Five counts
  were only good for that; those pairs follow the ladder like any other.
- Andorra, Monaco, San Marino, Liechtenstein, the Vatican and Gibraltar have no zone or market place of their own, so they
  get no official count.

**World long trips abroad a day** (the seventh run)

| Today | Targets | x1.0 | x1.2 | x1.35 | x1.4 | x1.45 | x1.5 | x1.6 | Holds today's | Holds the live game's 18.7M |
|---|---|---|---|---|---|---|---|---|---|---|
| 19.34M | 10.67M | 13.36M (-31%) | 16.04M (-17%) | 18.04M (-7%) | 18.71M (-3%) | 19.38M (+0%) | 20.05M (+4%) | 21.38M (+11%) | x1.447 | x1.399 |

| Set by | Pairs | Target, M legs a day | Today |
|---|---|---|---|
| Official, overnight | 21 | 1.66 | 1.71 |
| Official, all visitors | 7 | 0.14 | 0.09 |
| Rule 1, touching | 95 | 1.76 | 5.97 |
| Rule 1, don't touch | 290 | 0.69 | 1.06 |
| Rule 2 | 263 | 1.44 | 1.41 |
| GTMD, don't touch | 11,086 | 2.89 | 5.95 |
| Neighbours' share | 41 | 0.11 | 0.05 |
| Similar pair | 12,313 | 0.14 | 0.56 |
| Flights | 1,679 | 1.84 | 2.44 |
| None of these | 6,570 | 0 | 0.11 |

## How good the rules are

The measure is the typical miss of the plan against real plus the lift, before the multiplier; x1 is perfect. The rule 2
table uses the lift by income; the other tests were run with the flat 5%.

**Rule 2 on touching pairs that have a count**, set as if the count were not known (r3_landscale.txt's test, done again on
the checked counts):

| Pairs | Rule 2 | Today's game |
|---|---|---|
| The big seven outside Europe (US with Canada and Mexico, both ways; Hong Kong with China, both ways; Singapore to Malaysia) | x1.04 | x2.18 |
| All 28 official counts (five of the big seven are among them) | x1.51, 19 within 2 times | x1.97, 14 within 2 times |
| Surveys, a side outside the open area (11) | x1.88, too high | x1.54 |
| Surveys, inside the open area (81) | x2.98, too high | x3.53 |

- On ten official pairs GTMD's figure is that count itself, which proves nothing. Where GTMD's own figure is over 2 times
  off, it is too high, never too low (r8_counts_verdict.md).
- Inside the open area nearly every neighbour has a count, so rule 2 sets only 6 pairs there, 69,896 legs a day. Germany
  to Luxembourg (29,245) and Italy to Slovenia (28,698) are most of it.

**The similar pair**, on 5,061 pairs that don't touch, whose real figure is known and which are of the kind GTMD fills from
crossings (r7_plain5.md):

| | Typical miss | Added up |
|---|---|---|
| Similar pair, held to no border | x1.71 | 0.78 of real plus the 5% |
| The 5% alone | x6.32 | 0.20 |
| The typical factor | x3.54 | 0.40 |

In the game it adds 1.2% to the world's plan over the 5% alone, two thirds of it on 350 pairs.

**The neighbours' share**, on the 106 counted touching pairs with two such neighbours, as if they had no figure, against
the target itself: x2.27, a middle of 1.33 of it, 45 within 2 times. Before the two-neighbour condition it was x2.25 on 116
pairs, against x3.08 for a similar neighbour, x3.37 for rule 2 and x3.97 for a far similar pair (the sixth run).

**Pairs that don't touch, GTMD alone**: on the 408 with a Eurostat count whose target came from GTMD, x1.78 against
today's x2.27 (r3_landscale.txt).

**The flights split**, against survey overnight counts, 17 pairs each way (r2_check6.txt): the direction GTMD lacks was off
x3.2 with the old split and x1.5 now, the other direction x2.0 and x1.4.

## Why GTMD runs about twice Eurostat on pairs that don't touch

Over 481 such pairs overnight trips add up to 0.48 of all visits, though few people make a day trip that far. It goes by
country, not by pair: one factor per origin and one per destination take the typical gap from x1.72 to x1.32
(r2_eu_gtmd.txt).
- **By destination** (overnight / all visits): Austria 0.13, Czechia 0.14, Switzerland 0.15, Denmark 0.20, Hungary 0.25,
  against 0.72 for Spain and 0.86 for the US. The likely reason is what each country reports. Austria and Switzerland
  report hotel guests, which GTMD's formula scales up (Austria: 31.9M guests published, 359M visits in GTMD). Czechia,
  Hungary and Denmark report totals with same-day visitors. Which series each one uses in its tables by origin is not
  confirmed.
- **By origin**: North Macedonia 0.03, Romania 0.14, Greece 0.15, Netherlands 0.30, against 0.80 for Germany and 0.78
  for Finland. Some surveys probably run low, so rule 1 may be low for those origins.

## Tried and dropped

- **The flat 17% of all visits**: a European number. The big seven's counted shares (overnight / all visits) are 0.37 to
  0.60; a flat share learned in Europe misses them by x6.6, all visits as they are by x1.2 (tested on the counts as first
  looked up, where the shares ran 0.36 to 0.83).
- **The model's own share of long trips on each border**: it does not follow the counted share (rank correlation 0.04
  inside the open area, -0.34 outside).
- **Scaling each destination to its published total**: helps inside the open area, where counts exist already (x1.98
  against x3.30), but not outside it (x1.92 against x1.93), and in Asia and Africa it is worse (x2.05 against x1.27 on
  five official counts without Macau). With overnight totals the big seven go from x1.22 to x2.04. On pairs that don't
  touch it gains little (x1.89 against x1.98).
- **Pulling each pair halfway to the typical figure of its two countries**: worse, x2.21 against x1.98 for GTMD as it is.
- **What is left of a destination's published arrivals after its far visitors**: a typical miss of x10, and 42 of 96
  pairs came out at 0.
- **A no-border limit on pairs that don't touch**: real travel goes above it. Ireland to Spain is 9,747 a day by count
  against 2,635 with no border.
- **Flights in GTMD's place**: no better than GTMD (x2.8 against x2.2 under 800 km, x1.9 against x2.1
  from 800 to 1,500 km, x1.8 each over that). They are kept as a warning sign: where GTMD is over 3 times the flights,
  it is about 2 to 3 times too high.
- **A cap of about 8 on the day-trip multiple**: it never binds (the largest is 3.89).
- **The crossings fill** (GTMD's missing direction worked out from the pair's crossings): off x5.1 against the real figure
  on 5,061 known pairs, nearly always too high, and a false 0 on 375 pairs (Egypt to France). **The typical factor of the
  two countries**: off x9.7 on the same pairs, too low; the similar pair is off x2.1 (r7_bands.txt).
- **A similar pair on touching pairs**: far too low. A far one gives a middle of 0.26 of the target, a similar neighbour
  0.59 (r2_neigh6-final.txt, section 2).
- **Halfway between the fill and the typical factor**, for pairs with no similar pair, and **40 figures set by hand** for
  the largest false zeros (r7_zero_pairs.md): not worth their machinery. With the 5% the automatic figures come to 24,308
  legs a day on those 40, the hand ones 23,299.
- **Border guards' totals and counts by passport as official counts**, where many of the people counted live on the other
  side or only cross locally: Ukraine to Poland by the border guard, Hong Kong to China by papers (80.5M against 58.4M by
  people living in Hong Kong), South Africa to Zimbabwe. A count by passport stays where papers and home are nearly the
  same people.
- **Official counts as an upper limit only**: five pairs, and it changed one.
- **The same 5% for every country**: it gave poor countries with huge neighbours most of their trips (India to China 69,277
  before the multiplier, 39,744 now). Steeper powers of income (0.76, 0.97) and no lift at all are sized in r2_income.md.

## Known weak points

- **Rule 2 on European-type borders** is still 2 to 3 times too high (the Balkans, Germany to Luxembourg).
- **Myanmar to China, Vietnam to China and Uzbekistan to Kyrgyzstan** stay on GTMD's figure, which is the border-crossing
  count itself, local people included: 50,575, 41,046 and 25,339 legs a day, probably too high. No usable count was found.
- **GTMD alone on pairs that don't touch** is about 1.8 times too high in the middle, and nothing holds it down. 19% of
  those target legs have no flights figure to check against.
- **The day-trip multiple may add too few day trips at busy borders.** On Ukraine's border 47% of the foreigners crossing
  live within 30 km, so about 6.1M of the 11.56M visits come from further: about 29,700 legs a day against the 19,386 we
  get. Belarus to Poland and Serbia to Hungary probably lean the same way.
- **Short hops are counted twice where the target is all visits.** All visits include short hops, and everyday trips
  come on top: US to Mexico has 723,057 long and everyday trips a day at x1.2 against 352,636 visits; China to Macau has
  70,440 everyday trips and Singapore to Malaysia 73,785. On 113 of the 263 rule 2 pairs the target plus everyday
  trips is over 1.5 times all visits. That is T-7559's.
- **The similar pair is weak under 800 km** (off x2.9 on 247 known pairs, usually too low) **and for emigrant ties**: Serbia
  to Germany gets 757 from Serbia to Belgium.
- **The flights split goes wrong where a similar pair can't fit**, as on migrant workers' routes: UAE to Bangladesh went
  from 1,066 to 3.
- **Several rich countries still fall.** Before the multiplier trips abroad come to 0.38 of today's for Japan, 0.41 France,
  0.51 the Netherlands, 0.55 Poland, 0.60 Italy and 0.65 Spain, against 2.37 for India and 3.08 for China. Germany is at
  0.86, the US 1.29, Britain 1.31; the middle of 137 countries is 0.65. The lift by income adds at most 0.03 for Japan
  and France. France's fall is all inside the open area, where today's 0.5 gives 0.56 of no border against a real 0.11
  (r5_fr-FR.txt); outside it France rises to 1.39 of today's. Japan falls most to China, 235,384 to 50,145.
- **Small places get no long trips from most far countries in the prototype**: Hong Kong, Macau, Sint Maarten, Luxembourg,
  Monaco, Bahrain. A small place's coarse map cell goes to its neighbour. 3,523 pairs, whose real figures come to 129,243
  legs a day. Landing A1 checks it.
- **The neighbours' share ignores wars and closures**: Saudi Arabia to Yemen 18,417, Palestine to Israel 10,269, Albania to
  Kosovo 8,588. The build puts a few such pairs in the hand table. **Kosovo is lopsided**: with the lift, Serbia to Kosovo is
  7,087 and Kosovo to Serbia 813, since Kosovo has no figure of its own as an origin.
- **The lift is most of the figure** where a huge neighbour sits behind a border with little counted travel: India to
  China 47,693 at x1.2 (32,472 today, target 4,548), India to Bangladesh 42,675 (29,992, target 3,796).

## Prototype: legs a day by residents of the first country

The seventh run, everything on the average day, the plan at x1.2. Everyday trips and commutes are the game's own today,
each everyday kind at its own weekend rate. All visits are GTMD's own figure, or the official count of all visitors where
there is one; "none" where GTMD lacks the direction.
Commuters are in neither all visits nor the overnight count, so commutes stand apart. "Don't touch" marks pairs with no
land border. A count from the rows comes out 3% to 7% under the long trips.

| Pair | long now | long, plan | everyday now | long + everyday now | long + everyday, plan | all visits | overnight count | no border | commutes now | what set the target |
|---|---|---|---|---|---|---|---|---|---|---|
| Canada to US | 221,080 | 254,248 | 28,857 | 249,937 | 283,105 | 193,569 | 107,849 | 593,522 | 20,338 | rule 1: overnight count (StatCan) x 1.72 |
| US to Canada | 173,315 | 190,657 | 20,965 | 194,281 | 211,623 | 131,275 | 78,765 | 527,004 | 95,424 | official overnight count x 1.64 |
| Mexico to US | 121,709 | 232,764 | 60,516 | 182,225 | 293,280 | 181,846 | 102,570 | 483,679 | 96,986 | rule 1: overnight count (INEGI) x 1.87, held to all visits |
| US to Mexico | 110,156 | 423,163 | 299,894 | 410,050 | 723,057 | 352,636 | 193,762 | 338,933 | 85,301 | official overnight count x 2.16, held to all visits |
| Germany to Austria | 73,451 | 174,379 | 23,884 | 97,335 | 198,264 | 784,766 | 73,695 | 143,453 | 22,110 | rule 1: overnight count (Eurostat) x 1.97 |
| Austria to Germany | 121,663 | 47,303 | 20,391 | 142,054 | 67,693 | 73,179 | 15,851 | 180,234 | 16,905 | rule 1: overnight count (Eurostat) x 1.83 |
| Germany to Netherlands | 251,934 | 137,024 | 38,330 | 290,265 | 175,355 | 656,179 | 44,594 | 502,152 | 51,375 | rule 1: overnight count (Eurostat) x 1.93 |
| France to Spain | 95,928 | 69,135 | 9,151 | 105,078 | 78,285 | 111,141 | 33,129 | 192,099 | 12,016 | rule 1: overnight count (Eurostat) x 1.46 |
| Netherlands to Austria | 1,615 | 9,146 | 0 | 1,615 | 9,146 | 52,731 | 7,240 | 4,063 | 0 | rule 1: overnight count (Eurostat) x 1.05, don't touch |
| Germany to Spain | 21,001 | 82,898 | 0 | 21,001 | 82,898 | 58,703 | 69,081 | 52,477 | 0 | rule 1: overnight count (Eurostat) x 1.03, held up at the count, don't touch |
| Britain to France | 104,887 | 77,996 | 0 | 104,887 | 77,996 | 54,259 | 51,010 | 224,574 | 0 | official overnight count x 1.31, held to all visits |
| Slovenia to Croatia | 24,016 | 41,687 | 8,537 | 32,553 | 50,224 | 113,131 | 10,066 | 32,749 | 6,232 | rule 1: overnight count (Eurostat) x 3.45 |
| Croatia to Slovenia | 28,316 | 6,985 | 6,709 | 35,025 | 13,695 | 28,590 | 1,277 | 37,576 | 6,341 | rule 1: overnight count (Eurostat) x 3.06 |
| Thailand to Malaysia | 11,141 | 17,927 | 6,929 | 18,070 | 24,856 | 12,035 | 10,200 | 83,495 | 10,076 | official overnight count x 2.04, held to all visits |
| Malaysia to Thailand | 12,169 | 53,668 | 13,504 | 25,673 | 67,172 | 47,784 | 20,638 | 63,754 | 3,061 | official overnight count x 2.12 |
| Singapore to Malaysia | 336,800 | 126,037 | 73,785 | 410,585 | 199,822 | 90,047 | 53,732 | 289,139 | 344,728 | official overnight count x 3.89, held to all visits |
| Hong Kong to China | 733,467 | 404,515 | 65,083 | 798,549 | 469,598 | 311,380 | 148,485 | 672,904 | 137,478 | official overnight count x 3.41, held to all visits |
| China to Hong Kong | 53,134 | 312,718 | 44,051 | 97,185 | 356,769 | 239,800 | 88,744 | 723,932 | 59,149 | official overnight count x 3.51, held to all visits |
| India to China | 32,472 | 47,693 | 191 | 32,662 | 47,884 | 4,548 | none | 1,299,121 | 0 | rule 2: all visits |
| India to Bangladesh | 29,992 | 42,675 | 613,251 | 643,243 | 655,926 | 3,796 | none | 1,172,254 | 401,155 | rule 2: all visits |
| Russia to China | 97,012 | 37,269 | 28,777 | 125,789 | 66,046 | 15,098 | none | 300,888 | 16,427 | rule 2: all visits |
| Afghanistan to China | 2,395 | 203 | 0 | 2,395 | 203 | 74 | none | 8,014 | 0 | rule 2: all visits |
| Argentina to Brazil | 14,359 | 17,968 | 8,447 | 22,806 | 26,415 | 22,783 | 10,434 | 48,551 | 6,855 | official overnight count x 1.28 |
| Bangladesh to China | 111,678 | 7,787 | 0 | 111,678 | 7,787 | 586 | none | 234,156 | 0 | all visits, don't touch |
| Egypt to Japan | 14,086 | 1,714 | 0 | 14,086 | 1,714 | 33 | none | 39,157 | 0 | all visits, don't touch |
| Japan to China | 235,384 | 60,174 | 0 | 235,384 | 60,174 | 14,995 | none | 604,573 | 0 | all visits, don't touch |
| South Africa to Zimbabwe | 109 | 3,277 | 0 | 109 | 3,277 | none | none | 2,803 | 0 | neighbours' share: 0.973 of no border |
| Moldova to Ukraine | 1,803 | 20,361 | 7,316 | 9,119 | 27,677 | 82,394 | none | 16,968 | 4,530 | rule 2: held to no border |
| Serbia to Montenegro | 319 | 4,992 | 417 | 736 | 5,409 | 48,827 | 2,491 | 2,265 | 71 | official overnight count x 1.67 |
| China to Macau | 2,458 | 183,557 | 70,440 | 72,898 | 253,997 | 152,964 | 72,474 | 35,011 | 192,211 | official overnight count x 3.08, held to all visits |
| Macau to China | 55,697 | 118,971 | 16,457 | 72,154 | 135,428 | 143,533 | 32,736 | 50,128 | 28,077 | official overnight count x 3.03 |
| Georgia to Armenia | 1,749 | 2,279 | 368 | 2,117 | 2,647 | 1,575 | none | 9,113 | 432 | official count of all visitors |
| Saudi Arabia to Bahrain | 38,769 | 69,788 | 388 | 39,157 | 70,175 | 51,371 | none | 150,953 | 8,761 | official count of all visitors |
| Britain to Ireland | 48,029 | 52,090 | 3,502 | 51,531 | 55,592 | 74,128 | 23,359 | 96,232 | 9,806 | official overnight count x 1.71 |
| Ukraine to Poland | 5,690 | 24,920 | 3,659 | 9,349 | 28,579 | 56,283 | 12,674 | 59,435 | 8,101 | official overnight count x 1.53 |
| Egypt to France | 9,356 | 1,235 | 0 | 9,356 | 1,235 | none | none | 25,925 | 0 | flights, above the similar pair, don't touch |
| Serbia to Germany | 763 | 947 | 0 | 763 | 947 | none | none | 1,469 | 0 | similar pair: Serbia to Belgium x 3.84, don't touch |
| Saudi Arabia to Germany | 7,347 | 4,664 | 0 | 7,347 | 4,664 | none | none | 16,256 | 0 | similar pair: Saudi Arabia to Bosnia and Herzegovina x 4.67, don't touch |

The plan at x1.0 is each figure divided by 1.2. Trips at home are identical to today in every country, by construction
(same normaliser, same levels).

## What gets re-tuned (for her)

| Number | Today | Fitted to | What happens |
|---|---|---|---|
| Domestic levels (default blend, US, Japan, open Europe) | 0.856/1.917, 0.910/2.001, 0.802/1.833, 1.149/3.899 | T-6732's surveys | nothing: trips at home don't move |
| General border factor 0.26 x income^1.503 | trip side and normaliser | trips abroad a resident of the US, Britain and India (T-376; loosely pinned, powers 0.4 to 1.7 scored alike) | leaves the trip side; stays only as the weight at home |
| Open-Europe factor 0.5 | same | T-5960: 3 in 4 cross-border survey pairs reach their count | leaves the trip side; the six pairs are printed against the table as checks (her 12-17: read loosely) |
| Per-border factors, 35,140 | fitted on today's unit legs | overnight counts, official counts, GTMD 2019, similar pairs, flights, hand table | `border_fit.py` run again on the new unit legs and the new targets |
| Lift | 0.0177, solved each run to hold a world total | | 0.07526 x the origin's income^0.5, two stored numbers, her mild shift; the step that solves for it goes |
| Multiplier on every pair, new | none | her 12-23 "times 1.2 or something" | stored; she sets it last. 1.2 gives 16.04M legs a day, 1.447 holds today's 19.34M |
| Touching pairs' targets | overnight x the origin's home ratio (Germany 10), or GTMD x 0.86 | Eurostat, StatCan, INEGI and official counts | overnight count x the pair's day-trip multiple (median 1.78), never above all visits; with only GTMD, the lower of all visits and no border |
| Targets of pairs that don't touch, where Eurostat has a count | GTMD | Eurostat | the same rule 1, flights a floor; 482 pairs, 1.72M to 1.27M legs a day |
| Official counts, new | none | 28 checked counts, more in A2 | take GTMD's place and lift the no-border limit |
| Pairs with no real figure | the crossings fill, or the typical factor | GTMD's own figures and UN Tourism's regional arrivals | a similar pair; the neighbours' share where they touch; else 0 |
| Flights between two countries, whose they are | GTMD with its fills | the same | the two directions' real figures or similar pairs |
| Children, new | none | World Bank share aged 0-14, 2019 | Eurostat's counts x 1.15 to 1.26 |
| Share overnight by distance, new, fit only | none | France EMP 2019 and US NHTS 2017 microdata | 1 / (1 + (146 km / d)^1.60) |
| Unit legs in the fit | normaliser terms | | the trips' own curves (the ground formula faded past 300 km) |
| Ground part's normaliser | same fault | | same fix, same landing |
| Resort-town beta, kappa, Japan's towns | | | untouched here; the visitors landing as planned |

## Landings (each its own task under T-6730; trips change only at F)

Owners: pipeline and tools landings and every data run are the world data orchestrator's; sim and app landings are the
trainworld orchestrator's to schedule. Minutes are builder time.

- **A1. The fit's legs are the game's** (world data; pipeline; about 70 min). `Field._sum_parts` also returns the
  trips' own terms (the ground formula with its fade past 300 km) and the unweighted sums; `border_fit.py` takes its
  unit legs, today's legs and "no border" from them (each place's legs times today's normaliser over the world one,
  ground and far formula apart, at the place centre for now), keeps `closed_share` as it is (a tenth on the factor
  and on the room), holds the lift as two stored numbers (0.07526 and the power 0.5, on the `gdp` in
  world_field.countries.json over the US's, at most 1) and the multiplier as a third, applied last (`fit_lambda` and the
  world total it aimed at go). It also checks how the fit and the game treat small places whose coarse cell belongs to a
  neighbour (Hong Kong, Macau, Luxembourg, Bahrain): where the game makes trips to them, the fit must have unit legs. A worker may run `border_fit.py --dry` only; writing
  `border_factors.json` is the orchestrator's run.
- **A2. The new targets, and the preview** (world data; pipeline, tools; about 150 min, a guess).
  - *Look-ups first*, by a web agent before the builder starts: the six official counts not read at source (Macau to
    China, China to Hong Kong, Iran to Iraq, Argentina to Paraguay, Saudi Arabia to Bahrain, Georgia to Armenia), then
    counts for the largest rule 2 pairs not tried yet, Ukraine to Russia and Belarus to Ukraine first. The 30 largest hold 43% of
    rule 2's targets. Each new count is checked for like against like as in r8_counts_verdict.md, which also lists the
    pairs already tried.
  - *Inputs.* `border_targets.json`: `overnight` keeps the surveys (StatCan, INEGI); a new block `official`, copied from
    r8_official.json without its `ceiling` rows and Andorra (kind `overnight` or `all`, the counts, year, source, read at
    source or not); `under15`, the World Bank's SP.POP.0014.TO.ZS for 2019 (a copy of the download is r2_pop0014_2019.json);
    hand rows in `guesses` for the few neighbours' share pairs with a war or closure (Saudi Arabia to Yemen, Palestine to
    Israel, Kosovo's borders). Territories and their country come from Natural Earth's countries file, already in
    data/raw/world_field. New source: UN Tourism's 2019 arrivals by region
    of origin (its free bulk file, 02_Inbound/03_Total_arrivals_by_region; r7_region.py reads it, r7_auto.py has the
    country-to-region table and uses 2017 or 2018 where 2019 is missing). Read its terms before the file goes in.
  - *`border_fit.py`*: the curve's two numbers with their sources; the ladder in its order; the similar pair as `figure`
    in r7_auto.py does it, first on the region's arrivals, then on total arrivals; the neighbours' share, on
    open neighbours only; the flights split. The crossings fill
    stays only to split flights where there is no similar pair or the pair is a territory and its country. Every country
    in the field gets rows, Syria, Jordan and Lebanon too. The home ratio, the 0.86 land share and the typical factor go.
    It reads no everyday files. Macau joins the land list.
  - *The multiple* is worked out per cell, with no distance bands: `Field._sum_parts` returns, beside each pair's unit
    legs, the same legs weighted by the curve at each cell's distance; the multiple is the first over the second.
  - *Flights*: every pair that does not touch takes the larger of its target and its flights figure, Eurostat pairs too.
  - As in A1, a worker runs `border_fit.py --dry` only: the orchestrator runs `border_fit.py` to write
    `border_factors.json`, then `gtmdview_plan.py` to rebuild `plan-countries.json` for the twtrips "Before and after" tab.
- **B. The sim reads the world normalisers** (trainworld; sim build only; about 45 min). `ZoneRaw` takes `zone_wg`,
  `zone_wt`, `zone_ag`, `zone_at` with `#[serde(default)]`; `build.rs` fills `g_ab`, `t_ab` per zone and place where a
  pack has them and `Row` carries both. Nothing reads them; master's packs and tests pass unchanged.
- **C. The numbers into the data** (world data; pipeline; about 75 min, then the data run, about 2.5 to 3 h of machine
  time). `market_zones.build` writes `zone_wg`, `zone_wt` and, through one helper, each zone's abroad share after the
  table's factors (`zone_ag`, `zone_at`: factor x unweighted term, summed over foreign countries, over the world
  normaliser; cells with no country add 0; it may exceed 1). `market_zones.py --abroad` (modelled on `parts_only`)
  rewrites only those two from the same helper when the table changes. `border_fit.py` reads the rows' `g_ab`, `t_ab`
  and refuses rows without them; its place-centre estimate goes. Data run: market-only pass, rows, fit, `--abroad`,
  rows. The game is unchanged.
- **D. Sandbox border values above 1** (trainworld; app and sim; about 60 min; any time before F). One shared limit
  beside `savedBorders` in `saveFile.ts` (finite, 0 to a top value the registry build checks is above the table's
  largest factor) read by the clock worker's `border` op, `savedBorders` (so `sharedSave.ts` and both
  `clockSaveOpen.ts` calls follow), `stepBorder` and CountryView's typed value, which clamps to it so the worker
  never refuses a value the page sent (a refused value breaks undo: T-6730-read-undo.md). The cap at 1 and
  `NO_BORDER` go: a value is the pair's factor. Saved values of 0 to 1 load as they are. One test's expected result
  changes: `a_pairs_trips_scale_by_its_ratios` (t4632.rs) asserts that a huge ratio is held at 1; it then asserts the
  factor times the ratio, with no cap.
- **E. One way to ask for an origin's rates** (trainworld; sim and app; about 80 min; figures unchanged). `PairRule`
  knows home or abroad; every `directed` caller, `Market::apart` and selection's sums over far places (split by side)
  take the origin's pair of rates from one helper, which still returns `g`, `t` on both sides; the app's `directed`,
  `free` and `workSums` the same.
- **F. The switch** (trainworld; one landing in two builder runs of about 55 min, since a commit between them would
  leave sim and app disagreeing; then rows again and about 40 min of after-check). Run 1, sim: the helper returns
  `g_ab`, `t_ab` abroad; the factor comes from the table; `dep` uses `zone_ag`, `zone_at` (checked finite and at
  least 0, not at most 1); a world pack without the four arrays is refused; closed borders come from the table;
  `place_elsewhere_split` and `country_parts.py` move together (foreign parts unweighted, times the abroad rate and
  the factor; cells with no country add 0). Run 2: `marketRule.ts` parity, `borderMults.ts#ownFactor`, the registry
  rule carrying the table, docs.
- **G. Pipeline tools follow** (world data; about 50 min). `longtrip_fit.py`: `KNOBS`, `Scenario.ratios`,
  `Market.normalisers` and `Field.with_rule` go (a scenario is levels only; abroad = table x `g_ab`, `t_ab`); it and
  `gtmdview_plan.py` stop reading `border`, `border_eps`, `open_area_border` from the registry rule, which then drops
  them. Until G the registry rule keeps those keys, unread by the game.
- **Visitors** (T-6846, then its own switch and pass): unchanged, below. **L4** explorer catchments: any time.

| F, where | What |
|---|---|
| `sim/src/demand/intercity.rs#Rule#pair_floor#border_factor#longhaul_defaults#pair_rule` | factor from the table; border constants and their compiled defaults leave `Rule` |
| `sim/src/demand/intercity/build.rs#build_for` | a zone's departures: each part's budget x (level x home share + its abroad share); the refusal |
| `sim/src/demand/intercity/market.rs#apart#directed#directed_by#directed_with`, `selection.rs#*`, `borders.rs#Borders::of#long_b#rule_b#near_scale`, `corridor_file.rs#TripPrep::of#trip`, `api.rs#place_trip_bands#place_elsewhere_split` | the helper's flip; no closed means 0 |
| `app/src/game/marketRule.ts#MarketRow#Rule#pairFloor#ruleBorder#borderX#border#pairFactors#directed#nearScale#acrossOf#workSums#borderLong`, `borderMults.ts#ownFactor` | parity; closed pairs' own factor is the table's |
| `pipeline/market_zones.py#assign_places`, `borders.py#long_factor#long_pair_floor`, `country_parts.py#parts_of#parts_doc` | the registry rule carries the table; parts as above |
| tests, checks | `tests.rs`, `t4632.rs` (closed cases rewritten), `checks/t1148-market-rule.mjs` (its `border_floors` case becomes a border table case), `test_country_parts.py`, `test_crossunit_borders.py` |
| docs | regional.md 5.1, demand-worldwide.md "The world market's long trips", demand-plain.md, ui-inspectors.md "The country view", wiki/between-cities.md, code-map.md, DECISIONS.md (T-4617's "normalisers are not balanced again" becomes "nothing to balance"; the new level abroad and today's true total, 19.3M legs a day) |

Readers (grep on master 12-23; notes/T-6730-readers.md still holds for the border constants, closed means 0 and
`border_floors`). Origin rates `g`, `t` on pairs abroad [gain `g_ab`, `t_ab`; owner build.rs from `zone_wg`,
`zone_wt`]: market.rs:65,72 (`apart`),393,405,411,425,442,453,683-692,769; selection.rs:1381,1386,1392;
borders.rs:187,201,212,222; api.rs:162,203; corridor_file.rs:165; build.rs:331,334,419-420,444-445,903-904;
marketRule.ts:493-494,610,631-640; longtrip_fit.py:172-173; border_fit.py:201-202,235-237. Normalisers `zone_ng`,
`zone_nt`, `zone_dg`, `zone_dt` [stay; owner market_zones.build]: intercity.rs:331-338,529-532,588-591;
build.rs:190-199,267-268,328; mem.rs:123; market_check.py:69; t1177-data.mjs:14-15; tests.rs:738,2980. Border weight
in the normaliser [pipeline only after G]: market_zones.py:285,315-317,327; borders.py:95; border_fit.py:200,233;
purpose_fit.py:208-210 (T-6742's trial model, left as it is); longtrip_fit.py:40,160,195-202,579;
country_parts.py:33; gtmdview_plan.py:102-103; t1148-market-rule.mjs:92-108. A sandbox value's 0 to 1 limit [one
shared limit after D]: clock.worker.ts:610; saveFile.ts:348 (`savedBorders`; clockSaveOpen.ts:56,394;
sharedSave.ts:72); borderMults.ts:31-48; CountryView.tsx:110; borders.rs:132; marketRule.ts:475,544.
`zz.dep` against the parts file: api.rs:199-224. The solved lift: border_fit.py:179-185 (`fit_lambda`) and its callers.

## L2. Visitors (her 12-17 answers, unchanged; T-6846 builds the first half)

`pipeline/market_visitors.py` writes `market_visitors.json` (one owner), replacing market_pull.py, market_resorts.py
and market_tourism.py (market_tourism.csv stays: the published counts).
- Hotels: OSM tourism=hotel and guest_house per r5 cell, one sweep by `attractions_osm.py`'s reader (about 2.5 h).
- V, visitors a day: Japan's 79 towns their published count / 365; elsewhere `r x max(0, H - country's hotels per
  resident x people)`, r the median over the 79 towns. Share from abroad f: a hand list for the top 50 or so (Hurghada
  0.95, her figure), else the country's inbound far legs over inbound plus domestic.
- Where they land: each r5 cell and pack site by its share of the place's hotels (her 12-17). kappa fitted on the
  field so the far term adds 2 x 0.8 x V legs a day.
- The switch: each zone file carries `zone_v` and `v_abroad`; build.rs bakes `a` = people + beta x V(1-f), `ta` = far
  people + kappa x V(1-f) for home origins and a third weight (far people + kappa x V f) for foreign ones, read
  through one helper; the resort `pull` slot, `px`, both gammas, the off list, `zone_tw`, `tw_beta`, Japan's `spots`
  and `spot_km` go. `border_fit.py` and `--abroad` run again before its pass, since the far weights move.
- Files and tests as the 12-17 plan listed them (this file's git history, 12-17).

## Deletes

- A1: `fit_lambda` and the world total it solved for; normaliser terms used as legs. A2: the home ratio
  (`read_overnight`'s `home`, `land_targets`' overnight x home), the 0.86 land share, the crossings fill as a target,
  the typical factor (in `rules`), and the lines in
  `border_targets.json`'s note and docs/data-register.md that wait for Canada's and Mexico's trips at home.
- C: `border_fit.py`'s place-centre estimate of the world ratio.
- D: the cap at 1 (`min(1, b x)`: borders.rs once, marketRule.ts twice) and `NO_BORDER`.
- F: the income border rule and open-area floor on the trip side (`border_factor`, `pair_floor`, `ruleBorder`,
  `pairFloor`, `long_factor`'s income branch), `border_floors` and its fallbacks, the longhaul.json defaults compiled
  into the sim and app, every "closed means 0 long trips" (`Borders::of`, `borderX`, `ownFactor`: the table holds
  closed borders at a tenth of open, her 12-17; commutes and outings across them stay 0), weighted foreign parts in
  the country parts files.
- G: `KNOBS`, `Scenario.ratios`, `Market.normalisers`, `Field.with_rule`, longtrip_fit's `closed` table, the border
  constants in the registry rule.
- Visitors: as "L2" above.

## What the player will see

When F ships, long trips abroad change country by country and trips at home do not change anywhere. The multiplier is
1.2 (her 12-23): the world's long trips abroad fall 17% (19.34M to 16.04M legs a day; 1.35 would give 18.04M, 1.5
20.05M, and 1.447 holds today's). Figures below are at 1.2. Open European borders fall the most, since today's game sends
several times what the overnight counts support (Germany to the Netherlands 252,000 to 137,000, France to Germany 243,000 to
54,000); Singapore to Malaysia goes from 337,000 to 126,000 and Hong Kong to China from 733,000 to 405,000. Far pairs that
were inflated drop a lot: Cairo to Tokyo from about 7,200 a day to about 900, Dhaka to China from 43,500 to about 3,000,
Singapore to Indonesia from 298,000 to about 35,000, Japan to China from 235,000 to about 60,000. Some rise: US to Mexico
110,000 to 423,000, China to Hong Kong 53,000 to 313,000, China to Macau 2,500 to 184,000, Ukraine to Poland 5,700 to
24,900, Germany to Austria 73,000 to 174,000, Mexico to the US 122,000 to 233,000, India to China 32,000 to 48,000. Pairs with strong
ties rise (Egypt to Saudi Arabia, India to the Emirates, China to Japan, New Zealand to Australia). A line across a
border gains or loses riders with its pair; lines inside one country carry what they carried. The country view's
Border multipliers list shows factors above 1 for some pairs, and in a sandbox a value above 1 can be typed, stepped
to, saved, shared and undone (from D). Saves with sandbox values of 0 to 1 load as before; other saves hold no
demand. The release needs its own data version (packs and rows from the data run); a published page reads only its
own version, so old and new never mix for players. On 8800 the sim refuses a pack without the new arrays instead of
mixing.

## Not asked for

None. (The sandbox stepper above 1 is her 12-17 yes.)

## Edit time and derived state

Edit time: nothing per edit or preview. The country-pair table is built once per composition as today.
Derived state: `zone_wg`, `zone_wt` are stored once and depend on no border constant. `zone_ag`, `zone_at` (for `dep`
and "elsewhere") are worked out from the table by one helper and must be rewritten (`--abroad`, then rows) whenever
`border_factors.json` changes. Dropping them (counting only trips to places abroad in `dep`) was weighed and left:
trips to unzoned cells abroad would fall out of "elsewhere" (Nigeria has 20M of its people zoned), and
`selection.rs` reads one `dep` per zone.

## Done when (set before the first run; no figure here is a multiple of a pair's real travel)

- A1: today's legs abroad from the fit within 3% of a place-to-place count from the rows (prototype 19.3M against
  19.4M); every pair with a target within 1% of multiplier x (target + the origin's lift x room) in the fit's own legs; a closed
  pair at a tenth of its open figure; Bangladesh to China and Egypt to Japan under a third of master's in the same
  run (prototype: 7% and 12%); the lift printed by origin, 1.20% to 7.53%; the small places' pairs listed with what the game
  makes of them.
- A2: every pair with an overnight count at the count x its own day-trip multiple, held to all visits and never under the
  count; the multiples printed (the run, touching pairs: 1.14 to 3.89, median 1.78); every rule 2 pair at the lower of
  GTMD and no border; every official count in with its kind, year, source and whether it was read there; no target from
  the crossings fill or the typical factor; every pair with no real figure at its similar pair or neighbours' share, never
  above no border unless its flights are, or at 0; no neighbours' share on fewer than two open neighbours; territories
  and their country on the old flights split; no pair that doesn't touch under its flights figure; Syria, Jordan and Lebanon in the table; China and Macau touching; no
  everyday file read. The world totals printed beside today's (targets, with the lift, with the multiplier) and, on the
  same counts, within 3% of the seventh run's 10.67M, 13.36M and 16.04M (x1.2). The table above printed
  again from the fit, with nothing in it a player would call obviously wrong.
- B, E: Rust suite passes; t1148 passes as on master (4 PASS lines, worst trips 5.8e-8 of the sim's); master's rows
  unchanged in `g`, `t`, `a`, `ta`, `dep`, `near`.
- C: `market_check.py` reads every pack with 0 problems (master: 4,925 packs, 0 problems); every pack has the four
  arrays; each zone's `zone_wg` at least its `zone_ng`; the game's figures on the real NYC save equal master's.
- D: a value of 5 typed in a sandbox holds, survives save and reload, passes the shared-save check, and undo then
  redo returns to it after 3 s (the case the read found).
- F, on the new rows against master's in the same run: legs at home equal master's in every country (within 0.1%);
  each pair's legs within 5% of its factor x its no-border legs from C's fit; world legs abroad within 2% of that
  fit's total; Cairo to Tokyo and Dhaka to China under a third of master's; and the
  look: nothing a player would call obviously wrong in twtrips' top rows for five countries she picks.
- Done command (F): `agent_cargo.py test --demand`; `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/t1148-market-rule.mjs`; pytest on test_border_fit.py, test_country_parts.py,
  test_crossunit_borders.py; `wiki_build.py`; `market_check.py`; `gates.mjs --change feature`. Fixtures: tests.rs's
  border and closed-border tests, t4632.rs's border table cases. Tests must show: a factor change moves only its
  pair; a place whose destinations are all abroad sends factor x budget, not its whole budget; trips at home are
  bit-equal with and without the table; a closed pair gets a tenth of open; an island zone's corridor share
  (`apart`) uses the abroad rates for a foreign place.

## Production files

- A1: `trainworld/pipeline/market_zones.py#Field#_sum_parts#normalisers#r5_terms`,
  `trainworld/pipeline/border_fit.py#Inputs#fill_missing_units#lift_room#at_level#fit_lambda#report#main`,
  `trainworld/pipeline/test_border_fit.py#*`
- A2: `trainworld/pipeline/border_fit.py#Inputs#land_targets#rules#read_gtmd#read_air#read_overnight#report` and a new `read_arrivals`,
  `trainworld/pipeline/border_targets.json#*`, `trainworld/pipeline/test_border_fit.py#*`,
  `trainworld/pipeline/border_table.py#FIXED_LINKS` (Macau; its comment, since this one is not a link over water),
  `trainworld/pipeline/test_crossunit_borders.py#*`,
  `trainworld/pipeline/border_factors.json#*`, `trainworld/tools/gtmdview_plan.py#countries#main`,
  `trainworld/tools/gtmdview/plan-countries.json#*`, `trainworld/docs/data-register.md#*` ("Trips abroad by border": EMP 2019 and
  NHTS 2017 as the curve's sources; World Bank SP.POP.0014.TO.ZS; UN Tourism's arrivals by region, new; Eurostat's new use
  on pairs that don't touch; GTMD's crossings no longer a target; and in each country's cell its official count, used or
  turned down, from r8_counts_verdict.md)
- B: `trainworld/sim/src/demand/intercity.rs#ZoneRaw#ZoneIn#Zone#Place#Row`,
  `trainworld/sim/src/demand/intercity/build.rs#build_for#world_rows_for`, `trainworld/sim/src/demand/intercity/mem.rs#*`
- C: `trainworld/pipeline/market_zones.py#build#abroad_only#_main` (`abroad_only` and the shares helper new),
  `trainworld/pipeline/border_fit.py#Inputs`, `trainworld/checks/market_check.py#*`,
  `trainworld/docs/world-run.md#*` (the data run's five steps)
- D: `trainworld/app/src/workers/saveFile.ts#savedBorders`, `trainworld/app/src/workers/clock.worker.ts#*` (the
  `border` op), `trainworld/app/src/game/borderMults.ts#stepBorder#ratioOf#NO_BORDER`,
  `trainworld/app/src/game/marketRule.ts#border#borderLong`, `trainworld/app/src/ui/inspector/CountryView.tsx#CountryView`,
  `trainworld/sim/src/demand/intercity/borders.rs#long_b`,
  `trainworld/sim/src/demand/intercity/t4632.rs#a_pairs_trips_scale_by_its_ratios`, `trainworld/docs/ui-inspectors.md#*`
- E: `trainworld/sim/src/demand/intercity.rs#PairRule#pair_rule`, `trainworld/sim/src/demand/intercity/market.rs#*`,
  `trainworld/sim/src/demand/intercity/selection.rs#*`, `trainworld/sim/src/demand/intercity/borders.rs#*`,
  `trainworld/sim/src/demand/intercity/api.rs#place_trip_bands`, `trainworld/sim/src/demand/intercity/corridor_file.rs#TripPrep::of#trip`,
  `trainworld/app/src/game/marketRule.ts#directed#nearScale#workSums`
- F: the table under "F" above, each path from `trainworld/`. G: `trainworld/pipeline/longtrip_fit.py#*`,
  `trainworld/pipeline/test_longtrip_fit.py#*`, `trainworld/pipeline/market_zones.py#Field#with_rule#assign_places`,
  `trainworld/tools/gtmdview_plan.py#countries#place_pairs`

## Estimate and builders

From T-6845 (the fit, +617 lines, one landing) and T-6732 (+410 / -1114, two builder runs and a pass over about
14 h). Builder minutes: A1 70, A2 150 (a guess, the web look-ups apart), B 45, C 75, D 60, E 80, F two runs of 55, G 50, all Opus (data correctness; quiet wrong
answers). Machine time: C's data run 2.5 to 3 h; rows again after F. After-check after F about 40 min. Visitors as
before (100 min plus the 2.5 h sweep, then its switch about 120 min in two runs and a pass). Not for 0.5.1.

VERDICT: simplest
