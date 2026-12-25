# T-6730 plan: trips abroad from a no-border budget, one factor per border, one visitors count per place

Rewritten 12-23 (planner t6730-plan) for her 12-23 find (Cairo to Tokyo 7,200 a day, Dhaka to China) and her yes to
"work the budget out as if there were no borders, then apply the border"; revised the same day for the plan check, the
three reads (notes/T-6730-check.md, T-6730-read-undo.md, -saves.md, -readers.md) and her answers, and again for how
each pair's target is set (GTMD decides much less; the flat 17% is gone). Her calls are in the table at the top of
notes/T-6730.md; her 12-17 answers still hold. The old plan's L1 is in (T-6845: `pipeline/border_fit.py`,
`border_factors.json`); nothing in the game reads it yet. Prototype scripts and outputs:
artifacts/trainworld/scratch/t6730-plan. The final run is the ninth, r2_neigh9-final.txt (every
pair in r2_final_pairs9.csv), made by r2_neigh.py, which holds the rules in code; r2_rule2_test9.txt is the log of its tests
and counts. curve.txt has the surveys, live.txt the live
check. The proto files predate the 12-23 find and overcount. Field level at the place centres, legs on the average day;
no solve was run.

**Decided 12-23 (nothing open; the multiplier is 1.2, her last call; the rules under "How a pair's target is set" are her
standing best attempt, approved as a set on 12-23: "yeah i approve this proposal"; the similar pair and the lift by
income have their own yes, below)**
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
  multiple." It gives 15.89M long trips abroad a day, 18% under today's 19.34M and 15% under the live game's 18.7M (the
  table she picked from had 16.04M). France comes to 0.49 of today's trips abroad, Japan 0.46, the US 1.55, India 2.8 and
  China 3.7. One stored number, easy to change. Figures below are at 1.2 unless they say otherwise.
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
                    s(A) = 0.07527 x inc(A)^0.5, the lift; m = 1.2, applied last; a closed border takes a tenth

- Stored once per zone and part: the world normaliser (`zone_wg`, `zone_wt`), beside today's (`zone_ng`, `zone_nt`).
  The sim keeps two more rates per zone and place (`g_ab`, `t_ab` = budget / world normaliser) for pairs abroad.
- The world sum adds each cell's term with no weight (it is not today's term divided by its weight). Cells with no
  country count in it and get no trips abroad.
- The factor is T-6845's table, one per directed country pair; the targets are set as in "How a pair's
  target is set". The income rule, the open-area factor and `border_floors` leave the trip side. Today's border weight stays in the pipeline only (longhaul.json), as the weight places abroad compete at for trips
  at home, so trips at home don't move.
- Nothing simpler works: one normaliser for both sides moves trips at home (above); today's normaliser leaves "no
  border" meaningless (Bangladesh to China 22M a day, more than its whole budget), so a flat 5% of it was 388,705.
- **The tie to T-7600** (domestic long trips; its design was still moving on the evening of 12-23, so this states only
  what holds either way; the day's back and forth is in T-6730-state.md).
  - The tie is "A's domestic level": the registry rule's [kR, kT] for the origin (`domestic`, `domestic_by_country`), mixed for the pair's ground and far legs.
    It sets "no border", so the lift (2.70M of the 13.24M legs before the multiplier) and the limits in rule 2 and the
    similar pair. Targets from counts do not use it.
  - Her words, relayed by the T-7600 session (T-6730.md, row "Landing with T-7600"): the domestic fit first, then the
    abroad fit, "and land it all at once in some future update"; the 0.5.1 dampening should not move trips abroad. So F
    goes out in the same update as T-7600's change, each its own landing.
  - **A1 holds today's four far numbers (1.917 default, 2.001 US, 1.833 Japan, 3.899 open Europe) as the fit's own
    stored numbers, never read from the registry's rule** (landing A1 has the lines). T-7600 sets a country's domestic trips over 300 km from its income
    and size, so any far level it computes has the country's size in it (0.4 to 630 in level units, by its own figures)
    and cannot stand for "no border". Read unpinned, tonight's dampened levels alone would give 15.67M. The near
    levels stay read from the home rule while T-7600 leaves the near kind as today (its recommendation, not decided).
  - Kept for later, hers if ever raised: one world far number in place of the four. About 2.25 holds 15.89M at x1.2
    (2.2 gives 15.84M, 2.3 15.95M) with Spain and Italy about 0.91 of the approved plan, France 0.93, Germany 0.96,
    Japan 1.09, India 1.06, China 1.03 (scratch r11_compare.txt, runs n22, n23). Default: the four stay, nothing moves.
  - China's rise (3.69x today's game) is its targets, 814,853 legs a day against today's 342,445, not the lift.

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
gets a big multiple. On the 120 touching pairs with an overnight count it runs 1.14 (Finland to Norway) to 3.89
(Singapore to Malaysia), median 1.78, quartiles 1.54 to 2.10. It assumes trips abroad mix like trips at home at the same
distance: in EMP that holds from 140 km up, and abroad is lower under it (30% to 37%, on under 50 voyages a band).

**The rules**, the first that applies. All in legs on the average day by residents of the first country.

| | Pairs | Target |
|---|---|---|
| Hand table | the 5 written guesses in `border_targets.json` | the guess, as today |
| Official count | any pair in the table of official counts below; the 35 in use all touch and are open | kind *overnight*: count x the pair's day-trip multiple, never above all visits, never under the count. Kind *all visitors*: the count as it stands. No limit at no border |
| Rule 1 | a survey's overnight count (Eurostat, StatCan, INEGI), touching or not | the same as an official overnight count |
| Rule 2 | touching, only GTMD's own figure | the lower of all visits and the pair's no-border legs |
| GTMD | don't touch, only GTMD's own figure | all visits, no limit |
| Similar pair | don't touch, no real figure | the first country's real figure for a destination like this one, scaled (below), never above no border |
| None of these | every touching pair with no real figure (57); the rest with no similar pair | 0, and the lift does the work |

- **Flights are a floor** on every pair that doesn't touch (her 12-16 and 12-23): where the pair's flights figure is
  higher than its target, the target is the flights figure. They never override the hand table.
- **Then the lift**: s0 x inc^0.5 of the gap to no border, then one multiplier on every pair. A closed border takes a
  tenth, last. inc is the origin's income as the game holds it: GDP per head at PPP over the US's, at most 1. s0 is
  0.07527, set once so the world's lift adds up to a flat 5%'s.

  | US | Germany | France | Japan | China | Egypt | India | Bangladesh | all 143 origins |
  |---|---|---|---|---|---|---|---|---|
  | 7.53% | 6.80% | 6.37% | 5.96% | 4.30% | 3.57% | 2.72% | 2.53% | 1.20% to 7.53% |

  Why (r2_income.md): on 11,608 pairs with a real figure, poor origins make 6% of their no-border trips, middle ones 15%
  and rich ones 22%. The slope of that share on origin income is about 0.5 to 1. Today's game has income in its border
  rule (0.26 x inc^1.503), which a flat 5% dropped. The slope rests on GTMD: the counted pairs alone can't confirm it.
- **Similar pair**, approved 12-23 ("ok soure we can use similar country held to no border for all the pairs"). Take the
  10 destinations nearest this one that don't touch the first country and have a real GTMD figure from it. Scale each by
  GTMD's own totals: the two destinations' visitors from every other origin with a real figure for both, leaving out origins
  that touch either. Leave out those that need more than 6 times scaling, where two or more are left. Use the middle one (the
  lower of two). 10,487 pairs have a similar pair. 8,959 have none: 249 of those take their flights figure and 8,710 get 0.
- **Flights between two countries are split** between their residents as T-6845's fit does today: by GTMD's two
  directions, a missing one filled from the pair's crossings. That fill is used for this split only.
- **Eurostat's counts are scaled for children.** The survey covers residents aged 15 and over (its metadata, 3.6), so
  each origin's counts are multiplied by 1 / (1 - its share aged 0-14), World Bank SP.POP.0014.TO.ZS, 2019: 1.15
  (Italy) to 1.26 (Ireland). Not applied to StatCan, INEGI or the official counts (Georgia's is raised in the file).
- **Rule 1** sets 95 touching pairs (93 from Eurostat). On the 482 Eurostat pairs that don't touch, the counts come to
  1.04M legs a day against GTMD's 1.72M (Netherlands to Austria 7,621 against 52,731). Flights are above the count on 195
  of them and lift the total to 1.28M. With the official counts, 14 touching pairs are held to all visits; Ireland to
  Britain is held up at its count.
- **Touching pairs with no real figure**: 57, 69,522 legs a day today and 25,684 in the plan. The largest are Turkey to
  Iraq (10,597 to 3,310), Kuwait to Iraq (9,410 to 2,355) and Saudi Arabia to Yemen (7,542 to 2,175).
- **Macau counts as touching China.** It is missing from the land list today.
- **Every country in the field is fitted.** Syria, Jordan and Lebanon are missing from `border_factors.json`.
- **Nothing about everyday trips enters the fit.** The earlier ceiling, all visits less our everyday trips, is gone: it
  gave Russia to China a target of 0.

**Official counts.** Tourism ministries', statistics offices' and border surveys' own figures for one pair, checked one by
one for like against like (her 12-23), in two rounds. 37 pairs passed. Two are Andorra's, which has no zone of its own, so 35
are used: 25 as overnight counts and 10 as all visitors. Reasons, sources and the counts turned down are in
r8_counts_verdict.md and r10_counts_verdict.md; the set is r10_official.json. Visits a year:

| Pair | Used as | Overnight | All visitors | Year | What it counts | Read | Target, legs a day |
|---|---|---|---|---|---|---|---|
| US to Mexico | overnight | 36.90M | none | 2018 | US travellers, one night or more; GTMD is the cap | at source | 352,636 |
| Hong Kong to China | overnight | 27.83M | 58.36M | 2017 | trips by people living in Hong Kong | at source | 311,380 |
| China to Hong Kong | all visitors | none | 43.77M | 2019 | visitors from the mainland | at source | 239,800 |
| China to Macau | overnight | 13.23M | 27.92M | 2019 | by papers | at source | 152,964 |
| US to Canada | overnight | 15.00M | 25.00M | 2019 | trips by US residents | at source | 128,921 |
| Macau to China | overnight | 6.11M | 26.79M | 2019 | visits on Macau papers, people living in Zhuhai included | at source | 99,142 |
| Singapore to Malaysia | overnight | 10.16M | 17.03M | 2019 | visitors by passport | at source | 90,047 |
| Britain to France | overnight | 9.73M | 10.35M | 2019 | visits by UK residents | at source | 54,259 |
| Malaysia to Thailand | overnight | 4.27M | none | 2019 | tourists by passport; GTMD is the cap | at source | 43,698 |
| Britain to Ireland | overnight | 4.45M | none | 2019 | visits by UK residents; GTMD is the cap | at source | 39,854 |
| China to Vietnam | all visitors | none | 5.81M | 2019 | visitors, papers or home not stated; same as GTMD | at source | 31,808 |
| Norway to Sweden | all visitors | 1.75M | 5.51M | 2014 | Sweden's border survey, by home country | at source | 27,898 |
| Algeria to Tunisia | overnight | 2.93M | none | 2019 | arrivals by passport; GTMD is the cap | at source | 24,634 |
| Iran to Iraq | all visitors | none | 4.23M | 2016-17 | pilgrims from Iran to every country, Iraq about nine tenths | **on a copy** | 21,873 |
| Indonesia to Malaysia | overnight | 3.62M | 3.88M | 2019 | visitors by passport | at source | 20,384 |
| Ukraine to Poland | overnight | 2.60M | 11.56M | 2019 | visits by people living in Ukraine | at source | 19,386 |
| Laos to Thailand | overnight | 1.86M | none | 2019 | tourists by passport; GTMD is the cap | at source | 16,844 |
| Lesotho to South Africa | overnight | 1.56M | none | 2019 | tourists by country of residence; GTMD is the cap | at source | 14,122 |
| Argentina to Brazil | overnight | 1.95M | none | 2019 | tourists by home country; GTMD is the cap | at source | 13,381 |
| Argentina to Chile | overnight | 1.58M | 2.49M | 2019 | tourists by home country | at source | 12,141 |
| Argentina to Paraguay | overnight | 1.19M | 4.37M | 2017 | tourists, by the press; probably high. The cap is all of Paraguay's visitors in 2019 | **on a copy** | 12,062 |
| Thailand to Malaysia | overnight | 1.88M | 2.22M | 2019 | visitors by passport | at source | 12,035 |
| Vietnam to Cambodia | overnight | 0.91M | none | 2019 | tourists by country of residence; GTMD is the cap | at source | 9,166 |
| Brunei to Malaysia | overnight | 1.22M | 1.62M | 2019 | visitors by passport | at source | 8,124 |
| Azerbaijan to Iran | overnight | 0.84M | 1.35M | 2019 | trips by citizens for holidays, family, business, health; 0.69M other trips left out | at source | 7,348 |
| Belarus to Poland | overnight | 0.80M | 4.09M | 2019 | visits by people living in Belarus | at source | 7,297 |
| Serbia to Hungary | overnight | 0.70M | 4.14M | 2019 | border survey; Montenegro in the same row | at source | 7,279 |
| Turkey to Greece | all visitors | none | 0.93M | 2018 | border survey, by home country, day trips by land in it | at source | 5,212 |
| Serbia to Montenegro | overnight | 0.40M | none | 2019 | registered guests by home country, so a floor; GTMD is the cap | at source | 4,160 |
| Bulgaria to Romania | all visitors | none | 0.55M | 2019 | trips by Bulgarians, twelve months added up | at source | 3,283 |
| Bulgaria to Serbia | all visitors | none | 0.52M | 2019 | trips by Bulgarians, twelve months added up | at source | 3,052 |
| Bulgaria to North Macedonia | all visitors | none | 0.43M | 2019 | trips by Bulgarians, twelve months added up | at source | 2,543 |
| Ukraine to Hungary | overnight | 0.25M | 2.57M | 2019 | border survey | at source | 1,985 |
| Georgia to Armenia | all visitors | none | 0.35M | 2019 | Georgia's survey of its residents, raised for children | at source | 1,699 |
| China to Pakistan | all visitors | none | 0.11M | 2019 | arrivals by passport | at source | 595 |

- Two were read only in the press. Iran to Iraq is pilgrims to all countries. Argentina to Paraguay is a high year: 2019 would
  be nearer 0.91M and a target of about 9,300 (a guess). Both keep that mark in the file unless a source is found.
- Saudi Arabia to Bahrain is not in the set: its share was never read at a source, and GTMD's own figure is within 1% of it.
- **No "upper limit only" kind** ("yes we can drop the upper limit only kinds of counts i guess", 12-23). Five counts
  were only good for that; those pairs follow the ladder like any other.
- Andorra, Monaco, San Marino, Liechtenstein, the Vatican and Gibraltar have no zone or market place of their own, so they
  get no official count.

**World long trips abroad a day**

| Today | Targets | x1.0 | **x1.2, the plan** | x1.35 | x1.45 | x1.5 | Holds today's |
|---|---|---|---|---|---|---|---|
| 19.34M | 10.54M | 13.24M (-32%) | **15.89M (-18%)** | 17.87M (-8%) | 19.20M (-1%) | 19.86M (+3%) | x1.461 |

| Set by | Pairs | Today, M legs a day | Target | Plan |
|---|---|---|---|---|
| Hand table | 5 | under 0.01 | under 0.01 | under 0.01 |
| Official, overnight | 25 | 1.68 | 1.46 | 1.89 |
| Official, all visitors | 10 | 0.19 | 0.34 | 0.46 |
| Rule 1, touching | 95 | 5.97 | 1.76 | 2.82 |
| Rule 1, don't touch | 287 | 1.06 | 0.70 | 1.00 |
| Rule 2 | 256 | 1.35 | 1.39 | 2.06 |
| GTMD, don't touch | 11,223 | 5.98 | 2.91 | 4.71 |
| Similar pair | 10,132 | 0.52 | 0.12 | 0.22 |
| Flights | 1,570 | 2.43 | 1.86 | 2.68 |
| None of these, touching | 57 | 0.07 | 0 | 0.03 |
| None of these, don't touch | 8,710 | 0.10 | 0 | 0.02 |

**Trips abroad, the plan over today, by origin** (the run's section 9): US 1.55, Britain 1.56, Germany 1.03, Spain 0.77,
Italy 0.73, Poland 0.66, Korea 0.62, the Netherlands 0.61, France 0.49, Japan 0.46, China 3.69, India 2.81, Mexico 1.10,
Brazil 0.93, Indonesia 0.64, Singapore 0.30, Egypt 0.25, Bangladesh 0.20. The middle of 137 countries is 0.77.

## How good the rules are

The measure is the typical miss of the plan against real plus the lift, before the multiplier; x1 is perfect. GTMD
alone was tested with the flat 5%, the rest with the lift by income.

**Rule 2 on touching pairs that have a count**, set as if the count were not known (r2_rule2_test9.txt, pair by pair):

| Pairs | Rule 2 | Today's game |
|---|---|---|
| The big seven outside Europe (US with Canada and Mexico, both ways; Hong Kong with China, both ways; Singapore to Malaysia) | x1.04 | x2.18 |
| Official counts, the 32 open pairs with a GTMD figure of their own (five of the big seven are among them) | x1.51, 23 within 2 times | x2.07, 16 within 2 times |
| Surveys, a side outside the open area (11) | x1.88, too high | x1.54 |
| Surveys, inside the open area (81) | x2.98, too high | x3.53 |

- On eight official pairs GTMD's figure is the count of all visitors itself, which proves nothing. Where GTMD's own figure is over 2 times
  off, it is too high, never too low (r8_counts_verdict.md, r10_counts_verdict.md).
- Inside the open area nearly every neighbour has a count, so rule 2 sets only 5 pairs there, 58,893 legs a day. Germany
  to Luxembourg (29,245) and Italy to Slovenia (28,698) are most of it.

**The similar pair**, on 5,061 pairs that don't touch, whose real figure is known and which are of the kind GTMD fills from
crossings (r7_noun.md):

| | Typical miss | Added up |
|---|---|---|
| Similar pair scaled by GTMD's totals, held to no border | x1.68 | 0.72 of real plus the lift |
| Similar pair with no scaling | x2.14 | 0.45 |
| The lift alone | x6.72 | 0.21 |

In the game it adds 0.8% to the world's plan over the lift alone.

**Pairs that don't touch, GTMD alone**: on the 408 with a Eurostat count whose target came from GTMD, x1.78 against
today's x2.27 (r3_landscale.txt).


## Tried and dropped

- **The flat 17% of all visits**: a European number. The big seven's counted shares (overnight / all visits) are 0.37 to
  0.60; a flat share learned in Europe misses them by x6.6, all visits as they are by x1.2 (tested on the counts as first
  looked up, where the shares ran 0.36 to 0.83).
- **The model's own share of long trips on each border**: it does not follow the counted share (rank correlation 0.04
  inside the open area, -0.34 outside).
- **Scaling each destination to its published total**: helps inside the open area, where counts exist already (x1.98
  against x3.30), but not outside it (x1.92 against x1.93), and in Asia and Africa it is worse (x2.05 against x1.27 on
  five official counts without Macau). With overnight totals the big seven go from x1.22 to x2.04. On pairs that don't
  touch it gains little (x1.84 against x1.98).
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
  on 5,061 known pairs, nearly always too high, and a false 0 on 375 pairs (Egypt to France; 387 pairs come out at 0 in all). **The typical factor of the
  two countries**: off x9.7 on the same pairs, too low; the similar pair is off x1.96 (r7_bands.txt, r7_noun.md).
- **A similar pair on touching pairs**: far too low. A far one gives a middle of 0.26 of the target, a similar neighbour
  0.59 (r2_neigh6-final.txt, section 2).
- **Halfway between the fill and the typical factor**, for pairs with no similar pair: not worth its machinery.
- **40 figures set by hand** for the largest false zeros (r7_zero_pairs.md): the automatic similar pair replaced them.
- **UN Tourism's arrivals by region as the similar pair's scaling**: its terms may not allow it in a public project, and it
  tests no better (x1.74 against x1.68 on the 5,061 pairs, r7_noun.md). It would give a figure to about 780 more of the filled
  pairs. The World Bank's arrivals series (CC BY 4.0) is worse, x2.04.
- **The neighbours' share** for a touching pair with no real figure (the middle of target over no border across the first
  country's other neighbours): 41 pairs, about 1% of the targets, off x2.27 on 106 counted pairs. Its largest results
  were war zones (Saudi Arabia to Yemen 18,417), which needed hand rows on top (r2_neigh7-final.txt).
- **Splitting flights by real figures and similar pairs**: closer on 17 Eurostat pairs (x1.5 against x3.2, r2_check6.txt),
  but it needed 37 exceptions for territories and still broke migrant workers' routes (UAE to Bangladesh 1,066 to 3).
- **Border guards' totals and counts by passport as official counts**, where many of the people counted live on the other
  side or only cross locally: Ukraine to Poland by the border guard, Hong Kong to China by papers (80.5M against 58.4M by
  people living in Hong Kong), South Africa to Zimbabwe. A count by passport stays where papers and home are nearly the
  same people.
- **Official counts as an upper limit only**: five pairs, and it changed one.
- **The same 5% for every country**: it gave poor countries with huge neighbours most of their trips (India to China 69,277
  before the multiplier, 39,749 now). Steeper powers of income (0.76, 0.97) and no lift at all are sized in r2_income.md.

## Known weak points

- **Rule 2 on European-type borders** is still 2 to 3 times too high (the Balkans, Germany to Luxembourg).
- **Myanmar to China, Vietnam to China and Uzbekistan to Kyrgyzstan** stay on GTMD's figure, which is the border-crossing
  count itself, local people included: 50,575, 41,046 and 25,339 legs a day, probably too high. No usable count was found. By
  Myanmar's own count China and Thailand together were at most 3.46M visits; GTMD has 7.56M (r9_lookups.md).
- **Malaysia to Singapore** stays on GTMD's 5,894 legs a day (rule 2; plan 15,175 at x1.2, today 33,943), surely too low.
  Looked up 12-23 on her yes (r12_counts_my_sg.md): Singapore's 1,220,730 arrivals from Malaysia in 2019 leave out
  Malaysian citizens coming by land, the main group, and GTMD's figure is about that series. No source counts them as
  visitors (the checkpoints' totals are all crossings, commuters included), so there is nothing to fit to. The other
  direction has its count (Singapore to Malaysia, 126,039 at x1.2).
- **GTMD alone on pairs that don't touch** is about 1.8 times too high in the middle, and nothing holds it down. 19.1%
  of those target legs have no flights figure to check against (r2_rule2_test9.txt).
- **The day-trip multiple may add too few day trips at busy borders.** On Ukraine's border 47% of the foreigners crossing
  live within 30 km, so about 6.1M of the 11.56M visits come from further: about 29,700 legs a day against the 19,386 we
  get. Belarus to Poland and Serbia to Hungary probably lean the same way.
- **Short hops are counted twice where the target is all visits.** All visits include short hops, and everyday trips
  come on top: US to Mexico has 723,057 long and everyday trips a day at x1.2 against 352,636 visits; China to Macau has
  70,440 everyday trips and Singapore to Malaysia 73,785. On 110 of the 256 rule 2 pairs the target plus everyday
  trips is over 1.5 times all visits. That is T-7559's.
- **The similar pair is cheap to build now**: GTMD only, no new source. What it costs is coverage, 8,959 pairs with no figure.
  GTMD itself is CC BY 4.0, but its page also asks for academic, non-commercial use; "yea its fine to fit to" (her 12-16).
  `r7_similar_all.csv`, `r7_region.json` and the `target_now` column of `r7_similar_gtmd.csv` come from the UN file and must
  not go anywhere public.
- **The similar pair is weak under 800 km** (off x2.9 on 247 known pairs, usually too low, measured with the UN file) **and for
  emigrant ties**: Serbia to Germany would get 848 from Serbia to Switzerland; flights lift it to 2,423.
- **The flights split leans on the crossings fill where GTMD lacks a direction**: off x3.2 on 17 Eurostat pairs. Albania to
  Germany gets 2,978 against a count of 384.
- **Several rich countries still fall**: France, Japan, the Netherlands, Korea, Poland, Italy, Spain (the shares are
  above). The lift by income adds little there. France's fall is all inside the open area (0.37 of today's), where today's
  0.5 gives 0.56 of no border against a real 0.11 (r5_fr-FR.txt); outside it France rises to 1.66. Japan falls most to
  China, 235,384 to 60,179.
- **Small places got no long trips from most far countries in the prototype**: Hong Kong, Macau, Sint Maarten, Luxembourg,
  Monaco, Bahrain. A small place's coarse map cell goes to its neighbour. 3,523 pairs, whose real figures come to 129,243
  legs a day, all at target 0 in the 15.89M. A1 as built (T-7577) reads a coarse cell that holds several countries at its
  finer cells, so these pairs have unit legs and A2 gives them their targets: expect A2's world total about 0.15M to
  0.2M above 15.89M (129,243 x 1.2 plus their lift; an estimate, not run). Left after A1: Macau, whose fine cell is shared
  with Zhuhai (462,718 people on the field against 670,661 in its place; unit legs 1.6 times too few, 1.8 from far
  away). C settles it for every place at once (unit legs counted from the rows), so no fix to the field for Macau.
- **The lift is most of the figure** where a huge neighbour sits behind a border with little counted travel: India to
  China 47,698 (32,472 today, target 4,548), India to Bangladesh 42,680 (29,992, target 3,796).

## Prototype: legs a day by residents of the first country

The ninth run, everything on the average day, the plan at x1.2. Everyday trips and commutes are the game's own today,
each everyday kind at its own weekend rate. All visits are GTMD's own figure, or the official count of all visitors where
there is one; "none" where GTMD lacks the direction.
Commuters are in neither all visits nor the overnight count, so commutes stand apart. "Don't touch" marks pairs with no
land border. A count from the rows comes out 3% to 7% under the long trips.

| Pair | long now | long, plan | everyday now | long + everyday now | long + everyday, plan | all visits | overnight count | no border | commutes now | what set the target |
|---|---|---|---|---|---|---|---|---|---|---|
| Canada to US | 221,080 | 254,252 | 28,857 | 249,937 | 283,109 | 193,569 | 107,849 | 593,522 | 20,338 | rule 1: overnight count (StatCan) x 1.72 |
| US to Canada | 173,315 | 190,662 | 20,965 | 194,281 | 211,627 | 131,275 | 78,765 | 527,004 | 95,424 | official overnight count x 1.64 |
| Mexico to US | 121,709 | 232,766 | 60,516 | 182,225 | 293,282 | 181,846 | 102,570 | 483,679 | 96,986 | rule 1: overnight count (INEGI) x 1.87, held to all visits |
| US to Mexico | 110,156 | 423,163 | 299,894 | 410,050 | 723,057 | 352,636 | 193,762 | 338,933 | 85,301 | official overnight count x 2.16, held to all visits |
| Germany to Austria | 73,451 | 174,379 | 23,884 | 97,335 | 198,264 | 784,766 | 73,695 | 143,453 | 22,110 | rule 1: overnight count (Eurostat) x 1.97 |
| Austria to Germany | 121,663 | 47,304 | 20,391 | 142,054 | 67,695 | 73,179 | 15,851 | 180,234 | 16,905 | rule 1: overnight count (Eurostat) x 1.83 |
| Germany to Netherlands | 251,934 | 137,029 | 38,330 | 290,265 | 175,359 | 656,179 | 44,594 | 502,152 | 51,375 | rule 1: overnight count (Eurostat) x 1.93 |
| France to Spain | 95,928 | 69,136 | 9,151 | 105,078 | 78,287 | 111,141 | 33,129 | 192,099 | 12,016 | rule 1: overnight count (Eurostat) x 1.46 |
| Netherlands to Austria | 1,615 | 9,146 | 0 | 1,615 | 9,146 | 52,731 | 7,240 | 4,063 | 0 | rule 1: overnight count (Eurostat) x 1.05, don't touch |
| Germany to Spain | 21,001 | 82,898 | 0 | 21,001 | 82,898 | 58,703 | 69,081 | 52,477 | 0 | rule 1: overnight count (Eurostat) x 1.03, held up at the count, don't touch |
| Britain to France | 104,887 | 77,998 | 0 | 104,887 | 77,998 | 54,259 | 51,010 | 224,574 | 0 | official overnight count x 1.31, held to all visits |
| Slovenia to Croatia | 24,016 | 41,687 | 8,537 | 32,553 | 50,224 | 113,131 | 10,066 | 32,749 | 6,232 | rule 1: overnight count (Eurostat) x 3.45 |
| Croatia to Slovenia | 28,316 | 6,986 | 6,709 | 35,025 | 13,695 | 28,590 | 1,277 | 37,576 | 6,341 | rule 1: overnight count (Eurostat) x 3.06 |
| Thailand to Malaysia | 11,141 | 17,927 | 6,929 | 18,070 | 24,856 | 12,035 | 10,200 | 83,495 | 10,076 | official overnight count x 2.04, held to all visits |
| Malaysia to Thailand | 12,169 | 53,668 | 13,504 | 25,673 | 67,172 | 47,784 | 20,638 | 63,754 | 3,061 | official overnight count x 2.12 |
| Singapore to Malaysia | 336,800 | 126,039 | 73,785 | 410,585 | 199,824 | 90,047 | 53,732 | 289,139 | 344,728 | official overnight count x 3.89, held to all visits |
| Hong Kong to China | 733,467 | 404,519 | 65,083 | 798,549 | 469,602 | 311,380 | 148,485 | 672,904 | 137,478 | official overnight count x 3.41, held to all visits |
| China to Hong Kong | 53,134 | 312,721 | 44,051 | 97,185 | 356,772 | 239,800 | none | 723,932 | 59,149 | official count of all visitors |
| India to China | 32,472 | 47,698 | 191 | 32,662 | 47,889 | 4,548 | none | 1,299,121 | 0 | rule 2: all visits |
| India to Bangladesh | 29,992 | 42,680 | 613,251 | 643,243 | 655,931 | 3,796 | none | 1,172,254 | 401,155 | rule 2: all visits |
| Russia to China | 97,012 | 37,272 | 28,777 | 125,789 | 66,049 | 15,098 | none | 300,888 | 16,427 | rule 2: all visits |
| Afghanistan to China | 2,395 | 203 | 0 | 2,395 | 203 | 74 | none | 8,014 | 0 | rule 2: all visits |
| Argentina to Brazil | 14,359 | 17,968 | 8,447 | 22,806 | 26,416 | 22,783 | 10,434 | 48,551 | 6,855 | official overnight count x 1.28 |
| Bangladesh to China | 111,678 | 7,788 | 0 | 111,678 | 7,788 | 586 | none | 234,156 | 0 | all visits, don't touch |
| Egypt to Japan | 14,086 | 1,714 | 0 | 14,086 | 1,714 | 33 | none | 39,157 | 0 | all visits, don't touch |
| Japan to China | 235,384 | 60,179 | 0 | 235,384 | 60,179 | 14,995 | none | 604,573 | 0 | all visits, don't touch |
| South Africa to Zimbabwe | 109 | 106 | 0 | 109 | 106 | none | none | 2,803 | 0 | no real figure: 0 |
| Moldova to Ukraine | 1,803 | 20,361 | 7,316 | 9,119 | 27,677 | 82,394 | none | 16,968 | 4,530 | rule 2: held to no border |
| Serbia to Montenegro | 319 | 4,992 | 417 | 736 | 5,409 | 48,827 | 2,491 | 2,265 | 71 | official overnight count x 1.67 |
| China to Macau | 2,458 | 183,557 | 70,440 | 72,898 | 253,997 | 152,964 | 72,474 | 35,011 | 192,211 | official overnight count x 3.08, held to all visits |
| Macau to China | 55,697 | 118,971 | 16,457 | 72,154 | 135,428 | 143,533 | 32,736 | 50,128 | 28,077 | official overnight count x 3.03 |
| Georgia to Armenia | 1,749 | 2,422 | 368 | 2,117 | 2,790 | 1,699 | none | 9,113 | 432 | official count of all visitors |
| Saudi Arabia to Bahrain | 38,769 | 70,046 | 388 | 39,157 | 70,434 | 51,602 | none | 150,953 | 8,761 | rule 2: all visits |
| Britain to Ireland | 48,029 | 52,090 | 3,502 | 51,531 | 55,593 | 74,128 | 23,359 | 96,232 | 9,806 | official overnight count x 1.71 |
| Ukraine to Poland | 5,690 | 24,920 | 3,659 | 9,349 | 28,579 | 56,283 | 12,674 | 59,435 | 8,101 | official overnight count x 1.53 |
| Egypt to France | 9,356 | 1,376 | 0 | 9,356 | 1,376 | none | none | 25,925 | 0 | similar pair: Egypt to Switzerland x 1.51, don't touch |
| Serbia to Germany | 763 | 2,908 | 0 | 763 | 2,908 | none | none | 1,469 | 0 | flights, above the similar pair, don't touch |
| Saudi Arabia to Germany | 7,347 | 2,096 | 0 | 7,347 | 2,096 | none | none | 16,256 | 0 | similar pair: Saudi Arabia to Czechia x 1.00, don't touch |

The plan at x1.0 is each figure divided by 1.2. Trips at home are identical to today in every country, by construction
(same normaliser, same levels).

## What gets re-tuned (for her)

| Number | Today | Fitted to | What happens |
|---|---|---|---|
| Domestic levels (default blend, US, Japan, open Europe) | 0.856/1.917, 0.910/2.001, 0.802/1.833, 1.149/3.899 | T-6732's surveys | nothing: trips at home don't move |
| General border factor 0.26 x income^1.503 | trip side and normaliser | trips abroad a resident of the US, Britain and India (T-376; loosely pinned, powers 0.4 to 1.7 scored alike) | leaves the trip side; stays only as the weight at home |
| Open-Europe factor 0.5 | same | T-5960: 3 in 4 cross-border survey pairs reach their count | leaves the trip side; the six pairs are printed against the table as checks (her 12-17: read loosely) |
| Per-border factors, 35,140 | fitted on today's unit legs | overnight counts, official counts, GTMD 2019, similar pairs, flights, hand table | `border_fit.py` run again on the new unit legs and the new targets |
| Lift | 0.0177, solved each run to hold a world total | | 0.07527 x the origin's income^0.5, two stored numbers, her mild shift; the step that solves for it goes |
| Multiplier on every pair, new | none | her 12-23 "times 1.2 or something" | 1.2, stored: 15.89M legs a day; 1.461 would hold today's 19.34M |
| Touching pairs' targets | overnight x the origin's home ratio (Germany 10), or GTMD x 0.86 | Eurostat, StatCan, INEGI and official counts | overnight count x the pair's day-trip multiple (median 1.78), never above all visits; with only GTMD, the lower of all visits and no border |
| Targets of pairs that don't touch, where Eurostat has a count | GTMD | Eurostat | the same rule 1, flights a floor; 482 pairs, 1.72M to 1.28M legs a day |
| Official counts, new | none | 35 checked counts | take GTMD's place and lift the no-border limit |
| Pairs with no real figure | the crossings fill, or the typical factor | GTMD's own figures and totals | a similar pair where they don't touch; else 0 |
| Children, new | none | World Bank share aged 0-14, 2019 | Eurostat's counts x 1.15 to 1.26 |
| Share overnight by distance, new, fit only | none | France EMP 2019 and US NHTS 2017 microdata | 1 / (1 + (146 km / d)^1.60) |
| Unit legs in the fit | normaliser terms | | the trips' own curves (the ground formula faded past 300 km) |
| Ground part's normaliser | same fault | | same fix, same landing |
| Resort-town beta, kappa, Japan's towns | | | untouched here; the visitors landing as planned |

## Landings (each its own task under T-6730; trips change only at F)

**Changed 12-24, late; the text below is not yet rewritten for it.** She wants domestic (T-7600), trips abroad and holiday
places switched on in one update (relayed; T-6730.md, top). Until this section is rewritten after her design calls:
- A1 and A2 are in (38a267d6b, cec5a0da2). B, C and D move no trip and may land when ready; F is a switch and lands with
  T-7600's C and the visitors switch; G follows F.
- `zone_ag`, `zone_at`, `--abroad`, `dep` and everything for "elsewhere" (`place_elsewhere_split`, `country_parts.py`) leave B,
  C and F: T-7600's landing 0 removes "elsewhere" (notes/T-7600-plan.md).
- E is T-7600's landing B, widened to both rates; it is not built here.
- G keeps `border`, `border_eps`, `open_area` and `open_area_border` in `longhaul.json` and `market_zones.Field`: domestic's
  nearby share reads them. Only the registry rule and the game lose them.
- Not yet in the fit or the sums: density only on the arriving side and shared inside the destination country, the faraway
  distance power, and what "no borders" means without country levels. Both world sums depend on these and on visitors, so C's
  data pass waits for them.

Owners: pipeline and tools landings and every data run are the world data orchestrator's; sim and app landings are the
trainworld orchestrator's to schedule. Minutes are builder time.

- **A1. The fit's legs are the game's** (world data; pipeline; about 70 min). `Field._sum_parts` also returns the
  trips' own terms (the ground formula with its fade past 300 km) and the unweighted sums; `border_fit.py` takes its
  unit legs, today's legs and "no border" from them (each place's legs times today's normaliser over the world one,
  ground and far formula apart, at the place centre for now), keeps `closed_share` as it is (a tenth on the factor
  and on the room), holds the lift as two stored numbers (0.07527 and the power 0.5, on the `gdp` in
  world_field.countries.json over the US's, at most 1) and the multiplier 1.2 as a third, applied last (`fit_lambda` and the
  world total it aimed at go). It also checks how the fit and the game treat small places whose coarse cell belongs to a
  neighbour (Hong Kong, Macau, Luxembourg, Bahrain): where the game makes trips to them, the fit must have unit legs. A worker may run `border_fit.py --dry` only; writing
  `border_factors.json` is the orchestrator's run.
  - *The far level is the fit's own* (added 12-23; T-7600's landing L1 is ordered after this and stops without it).
    `Inputs` reads `[kR, kT]` from the registry's rule (`domestic`, `domestic_by_country`; border_fit.py lines 223-226),
    and master's registry already carries the 0.5.1 dampening (506280699: far 1.2 or 1.3 for eight countries), so a
    fit run before this would already move figures (15.67M against 15.89M in the prototype). `self.kT` becomes four
    stored numbers beside the lift's: 3.899 for the rule's open-area countries, 2.001 US, 1.833 Japan, 1.917 for the
    rest. That covers every use: `lift_room` and the report's "no border" (lines 379, 494), and the domestic legs at
    line 239 that feed the home ratio until A2 drops it. `kR` stays read from the rule. Check: the pinned `kT` equals,
    country by country, the one read from the registry as it was before 506280699, and the `--dry` table is the same
    with tonight's registry and with that one.
- **A2. The new targets, and the preview** (world data; pipeline, tools; about 150 min, a guess).
  - *The look-ups are done* (r9_lookups.md, r10_counts_verdict.md). Still worth a re-read if a source turns up, holding nothing
    up: Iran to Iraq and Argentina to Paraguay. Not looked up yet: Croatia to Bosnia, Russia to China. The 30 largest rule 2
    pairs hold 47% of its targets. A new count is checked for like against like as in those files.
  - *Inputs.* `border_targets.json`: `overnight` keeps the surveys (StatCan, INEGI); a new block `official`, copied from
    r10_official.json without Andorra's two rows (kind `overnight` or `all`, the counts, year, source, read at
    source or not); `under15`, the World Bank's SP.POP.0014.TO.ZS for 2019 (a copy of the download is r2_pop0014_2019.json). No other new source.
  - *`border_fit.py`*: the curve's two numbers with their sources; the ladder in its order; the similar pair as
    r7_noun.py does it (`matched_far`, `less`, `pick`; way c2, the origin itself left out of the totals); 0 for a touching
    pair with no real figure. The flights split stays as it is, and the crossings fill stays for it alone. Every country
    in the field gets rows, Syria, Jordan and Lebanon too. The home ratio, the 0.86 land share and the typical factor go.
    It reads no everyday files. Macau joins the land list.
  - *The multiple* is worked out per cell, with no distance bands: `Field._sum_parts` returns, beside each pair's unit
    legs, the same legs weighted by the curve at each cell's distance; the multiple is the first over the second.
  - *Flights*: every pair that does not touch takes the larger of its target and its flights figure, Eurostat pairs too, the
    hand table's not.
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
  - *Unit legs come from the rows, place to place* (added 12-23 after T-7577; allow about 20 min more, a guess). The
    fit's unit legs and today's legs are counted as the game makes trips: the market scenario place to place, as
    T-7577's `place_legs` counts today's, with every border at factor 1 and the abroad rates `g_ab`, `t_ab`. The field
    then supplies only the two normalisers. Reason: on the field a destination weighs what its cells hold, in the game
    what its place holds, and the two differ (9% over all pairs by legs; Macau 1.8 times from far away, Bahrain 1.49
    from Saudi Arabia), so a factor fitted on the field gives the wrong trips in the game. Counted from the rows,
    factor x unit legs is the game's trips for every place, and F's 5% check holds for Macau without a fix of its own.
    The share of long legs overnight (the day-trip multiple) stays per field cell: it is a ratio.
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

**The V rule below is wrong; do not build on it (12-24).** T-7600's session ran it as coded on every place
(http://localhost:8800/tourists/, artifacts/trainworld/scratch/t7600/s2/tourists/check.md): counting only hotels above
the country's average per resident gives Paris, London, New York, Las Vegas, Benidorm and Macau 0, Bali 1.0M a day and
Innsbruck 859,000, and misses Japan's 79 towns by 1.9x. Her words on seeing it (relayed by that session): "yes i agree
rooms without subtracting avg makes more sense". She also confirmed the 12-17 shape: visitors added, not a multiple of
the place's people ("it doesnt depend on local population ... yeah this seems reasonable"). A rooms version (staying
visitors, missing room counts filled by hotel type) is being worked out there; first figures Las Vegas 38,000,
Innsbruck 102,000, Bali 236,000, miss 1.5x. No hotel data for Jordan, Syria and Lebanon. The rest of this section
(where visitors land, the share from abroad, the switch) stands until that rule is settled.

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
1.2 (her 12-23): the world's long trips abroad fall 18%, 19.34M to 15.89M legs a day. Open European borders fall the most, since today's game sends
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
  the crossings fill or the typical factor; every pair with no real figure at its similar pair, never above
  no border unless its flights are, or at 0; every touching pair with no real figure at 0; no pair that doesn't touch under its
  flights figure, the hand table apart; Syria, Jordan and Lebanon in the table; China and Macau touching; no
  everyday file read. The world totals printed beside today's (targets, with the lift, with the multiplier) and, on the
  same counts, within 3% of the ninth run's 10.54M, 13.24M and 15.89M (x1.2). The table above printed
  again from the fit, with nothing in it a player would call obviously wrong.
- B, E: Rust suite passes; t1148 passes as on master (4 PASS lines, worst trips 5.8e-8 of the sim's); master's rows
  unchanged in `g`, `t`, `a`, `ta`, `dep`, `near`.
- C: `market_check.py` reads every pack with 0 problems (master: 4,925 packs, 0 problems); every pack has the four
  arrays; each zone's `zone_wg` at least its `zone_ng`; the game's figures on the real NYC save equal master's; the
  fit's today's legs equal the rows' place to place for every pair (same count), Macau, Hong Kong, Luxembourg and
  Bahrain named in the report.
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
- A2: `trainworld/pipeline/border_fit.py#Inputs#land_targets#rules#read_gtmd#read_air#read_overnight#report`,
  `trainworld/pipeline/border_targets.json#*`, `trainworld/pipeline/test_border_fit.py#*`,
  `trainworld/pipeline/border_table.py#FIXED_LINKS` (Macau; its comment, since this one is not a link over water),
  `trainworld/pipeline/test_crossunit_borders.py#*`,
  `trainworld/pipeline/border_factors.json#*`, `trainworld/tools/gtmdview_plan.py#countries#main`,
  `trainworld/tools/gtmdview/plan-countries.json#*`, `trainworld/docs/data-register.md#*` ("Trips abroad by border": EMP 2019 and
  NHTS 2017 as the curve's sources; World Bank SP.POP.0014.TO.ZS; Eurostat's new use
  on pairs that don't touch; GTMD's crossings no longer a target; and in each country's cell its official count, used or
  turned down, from r8_counts_verdict.md and r10_counts_verdict.md)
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
14 h). Builder minutes: A1 70, A2 150 (a guess), B 45, C 75, D 60, E 80, F two runs of 55, G 50, all Opus (data correctness; quiet wrong
answers). Machine time: C's data run 2.5 to 3 h; rows again after F. After-check after F about 40 min. Visitors as
before (100 min plus the 2.5 h sweep, then its switch about 120 min in two runs and a pass). Not for 0.5.1.

VERDICT: simplest
