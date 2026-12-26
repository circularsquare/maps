# T-6730: how each country pair's real figure is set

**Her words, 12-25: "you shoudl basically never be thinking about 1.2 ... it happens *after everything* and should not be cconsidered as an input to anything."** Every new figure leaves it out; no design is weighed with it, and it isn't brought up with her. Older figures below marked x1.2 are records from before; divide by it to compare.

Cut out of `T-6730-plan.md` on 12-24 so the plan is short; the text is as it was on 12-23. The rules here are Anita's calls and are built (T-7577, T-7609: `pipeline/border_fit.py`,
`border_targets.json`). **What has changed since:** the model that gives "no border" (now the domestic rule over the whole world, `T-6730-plan.md`), so every total, "no border" and "plan" figure below is
the 12-23 model's; and landing letters are the old plan's. The rules, the counts with their sources, the tests of method and what was tried still hold.

## How a pair's target is set

**Words used here.** *Long trips*: 25 km and up, day trips included. *Everyday trips*: outings to shops, friends,
school and the like, short, from the everyday layer. *All visits*: GTMD 2.0's 2019 figure for the pair, same-day visits
included, or an official count of all visitors where one is used. *Overnight count*: trips with a night away, counted by
a survey or at the border. *Day-trip multiple* (since 12-25 with nearby trips at 0.3, `T-6730-plan.md`): all our long legs over a border divided by those likely to be part of a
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
| Closed border | the pairs `borders.json` closes, unless in the hand table (12-25, hers) | 0, whatever other figures say, and the lift does the work |
| Official count | any pair in the table of official counts below; the 35 in use all touch and are open | kind *overnight*: count x the pair's day-trip multiple, never under the count, never above an official count of all visitors where the pair has one (12-25, hers: the ceiling at GTMD's all visits is dropped). Kind *all visitors*: the count as it stands. No limit at no border |
| Rule 1 | a survey's overnight count (Eurostat, StatCan, INEGI), touching or not | the same as an official overnight count |
| Rule 2 | touching, only GTMD's own figure | the lower of all visits and the pair's no-border legs |
| GTMD | don't touch, only GTMD's own figure | all visits, no limit |
| Similar pair | don't touch, no real figure | the first country's real figure for a destination like this one, scaled (below), never above no border |
| None of these | every touching pair with no real figure (57); the rest with no similar pair | 0, and the lift does the work |

- **Flights are a floor** on every pair that doesn't touch (her 12-16 and 12-23): where the pair's flights figure is
  higher than its target, the target is the flights figure. They never override the hand table or a closed border.
- **Every figure is scaled to what the game has built** (T-7798): the first country's residents and the part of the second
  country's people its places hold.
- **Then the lift**: s0 x inc^0.5 of the gap to no border, then one multiplier on every pair, the very last step. inc is the origin's income as the game holds it: GDP per head at PPP over the US's, at most 1. s0 is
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
| US to Mexico | overnight | 36.90M | none | 2018 | US travellers, one night or more | at source | 352,636 |
| Hong Kong to China | overnight | 27.83M | 58.36M | 2017 | trips by people living in Hong Kong | at source | 311,380 |
| China to Hong Kong | all visitors | none | 43.77M | 2019 | visitors from the mainland | at source | 239,800 |
| China to Macau | overnight | 13.23M | 27.92M | 2019 | by papers | at source | 152,964 |
| US to Canada | overnight | 15.00M | 25.00M | 2019 | trips by US residents | at source | 128,921 |
| Macau to China | overnight | 6.11M | 26.79M | 2019 | visits on Macau papers, people living in Zhuhai included | at source | 99,142 |
| Singapore to Malaysia | overnight | 10.16M | 17.03M | 2019 | visitors by passport | at source | 90,047 |
| Britain to France | overnight | 9.73M | 10.35M | 2019 | visits by UK residents | at source | 54,259 |
| Malaysia to Thailand | overnight | 4.27M | none | 2019 | tourists by passport | at source | 43,698 |
| Britain to Ireland | overnight | 4.45M | none | 2019 | visits by UK residents | at source | 39,854 |
| China to Vietnam | all visitors | none | 5.81M | 2019 | visitors, papers or home not stated; same as GTMD | at source | 31,808 |
| Norway to Sweden | all visitors | 1.75M | 5.51M | 2014 | Sweden's border survey, by home country | at source | 27,898 |
| Algeria to Tunisia | overnight | 2.93M | none | 2019 | arrivals by passport | at source | 24,634 |
| Iran to Iraq | all visitors | none | 4.23M | 2016-17 | pilgrims from Iran to every country, Iraq about nine tenths | **on a copy** | 21,873 |
| Indonesia to Malaysia | overnight | 3.62M | 3.88M | 2019 | visitors by passport | at source | 20,384 |
| Ukraine to Poland | overnight | 2.60M | 11.56M | 2019 | visits by people living in Ukraine | at source | 19,386 |
| Laos to Thailand | overnight | 1.86M | none | 2019 | tourists by passport | at source | 16,844 |
| Lesotho to South Africa | overnight | 1.56M | none | 2019 | tourists by country of residence | at source | 14,122 |
| Argentina to Brazil | overnight | 1.95M | none | 2019 | tourists by home country | at source | 13,381 |
| Argentina to Chile | overnight | 1.58M | 2.49M | 2019 | tourists by home country | at source | 12,141 |
| Argentina to Paraguay | overnight | 1.19M | 4.37M | 2017 | tourists, by the press; probably high. The cap is all of Paraguay's visitors in 2019 | **on a copy** | 12,062 |
| Thailand to Malaysia | overnight | 1.88M | 2.22M | 2019 | visitors by passport | at source | 12,035 |
| Vietnam to Cambodia | overnight | 0.91M | none | 2019 | tourists by country of residence | at source | 9,166 |
| Brunei to Malaysia | overnight | 1.22M | 1.62M | 2019 | visitors by passport | at source | 8,124 |
| Azerbaijan to Iran | overnight | 0.84M | 1.35M | 2019 | trips by citizens for holidays, family, business, health; 0.69M other trips left out | at source | 7,348 |
| Belarus to Poland | overnight | 0.80M | 4.09M | 2019 | visits by people living in Belarus | at source | 7,297 |
| Serbia to Hungary | overnight | 0.70M | 4.14M | 2019 | border survey; Montenegro in the same row | at source | 7,279 |
| Turkey to Greece | all visitors | none | 0.93M | 2018 | border survey, by home country, day trips by land in it | at source | 5,212 |
| Serbia to Montenegro | overnight | 0.40M | none | 2019 | registered guests by home country, so a floor | at source | 4,160 |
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
