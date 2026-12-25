# The no-cut plan

Plain summary for Anita: the plan of record for taking the commuter cut off, the Europe round (her "Europe
rebuild plan") included. When anything below changes, change it here first; the working detail (code, settings,
queue jobs) is notes/T-5548-europe-plan.md, the reasons in DECISIONS.md Demand.

## The rule (decided)

- No commuter cut between a country's own zones, anywhere in the world (her 12-07; again 12-12: "i basically never
  want to rebuild a region with cuts"). Zone lines are the game's own, so they shouldn't hold commuters back.
- US state lines count as zone lines: their cut goes too (her 12-12, "lets remove the state boundaries").
- A solve with a cut is a point of comparison only. A country that misses its census gets another function, never a
  cut under another name (Italy).
- Instead of the cut, each country has one **commute reach** (her 12-12): the length of its commute curve (how fast
  commuting falls off with distance), one shape everywhere (pow 1.0, no flat near end). It is set so the country's
  trips by distance match its travel survey and its commuters between zones its census; about 10 km for a country
  with neither ("something like a 10km default"). Japan 10 km, Italy 9, the other surveyed European countries 16
  unless their no-cut solves say otherwise.
- Fewer commuters where people work from home: every country with a published work-from-home share takes it off its
  commuters, capped at 20% (her 12-12, T-6307); a country with no figure stays at 0. Taken instead of T-6294's idea
  of counting only commuters with a fixed workplace.
- What a reach leaves is left in: Italy keeps about 1.6x its census's commuters between zones, a real province-line
  effect in the census, with no line factor (her 12-12, "we can leave the 1.6 times in").
- **A country ships with no cut only after its no-cut solve has been looked at** (her 12-12): against its travel
  survey, each number within 40%, where it has one. With no survey: its census commuting between zones within 40%
  where the census publishes one, and each fit-board number set against the surveyed countries' range; a number
  outside that range is judged on whether it is reasonable for how people there really travel (her 12-12: "does this
  feel intuitively reasonable given the real world situation of the country ... maybe even relying on stereotypes"),
  with one line why, and shown to her at the look. The fit board (T-6292) is where it is looked at.
- Country borders keep a factor: 0.05 by default, 0.07 on Europe's open land borders (her 12-11; it lands with
  Europe's re-solve), 0.08 Mexico-US, 0 where a border is closed.

**Like for like, always** (her 12-12): every comparison sets the same kind of thing side by side: commutes against
commutes (a census of workers, India's distance to work), all trips against all trips (a travel survey), people
against people or trips against trips, and the same day (average or weekday). Where a source can only be matched
roughly, the fit board says so beside the number.

## Done

- Japan: no cut, reach 10 km; shipped 12-10.
- Europe's survey targets and open-border factor (12-11); full rebuilds skipped for Europe, re-solving the existing
  zones instead (her yes to the Morocco test, 12-11).
- Europe's reach measured with zones solved alone: 16 km (12-12, notes/T-5548.md section L).
- Fit board designed, mockup at http://localhost:8800/twfit/ (12-12, T-6292).
- Italy diagnosed (12-12, notes/T-6294.md): its 3.15x the census's commuters between zones is too many commuters
  (1.27x; the work-from-home share takes some off), too long a reach (about 1.6x; 9 km fixes it) and the
  province-line effect (about 1.55x, left in).

## Open, in the order they get answered

1. **Europe with no cut** (T-6263, running): every surveyed country's trips by distance and census commuters, solved
   with no cut. These are the figures her yes rests on, not the zones-alone ones.
2. **Each country's reach** (T-6293): more countries (India found; the US waits on her download) on the fit board,
   to compare reaches and see whether the 10 km default follows something simple (income, density).
3. **The fit board's numbers and when it holds a re-solve** (her asks a-2026-12-12-30, -31).
4. **Checks for a country with no travel survey**: settled 12-12 (the rule above); for Europe the comparables are the
   five surveyed countries, their real range with 40% slack, stored as fixed numbers (her 12-13, DECISIONS.md). Warnings beside them: a zone
   sending an implausible share of its workers to one other zone, or an average commute far outside any surveyed
   country's.

## How countries switch

Each country switches to no cut on its own, when it has been looked at (not one switch for the world). Until then a
country keeps the old cut, and a rebuild of it ships with the old cut (the airport rebuilds of 12-12, her OK) and
takes no cut at its next re-solve after it is looked at. A re-solve recalculates commuting on the zones already built;
it is not a rebuild.

## Europe (her "Europe rebuild plan")

What players get once Europe's re-solve ships:
- Commuting no longer halved at the lines between a country's zones (more trips between the Ruhr cities, across the
  Randstad, around Milan and Venice, at the edges of London and Paris), with each country's reach from its travel
  survey: the Netherlands (ODiN 2019), England (NTS 2019), Germany (MiD 2017), France (EMP 2019), Italy (Audimob 2019
  and its census).
- Open land borders at 0.07 for commutes and everyday outings (her 12-11, T-6174); Italy-Slovenia stays 0.05.
- The cross-border hotspots at their published counts, as named rows: Luxembourg (about 229k cross-border workers,
  about 6k in the game today), Geneva, Basel, Ticino (414k across the Swiss cantons).
- Fixes that ride along: the 23 held rows rebuilt in the same round (about 20 European airports' staff figures;
  Munich's airport, Erding, into Munich's zone).
- Long trips, side by side (her 12-11; the fit her yes of 12-12): T-5960 refits the long-trip pull on all-mode counts
  and the cross-border long-trip factor (0.5 today; its rule in DECISIONS.md Demand 12-12). If its values are in before Europe's re-solve they ride along, otherwise
  one market-only pass picks them up later.

Not in it: the one-way cross-border flows (into the Netherlands from Germany and Belgium, from France into Belgium);
the game keeps them too even, and only named rows like Luxembourg's would fix them; not planned.

Machine time: the re-solve on merged packs takes about 20 h on 6 cores (est.). That is up from 12-15 h because all
31 open-area countries switch together and the airport rebuilds stay one job per country. Switzerland and
Luxembourg go first, then her look at them, then the rest of Europe together. The settings, the jobs and the
fit-board hold are in notes/T-6263-plan.md.

## Order from here

1. Measure (open items 1-2), then her yes on Europe's figures.
2. One settings change: the reaches, the open-border factor, and the country-by-country switch. The old tools
   that softened the cut (the continuous-city list, the near-line fade) stay while any country still has its cut,
   since they only soften it there (China's, India's and Indonesia's twin cities would otherwise get the full cut at
   their next solve), and go with the last country's switch (orchestrator's call 12-12, T-6298).
3. Europe re-solved: Switzerland and Luxembourg first, then the rest of Europe together, then the check against the
   published cross-border counts (T-5549).
4. The rest of the world, country by country as each is looked at: China next, then the US with its state lines
   (her 12-13: "lets do china before US actually").

## Where the cut is left (read from the packs, 2026-12-22)

A pack solved with no cut has `decay_pow` 1.0 and no `decay_flat_km` in its header's `gravity`. Read again 12-22 after the 18 below: **72 countries and
349 zones (301M people) still have the cut**: Afghanistan 48 zones, Ecuador 18, Guatemala 17, Tunisia 16, Honduras 15, Cuba 14 and 66 smaller ones; 29 of
them are one zone. They need a solve on today's zones only, no redraw (a one-zone country: that zone built again).
List: artifacts/trainworld/scratch/reach-next/left.py; solve groups units2.log; estimates light_next.log.

Solved 12-21, at a 5 km reach but for Venezuela, half of farm and family workers off the commute (trips a person, share over 10 km, commuters
to another zone per 100; with cut -> no cut):
- Egypt: 2.42 -> 2.36, 0.168 -> 0.142, 5.01 -> 3.14. Accepted.
- Vietnam: 2.78 -> 2.54, 0.194 -> 0.146, 7.47 -> 4.49. Accepted.
- Venezuela, at 7 km (her 12-21: "lets do 7"): 2.41 -> 2.30, 0.112 -> 0.096, 2.07 -> 1.61. Accepted, freeze 20261221-103004.
  5 km sent too few people from the Valles del Tuy cities to Caracas, where a player already said it looked low (T-3706).

  | | with cut | 5 km | 7 km (live) | 7.5 km | 10 km |
  |---|---|---|---|---|---|
  | share over 10 km | 0.112 | 0.087 | 0.096 | 0.098 | 0.106 |
  | commuters to another zone per 100 | 2.07 | 1.22 | 1.61 | 1.71 | 2.11 |
  | leaving Ocumare del Tuy (of them to Caracas) | 17,057 | 12,010 (2,184) | 16,059 (3,721) | 17,029 (4,149) | 21,478 (6,338) |
  | leaving Charallave | 14,959 | 12,752 (5,680) | 15,985 (7,101) | 16,747 (7,451) | 20,070 (9,201) |
  | leaving Guarenas | 31,179 | 21,045 (10,098) | 26,978 (12,929) | 28,423 (13,670) | 34,767 (17,987) |

Next, queued 12-21 on today's zones (reaches from artifacts/trainworld/scratch/reach-next/findings.md, which has each source; "farm" = half of
farm and family workers off the commute). Weakest basis: Kazakhstan and Russia.

| Country | Reach km | Basis | Farm |
|---|---|---|---|
| Taiwan | 5 | census 2020: 1.57 commuters between zones per 100 | no |
| Malaysia | 10 | employers' survey 2007, mean 13 km by road | yes |
| Bangladesh, North Korea, Uzbekistan, Iraq, Argentina, Algeria, Nigeria | 5 | like measured neighbours | yes |
| Peru | 7 (5 until 12-22) | like measured neighbours; 5 left almost no commuting between zones | yes |
| Iran, Colombia, Morocco | 5 | census counts between regions, as a ceiling | yes |
| Australia | 15 | census 2016 commuting distances | no |
| Russia | 8 | between Ukraine and Poland | no |
| Kazakhstan | 7 | between Ukraine and Russia | yes |
| South Africa | 10 | Gauteng survey 2013, mean 14 km | no |
| Chile | 7 | census 2024, region to region | no |

Results of these runs (trips a person, share over 10 km, commuters to another zone per 100; with cut -> no cut; the board's own look:
`artifacts/trainworld/scratch/t5548-next/show_fit.py <CC>`):
- Taiwan: 2.81 -> 2.80, 0.174 -> 0.144, 2.43 -> 1.64 (census 1.57). Accepted 12-21.
- North Korea: 2.60 -> 2.31, 0.148 -> 0.107, 5.24 -> 2.67. Accepted 12-21 under her 0.09 rule, freeze 20261221-194851.
- Malaysia: 2.76 -> 2.67, 0.177 -> 0.172, 2.21 -> 2.37. Accepted 12-21.
- Bangladesh: 2.64 -> 2.45, 0.184 -> 0.144, 9.09 -> 4.63. Accepted 12-21.
- Australia: 2.88 -> 2.88, 0.196 -> 0.212, 0.63 -> 1.01. Accepted 12-21.
- Russia: 2.62 -> 2.61, 0.147 -> 0.134, 1.54 -> 1.51. Accepted 12-22. One unit of 179 zones: its solve alone is an hour on 3-4 cores.
- Iran: 2.30 -> 2.20, 0.119 -> 0.095, 1.17 -> 0.58. Accepted 12-22 under her 0.09 rule.
- Iraq: 2.42 -> 2.37, 0.110 -> 0.092, 1.78 -> 0.97. Accepted 12-22 under her 0.09 rule.
  Countries on the farm list land at about two thirds to three quarters of findings.md's between estimate, which leaves the farm share out.
- Kazakhstan: 2.62 -> 2.53, 0.122 -> 0.105, 1.16 -> 0.96. Accepted 12-22 under her 0.09 rule.
- Uzbekistan: 2.58 -> 2.48, 0.158 -> 0.128, 4.59 -> 3.26. Accepted 12-22 under her 0.09 rule.
- South Africa: 2.37 -> 2.37, 0.170 -> 0.169, 1.76 -> 1.98. Accepted 12-22.
- Colombia: 2.55 -> 2.39, 0.139 -> 0.107, 2.55 -> 1.31. Accepted 12-22 under her 0.09 rule.
- Peru at 5 km: 2.65 -> 2.45, 0.136 -> 0.099, 0.90 -> 0.39, not accepted: the lowest between anywhere, just over the board's 0.36 floor, and trips inside
  Cajamarca's zone fell 29%. ILO's vulnerable share is 47.5%, and half of it comes off mostly the highland zones. Again at 7 km: 2.45, 0.112, 0.52.
  The reach isn't the cause: the farm and family rule (T-7041) places all of the stay-home half by rural people, and few Peruvians are rural, so
  79% of Cajamarca's workers never commute (7 of 26 zones at 50% or more; tables: scratch/home-share/home_share.py, predict.py). Her answer
  12-22: only farm workers by rural people, the rest evenly (T-7440). Peru, Nigeria, Argentina, Chile, Algeria and Morocco are solved with that. Colombia's La Vega has 76% (0.56M people), accepted.
- Peru at 7 km with T-7440's placing: 2.65 -> 2.45, 0.136 -> 0.112, 0.90 -> 0.57. Accepted 12-22 under her 0.09 rule: zones now lose 20-40% of their
  trips to other zones and 6-19% inside (Cajamarca 19%, was 29%).
- Argentina: 2.68 -> 2.59, 0.139 -> 0.112, 1.07 -> 0.60. Accepted 12-22 under her 0.09 rule (T-7440's placing).
- Chile: 2.68 -> 2.68, 0.160 -> 0.144, 1.14 -> 0.79. Inside the board's range; not on the farm list.
- Algeria: 2.24 -> 2.18, 0.141 -> 0.120, 1.81 -> 1.22. Accepted 12-22 under her 0.09 rule (T-7440's placing).
- Morocco: 2.20 -> 2.11, 0.144 -> 0.117, 2.17 -> 1.26. Accepted 12-22 under her 0.09 rule (T-7440's placing).
- Ecuador: 2.58 -> 2.38, 0.131 -> 0.098, 2.35 -> 1.33. Accepted 12-22 18:45 on the 0.09 rule (freeze 20261222-184528).
- Guatemala: 2.49 -> 2.37, 0.191 -> 0.155, 4.13 -> 2.73. Honduras: 2.43 -> 2.33, 0.161 -> 0.132, 3.03 -> 1.91. Both as expected.
- Afghanistan: 2.03 -> 1.91, 0.116 -> 0.095, 1.09 -> 0.42. Accepted 12-22 20:22 on the 0.09 rule (freeze 20261222-202240); between is near the 0.36 floor, as predicted (0.45).
- Tunisia: 2.33 -> 2.28, 0.160 -> 0.136, 1.95 -> 1.32. Passed the board by itself.
- Azerbaijan: 2.60 -> 2.39, 0.149 -> 0.108, 1.70 -> 0.58. Accepted 12-23 04:30 on the 0.09 rule; between is as low as Peru's and Argentina's, above the 0.36 floor.
- Cuba: 2.29 -> 2.21, 0.151 -> 0.117, 1.30 -> 0.74. Dominican Republic: 2.70 -> 2.56, 0.140 -> 0.110, 2.53 -> 1.61. Both accepted 12-23 05:12 on the 0.09 rule.
- Laos at 5 km: 2.31 -> 2.04, 0.202 -> 0.144, 1.90 -> 0.81. Passed the board by itself.
- Mongolia at 7 km: 2.38 -> 2.26, 0.077 -> 0.063, 0.50 -> 0.27. **Held, asked Anita 12-23**: far is under 0.09, but was with the cut too; between is under the 0.36 floor. 53% live in Ulaanbaatar and the other towns are far apart.
- Balkans at 10 km, all passed by themselves 12-23: Serbia 2.53 -> 2.42, 0.169 -> 0.164, 2.31 -> 2.51; Bosnia 2.35 -> 2.27, 0.176 -> 0.171, 1.58 -> 1.77; Albania 2.61 -> 2.44, 0.149 -> 0.140, 2.53 -> 2.42; North Macedonia 2.34 -> 2.29, 0.144 -> 0.140, 1.20 -> 1.16; Kosovo 2.24 -> 2.24, 0.165 -> 0.166, 0.76 -> 1.04.
- New Zealand at 15 km: 2.81 -> 2.65, 0.158 -> 0.164, 0.30 -> 0.34. Accepted by Anita 12-23 ("mongolia 7 and nz 15 seem fine"), Mongolia too.
- UAE 3.04 -> 3.03, 0.203 -> 0.202, 1.57 -> 1.74; Israel 2.79 -> 2.78, 0.161 -> 0.161, 1.53 -> 1.60; Kuwait 2.96 -> 2.95, 0.174 -> 0.172, 1.71 -> 1.90; Oman 2.73 -> 2.72, 0.163 -> 0.162, 1.76 -> 2.08; Qatar 3.15 -> 3.15, 0.173 -> 0.176, 3.57 -> 3.86 (all passed); the Palestinian territories 2.39 -> 2.38, 0.114 -> 0.100, 1.07 -> 0.78 (accepted, over 0.09).
- Longer reach for the big drops (Anita 12-23: raise it a bit "if we dont have any evidence that pushes them down"). Evidence, sources and estimates: artifacts/trainworld/scratch/reach-six. **Peru 7 to 10** (JICA's Lima survey 2004: 21% of trips over 10 km, our Lima 11.6%). **Colombia 5 to 7** (Bogota 2019: 6.7-8.7 km straight, ours 6.6 at 5; the 2005 census ceiling of 2.1 per 100 argues against more). **Ecuador and Azerbaijan 5 to 7**: nothing either way, her taste. **Vietnam and Laos 5 to 7** (Anita 12-23: "i dont like using hanoi / vietniane cuz theyre 20 years old ... we should just raise them to 7km. it's just a big drop"), though Hanoi 2005 (mean 5.5 km) and Vientiane 2007 (about 6.8 straight, ours 7.2) push down. Estimates, over 10 km / between: Peru 0.126 / 0.7, Colombia 0.116 / 1.6, Ecuador 0.109 / 1.6, Azerbaijan 0.120 / 0.7, Vietnam 0.164 / 5.5, Laos 0.160 / 1.0. Job: scratch/t5548-next/reach6.json.
- Real commuting data, searched 12-23 (artifacts/trainworld/scratch/reach-data/findings.md: sources, doubts). **Argentina 5 to 8** (Anita 12-23: "argentina 9 seems fine? ur saying argentina says 9? then we should follow it"; the 9.4 is Buenos Aires' mean km to work, 2009-10, and a reach of 8 gives the game 9.3, 7 gives 8.9, 10 gives 10.0; Cordoba fits 8-10). **Iraq 5 to 7** (national survey 2007: mean 10.5 km by road, about 8.1 straight, against about 6.4; a few very long answers lift it). **Afghanistan 5 to 7** (thin data that fits 5-7, so her 7 for no data). **Bangladesh stays 5** (Dhaka 2009: about 6.1 km straight, game 5.9). **Azerbaijan stays 7** (Baku 2000: 15-18% of trips over 10 km). **Ecuador 7 back to 5** (Anita 12-23: "i think ecuador 5"): a 2014 survey has 6.4% of workers in another canton, the game about 13% at 7 and 11% at 5. Estimates, over 10 km / between: Argentina at 10 0.14 / 0.9 and at 7 0.13 / 0.7, Ecuador at 5 0.098 / 1.33 (solved there before); at 7 Iraq 0.11 / 1.2, Afghanistan 0.11 / 0.55. To run: set AR 8, EC 5, IQ 7 and AF 7 in borders.json once no queue job runs (its solve stage hashes the file), then one solve job.
- Belarus at 8 km: 2.67 -> 2.64, 0.117 -> 0.106, 1.05 -> 0.96 (accepted, over 0.09); Moldova at 5: 2.66 -> 2.38, 0.192 -> 0.144, 3.03 -> 1.93 (passed).
- Six at a longer reach, her 12-23 call (trips, over 10 km, between): Colombia 7 km 2.39 -> 2.39, 0.107 -> 0.120, 1.31 -> 1.83; Ecuador 7 2.38 -> 2.39, 0.098 -> 0.110, 1.33 -> 1.68; Azerbaijan 7 2.39 -> 2.39, 0.108 -> 0.121, 0.58 -> 0.84; Vietnam 7 2.54 -> 2.55, 0.146 -> 0.164, 4.49 -> 5.65; Laos 7 2.04 -> 2.05, 0.144 -> 0.160, 0.81 -> 1.12; Peru 10 2.45 -> 2.45, 0.112 -> 0.126, 0.57 -> 0.78. Freeze 20261223-131157, the 0.5.1 data. Taiwan stays at 5 km (Anita): its census has 1.57 between, the game 1.64.
- Tajikistan at 5: 2.26 -> 2.22, 0.130 -> 0.112, 1.83 -> 1.13; Kyrgyzstan: 2.46 -> 2.36, 0.141 -> 0.109, 0.99 -> 0.65; Turkmenistan: 2.34 -> 2.28, 0.139 -> 0.113, 0.59 -> 0.46. Accepted 12-24 00:32 on the 0.09 rule (freeze 20261224-002856).
- Real survey reaches, 12-24 08:16 (freeze 20261224-081458): Argentina 5 -> 8: 2.587 -> 2.590, 0.112 -> 0.126, 0.60 -> 0.89 (accepted by hand, held only because between rose); Ecuador 7 -> 5: 2.386 -> 2.383, 0.110 -> 0.098, 1.68 -> 1.33; Iraq 5 -> 7: 2.369 -> 2.370, 0.092 -> 0.099, 0.97 -> 1.28; Afghanistan 5 -> 7: 1.909 -> 1.910, 0.095 -> 0.100, 0.42 -> 0.57 (these three passed by themselves).
- **The last two, 12-24 14:21 (freeze 20261224-142150), at 20 km from census homes and workplaces** (scratch/hksg-commute/findings.md): Singapore
  2.978 -> 2.978, far 0.182 -> 0.206; Hong Kong 2.741, far 0.187 (new to the board). Hong Kong residents working in Shenzhen 86,000 -> 67,000;
  Singapore to Malaysia unchanged (214,000, and the wrong way round in life, notes/T-3484.md). The neighbours' own side moves at their next solve.
- **T-7634 solved for real 12-24 21:32 (freeze 20261224-212851)**, trips; over 10 km; between: Finland 10 -> 18: 2.480 -> 2.483, 0.161 -> 0.186, 0.85 -> 1.64; Russia 8 -> 10: 2.611 -> 2.613, 0.134 -> 0.144, 1.51 -> 1.82. Mean commute km, before -> after (real):
  Finland 8.3 -> 12.3 (13.2), Helsinki area 7.0 -> 9.2 (9.3), Moscow 7.8 -> 8.8, St Petersburg 6.5 -> 7.1, Rostov 6.5 -> 7.3 (calcB.py in scratch/commute-check). New at 5: Nepal 2.18, 0.132, 1.02; Bhutan 2.13, 0.147, one zone.
- T-7634, light trials 12-24 (not real solves): **Finland 10 -> 18, Russia 8 -> 10**, asked of her 12-24. Straight-line mean km: Finland 8.4 at 10, 11.1 at 15, 13.8 at 20, real 13.2 (registers); Helsinki area 7.1, 8.4, 9.6, real 9.3. Russia has no all-workers figure: Moscow 7.9 at 8, 8.8 at 10, drivers 12-13; Rostov 5.6, 6.0, drivers 6.9; no reach fits both. artifacts/trainworld/scratch/commute-check/findings.md.
- The last 11 at 5, 12-24 (trips; over 10 km; between): Nicaragua 2.46 -> 2.31, 0.170 -> 0.126, 3.40 -> 1.94; El Salvador 2.56 -> 2.44, 0.189 -> 0.156, 2.96 -> 1.98; Costa Rica 2.58 -> 2.49, 0.163 -> 0.124, 2.80 -> 1.33; Panama 2.61 -> 2.46, 0.171 -> 0.137, 1.78 -> 1.25; Jamaica 2.78 -> 2.64, 0.154 -> 0.123, 2.63 -> 2.12; Paraguay 2.65 -> 2.51, 0.173 -> 0.132, 2.30 -> 1.21; Uruguay 2.66 -> 2.56, 0.126 -> 0.100, 1.91 -> 1.13; Georgia 2.61 -> 2.45, 0.155 -> 0.119, 2.08 -> 1.27; Armenia 2.47 -> 2.36, 0.147 -> 0.114, 3.92 -> 2.39; Lesotho 2.38 -> 2.29, 0.178 -> 0.141, 1.65 -> 1.35; Timor-Leste 2.49 -> 2.28, 0.156 -> 0.124, 2.34 -> 1.51. Accepted 12-24 on the 0.09 rule.
- Nigeria: 2.97 -> 2.86, 0.132 -> 0.122, 0.73 -> 0.29. Accepted 12-22 by Anita ("only has 4 zones currently makes these numbers almost meaningless"): between is under the 0.36 floor because Lagos (two thirds of the people) has no
  neighbour zone; among Owerri, Aba and Aboh it is about 0.9. Lagos kept its old curve and no stay-home share.
- **A zone with no neighbour in its group isn't touched by a solve** and keeps the old curve: Lagos 13.8M; Tenerife and Mallorca 1M each, and 22 small
  ones (ID 9, RU 4, PT 2, IN 2, ES 1, MY, MA, AU, PH 1 each). They need a rebuild of that zone, no redraw.

Queued 12-22: Ecuador, Guatemala, Honduras, Afghanistan, Tunisia, Azerbaijan, Cuba and the Dominican Republic, all at 5 km by analogy (every measured
country near them is at the 5 km floor) and on the farm list (7.0% of jobs or more, 2025).

Queued behind those, 12-22 (30 countries, jobs-1222b.json; predictions of between and far: `scratch/reach-next/predict.py`). Farm list: all of 7% or more.
- 5 km, like their measured neighbours: Laos, Tajikistan, Kyrgyzstan, Turkmenistan, Georgia, Armenia, Moldova (Ukraine), Nicaragua, El Salvador, Costa
  Rica, Panama, Paraguay, Uruguay (Argentina), Jamaica, Lesotho, the Palestinian territories (Jordan), Timor-Leste.
- 7 km: Mongolia, like Kazakhstan; 5 would leave far at about 0.084, under her 0.09. 8 km: Belarus, like Russia. 15 km: New Zealand, like Australia.
- 10 km: Serbia, Bosnia, Albania, North Macedonia and Kosovo like the rest of the Balkans; the UAE, Israel, Kuwait, Oman and Qatar like Saudi Arabia.
Not queued: Puerto Rico (the US's 25 km would send about 7 per 100 to other zones; its reach should come from the US census's county flows, which cover it);
Trinidad and Tobago (two islands, about 0.2 between at any reach); Guyana, the Bahamas and the US Virgin Islands (each zone alone), with the one-zone countries.
Hers, 12-24: "lets do hong kong and singapore and then consider "rebuild with no cut" completely done". So the other 27 one-zone countries,
Puerto Rico, Trinidad and Tobago, Guyana, the Bahamas, the US Virgin Islands and the lone zones keep the old curve until a rebuild for another reason.

## Countries with held fixes (her 12-18: "we should have these prepared")

A held fix is not parked: each country's no-cut fit is prepared ahead, so its fixes and its no-cut solve run as one
queue job. Prepared means: (1) a reach from its census or survey (commuters between our zones, or trip shares by
distance, as notes/T-6293.md and T-6293-asia.md did), else by analogy with measured countries, never under her 5 km
floor; written to borders.json `commute_reach_km`; (2) its with-cut game measured on the fit board ("before");
(3) the combined job written and its held jobs folded into it. Update this table at every step; order by player
priority (docs/orchestrator-world.md). Done countries leave the table.

| Country | Task | Held jobs | Reach | Fit board | Combined job |
|---|---|---|---|---|---|
| Indonesia | T-7235 | none queued; T-5059's IDN plan edit (Tana Tidung to ktt, Salatiga to sem); T-5275 done by T-6053 | 5 km, Sakernas 2.7 per 100 a ceiling (T-6293); in borders.json; vulnerable_at_home ID 0.5 added 12-20 | live 12-17 already no cut on 191 of 207 packs (Papua's koy unit missed 12-15): trips 2.69, far 0.142, between 3.24; with cut 12-15: 2.70, 0.180, 4.70 | t7235-id (notes/T-7235.md), running since 12-20 17:15 |
| Canada | T-6995 | t1375-ca-replan, t5059-ca-*, t4876-tor-ca: all folded (t5059-ca-edm with the four units inside Parkland County added) | 10 km: all 52 packs with no cut give 2.142 per 100 between, census 1.93-2.20 (12-20, notes/T-6995.md). Not in vulnerable_at_home (advised); no work-from-home entry yet | shipped 12-21 on redrawn zones (freeze 20261221-183425): trips 2.70 to 2.70, far 0.178 to 0.172, between 1.74 to 1.82, fit accepted | done (t6995-ca); docs in T-7178 |
| Brazil | T-6996 | T-3747's 178 rows (folded in) | 5 km, census 2010 centre-west (T-6293) | shipped 12-20 (freeze 20261220-171308): trips 1.39 to 1.59, far 0.230 to 0.149, between 2.56 to 1.20, fit accepted | done (t6996-br); docs in T-7178 |
| (all zones) | T-4722 | t4722-spikes, t4722-outlines | outlines only, no solve: not a no-cut job | | |
