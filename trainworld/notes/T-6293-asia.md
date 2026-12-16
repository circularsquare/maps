# T-6293 stage 1: the Philippines and South Korea (12-16, fit-asia)

Census commuters between our packs per 100 residents, for the backlog of countries whose reach is set before their
no-cut rebuild (method: notes/T-6293.md, Mexico and Brazil). Nothing under trainworld/ was written by the scripts.
Scripts and outputs: artifacts/trainworld/scratch/t6293/ph/ and .../kr/ (downloads in fetched/ there).

## Philippines: a ceiling only (no municipality-to-municipality table is open)

Packs: 99 (108.8M game pop), one solve unit ceb-ph of 98 (mpn on its own, never solved jointly); units are
geoBoundaries ADM3, the cities and municipalities. mai (Mega Manila) alone is 25.0M and holds Bulacan, Cavite,
Laguna and Rizal besides the NCR.

Sources looked at:
- **2010 Census of Population and Housing**, Form 3 (the sample long form) asks every person 15+ with a gainful
  occupation "In what city/municipality did ... work during the past 12 months?" (questionnaire:
  https://unstats.un.org/unsd/demographic/sources/census/quest/PHL2010enHhL.pdf). The OD is in the microdata only:
  PSA's archive (psada.psa.gov.ph, catalog 13; request form) and IPUMS International (account blocked). PSA's
  published 2010 tables (Table 1.7 of the NCR yearbook, "gainful workers 15+ by city/municipality and place of
  work") give same / other municipality / other province by city, no OD; psa.gov.ph and its regional sites answer
  scripts with a Cloudflare challenge (403), so not opened.
- **2020 census**: Form 3's place of work was not published (ADB EWP 736, 2024, footnote 4); PSA's 2025 provincial
  "gainful workers" releases are by occupation and industry (Marinduque's, from search snippets).
- **Labor Force Survey**: OpenSTAT (PSA's PX-Web API, which does answer) has no place-of-work table under Population,
  Labor, Decent Work or Gender (669 tables listed, ph/fetched/px_tables.tsv); the public LFS file has region only.
- **Used: IPUMS International's public "Codes and Frequencies"** for the 2010 sample (10% of the census, 9,411,256
  persons; unweighted counts; no login): PH2010A_WKLOC (work place against residence), PH2010A_WKPROV and
  PH2010A_WKMUNI (province and municipality of work, coded only for those working outside their own municipality).
  https://international.ipums.org/international-action/variables/PH2010A_0435 (and _0433, _0434); counts from
  /international-action/frequencies/PH2010A_<n>.

| 2010, per 100 residents | |
|---|---|
| work in another city or municipality (known place) | **3.72** (11.7% of workers with a known place) |
| of which another province | 1.92 (the four NCR districts and Manila count as provinces, so NCR city-to-city moves are here) |
| abroad | 1.60 |
| ceiling outside mai: workers placed in the other 98 packs from any other municipality, per 100 of their residents | 1.88 |

The work municipality is joined to packs by name within province (ph/join_ipums.py; 828 codes, 362,440 workers;
11,899 "province known, municipality unknown" and 170 unmatched left out). 61% of workers who cross a municipal line
work in mai (Makati 35k, Quezon City 34k, Pasig 13k in the sample), nearly all of them from inside mai by geography.

Not a daily-commute figure: "place of work in the past 12 months" counts weekly and seasonal workers at home too
(as Brazil's wide figure does). By analogy only: between packs is 0.15 of "another municipality" in Mexico (0.98 of
6.62) and 0.16 in Brazil (0.66 of 4.15), on packs of the same size (about 1.1M) and municipalities of similar size,
which would put the Philippines near 0.6 per 100.

Subsets (ph/ceilings.py; residents shared from game pop, so approximate): Luzon within 150 km of Manila, 17 packs,
41.2M (mai tna ctg smg nab spb ang lpa ola ler bts cby lty pll cyt pqu cyc): ceiling 7.0, mostly mai's own municipal
moves, 2.6 without mai; Cebu and its neighbours within 120 km, 14 packs, 12.0M (ceb tot brl tlb uby cyh dag tgr cdi
cyn cyy bco orm bgy): 3.0; Iloilo and Negros, 10 packs, 8.5M: 2.0.

**Reading**: 5 km (her floor). Both Mexico (1.59 at 5 km against 0.86) and Brazil centro-oeste (1.25 against 1.00)
stayed above the census at 5 km, and the Philippines' share leaving their municipality (3.7 per 100) is below both
(6.6, 4.2). A stage 2 run cannot settle more: a ceiling of 2.6-7 is above what 5 km gives, so a run would neither
confirm nor refute. Only the 2010 microdata OD would.

## South Korea: census between 1.47 per 100 (commuters), 2020

Packs: 24 (51.4M), one solve unit (seo-kr); seo (26.0M) is a hand-made outline holding Seoul, Incheon and 76
si-gun-gu of the capital region; the rest are geoBoundaries ADM3 unions.

Source: Statistics Korea, census 2020 20% sample, KOSIS table **DT_1PA2021**, "Commuters and Students by Place of
Usual Residence and Place of Work or School (12 years old and over)", si-gun-gu by si-gun-gu,
https://kosis.kr/statHtml/statHtml.do?orgId=101&tblId=DT_1PA2021. KOSIS serves tables only through its page scripts
(its OpenAPI needs an account), so Anita downloaded it (12-16): kr/fetched/101_DT_1PA2021_20261216132859.csv, CP949,
2020 only, one item (T1, commuters and students together), codes included. Summed by kr/kr_sum.py into
kr/between_kr.json. A city with gu (Suwon, Changwon and 9 others) has total rows beside its gu; those are dropped,
after which the pairs sum to the national 28,012,287 exactly. Every remaining code joins.

| Set (per 100 of the packs' population) | packs | pop | between, travellers | between, commuters only | another si-gun-gu | live game between |
|---|---|---|---|---|---|---|
| Korea, the one unit | 24 | 51.4M | 1.65 (846,638) | **1.48** | 18.6 | 3.24 |
| capital and Chungcheong (seo cna asn ceo daj dnj cug won cuc) | 9 | 33.1M | 1.24 | **1.11** | 21.7 | 2.32 |
| southeast (bus uls cno geo too dae gum pog jij) | 9 | 12.9M | 2.50 | **2.25** | 14.4 | 4.36 |

Per 100 census residents (51,829,136) nationally: between 1.63, commuters only 1.47; another si-gun-gu 18.4
(the press release's 17.5 counts a city's gu as one). Live is the shipped packs' market files (kr/live_between.py,
mxbr's method); Korea's packs were solved on the Korea curve (power 1.4, decay 165 km, from the 20.4 km mobile-data
mean), not on a reach, so the live point has no reach to put on the guess line.

Students: the table has no commuter/student split, nor does the press release by destination. Its age table
(table 6: people leaving their si-gun-gu by age) with table 24 (students by age: 98% of travellers aged 12-19 are
students, 29% at 20-29, under 1% from 30) gives students about 9.4% of those leaving their si-gun-gu, taking students
to cross at their age group's rate. Commuters only = travellers x 0.90 (about 0.85-0.91 if university students cross
more than workers of their age).

COVID rule: this is 2020 (1 November 2020). Korea had no lockdown, but school travel fell (13.3 to 10.4 per 100 aged
12+, online classes) and work travel less (53.4 to 51.4); the share of travellers leaving their si-gun-gu fell from
35.1% to 32.4%. The commuters-only figure is the one least touched; 2015 would likely read up to 10% higher. The 2015
table is in KOSIS's 2015 census section if a check is wanted.

Biggest pairs, both ways (travellers): bus-cno 88k (Busan with Changwon and Gimhae's neighbours), dae-gum 65k,
asn-cna 59k, ceo-daj 53k (Sejong is cut between them), bus-uls 45k, cna-seo 39k, iks-jeo 36k, ceo-cug 34k, asn-seo
30k, daj-seo 29k. Four si-gun-gu are cut by a pack line and sit whole in one pack (Sejong daj, Yangsan and Gijang
bus, Chilgok gum), so the census misses those flows across the cut: small next to the totals (Yangsan and Gijang
send most of theirs to Busan anyway).

Census between is 0.46 of the live game's in all three sets (1.48 against 3.24; 1.11 against 2.32; 2.25 against
4.36), so 5 km was run first, not 8-10 (stage 2 below).

National figures from the 2020 census press release (2021-11-29, table 25, copy at
https://kiri.or.kr/PDF/weeklytrend/20211206/trend20211206_8.pdf), commuters and students together:

| per 100 residents | 2015 | 2020 |
|---|---|---|
| commute or study in another si-gun-gu | 20.2 (10.32M) | 17.5 (9.08M) |
| of which another si-do | 7.0 (3.59M) | 6.3 (3.25M) |

(Students are 4.7M of the 28.0M in 2020; the release does not split their destinations.) Korea's si-gun-gu include
Seoul's 25 gu, so "another municipality" is far above Mexico's 6.6.

The join (kr/join.py, kr/join_2016.json for 2015 codes, join_2020.json for 2020): census statistical si-gun-gu
codes (the first five digits of admdongkor's adm_cd: vuski/admdongkor, CC BY 4.0 from SGIS) placed by their dongs'
overlap with the packs. 250 (2020) and 252 (2016) si-gun-gu; Ongjin and Ulleung in no pack; four are cut by a pack
line and go to the pack holding most of their dongs: Sejong (daj 13 dongs, ceo 7), Yangsan (bus 8, uls 5), Gijang
(bus 3, uls 2), Chilgok (gum 6, dae 2); every other one is whole (the rest under 90% are coastal dongs outside
geoBoundaries' coarser coast).

## Korea: 5 km against the census (stage 2, 12-16)

The scratch-root sweep exactly as Mexico's (kr/sweep.py, a copy of mxbr/work/sweep.py with its own claim name;
joint_gravity and trip_bands built from the main tree's sim/ into kr/target, deleted after; 2 cores claimed in the
world pool for the build and the solve). Set krse: the southeast's 9 packs solved as their own unit (bus uls cno geo
too dae gum pog jij), 17 packs within 150 km held at their live factors (asn ceo cna cuc cug daj dnj gwn iks jeo mop
seo sne won, and fuk, ngs, pyx across the borders, at the national factors). Settled in 130 steps (0.23% max column
change), 9.2 minutes on one thread, after a 3.2 minute build. Outputs in kr/root_krse_5 (numbers.json, report.json,
solve.log, bands.json; the pack links deleted).

| southeast | between /100 | far | commute share over 10 km |
|---|---|---|---|
| census 2020, commuters only (with students) | 2.25 (2.50) | | |
| live (Korea curve, power 1.4) | 4.36 | | 0.294 |
| 5 km | **3.22** | 0.190 | 0.195 |

5 km is still above the census (1.43 times the commuters-only figure, 1.29 times with students), so by her floor the
southeast takes **5 km** and no second run is needed: the line through the long-commuter floor (0.4 at 0 km) and 3.22
at 5 km meets 2.25 at about 3.3 km (3.8 km with students), under the floor. Between fell 26% from live to 5 km
(Mexico's central set 39%), less than the guess from Mexico expected.

Mean one-way commute, straight line, from trip_bands' bands (kr/mean_km.py; each band at an assumed inner mean, the
bounds from taking every band at its lower or upper edge; route about 1.3 times):

| | straight km | bounds | route km, about |
|---|---|---|---|
| southeast at 5 km | 7.0 | 4.6-10.3 | 9.1 |
| southeast live | 10.5 | 7.0-15.8 | 13.7 |
| all 24 packs live | 14.4 | 9.6-21.9 | 18.7 |

Against the Korea Herald's mean of about 9.2 km one way (Greater Seoul about 10.2, Chungcheong about 8.7; found by
Anita, method not read): if that is route distance, 5 km's 9.1 matches it and both measures point to 5 km; if it is
straight-line, it asks for a little more, about 6-7 km. Both sit well under the live curve (18.7 km route over all
packs, near the 20.4 km Statistics Korea mobile-data mean the live curve came from; 20.4 and 9.2 cannot be the same
measure, and which is which is not checked). Why the two can differ:
- straight line against route km (about 1.3, more along the coast and over Busan's hills);
- the census between counts students (taken out at 0.90; university students may cross more than that);
- between depends on where our pack lines fall: the southeast's packs are small and cut the Busan, Gimhae, Changwon
  and Ulsan conurbation (bus-cno is the biggest pair), so between there reacts to short commutes more than a mean
  distance does, while seo's 26M keeps nearly all of the capital's flows inside one pack;
- the game's mean is from bands with an assumed inner mean (bounds 4.6-10.3 km at 5 km);
- the 1% long commuters (50-150 km) add about 0.4 to between at any reach and lengthen the mean a little.
