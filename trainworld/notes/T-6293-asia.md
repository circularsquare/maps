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

## South Korea: the table exists, its download is for Anita

Packs: 24 (51.4M), one solve unit (seo-kr); seo (26.0M) is a hand-made outline holding Seoul, Incheon and 76
si-gun-gu of the capital region; the rest are geoBoundaries ADM3 unions.

Source: Statistics Korea, census 20% sample, KOSIS table **DT_1PA2021**, "Commuters and Students by Place of Usual
Residence and Place of Work or School (12 years old and over)", si-gun-gu by si-gun-gu,
https://kosis.kr/statHtml/statHtml.do?orgId=101&tblId=DT_1PA2021 (title read from the page). KOSIS serves tables
only through its page scripts (or its OpenAPI, which needs an account; data-register.md already marked it browser
download only, T-504), so it was not scripted. The rule on COVID-era counts prefers 2015 (1 November 2015) to 2020
(1 November 2020) when both exist.

National figures, 2020 census press release (2021-11-29, table 25, copy at
https://kiri.or.kr/PDF/weeklytrend/20211206/trend20211206_8.pdf), commuters and students together:

| per 100 residents | 2015 | 2020 |
|---|---|---|
| commute or study in another si-gun-gu | 20.2 (10.32M) | 17.5 (9.08M) |
| of which another si-do | 7.0 (3.59M) | 6.3 (3.25M) |

(Students are 4.7M of the 28.0M in 2020; the release does not split their destinations.) Korea's si-gun-gu include
Seoul's 25 gu, so "another municipality" is far above Mexico's 6.6.

Join ready (kr/join.py, kr/join_2016.json for 2015 codes, join_2020.json for 2020): census statistical si-gun-gu
codes (the first five digits of admdongkor's adm_cd: vuski/admdongkor, CC BY 4.0 from SGIS) placed by their dongs'
overlap with the packs. 250 (2020) and 252 (2016) si-gun-gu; Ongjin and Ulleung in no pack; four are cut by a pack
line and go to the pack holding most of their dongs: Sejong (daj 13 dongs, ceo 7), Yangsan (bus 8, uls 5), Gijang
(bus 3, uls 2), Chilgok (gum 6, dae 2); every other one is whole (the rest under 90% are coastal dongs outside
geoBoundaries' coarser coast). Once the CSV is in kr/fetched/, the sum is between.py's with a KOSIS reader (about
30 minutes).

Subsets for stage 2: Korea is one unit of 24 packs, so the whole country can be the sweep (seo is in any useful
subset anyway). If a subset is wanted: the capital and Chungcheong, seo cna asn ceo daj dnj cug won cuc (9 packs,
33.1M), or the southeast, bus uls cno geo too dae gum pog jij (9 packs, 12.9M).
