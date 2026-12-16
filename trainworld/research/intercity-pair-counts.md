# Published trip counts between city pairs 250 km+ apart, by region

Research for T-5960 (the long-trip pull fit), 2026-12-15, read-only. Her ask: more pairs, in more countries, so the
fit isn't set by Madrid - Barcelona and Milan - Rome alone. Her steer the same night: include lower-income countries,
and allow a fit that can lower the game's long trips where counts are below it.

Every figure below is converted to the game's unit: **one-way trips a day, both directions added, on the average
day of the year** (annual / 365 unless a row says otherwise). "All" means car, rail, air and bus (plus motorcycle
and ferry where the source has them). Rows marked *uncertain* need checking before they become target rows.
Fetched files and scripts: `artifacts/trainworld/scratch/pairs-research/` (`fetched/<region>/`, `scripts/`,
`*-scripts/`).

## Summary

| Region | All-mode pairs usable now | Source | All-mode pairs one download away |
|---|---:|---|---|
| Japan | 932 prefecture pairs 250 km+ (165 of them over 1,000 a day) | MLIT net-flow survey 2015, open CSV, **already fetched** | 207-zone table (same page): finer, nearer to city pairs |
| US | 4 (California) | CHSR ridership model doc | NextGen NHTS OD: every pair of 583 zones, phone data, by mode |
| Europe | 0 new city pairs (6-city Italy aggregate only) | Cascetta and Coppola 2011 | Spain MITMA phone OD (open, huge); Germany Verkehrsprognose 2040 NUTS3 matrix (Mobilithek, licence unconfirmed) |
| Australia | 3 | HSR Study Phase 2 (2009) | the appendix PDF itself (403 to scripts) |
| Brazil | 2 | Rio - São Paulo high-speed rail study (2008) | ANTT bus tickets by OD (open, a floor) |
| Vietnam | 2 over 250 km, plus a national distance-band table | JICA VITRANSS 2 (2008) | full 64-province matrix not found online |
| Indonesia | 1 partial (road from Jakarta into central/east Java) + air | JICA Java HSR study | Balitbanghub national OD (ATTN 2018), not online |
| Egypt | none by pair; a national rate (trips over 100 km) | JICA MiNTS (2010) | MiNTS 394-zone OD, tables not found in the parts read |
| Thailand, Malaysia | 1 each, weak | press and a paper not opened | - |
| China | none all-mode | - | Baidu migration index, scalable to people but unofficial |
| Korea | none read | - | KTDB national OD (application needed) |
| Canada, Mexico, India, the Philippines, Pakistan, Bangladesh, Nigeria | none found | - | India DGCA air pairs (a floor); Canada NTS PUMF (CMA fields unconfirmed) |

## Japan

**MLIT National Inter-regional Passenger Net-Flow Survey (Zenkoku Kansen Ryokaku Jun Ryudo Chosa), 6th round, FY2015.**
- URL: e-Stat statistic 00600465, https://www.e-stat.go.jp/stat-search/files?toukei=00600465&tstat=000001218540.
  The file used: "2015年都道府県間（年間;代表機関;出発地-目的地）" (annual, main mode, departure to destination),
  https://www.e-stat.go.jp/stat-search/file-download?statInfId=000040193108&fileKind=1 (CSV, 147 KB, cp932). Saved as
  `fetched/japan/jp2015_pref_annual_rep.csv`; the weekday file with purpose and age is beside it.
- Modes: air, rail, ferry, intercity bus, car (cars and taxis, from the road census owner interviews). Main mode
  per trip, so no double counting at transfers.
- Unit and day: one-way trips. Columns give annual (thousand a year, fiscal year), autumn weekday and autumn holiday
  (people a day). Annual is expanded from the two autumn days with operators' yearly totals.
- Scope (glossary, kaisetu.pdf): "trips for purposes other than commuting and school, by trunk modes, crossing a
  prefecture boundary". Trips inside the Tokyo, Nagoya and Osaka metro areas, inside a prefecture and inside each of
  Hokkaido's four parts are left out. Domestic only. For 250 km+ pairs the commuting exclusion barely matters.
- Zones: 50 (47 prefectures, Hokkaido in four). A 207-zone "living area" (seikatsuken) table is on the same page:
  closer to the game's city places.
- Access: open (e-Stat terms, attribution). 7th round (FY2020) was cancelled; the 8th ran in October 2025, with
  results due about September 2026 (preliminary) and March 2027.

Examples (prefecture to prefecture, annual / 365, both directions, `scripts/jp_pairs.py`):

| Pair | km (capitals) | Air | Rail | Bus | Car | All | Car share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tokyo - Osaka | 395 | 7,866 | 30,819 | 3,058 | 910 | **42,652** | 2% |
| Tokyo - Aichi (Nagoya) | 258 | 351 | 39,197 | 2,581 | 5,523 | **47,652** | 12% |
| Tokyo - Miyagi (Sendai) | 305 | 22 | 14,348 | 1,573 | 2,356 | **18,299** | 13% |
| Tokyo - Fukuoka | 879 | 14,600 | 978 | 121 | 247 | **15,945** | 2% |
| Osaka - Hiroshima | 282 | 5 | 8,942 | 704 | 4,529 | **14,186** | 32% |
| Osaka - Fukuoka | 484 | 1,929 | 8,745 | 233 | 1,036 | **12,334** | 8% |
| Kanto 4 (Tokyo, Kanagawa, Saitama, Chiba) - Kinki 4 (Osaka, Kyoto, Hyogo, Nara) | 365 | 19,956 | 99,189 | 7,638 | 8,616 | **135,400** | 6% |

932 prefecture pairs 250 km+ apart carry any flow; 165 carry over 1,000 a day. The car shares look low on the long
pairs (2% Tokyo - Osaka); the car leg comes from one autumn day of road-census interviews, so treat car as the
weakest part. A game comparison has to sum the game's places to the same prefectures.

## Europe

No new all-mode figure for a single city pair 250 km+ was found beyond the rows already stored (CNMC Spain, Milan -
Rome, Rome - Naples, London - Paris). Two matrices could give many pairs:

| Source | Year | URL | Modes | Unit, day | Coverage | Access | Examples | Notes |
|---|---|---|---|---|---|---|---|---|
| Spain MITMA big-data mobility, "estudios básicos" (Nommon, Orange phone data) | 2022 on, daily | transportes.gob.es big-data pages; R package spanishoddata | all, no split | trips a day by hour, distance bands up to "> 50 km" | 3,743 districts, municipalities, 86 large urban areas, plus NUTS3 in Portugal and France | open download (licence named on the site, CC BY not confirmed); about 400 GB in full | none pulled | Measured. Sum to provinces or urban areas, keep > 50 km, average a full year. The "estudios completos" (from Nov 2023) split by mode; open download uncertain |
| Germany Verkehrsprognose 2040 passenger matrices | base 2019 | BASt MobilityData-Campus, Mobilithek | 8 modes | probably annual (unconfirmed) | NUTS3 (about 400 districts) and finer zones | Mobilithek; one catalogue says "other-open", not verified | none | Modelled. Thousands of pairs 250 km+ |
| Germany Verkehrsverflechtungsprognose 2030 | 2010 | bmv.de | all | annual | districts | via BASt; terms unknown | none | older version of the row above |
| Switzerland NPVM 2017 | 2017 | zenodo.org/records/3846547 | car (vehicle trips) and public transport (person trips) | average weekday | NPVM zones | CC BY 4.0, 150-175 MB zips | none | Few Swiss pairs reach 250 km (Geneva - St. Gallen) |
| Italy, Cascetta and Coppola, ETC 2011, Table 3 | 2010 | art.torvergata.it (saved in fetched/europe) | car, air, Intercity, high-speed rail | million a year | all pairs among Turin, Milan, Bologna, Florence, Rome, Naples together | open PDF | 22.0M a year = **60,300 a day** (car 37%, HSR 49%, air 8%) | one aggregate; includes pairs under 250 km; whether both directions is not stated |
| Czechia, Masaryk Univ. "Nová mobilita" (phone data) | 2019 | em.muni.cz article 13828 | rail + road | per day, one direction into Prague | Brno and Ostrava combined | press article | about 23,500 into Prague -> about 40,400 both ways, average day | *uncertain*; Brno - Prague is under 250 km |

Floors (partial modes):

| Source | Year | Modes | Pairs (a day) |
|---|---|---|---|
| Eurostat route data via Jernbanedirektoratet "Nasjonal potensialanalyse" 2024 p. 71 | 2019 | air | Oslo - Bergen 5,490; Oslo - Trondheim 5,770; Oslo - Stavanger 4,610; Oslo - Stockholm 3,780 |
| Eurostat `avia_par_xx` (not fetched) | yearly | air | every European airport pair, open |
| UK ORR station-to-station matrix (not fetched) | yearly | rail | every GB station pair, open |
| Portugal press | recent | air | Lisbon - Porto about 2,700 (*uncertain*) |

France: no public all-mode city-pair data found (ART reports give national mode shares; the LGV SEA "bilan LOTI"
returned 403; the LGV Méditerranée one, over 10 MB, may hold Paris - Marseille before and after, not read). Sweden,
Poland: national models not public. Austria, Finland, the Netherlands - Belgium and the ECA 2018 report: not checked.

## US, Canada

| Source | Year | URL | Modes | Unit, day | Coverage | Access | Examples (a day) |
|---|---|---|---|---|---|---|---|
| CHSRA ridership model BPM-V3, Table 2-11 (from the California Household Travel Survey long-distance recall) | 2012-13 | hsr.ca.gov/docs/about/ridership/CHSR_Ridership_and_Revenue_Model_BP_Model_V3_Model_Doc.pdf | all, trips over 50 mi | average day, production-attraction | 6 regions, California residents only | open | LA - SF Bay **46,426**; LA - Sacramento **12,021**; SF - San Diego **10,113**; Sacramento - San Diego **2,479** |
| same, Table 8-9 (observed, from ATS 1995, 2000-01 CA survey, CTPP 2000) | 2000 | same | all | million a year | 4 pairs | open | LA - SF 50,137; SF - San Diego 15,068; LA - Sacramento 11,507; Sacramento - San Diego 2,192 (both directions assumed) |
| FHWA NextGen NHTS OD (passive phone data) | 2020-2022 | nhts.ornl.gov/od | air, rail, vehicle (bus in vehicle) | annual, monthly for 2021-22, 8 distance bands to 300+ mi | 583 zones (MSA parts and rest of state): every US pair | open portal, CSV export; licence not stated; no bulk URL found (JavaScript app) | none pulled |
| American Travel Survey (BTS) | 1995 | rosap.ntl.bts.gov/view/dot/39057 | all, trips 100+ mi | microdata, quarterly | state and MSA | open zip | none extracted; needs weighting |

Floor: Cascadia 2019 business case, 10.7M a year one-way "addressable market" for Vancouver - Seattle - Portland
together (29,300 a day for the corridor, not split by pair). Canada: no all-mode pair figure found; the National
Travel Survey microdata (StatCan 24-25-0001) is open but whether it has CMA of origin and destination is unconfirmed
(StatCan refused the fetch). Toronto - Quebec City corridor: car 94%, rail 2% (C.D. Howe, 2019), no pair counts.

## Australia, New Zealand

| Source | Year | URL | Modes | Examples (a day) | Notes |
|---|---|---|---|---|---|
| High Speed Rail Study Phase 2, Appendix Group 1 "Travel markets" (AECOM), Table 2-1 | 2009 | infrastructure.gov.au (HSR_Phase_2_Appendix_Group_1_Travel_markets.pdf) | car, air, coach, rail | Sydney - Melbourne 6.30M a year = **17,260**; Sydney - Canberra 4.64M = **12,712** (*uncertain*, garbled snippet); Sydney - Brisbane "almost 4M" = about **10,900** | 403 to scripts; figures from search snippets; both directions assumed |
| BITRE domestic aviation (top routes) | yearly | bitre.gov.au | air | not pulled (403) | a floor |

New Zealand: not reached.

## Latin America

| Source | Year | URL | Modes | Examples (a day) | Access |
|---|---|---|---|---|---|
| Rio - São Paulo high-speed rail demand study, Vol 1 (Halcrow-Sinergia), Table 6-7 | 2008 | slideshare copy (slideshare.net/slideshow/vol1demand-revenue-forecastfinal-report/1736699) | air 60%, bus 23%, car 17% | Rio - São Paulo 7.308M a year = **20,022**; Rio - Campinas 483k = 1,323 | open copy |
| ANTT MONITRIIP "bilhetes de passagem" | monthly, 2024 on | dados.antt.gov.br/dataset/monitriip-bilhetes-de-passagem | interstate bus (a floor) | per ticket, origin and destination municipality | open CSV, CC BY |
| ANAC air statistics | monthly | ANAC open data | air (a floor) | airport pairs | open, not checked |
| Argentina "Conectividad terrestre interurbana" (CNRT records) | monthly | datos.yvera.gob.ar | bus (a floor) | passengers a year per route | CC BY 4.0; host refused the fetch |

Mexico: nothing all-mode found. Mexico - Querétaro rail forecasts disagree tenfold (about 2k against 27-50k a day).
An IMT study tabulates bus passengers by origin and destination municipality, 2001 and 2016 (TRID record only).
Chile and Colombia: only urban OD surveys found.

## East Asia outside Japan

- **China:** no open all-mode pair count. Air only: Beijing - Shanghai is already stored. Baidu's migration index
  gives city-pair shares (an "OD" version circulates through unofficial data sharers) and is proportional to people:
  a paper in the Journal of UESTC (doi 10.12178/1001-0548.2020441) fits k = 3.24e-5, read as about 30,900 people
  per index point (*uncertain*: which way k runs needs the paper). Unofficial, phone-based, Spring Festival heavy.
  China's level stays untouched anyway (her 12-09).
- **Korea:** KTDB national passenger OD (all modes, si/gun zones, base years from the household survey, updated
  with mode counts) is given on application at ktdb.go.kr. MOLIT's express and intercity bus plus urban rail OD is on
  data.go.kr (15142072, no restriction on use; a floor). Korea is on the exempt list.
- **Taiwan** (not checked this session): high-speed rail station-to-station monthly OD and the freeway ETC per-trip
  records (M06A) are open; Taipei - Kaohsiung (about 300 km) could be assembled from rail, bus and car (vehicles ×
  occupancy).

## Southeast and South Asia, Africa, Middle East

| Country | Source | Year | URL | Modes | Examples (a day) | Notes |
|---|---|---|---|---|---|---|
| Vietnam | JICA VITRANSS 2 final report, Table 3.2.6 | 2008 | openjicareport.jica.go.jp/pdf/11999943_02.pdf | car, bus, rail, air, motorcycle | Hanoi - Ho Chi Minh City (1,508 km) **10,139** (air 6,960, rail 1,537, bus 1,606, car 36); Lam Dong - Ho Chi Minh City (260 km) **18,796** | "two-way movement, passengers/day", printed for the top 20 province pairs (most under 250 km). Table 3.2.5 gives all-mode trips by distance band nationally (300-400 km: 29,342 a day): a national band row. Average day assumed |
| Vietnam | JICA HSR study Vol I, Table 2.4.4 | 2010 | openjicareport.jica.go.jp/pdf/12154662.pdf | rail (a floor) | Hanoi - Vinh 1,696; Hanoi - Saigon 772 | *uncertain* whether one- or two-way |
| Indonesia | JICA Java HSR study, ch. 6 (Japanese) | 2013-14 | openjicareport.jica.go.jp/pdf/12235362_03.pdf | car and bus on the Jakarta - Cikampek toll road | Jakarta - Cirebon, Semarang, Surabaya and east Java together **60,500** (car 53,600, bus 6,900) | survey day; one- or two-way *uncertain*; misses other roads, rail and air |
| Indonesia | same, Table 6.2-4 (DGCA) | 2013 | same | air (a floor) | Jakarta - Surabaya 15,221; Jakarta - Semarang 6,225 | |
| Indonesia | Balitbanghub national OD (ATTN) 2018 | 2018 | not online | passengers from phone data | none | Lebaran (homecoming) surveys are seasonal, destination shares only |
| Thailand | a paper seen only in a search result | unknown | - | air, bus, car, rail | Bangkok - Chiang Mai about 14.5M a year = 39,700 (*unverified*) | OTP's national model (2019) has no public OD |
| Malaysia | Rail Magazine, citing an unnamed study | 2011 | - | all | Kuala Lumpur - Singapore 7.45M a year = 20,400 | weak; cross-border; air alone 13,425 (2023) |
| India | DGCA city-pair domestic traffic (Dataful mirror) | 2015 to Oct 2026 | dataful.in/datasets/23652/ | air (a floor) | Delhi - Mumbai 16,963; Bengaluru - Delhi 12,785; Bengaluru - Mumbai 9,859; Delhi - Kolkata 7,708 (Oct 2026 / 31) | about 125 cities, CSV, licence not stated |
| India | JICA Mumbai - Ahmedabad HSR feasibility study, ch. 5 | 2015 | jica.go.jp (parts bzv95m, bzv95n, 21-28 MB) | all (roadside counts) | not read | over the download cap |
| Egypt | JICA MiNTS (Misr National Transport Study) | 2010 | openjicareport.jica.go.jp/pdf/12066007_01.pdf and _02.pdf (technical reports, read; no OD values in them) | all | Nationally 3.5M person trips a day over 100 km, of 18.5M "total person trips" (search snippet; the file it came from is not identified) | 394-zone national OD built; road modes carry 93% of passenger-km. A national rate for trips over 100 km: 3.5M / about 78M people = about 0.045 a resident a day (*uncertain* until the table is found) |
| Pakistan | JICA Pakistan Transport Plan Study | 2006 | openjicareport.jica.go.jp/pdf/11821907_03.pdf (read), annex _05 | roadside vehicle OD | none found | national vehicle OD exists; passenger pair tables not in the part read |
| Philippines | PSA Household Survey on Domestic Visitors | 2022 (trips from Jul 2021) | psa.gov.ph/hsdv | all, overnight and same-day trips from home | destination shares by region only | no origin-by-destination table published; microdata on PSADA |

The Philippines (no inter-island all-mode OD; the Matnog - Allen ferry carries 4,370 a day, 2005), Bangladesh,
Nigeria and Cambodia: nothing found or not reached.

## What to add first

1. **Japan, MLIT net-flow survey 2015** (already fetched, open): 165 prefecture pairs over 1,000 a day, all modes.
   Japan is exempt from the pull, so they are checks today, but they are the only large all-mode set in hand.
2. **US NextGen NHTS OD**: every pair of 583 zones, measured by phone, split air, rail and vehicle. Needs a browser
   export.
3. **Spain MITMA phone OD** at province or urban-area level, > 50 km band: open, measured, every day. Large; one
   month of daily files summed is enough for the big pairs.
4. **CHSR Table 2-11, VITRANSS 2 Table 3.2.5-3.2.6, Australia HSR Phase 2**: small, all-mode, single PDFs; Vietnam
   is the one lower-income all-mode source found.
5. **Germany Verkehrsprognose 2040 NUTS3 matrix**, once its licence is confirmed: modelled, but all modes and every
   German pair.

Air and bus floors with many pairs and open licences: Eurostat `avia_par`, India DGCA, Brazil ANTT and ANAC.

## For the fit: many anchors

With many all-mode pairs, "the least gamma that puts every anchor at or above its count" lets the single most
demanding pair set the strength, and with sources that differ by method (survey recall, phone data, modelled car
legs) by 30-50%, that pair is as likely the noisiest as the most telling. A fit with many anchors should instead
centre on them: the gamma at which the median (or a quality-weighted median) of log(game / count) across all-mode
anchors is zero, with one vote per country or source, so Japan's 165 prefecture pairs don't outvote the rest. That
fit can lower the game's long trips as well as raise them, which is what her 12-15 steer asks for. Partial-mode rows
stay floors, applied softly the way the open-area border already is (DECISIONS.md 12-12: the least value at which at
least 3 in 4 reach their count, the rest listed). If the residuals after one global gamma line up with income (the
game too high in Vietnam, Egypt or Brazil, too low in Spain), that is the case for one extra term (a pull scaled by
income or car ownership) rather than per-country factors. Prefecture or region anchors must be compared with the
game's places summed to the same zones, never a single city pair.
