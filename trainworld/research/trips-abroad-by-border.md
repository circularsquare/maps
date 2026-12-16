# Trips abroad by border: what figures exist per country pair

Research for a long-trip factor per border (country pair), fitted to real figures. Written 2026-12-16. Read-only
research; nothing in the game or pipeline was changed.

Today the game has a rule from the home country's income (research/long-trips-by-income.md, fitted on UN Tourism
departures through World Bank ST.INT.DPRT) plus the `"scope": "international"` rows in
pipeline/survey_targets.json: Japan JNTO 2019, Britain ONS 2019, India 2019 departures, US NTTO 2019 by region,
and six city-pair floors (London - Paris, Paris - Brussels, Amsterdam - Brussels, Madrid - Lisbon air,
Copenhagen - Stockholm air, Singapore - Kuala Lumpur air). Nothing below repeats those.

Unit used throughout: a "trip" is one visit abroad (out and back). The game's figure is legs a resident a day,
so `trips a year x 2 / 365 / residents`, as the existing rows do.

## Sources at a glance

| Source | Counts | Pairs | Years | Access, licence | Day trips |
|---|---|---|---|---|---|
| GTMD 2.0 (EUI, Grohmann, Recchi, Bernasconi) | visitors by country of residence for every pair, plus border crossings | 243 x 243 | 1995-2022 | free, Zenodo, CC BY 4.0 (page also says "academic and non-commercial"); one 278 MB CSV | yes (harmonised to UN Tourism's "visitors", overnight + same-day) |
| UN Tourism Yearbook (arrivals by country of residence, per destination) | arrivals at the border or in hotels | about 187 destinations x their origins | 1995-2022 | paid e-library; untourism.int refuses automated reads (403) | some countries only (VF series) |
| UN Tourism free bulk file and Our World in Data | arrivals by region of origin (6 regions) | none at country level | 1995-2024 | free | no |
| Eurostat tour_dem_ttw | residents' overnight trips by main destination country (survey) | about 31 reporting countries x 43 named destinations | 2012-2025 | free, API, EC reuse | no (overnight only, ages 15+) |
| Flights project, maps/flights/routes_fr24.json | air passengers per airport pair, both directions together | 2,584 country pairs with traffic | May 2026, two days x 182 | own data (FR24 terms: aggregates only) | n/a, air only |
| Eurostat avia_par_xx | air passengers per airport pair, reported by EU airports | every EU airport to its partners | 1993-2024 | free, API | n/a, air only |
| ICAO Data+ (Traffic by Flight Stage), Sabre MI, OAG | air passengers by segment or by true origin-destination | world | yearly | paid (TFS listed at USD 3,300) | n/a |
| US BTS border crossings | inbound people at US land ports | US-Canada, US-Mexico | monthly from 1996 | free, Socrata API | yes, all crossings |
| Statistics Canada 24-10-0053 | Canadians returning, Americans arriving, same-day and overnight, by mode | Canada-US, Canada-overseas | monthly | free | yes |
| INEGI Encuestas de Viajeros Internacionales | visitors in and out of Mexico: interior tourists, border tourists, border day-trippers | Mexico-US mostly | monthly | free PDFs, BIE tables | yes |
| ASEANstats visitor portal | arrivals by country of origin to each ASEAN member | 11 hosts x many origins | 2012-2025 | free, interactive query only | depends on the member |
| OECD-WTO BaTIS, item SD Travel | travel spending between every pair | 200+ x 200+ | 2005-2025 | free bulk download | n/a (money, not trips) |
| Hong Kong ImmD, Singapore ICA, Stats SA | crossings at single land control points | single borders | yearly | free | yes, and mostly commuters |

## Detail

### GTMD 2.0: the only free global matrix

The Global Transnational Mobility Dataset 2.0 (https://doi.org/10.5281/zenodo.18496028, newer v2 record
https://zenodo.org/records/19691950) estimates cross-border travel for every pair of 243 UN M49 units, 1995-2022.
Files: `GTMD2_trips.csv` (278.4 MB), a variable list, and a 74 kB replication package (Stata do-files and readmes).
Licence CC BY 4.0; the description also asks for academic, non-commercial use, so that wording needs a look before
the game ships anything derived from it. The project page is
https://migrationpolicycentre.eu/global-mobility/global-transnational-mobility-dataset/.

How it is built (read from the replication package's "Readme GTMD2 construction.txt" and do-files 103, 105, 106, 301):
- **Tourism side (tripsA).** UN Tourism Yearbook arrivals per destination by origin, all eight series: TF (tourists
  at frontiers), VF (visitors at frontiers, which include same-day visitors), THS (hotel guests), TCE (guests in all
  accommodation), each by residence or by nationality. Nationality is used as residence where residence is missing.
  TF, THS and TCE are converted to VF-by-residence with a gravity regression (PPML; distance, contiguity, language,
  visas, income, climate), checked by k-fold cross-validation. The result is `gtmd2_vflow_int`: visitors from i to j
  a year, by residence, overnight and same-day together.
- **Return legs and migrants.** `gtmd2_trips_a = vflow(i to j) + vflow(j to i) reversed + migrants`: residents of j
  returning home count as crossings from i to j. Migrants (Abel and Cohen) are under 1% of the total.
- **Air side (tripsB).** Sabre Market Intelligence true origin-destination air passengers 2010-2022, scaled up for
  short corridors with a gravity correction (air misses road, rail and sea at short range). Used only where the
  corrected figure is larger.
- **Final.** `gtmd2_trips_s1` = the larger of tripsA and tripsB, no imputation; `gtmd2_trips_s2` adds
  interpolation and a backcast. Each has a `_source` column saying which side won. Units: visitors a year.
- Headline: 4.87 billion crossings in 1995, 9.64 billion in 2019
  (https://events.gwdg.de/event/970/contributions/3491, conference page; now 404). The 2019 figure counts out and
  back, so roughly 4.8 billion visits.

For the game: use `gtmd2_vflow_int` for 2019 (pre-COVID), not `gtmd2_trips_s*`. vflow is "residents of A visiting
B", which is what a per-border factor needs; trips_s counts both directions of crossing and takes the air figure when
larger. Legs a resident a day = `vflow(A to B) x 2 / 365 / pop(A)`; a border's two-way legs a day =
`(vflow(A to B) + vflow(B to A)) x 2 / 365`.

Traps: VF counts each country entered, so a three-country trip counts three times (that is right for border legs);
same-day counts from countries that report them include short shopping trips under 25 km; nationality stands in for
residence in some cells (diaspora visits home then land on the wrong side); every cell missing in the UN Tourism
Yearbook is a regression estimate, and the `_source` column says which. GTMD 1.0 (2011-2016,
https://zenodo.org/records/3911054, 14.9 MB Excel) left about 12% of cells empty. I did not open the 278 MB CSV, so
no pair figures from it are quoted here.

### UN Tourism (UNWTO)

- The free "145 key indicators" and the bulk zip
  (https://pre-webunwto.s3.amazonaws.com/s3fs-public/2025-12/UN_Tourism_bulk_data_download_12_2025.zip, listed in Our
  World in Data's metadata, https://archive.ourworldindata.org/api/v1/indicators/1146092.2m1p71r8fp.metadata.json)
  give arrivals by six regions of origin, not by country. Our World in Data republishes them
  (https://ourworldindata.org/grapher/international-tourist-arrivals-by-region-of-origin).
- Country-of-origin detail is in the Yearbook of Tourism Statistics (2023 edition: data 2017-2021, 187 destinations,
  1,138 pages; https://digitallibrary.un.org/record/4022271) and the paid e-library
  (https://www.e-unwto.org/toc/untourism1995/1/1). GTMD bought this. Students can ask for free access in writing.
- Counts arrivals, not people or trips: a repeat visit counts again, a multi-country tour counts in each country.
  Destinations pick their own series (TF, VF, THS or TCE), so one origin's figures mix border counts and hotel
  counts. Transit passengers are excluded in principle but leak into some border counts.
- untourism.int and unwto.org return 403 to automated reads, so any further checks there are manual.

### Eurostat tour_dem_ttw (Europe)

"Trips by detailed country/world region of main destination", 2012-2025, 103,062 values
(https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/dataflow/ESTAT/tour_dem_ttw). Reporting country (geo) x
destination (c_dest: 27 EU members, Iceland, Norway, Switzerland, UK, Türkiye, Ukraine, Russia, plus US, Canada,
Brazil, Argentina, China, Japan, Korea, Australia, South Africa, and region totals) x purpose x duration (1-3 nights,
4+). Example, German residents in 2019, overnight trips all purposes: Austria 11,718,287, Italy 11,633,147, Spain
10,984,639, Netherlands 7,090,968, France 6,467,657, Switzerland 3,347,817, Poland 3,126,133
(https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/tour_dem_ttw?geo=DE&time=2019&lang=en).

- Survey of residents, so it is the right unit: trips by residents of A, counted once, by main destination only
  (a trip through Austria to Italy counts only for Italy).
- Overnight only, residents 15+. Same-day visits abroad are collected separately (annual from 2014) but I found no
  published table by destination country (metadata: https://ec.europa.eu/eurostat/cache/metadata/en/tour_dem_esms.htm).
  For neighbours (DE-NL, DE-PL, FR-BE, AT-DE) day trips are a large share, so these rows are floors.
- Scale 15+ to all residents with the population share, or keep the per-resident-15+ base, as eu_fit.txt already does.
- Coverage: EU residents made 264M overnight trips to other EU countries in 2025
  (https://ec.europa.eu/eurostat/statistics-explained/index.php/Tourism_statistics_-_intra-EU_tourism_flows).
  The busiest intra-European borders are all here, both directions.

### Air passengers by country pair

**The flights project** (C:/Users/anita/projects/maps/flights/routes_fr24.json; CLAUDE.md and README.md there):
Flightradar24 flights x seats per aircraft type x a load factor, over Friday 15 and Saturday 16 May 2026, x 182 for
a year, plus 1,030 schedule-derived routes filling FR24 holes (Kuwait, Uzbekistan, Kyrgyzstan, Dhaka and others).
Every airport carries a country name, so a country-pair matrix is a straight sum. I summed it (script in the
scratchpad, not kept): 2,705.8M domestic and 2,086.0M international passengers a year, 2,584 country pairs with
traffic. Top pairs: Spain - UK 54.85M, Mexico - US 37.68M, Japan - Korea 32.44M, Canada - US 31.73M, Germany - Spain
31.29M, UK - US 27.96M, Germany - Türkiye 23.21M, China - Korea 21.92M, Japan - Taiwan 19.08M, India - UAE 18.82M.
The top 100 pairs hold 49% of the total, the top 500 82%.

How good it is for trips abroad:
- Both directions together and both countries' residents together; halve for round trips. It cannot say whose
  residents fly.
- One check: UK residents made about 18.1M visits to Spain in 2019 (ONS Travel trends,
  https://www.ons.gov.uk/peoplepopulationandcommunity/leisureandtourism/articles/traveltrends/2019). With a few
  million Spanish visits the other way, that is about 41M legs, against FR24's 54.85M: about 1.3x high, as expected
  from a May Friday-Saturday sample (the README notes weekend charter bias) and connecting passengers.
- Connecting passengers stay in: pairs touching Dubai, Doha, Istanbul, Singapore, Frankfurt and the like are
  inflated, and their true destinations are lost.
- Air only. Austria - Germany is 5.17M a year by air against 11.7M German overnight trips to Austria alone. For
  neighbours it is a weak floor; for overseas pairs (over about 1,000 km, or across sea) it is most of the traffic.
- Holes: Russia and Iran thin, Ukraine closed, some backfills at schedule frequency.

**Eurostat avia_par_xx** (one table per reporting country, e.g. avia_par_de, 3.8M values, 1993-2024 Q4;
https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/dataflow/ESTAT/avia_par_de): passengers carried between each
EU airport and its partner airports, from airport and airline reports. Better than FR24 for any pair with an EU end,
still segment-based (connections in). Already listed in research/intercity-pair-counts.md.

**Paid:** ICAO Data+ Traffic by Flight Stage, USD 3,300 (https://store.icao.int/en/icao-data-m2-traffic-by-flight-stage),
segment-based; Sabre MI and OAG Traffic Analyser give true origin-destination but are commercial. The free 2010
modelled matrix (Huang et al. 2013, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3655160/) pointed to vbd-air.com,
which now returns 404.

**Free national air tables** for single countries: US BTS T-100 and NTTO's APIS/I-92 (US flights by foreign country),
UK CAA, Australia BITRE. Each gives every pair with that country.

### Land border crossings

- **US, BTS Border Crossing Entry Data** (https://data.bts.gov/resource/keg4-3bc2.json, queried for 2019). Inbound
  people in 2019: US-Mexico 136,436,159 in personal vehicles + 49,175,926 pedestrians + 2,161,785 by bus + 10,136 by
  train = about 187.8M; US-Canada 50,562,996 in vehicles + 1,713,500 bus + 522,989 pedestrians + 284,546 train =
  about 53.1M. Inbound only (each round trip appears once), all nationalities, crossings not people
  (FAQ: https://www.bts.gov/browse-statistical-products-and-data/statistical-products/border-crossingentry-data-faq).
- **Canada, Statistics Canada** table 24-10-0053-01 (monthly, by mode, same-day or overnight). 2019: Canadian
  residents returned from 43.8M trips to the US, of which 21.5M same-day car, 10.9M overnight car, 10.0M air; 12.3M
  overseas trips. US residents arriving by car: 8.3M same-day, 8.5M overnight
  (https://www150.statcan.gc.ca/n1/daily-quotidien/200221/dq200221b-eng.htm). Canada-US is the one border with a
  clean residence split, same-day included.
- **Mexico, INEGI** (https://www.inegi.org.mx/contenidos/saladeprensa/notasinformativas/2020/ViajInternales/ViajInternales2020_02.pdf,
  p.4, full year 2019). Entering Mexico: 97.4M visitors, of which 23.8M interior tourists, 21.3M border tourists,
  43.3M border day-trippers, 9.1M cruise. Leaving (Mexican residents abroad): 82.5M, of which 12.0M interior
  tourists, 7.6M border tourists, 62.9M border day-trippers. So Mexicans made about 82M trips to the US in 2019,
  three quarters of them same-day border trips, against the NTTO row's 39M US trips to Mexico.
- **Hong Kong - mainland China**: Lo Wu alone handled 78.2M passengers in 2019, of whom 19.9M visitors; Lok Ma Chau
  Spur Line 50.1M, Shenzhen Bay 38.5M (https://www.immd.gov.hk/publications/a_report_2019/en/chapter3.html; yearly
  tables on data.gov.hk). Hong Kong had 55.9M visitor arrivals in 2019, 78% from the mainland, more than half of all
  arrivals same-day (https://tourism.gov.hk/en/tourism-statistics.php).
- **Singapore - Malaysia**: close to 300,000 travellers a day at Woodlands in 2019
  (https://www.mha.gov.sg/stories/stories-collection/reunion-safe-travel-at-woodlands-checkpoint/); 327,000 a day in
  2024 (https://www.ica.gov.sg/about-ica/news-and-publications/media-room/update-on-the-redevelopment-and-extension-of-woodlands-checkpoint).
- **Southern Africa**: Stats SA Tourism and Migration (P0351, monthly) splits arrivals by country of residence into
  same-day and overnight; Zimbabwe, Lesotho, Mozambique and Eswatini supply nearly 90% of road arrivals
  (https://www.statssa.gov.za/publications/Report-03-51-02/SG_Presentation_Tourism_2020.pdf).
- **Schengen**: no frontier counts inside the area. Only surveys (tour_dem_ttw) and cross-border commuter counts
  (Eurostat lfst_r_lfe2ecomm, in research/travel-evidence-world.md).
- **Southeast Asia**: ASEANstats (https://data.aseanstats.org/visitors) has arrivals by individual origin for each
  member, 2012-2025, but only through an on-page query ("Display Data"); a bulk export needs a manual visit.

The commuter trap: these counts are crossings, dominated by people who cross daily or weekly and mostly travel under
25 km (Tijuana - San Diego, Shenzhen - Hong Kong, Johor Bahru - Singapore). Lo Wu's 58M non-visitor passengers are
mostly Hong Kong residents going back and forth. UN Tourism's definitions leave out border workers, but national
border counts often keep them. Use these as ceilings on a border's total; the game's own 25 km rule removes the
short part, and the remainder is best judged from the overnight and interior-tourist figures (INEGI's "interior
tourists", StatCan's overnight trips).

### Other matrices and models

- **ESPON "People Tourism - Country to Country OD matrix"**: 32 x 32 European countries, 2010-2018, from Eurostat and
  UN Tourism (https://database.espon.eu/indicator-other-data/2651). Superseded by tour_dem_ttw plus GTMD.
- **OECD-WTO BaTIS, travel item (SD, split into business SDA and personal SDB)**: bilateral travel spending for 200+
  economies, 2005-2025, free bulk download (https://data.wto.org/en/dataset/batis). Money, not trips; only useful to
  rank partners where no trip figure exists, by dividing by spend a trip. Weakest for Africa.
- **Llano et al. 2023**, 74 countries 1995-2018 (cited in GTMD 2.0): no public download found.
- **Telefonica-powered UN Tourism flows** (https://unwto.org/tourism-flows-source-markets-and-destinations): phone
  data on source markets; page refused automated reads (403), coverage unknown.

## Recommendation

1. **Base every pair on GTMD 2.0 `gtmd2_vflow_int`, year 2019.** One free CSV, all 243 x 243 pairs, residence-based,
   same-day included, gaps filled by a documented gravity model. Convert with `vflow x 2 / 365 / pop`. Keep its
   `_source` column so the fit can weight measured cells above modelled ones. It needs one 278 MB download from
   Zenodo; it is not blocked, so a later task can fetch it.
2. **Override with surveys where they exist**, since they count residents' trips directly:
   - Europe: Eurostat tour_dem_ttw 2019 for about 31 home countries x 43 destinations (overnight; floor for
     neighbours, since day trips are missing).
   - North America: StatCan for Canada-US (both directions), INEGI for Mexico-US, NTTO as now.
   - Britain by destination country from ONS Travel trends (the existing gb row is the total only).
3. **Use the flights project's country-pair sum as an air floor** on every pair: half the two-way total is round
   trips, cut by about 1.3 for the May weekend sample, and not trusted at Gulf, Istanbul and Singapore hubs. Flag
   pairs where GTMD comes out below this floor. That catches the worst modelled cells.
4. **Treat land crossing counts as ceilings** (US-Mexico 188M, US-Canada 53M inbound a year, Hong Kong control
   points, Woodlands), because of commuters and trips under 25 km.
5. **Borders with nothing measured**: GTMD's series-2 value is itself a gravity estimate (distance, shared border,
   language, visas, income), which is better than the income-only rule. Keep the income rule only as a last resort
   for the few units GTMD drops, and cap the result at the air floor plus a land share from the nearest measured
   border of the same kind.

Together, GTMD plus Eurostat plus the three North American sources plus the air floor give a figure or a usable
floor for every busy border: the top 100 air pairs, all intra-European borders, both US land borders, and
China - Hong Kong.

## Manual downloads and refusals

- UN Tourism Yearbook by country of origin: paid e-library (https://www.e-unwto.org/toc/untourism1995/1/1);
  untourism.int and unwto.org pages return 403 to automated reads.
- ASEANstats visitors: interactive query only (https://data.aseanstats.org/visitors).
- GTMD 1.0 working paper (HAL, bot wall: https://hal-sciencespo.archives-ouvertes.fr/hal-03456955) and the EUI
  repository (https://cadmus.eui.eu/handle/1814/67634, 403); the Springer chapter needs a login. The 2.0 method is in
  the Zenodo replication package anyway.
- Paid only: ICAO Data+, Sabre MI, OAG.
- GTMD 2.0 CSV: not blocked, just 278 MB; not downloaded here, per the brief.
