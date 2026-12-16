# Long trips by income: what poorer countries' figures say about the game's income power

Research for T-5960 (her 12-16: "i feel like someone must have studied this globally"). Read-only; nothing in the
game changed. Scratch scripts and their outputs: `artifacts/trainworld/scratch/longtrips-income/` (eu_fit.py,
outbound_fit.py, gdp_table.py and their .txt results).

## The short answer

- **No global study counts long trips (past 100 or 300 km) per person by income.** The global work is about total
  passenger-km or one mode:
  - **Schafer and Victor** (2000, Transportation Research A 34(3) 171-205; IIASA RR-97-13): people everywhere spend
    about 1.1 h a day travelling and a fairly fixed share of income on it, so passenger-km per person rises "nearly in
    proportion with income" (elasticity about 1), and the extra distance comes from faster modes. Slow public transport
    dominates up to about 1,000 km a person a year, cars from 1,000 to 10,000, high-speed modes above. Since trips a day
    stay near 3 everywhere, nearly all of that growth is longer trips: the income power for long trips must be at least
    1 in passenger-km terms. (Abstract only: the IIASA, ITF and National Academies copies all refused the fetch.)
  - **Kraemer et al. 2020** (Nature Human Behaviour 4, 800-810; Google location data from 300M phones, 65% of
    inhabited land): in low-income settings "human movement laws apply at 10 times shorter distances and movement
    declines 40% more rapidly"; long movements are "much less frequent" than in high-income settings. Only the abstract
    and press release were readable (EurekAlert 612058). This says the income effect grows with distance: poorer
    places lose more of their far trips than their near ones.
  - **IATA / Tourism Economics** (Chart of the Week, 26 April 2019): air trips per person (flights to, from and within
    a country over its population) rise very steeply up to about $20,000 GDP per head (US$, inflation-adjusted), then
    flatten near 2-3. India and Nigeria sit around 0.05-0.2, China and Brazil about 0.5-1. An S-curve, not one power.
  - **ITF Transport Outlook non-urban passenger model**: GDP drives trip generation and destination choice, but the
    functional form and elasticities were not readable (itf-oecd.org/sites/default/files/non_urban_passenger.pdf
    refused with 403).
- **National surveys do exist for poorer countries**, mostly tourism surveys of overnight trips with no distance
  threshold. Compared against rich countries on the same footing, overnight trips rise with income at about the
  **power 1** (range 0.5-1.8 outside Europe; 0.8-2 within Europe). Within one country (urban against rural China,
  income classes in Brazil) the power is lower, **0.55-0.65**.
- **For the game:** 0.7 looks right for nearer trips and for within-country differences, and probably **too low for
  the far rate** in middle-income countries (Brazil, Turkey, South Africa). The best evidence is Kraemer's steeper
  decay, the Brazil pairs and the cross-country overnight figures; all are weak on their own.

## Table: long and overnight trips per person a year

GDP per head: World Bank NY.GDP.PCAP.PP.KD (PPP, constant 2021 international $, the game's measure) and
NY.GDP.PCAP.CD (current US$), for the survey's year (gdp_table.txt). "Round trips" means a trip out and back; the game
counts one-way legs, so its figures are about twice these. Only ratios between countries are compared below.

| Country | Year | GDP/head PPP 2021$ (US$) | Trips per person a year | Definition | Source |
|---|---|---|---|---|---|
| India | 2025-26 | 10,039 (2,702) | **about 1.0-1.15 overnight round trips** (households: 0.34 trips a year for holiday, religious, medical, shopping + 0.18 a month for social, business, education = about 2.5 a year; times 2.03 and 1.95 people a trip; over 4.4-4.9 people a household). Same-day: about 1 household trip a month | Overnight = away 12 h+ across midnight-5 am, outside the usual environment, **any distance**, all purposes incl. visiting family, religious and medical; 365-day recall for 4 purposes, 30-day for the rest. 80%+ stay in the home state (2014-15). Bus 32-48% of visitor-trips, train 35% for urban holiday trips | MoSPI NSS 80th round, NSS Report 597 "Domestic Tourism in India", Statements 3.1-3.3; press note 23 Sep 2026. Per-person figure is mine |
| India, rail only | 2023-24 | 9,416 | 4.7 rail journeys incl. suburban, 750 rail pkm a person; average 160 km | One-way, rail only | Economic Survey 2023-24 statistical appendix Table 1.26, indiabudget.gov.in (6,730M passengers, 1,076 bn pkm, provisional); population 1,430M |
| China | 2019 | 18,821 (10,343) | **4.3 trips** (urban 5.3, rural 2.8) | Domestic tourist trips **including same-day** trips (same-day: 10 km+ from home and 6 h+, as quoted from the China Tourism Statistical Yearbook) | Ministry of Culture and Tourism / China Tourism Academy: 6.006 bn trips, urban 4.47 bn, rural 1.54 bn (China Daily 11 Mar 2020, gov.cn 21 Jun 2020); NBS end-2019 urban 848M, rural 552M |
| China, rail and air | 2024 | 23,841 (13,293) | 3.06 rail trips (one-way), 0.52 air passengers incl. international | Single modes | National Railway Administration 4.31 bn; CAAC 730M (people.cn 7 and 12 Jun 2025); population 1,408M |
| Indonesia | 2024 | 14,471 (4,925) | **3.6 trips** (1.02 bn) | From mobile phone positioning plus a digital survey; definition not read (BPS pages 403). The older household-survey definition was a trip to a commercial attraction, or commercial lodging, or 100 km+ round trip (from memory, not checked) | BPS via Antara; population 281M |
| Brazil | 2024 | 19,652 (10,311) | **about 0.75 round trips** (0.58 with an overnight) | Trips outside the usual environment, **any distance**; 23% without an overnight; 96.7% domestic; 85.5% personal. Asked about the last 3 months: 20.6M household trips a quarter, so about 82M a year (1.06 per household), times about 1.9 people a trip | IBGE PNAD Continua Turismo 2024 informativo (liv102209). Annualising and per-person figure are mine |
| Brazil by income | 2024 | | Share of households with a trip in 3 months: 10.4% (under half a minimum wage per head) to 45.7% (4+ minimum wages) | Participation only | same, page 3. A power of about 0.5-0.6 on income for participation alone |
| South Africa | 2016 | 14,501 (5,651) | **0.77 overnight + 0.70 day trips** | Stats SA Domestic Tourism Survey; counted per person or per travelling group not confirmed; definition not read (Stats SA PDFs 403) | gov.za media statement 4 Sep 2017 (43.0M overnight, 39.4M day trips); population 56M |
| Turkey | 2019 | 28,741 (9,395) | **0.94 overnight trips** | TurkStat household domestic tourism survey, 1+ nights; 63.7% visiting relatives; 8.1 nights a trip | TurkStat Q4 and annual 2019 via muhasebenews (78.2M trips); population 83M |
| Thailand | 2024 | 21,882 (7,387) | **1.84 overnight visitors**; all trips 2019: 2.4-3.2 | Counted at destinations, so a multi-province trip may count twice | OECD Tourism Trends and Policies 2026, Thailand (131.6M); 2019: Thaiger 167M, Bangkok Post 222M |
| Vietnam | 2019, 2024 | 11,629, 14,396 | 0.88, 1.09 visits | Counted at destinations; definition unknown | VNAT via Vietnam Plus and DTiNews (85M, 110M) |
| Bulgaria, Greece, Romania, Poland | 2019 | 29,150, 33,503, 36,399, 38,182 | 0.86, 0.67, 1.18, 1.98 overnight trips per resident 15+ | Eurostat household surveys, 1+ nights, all purposes, any distance | Eurostat tour_dem_tttot, demo_pjanbroad (eu_fit.txt) |
| France, Germany, Sweden, Finland | 2019 | 53,449, 62,950, 61,071, 56,922 | 3.93, 3.63, 6.53, 8.35 per resident 15+ | as above | as above |
| Japan | 2019 | 46,055 (41,425) | 2.47 overnight + 2.18 day trips | JTA: day trips count only past 80 km one way or 8 h (threshold from memory) | JTA Travel and Tourism Consumption Trends Survey, 2019 final: 311.62M overnight, 275.48M day |
| US | 2017 | 69,121 (2019) | 27.7 one-way trips past 50 route miles, 2.85 past 300 miles | NHTS, all modes, all purposes | `research/us-long-trips-nhts-vs-nextgen.md` |

Not comparable, and why: China and Indonesia include day trips with low thresholds (10 km; mobile data), so their
counts sit far above the overnight-only ones. Thailand and Vietnam count visitors at destinations. India's and Brazil's
counts have no distance floor, so many trips are under 100 km. Eurostat's poorer members (Greece, Bulgaria, Italy)
are known low counts, and small countries have few domestic trips. The South African unit (person or group) is
unconfirmed.

## How the count moves with income

**Across countries, overnight trips.** Against the rich level (France, Germany per resident 15+ times about 0.85,
Japan: about 3.0 overnight trips a resident a year at about $54,000), the power implied by each country is
ln(trips / 3.0) / ln(GDP / 54,000):

| Country | Overnight trips | GDP | Implied power |
|---|---|---|---|
| Thailand 2024 | 1.84 | 21,882 | 0.54 |
| India 2025-26 | 1.07 | 10,039 | 0.61 |
| South Africa 2016 | 0.77 | 14,501 | 1.03 |
| Brazil 2024 | 0.58 | 19,652 | 1.63 |
| Turkey 2019 | 0.94 | 28,741 | 1.84 |

Median about 1.0. India and Thailand look high for their income (India's trips are many short religious, medical and
family trips; Thailand's are counted at destinations).

**Within Europe** (Eurostat, eu_fit.txt): log trips per resident 15+ against log GDP per head in PPS, 2019, leaving out
Luxembourg, Ireland and Norway (whose 2019 row is incomplete): all overnight trips 1.33 (r 0.61, 27 countries),
domestic 1.13, abroad 1.72. The 18 countries over 5M people: 1.79, domestic 1.23, abroad 2.92. 2024 is similar
(1.59 all, 0.82 domestic). Noisy (Nordic second homes, Italy's low count), but steep.

**Within one country:** China 2019, urban residents took 5.27 trips and rural 2.78 a person, against disposable
income 42,359 and 16,021 yuan (NBS 2019 communique; these and the urban and rural populations are from memory,
not re-fetched): power 0.65. Brazil 2024, the share of households travelling in 3 months
rises from 10.4% to 45.7% across per-head income classes about 10-20x apart: power about 0.5-0.6 for participation
alone (trips per travelling household add a little).

**Trips abroad** (outbound_fit.txt; UN Tourism departures via World Bank ST.INT.DPRT, 2019, 83 countries over 1M
people): power 1.17 overall (r 0.73), 1.01 under $20,000, 1.66 at $20,000-50,000, 0.76 above $50,000. Medians: 0.13
departures a person under $20,000, 0.66 at $20,000-50,000, 1.56 above. India 0.019, China 0.110, Indonesia 0.043,
Thailand 0.146, Turkey 0.117, US 0.518, Japan 0.159. Small countries and land borders go abroad much more (Hong Kong
12.6, Albania 2.3, Hungary 2.6 count border crossings), so size matters as much as income. The game's abroad share
goes as income^(0.7 + 1.5) = income^2.2 below the US, steeper than this cross-section, but it was fitted on India's
departures, so it is anchored at the poor end; middle incomes (China, Thailand, Mexico) are where it could be off.

## What this suggests for the game

1. **The income power 0.7 fits within-country differences (0.55-0.65) and India's and Thailand's overnight counts,
   but middle-income countries' overnight trips imply about 1.0-1.8, and Europe's cross-section about 1.1-1.8.**
   Schafer and Victor's passenger-km relation (about 1) and Kraemer's steeper decay in poor places both point the same
   way for far trips. So the likeliest error is a far rate too high in middle-income countries.
2. **The Brazil and Vietnam pairs agree once the years match.** The game uses today's GDP; the counts are from 2008.
   Vietnam's GDP per head is 2.3x its 2008 level (6,659 then, 15,457 in the game), which at power 0.7 is 1.8x of its
   4.5x gap; about 2.5x remains, which a far power of about 1.1 would close. Brazil grew only 1.17x since 2008 (17,113
   to 20,025), so its 2.1-3.1x gap stays and would need a far power of about 1.4. One or two pairs each: low trust.
3. **A split power is the simplest change that fits all of it:** keep 0.7 on the ground rate (25-300 km) and fit a
   separate power on the far rate (past 300 km), likely near 1.0-1.2. Today's evidence is not enough to set it: the
   plan's trend rule (4 groups spanning 2x income) needs poorer groups with distance-banded counts.
4. **Sources that could become fit rows** (all-mode, a distance you can compute):
   - **Brazil, PNAD Continua Turismo microdata** (IBGE, free download): household state and capital or not, main
     destination state and municipality, mode, nights, people. Distance from origin to destination gives national band
     rates past 100 and 300 km. Check the destination municipality field before relying on it. Best candidate: large
     sample, every year 2019-2024.
   - **India, DTES 2025-26 microdata** (microdata.gov.in, free registration): origin district from the sample,
     destination as same district / other district / other state plus the state code, mode, people. Other-state trips
     give a far rate (state centroid distances); coarse but national and all-mode.
   - **South Africa, Domestic Tourism Survey or National Household Travel Survey 2020 microdata** (DataFirst,
     registration): destination province or district.
   - **Floors only (one mode):** China rail 3.06 and air 0.52 trips a person (2024); India rail 750 pkm a person
     (2023-24). Need average trip length by band before they say anything past 300 km.
   - Eurostat, Japan's JTA and the overnight tables above have no distance bands: checks on the trend, not rows.

## What is still unknown

- No study gives trips past 300 km per person for a low-income country. The microdata above could, after an
  afternoon's work each.
- Whether the overnight power (about 1) carries to the game's definition (25 km+ day and overnight trips). Day trips
  look less tied to income (China and Indonesia count 3.6-4.3 a person with day trips included).
- Schafer and Victor's regional tables, ITF's trip-generation form, Stats SA's definitions and BPS's definition:
  blocked (IIASA bot wall; 403 at itf-oecd.org, nap.nationalacademies.org, statssa.gov.za PDFs, bps.go.id). She could
  grab those PDFs in a browser if wanted.
