# T-6730 plan: one long-trip factor per border, a visitors term for tourist towns

Design round only (worker t6730, 12-17). Nothing in the game, pipeline or values changed. Her words: notes/T-6730.md.
Scratch scripts and logs (read-only): artifacts/trainworld/scratch/t6730/ (prep.py, prep2.py, common.py, stage1-5;
the numbers below are from stage1.log, stage3.log, stage4.log, stage4b.log, stage4c.log, stage5.log). Estimates
work at place centres on the world field, as longtrip_fit's scenarios do; the pass checks them.

## Simplest model and the invariant

**Invariant:** a border's factor changes only the trips across that border. Domestic trips, and trips across every
other border, do not move when it changes. A place's pull on visitors is added visitors, independent of its people.

- **One stored factor per directed country pair** (residents of A going to B), multiplying the pair's trips after the
  normalisers, as T-6732's domestic levels do. Today the factor sits inside the normalisers too, so raising one
  border pushes trips off every other border and home: in the in-normaliser fits tried here (stage4b) domestic trips
  moved France +17%, Britain -17%, Austria +46%. After the normalisers, the fit is closed-form (one division per pair),
  and a factor can be retuned later without a market pass.
- **The normalisers count every foreign cell at one constant, b0 = 0.26** (today's `border`, without its income
  term), so a border town still loses some home trips to the places across the line. Domestic levels are refitted
  once in the same pass (T-6732's `longtrip_fit.py --fit --levels`), since b0 moves domestic trips once (table below).
- **Directed, not one number per border:** fitted both ways on 6,025 borders, each factor over its origin's median
  correlates 0.13 with the reverse one (median gap x6.7), so ties are not symmetric in the data (origin income,
  nationality counting). Two numbers per border.
- **Visitors added, not multiplied:** the far part's destination weight becomes `ta + kappa x visitors`, one kappa
  for the world, at home and abroad alike (the border factor handles abroad). It replaces the resort excess, its two
  gammas and the six-country off list.

Goes: `border`'s income power `border_eps` (1.503), `open_area_border` (0.5), `border_floors`, the open area as a
border rule (it stays the list Europe's domestic level reads), the resort factor (`pull_gamma` 0.6, `pull_gamma_x`
0.25, `pull_off`, `px` everywhere, market_pull.py's resort excess, market_resorts.json). Comes: `border_factors`
(directed pairs with a figure), each origin's default, one land-border tie, b0, a visitors table, kappa.

## 1. The factor and its fit

Targets, residents of A's legs a day to B (`visitors x 2 / 365`), in this order:
1. **GTMD 2.0 `gtmd2_vflow_int`, 2019,** on every pair without a land border. 18,171 directed cells have it; 8,151
   more are filled from GTMD's own crossings (`trips_s2[B, A] - vflow[B, A]`: crossings from B to A are B's residents
   going plus A's coming home), which fixes the one-way pairs she saw (Morocco to France 0.57M a year this way).
   Checked: Eurostat's German overnight trips to Spain are 1.02x GTMD's, so far pairs need no overnight discount.
2. **Overnight figures on land borders:** StatCan (Canada to the US 22.3M overnight), INEGI (Mexico to the US 19.6M:
   interior plus border tourists), Eurostat `tour_dem_ttw` 2019 for European origins (to fetch in the build; only
   Germany's row is on hand). GTMD's land-border cells are far above overnight counts and not by a steady ratio:
   overnight / GTMD is 0.06 (DE-NL), 0.08 (DE-AT, 144.5M in GTMD), 0.09 (DE-CH, DE-PL), 0.25 (DE-FR), 0.56 (CA-US,
   MX-US). DE-IT, not touching, is 0.72. Leave-one-out, GTMD x the others' median misses by x4.0 on average, so a
   ratio can't stand in.
3. **A land border with no overnight figure** takes its origin's median factor (weighted by trips) x the land-border
   tie (median of the measured pairs' factor over their origin's median: 0.16; spread x2.5), capped where it would
   pass GTMD's all-visitors count. 12% of legs abroad sit on these after the fit (US-Mexico, US-Canada from the US
   side, China-Hong Kong, Malaysia-Singapore, most of Africa and Asia's land borders).
4. **Air as a floor on pairs without a land border:** FR24 summed per country pair, both ways / 1.3 (the explorer's
   cut), split by GTMD's direction shares, less each end's connecting share. It lifts 1,531 directed pairs (16% of
   legs abroad after): Turkey-Germany, India-UAE, Turkey-Britain, US-Netherlands are the biggest, mostly diaspora
   trips GTMD misses (a destination counting arrivals by nationality drops its own citizens living abroad).
5. **Pairs with no figure:** the origin's median.

Connecting share per country, from air over GTMD on pairs without a land border: Panama 0.63, Qatar 0.46, UAE 0.21;
everyone else 0 (the Channel Islands, Man and Kosovo at the 0.9 cap are GTMD gaps, not hubs). Land border = Natural
Earth 10m outlines within about 5 km (338 pairs; Britain-France is not one, Spain-Andorra and Spain-Morocco are).

**Overall level:** every factor x s, one number, so world legs abroad stay today's 25.7M a day (her 12-16 "keep
generous overall"): s = 2.74, so every country goes abroad about 2.7x its real overnight-ish rate. Tried and dropped:
weighting the game's trips by an overnight share by distance (stage4.log): with its midpoint at 100-400 km the
measured land-border ties keep the same spread (x2.4-2.5), and the midpoint Japan's JTA split wants (about 200 km)
leaves their median at 0.31, so it explains nothing and adds a curve.

Stored: about 19,000 directed factors (2 significant digits, about 230 KB in the registry, 7% of its 3.45 MB; 99%
of legs abroad ride on 8,600 of them), 140 origin defaults, the tie, b0. Fitted factors run 0.004-6.5 (10th-90th
percentile); 1,408 are over 10, the tourist islands (US-Aruba 181).

Her Africa point (12-16, not urgent): 5,837 fitted pairs sit under a tenth of their origin's median (6% of legs
abroad). A floor of 0.1 x the origin's median is one number; left out of the estimates, her call when to add it.

## 2. Airport catchments and connecting passengers

- **Shape:** a place's far trips split over the airports within 150 km (market_zones' `AIR_RADIUS_KM`) by passengers
  x exp(-km / 50). A flight pair is compared with the game's trips between the two catchments. Hubs differ only by
  being bigger, so they hold their share further out; no hub list. The same weights spread an airport's arrivals
  over places for the visitors signal.
- Why: the explorer gives each airport to the nearest place within 75 km, which hands Dubrovnik's passengers to
  Trebinje (63 arrivals a resident a year), Malpensa's to Novara, Noi Bai's to Hiep Hoa, Bengaluru's to Dodballapur.
- **Connecting passengers can't be taken out yet.** FR24 counts flights, not where people end their trip. At country
  level it shows (Qatar, Panama, UAE above). At an airport it doesn't: on air arrivals over the country's rate, Dallas
  (69k a day), Chicago, Atlanta, Denver and Charlotte rank among the world's top visitor places; leaving out the 50
  busiest airports instead drops Mallorca from 42k to 1.5k and Las Vegas and Orlando to 0. Ways out: a published
  connecting share for about 15 hubs (a hand table), or a signal with no transfers (part 3).

## 3. Tourist towns: added visitors

- **Form:** far destination weight `ta + kappa x V`, V a place's visitor arrivals a day over what its country's rate a
  resident gives (`max(0, arrivals - country's arrivals a resident x its people)`). kappa fitted so the term adds
  twice the visitors as legs (in and out): **kappa = 550** on air. Domestic trips move under 1% in the 23 countries
  checked.
- At kappa 550, on air: Hurghada's far pull x73 (today at most x1.45 from abroad), Sharm x143, Mallorca x20, Marrakesh
  x2.4 (today x1, not on the resort list), Paris x1.45, Madrid x1.08. Aruba is a country of one place: its visitors
  come through the border factor (US-Aruba 181), not this term.
- **Signal:** air arrivals per resident is the lead she gave; the catch is part 2's hubs. The other is OSM
  accommodation (tourism=hotel, guest_house, hostel, apartment, motel, camp_site; beds or rooms where tagged, else a
  count), read from the country extracts the way attractions_osm.py reads sights: no connecting passengers, every
  country. Not measured here (no extracts on hand). I would take OSM, with air as its check.
- **Her T-6732 call:** big-city pull dropped as having no evidence. This term gives tourist cities extra far pull on
  evidence (Paris x1.45, London, Istanbul, Dubai, Bangkok on the air signal). Hers to accept.
- FR24's terms allow derived aggregates with credit; a visitors figure a place is one.

## 4. What stays for T-6818

This task sets how many trips cross each border and how a country's far trips favour its tourist places. T-6818
(thinking stage) would set which city pairs carry them in the flying range, from flights over the catchments of part
2, inside this task's country-pair totals. What is left for it, after this plan: Paris-Marrakesh 953 a day against
3,214 by air, though France-Morocco as a whole is above its figure (45k legs a day against s x GTMD 35k): the game
spreads a border's trips over every place by distance, while real far trips bunch on the big cities and airports.
7,470 cross-border flight pairs stay under their air count. London-Paris (below) is the same shape.

## The expected effect

Legs abroad a resident a day, field level (unzoned cells in); domestic is before the levels refit. Factors as part 1
(with Germany's Eurostat row only: other European land borders take GTMD x 0.087, Germany's land-border median, as a
stand-in, so European rows will move once the full table is in); visitors on air, every airport (hubs included).

| Country | Today | After | x | GTMD (all visitors) | Domestic | Top destinations after |
|---|---|---|---|---|---|---|
| US | 0.00319 | 0.00445 | 1.39 | 0.00268 | +1% | CA 13%, MX 9%, GB 5% |
| Japan | 0.00592 | 0.00335 | 0.57 | 0.00120 | -3% | KR 17%, US 11%, CN 10% |
| Britain | 0.01140 | 0.02466 | 2.16 | 0.00967 | +3% | ES 17%, FR 11%, NL 6% |
| France | 0.02569 | 0.01164 | 0.45 | 0.01039 | +10% | GB 7%, MA 6%, AT 5% |
| Germany | 0.02015 | 0.02202 | 1.09 | 0.03820 | +7% | AT 10%, IT 9%, ES 9% |
| Netherlands | 0.03857 | 0.05366 | 1.39 | 0.05387 | +14% | AT 15%, DE 13%, FR 10% |
| Austria | 0.05630 | 0.02873 | 0.51 | 0.05461 | +27% | CZ 17%, HR 11%, DE 7% |
| China | 0.00035 | 0.00077 | 2.17 | 0.00061 | -3% | TH 14%, JP 13%, KR 8% |
| India | 0.00010 | 0.00032 | 3.06 | 0.00011 | -8% | AE 18%, TH 7%, SA 6% |
| Brazil | 0.00083 | 0.00064 | 0.77 | 0.00038 | -7% | US 22%, IT 9%, CL 7% |
| Mexico | 0.00245 | 0.00271 | 1.11 | 0.00162 | -11% | US 82% |
| Canada | 0.01359 | 0.01466 | 1.08 | 0.00770 | -4% | US 55%, MX 5% |
| Korea | 0.01094 | 0.01050 | 0.96 | 0.00374 | -1% | JP 22%, CN 12%, VN 12% |
| Egypt | 0.00373 | 0.00130 | 0.35 | 0.00068 | -8% | SA 9%, KW 9%, AE 8% |
| Morocco | 0.00155 | 0.00298 | 1.93 | 0.00110 | -11% | FR 10%, DE 9%, NL 8% |
| Pakistan | 0.00021 | 0.00089 | 4.23 | 0.00011 | -20% | RU 15%, SA 14% |
| Singapore | 0.13852 | 0.03200 | 0.23 | 0.01907 | 0% | MY 28%, ID 15%, TH 12% |
| World legs a day | 25.7M | 25.7M | | 21.4M (overnight-ish targets 9.4M) | | |

Pakistan's 4x is its defaults (Russia 15%: GTMD has no Pakistan-Russia figure, and Russia is big on the field);
Germany stays under GTMD because GTMD's German land-border cells are mostly same-day.

Flight-pair verdicts (the explorer's own rule: model against FR24 / 1.3 as a floor, its nearest-place mapping):

| | past | near | ok |
|---|---|---|---|
| All 17,113 flight pairs, today | 11,248 | 580 | 5,285 |
| After | 10,835 | 889 | 5,389 |
| The 9,868 across a border, today | 8,083 | 241 | 1,544 |
| After | 7,470 | 442 | 1,956 |

Named pairs, average day both ways (real air, explorer mapping; catchments in brackets):

| Pair | Real | Today | After |
|---|---|---|---|
| Paris - Marrakesh | 3,214 (3,437) | 103 (174) | 953 (1,404) |
| Madrid - Hurghada | 44 | 1 | 7 |
| New York - Aruba | 1,510 | 17 (33) | 959 (973) |
| Lahore - Riyadh | 745 | 139 (210) | 1,048 (1,546) |
| London - Paris | 2,184 air; 28,091 rail + air (survey floor) | 31,795 | **18,191** |

**London-Paris falls under its survey floor** (Britain to France is fitted to GTMD, 13.0M visits, and the game spreads
them over every pair). Fix in the fit: the six international survey floors (London-Paris, Paris-Brussels,
Amsterdam-Brussels, Madrid-Lisbon air, Copenhagen-Stockholm air, Singapore-Kuala Lumpur air) raise their border's
factor until met (Britain-France about x1.55). Madrid-Hurghada stays low because Spain-Egypt is small in GTMD
(0.10M visits a year) and Hurghada's share of it is small.

## The build (after her yes)

| Where | What |
|---|---|
| `pipeline/border_fit.py` (new) | targets as part 1 (GTMD 2019 from data/raw/gtmd2, Eurostat tour_dem_ttw 2019 fetched once into data/raw, StatCan and INEGI as international rows in survey_targets.json, FR24 country pairs), unit terms from `Field.normalisers(by_country=True)` at b0, closed-form factors, s, survey pair floors; writes `border_factors` into longhaul.json |
| `pipeline/longhaul.json` | `border_factors` {"FR>MA": 4.8, ...}, `border_default` {origin: x}, `land_tie`, `border_norm` 0.26; drop `border_eps`, `open_area_border`, `border_floors` (`border` becomes `border_norm`) |
| `pipeline/borders.py` | `long_factor`, `long_pair_floor`, `long_floor_matrix` become one lookup; closed borders keep 0 in both trips and normalisers (today the normaliser still counts a closed border) |
| `pipeline/market_zones.py` | normalisers at b0; each zone's `dep` with the factors applied, from the by-country terms (fix 1 of T-6732 again: "elsewhere" stays right); visitors in the far weight; `cell_excess`, `PULL` go |
| `pipeline/market_pull.py`, `market_pull.json`, `market_resorts.json` | become the visitors table and kappa (or go, with a new `market_visitors.py`) |
| `sim/src/demand/intercity.rs`, `intercity/borders.rs`, `corridor_file.rs`, `market.rs`, `selection.rs`, `build.rs`, `api.rs`, `t4632.rs`, tests | `Rule` fields as above; `rule_b` reads the pair's factor; `pull_gamma_of` and `px` go, `ta` carries the visitors |
| `app/src/game/marketRule.ts`, `checks/t1148-market-rule.mjs` | the same in TypeScript, parity held |
| `pipeline/longtrip_fit.py`, `longhaul_fit.py`, `purpose_fit.py`, tests (`test_longtrip_fit.py`, `test_crossunit_borders.py`) | readers of the old border knobs |
| `tools/demandview/helper.py` | catchments for flight pairs (part 2) |
| docs | regional.md 5.1, demand-worldwide.md "The world market's long trips", demand-plain.md, data-register.md (GTMD, Eurostat, StatCan, INEGI cells), wiki/between-cities.md, DECISIONS.md (factor after normalisers; directed; land-border tie; s; visitors) |

Order: build in a tree -> unit tests and parity -> one market-only pass (normalisers at b0 and the visitors: about
1.5-2 h on 6 world cores, 2.3 h measured on 4, notes/T-5548-remaining-estimate.md) -> levels refit and border refit
on the pass's own terms (no second pass: factors apply after the normalisers) -> after-check.

**Done when** (on the pass's output): every fitted directed pair within 5% of s x its target and world legs abroad
within 2% of 25.7M; the US and Japan rows and Europe's pair within 3% after the levels refit (T-6732's items 1-2);
the six survey floors met; the visitors term adds 2 x visitors' arrivals in legs; cross-border flight pairs under
their air count at or below 7,470; nothing odd for a player (no country's domestic trips off more than 10% after the
refit; no place's far pull up except by its visitors).

Cost in landings: one build landing with its pass. Complexity: adds a 19,000-number table, a fit script, three
small sources and the visitors table; removes the income border rule, the open-area border, border floors and the
resort factor with its off list.

## For her

- The overall level: s = 2.7, so every country goes abroad about 2.7x its real rate (against GTMD: Japan 2.8x,
  today 4.9x; Britain 2.6x, today 1.2x). Fine, or lower?
- The visitors signal: OSM accommodation (my pick) or air with a hand list of hub connecting shares.
- Paris, London and other tourist cities gain far pull from visitors (Paris x1.45): the evidence-based cousin of
  the big-city pull she dropped in T-6732.
- The Africa floor (0.1 x the origin's median): now or later.
