# T-3764 Sahel batch: plan for Libya, Senegal, The Gambia, Cape Verde, Guinea-Bissau, Guinea, Mauritania, Mali

Planned 2026-12-24 by agent sahel-plan. Nothing is built and no live file was changed. Kit (scripts, downloads, dry plans, pictures):
`C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t3764-sahel\`.

**Decided 2026-12-24 by the world-data orchestrator**: all four hand edits are in; Libya and Mali zoned whole; Western Sahara stays as it is;
refugees as the census counts them; Guinea joins; everything builds in one go after 4 January. Realms follow Anita's map of 12-24. Cape Verde
was added because she linked it to Senegal. **Total: 73 rows, about 75.7M people** (55 rows in the first dry plans, +3 from the hand edits,
+13 Guinea, +2 Cape Verde).

## Blocker: GHSL's server is closed until 4 January 2027
- Every tile URL on jeodpp.jrc.ec.europa.eu redirects to a "temporarily unavailable" page (until 3 January inclusive). On the last try, on
  12-24, there was no answer at all.
- Missing on disk: tiles R8_C17 and R8_C18 of all five products (POP E2020, BUILT_V, BUILT_V NRES, BUILT_S NRES, BUILT_S), about lat 8-16.3 N:
  Senegal, The Gambia, Guinea-Bissau, Guinea, south Mali and south Mauritania. Also R9_C18 (Guinea south of about 8.1 N: Nzerekore, Yomou,
  Lola), and R7_C16 and R8_C16 (Cape Verde). Six tiles of each product in all. Also BUILT_S (total) R7_C18 to C21, which is wanted south of about 24.6 N.
- Only Libya has its people and jobs tiles. All of Libya but the south of Sabha's zone lies in row R6, which is complete.
- **Hazard**: `tier0._tile_path` does not check what it receives. A redirect that ends in a 200 page is saved as a tile .zip in the live cache
  and stays there. Don't start these rows before the server is back; check the first tile with `zipfile.is_zipfile`. A fix worth a task:
  the same zip check `admin_totals.source_path` already has.
- All eight build after 4 January, with one join.

## Rows (73 with the hand edits; the table is the dry plan before them)
| Country | Rows | People | Biggest | Smallest | Left out as dead space |
|---|---|---|---|---|---|
| Libya | Tripoli + 10 zones | 6.85M | Tripoli 1.51M | Nalut (Ghadamis) 0.12M | 3 districts, 150,926: Jufra 63,483, Kufra 58,970, Ghat 28,473 |
| Senegal | Dakar, Touba + 10 zones | 18.24M | Dakar 4.02M | Fatick (Toubakouta) 0.79M | none |
| The Gambia | Serrekunda + 1 zone | 2.78M | Serrekunda 1.70M | Basse 1.08M | none dead, but 5 Banjul wards are in no row (hand edit 1) |
| Guinea-Bissau | 2 zones, no metro | 2.25M | Bissau 1.63M | Gabu 0.62M | none |
| Mauritania | Nouakchott + 8 zones | 4.97M | Nouakchott 1.69M | Bassikounou 0.14M | 11 moughataas, 191,860: Zouerate 64,190, Atar 47,319, Akjoujt 23,544 and others |
| Mali | Bamako + 18 zones | 23.15M | Bamako 5.48M | Menaka 0.30M | 11 communes, 179,068: Salam 92,695 (all the far north), Kidal 26,167 and others |
| Guinea | Coyah (Conakry) + 12 zones | 16.61M in the plan, 17.52M by the census | Conakry 3.29M in the plan, 4.20M by the census | Forecariah 0.41M | none |
| Cape Verde | 7 by the rules, 2 by hand (below) | 0.49M | Praia 0.32M | Mindelo 0.17M | none once regrouped |

Metro rows' people were counted on GHSL when first planned, so Dakar's, Serrekunda's and Conakry's are not the census's; the build's will be.
Final files: `plans\dry3_ly.json` (LY), `dry2a.json` (SN GM GW; its Libya is a rejected trial), `dry_ml.json` (MR; its Mali is a rejected trial),
`dry2b.json` (ML; its Mauritania is a rejected trial). Pictures: `pics\<plan>_<ISO>.png`, all but Mauritania in `pics\montage.png`.
Second pass: `dry_gn.json` (GN), `dry_cv.json` (CV). They were run apart, so ids clash between files; the real dry run takes all eight in one call.

How it was run: `dry.py` calls `plan_zones(..., out_path)` with the rules below added in memory (`rules.py`), geoBoundaries' files and caches
kept in the kit, and a hook that refuses Python writes outside the kit. The documented command would have written caches (and Guinea-Bissau's
files) into `data/raw/worldplan/geoboundaries`, and without tracked rules it can't show these zones. A dry run of all eight takes 30-45 minutes.
`checks/country_preflight.py` says "reads only" but refreshes `data/work/pack_boxes.json`; it was pointed at a copy.

Preflight on the first six: one flag (Guinea has two, see "Guinea"). Menaka and Inekar each hold their people on one 1 km pixel (21,075 and 35,127 after scaling). Menaka region was counted
(September 2022, 318,876), so the total stands; relax it. The preflight does not catch the origins and the Banjul gap below.

## Population: source per country
Compared by unit with GHS-POP E2025 at 1 km (the planner's grid), because the E2020 tiles are missing. Tables: `tables\cmp_<cc>.csv`.
"Misplaced" is the share of people in the wrong unit once the national totals are made equal.

| | Source | Units | GHSL/source | Misplaced | Decision |
|---|---|---|---|---|---|
| LY | Bureau of Statistics 2020 estimate, Libyans only, 6,872,674; its 2024 yearbook has 7,384,208 in the same proportions | 22 districts | 1.02 | 2.5% | D: GHSL as it is. Benghazi reads 1.22, all others 0.96-1.06 |
| SN | Census (RGPH-5) 2023, 18,126,390 | 46 departements | 1.02 | 4.9% | C: scale. Rufisque 0.61, Keur Massar 0.86, Pikine 1.35, Ziguinchor 1.26 |
| GM | Census 2024, preliminary, 2,422,712 | 8 local government areas | 1.20 | 4.3% | C: scale. Kanifing 1.52 |
| GW | INE projection for 2025 on the 2009 census, 1,852,784 | 9 regions | 1.18 | 4.2% | D. No census since 2009; the UN has 2.25M for 2025, as GHSL's 2.18M |
| MR | Census (RGPH-5) 2023, 4,927,532 | 63 moughataas | 1.04 | 14.4% | C: scale. Inside Nouakchott, Tevragh Zeina 5.3, Ksar 3.1, El Mina 0.40, Dar Naim 0.41 |
| GN | Census (RGPH-4) 2025, preliminary, 17,521,167 | 33 prefectures and Conakry | 0.85 | 8.9% | C: scale. Yomou 0.57, Conakry 0.62, Mandiana 0.68; Dubreka 1.44, Coyah 1.62 |
| CV | Census (RGPH-5) 2021, INE, 491,233 | 22 concelhos | 1.16 | 41% | C: scale, and it can't be skipped: GHSL puts Praia's people in the hills. See "Cape Verde" |
| ML | INSTAT 2023-07-01 on the 2022 census (RGPH5), 23,143,455 | 160 cercles | 1.07 | 6.8% | C: scale. Kidal 2.5, Menaka 0.35, Sikasso region 1.22 |

Weak spots:
- **Libya**: no census since 2006, non-Libyans (about 0.8-0.9M) not in the source, and only 22 districts, from Natural Earth. HDX lists a
  "Libya - Admin Level 3" set of about 100 municipalities (2015-2017); not opened.
- **Mali**: the 2022 census estimates 941,335 people in areas it could not reach (48 communes). COD-AB's cercle codes differ from
  citypopulation.de's, so the join is by name inside each region (whose codes agree). One pair is by elimination and unchecked: Soumpi with Niafunke.
- **Guinea**: the 2025 census is preliminary and its growth since 2014 is very uneven: Siguiri 687,002 to 1,718,147 (x2.5), Mandiana x2.4, Conakry
  x1.8, but Pita x1.03. Gold mining explains some of Siguiri's. The World Bank still has 15.1M for 2025, from before this census. Taken as published.
  Names in the census table and COD-AB pair one to one for all 34.
- **The Gambia**: 2024 figures exist only by local government area; districts are 2013.
- **Senegal**: the 2023 commune list on ansd.sn could not be fetched (see "Not fetched").
- The figures for Senegal, Mauritania and Mali were read off citypopulation.de and the census PDFs. The UN's COD-PS files are not used: Senegal's
  and Mali's are projections from the 2013 and 2009 censuses.
- HDX reissued COD-AB on 2026-12-18 with new p-codes (`LBY.001.002`; the old ones are in `srcid`). Use the copies in religiondots/data/raw through
  `mirror`. Any existing config whose COD-AB file is fetched again would lose its join.

## National figures (World Bank unless said)
| | Workers a resident, 2025 | Under 15 | Tertiary share the build would read | Vulnerable | Farm | Income in countryIncome.json |
|---|---|---|---|---|---|---|
| LY | 0.285 | 26.8% | none since 2003 | 21.6% | 10.0% | 14,118 |
| SN | 0.315 | 37.7% | 0.0119 (2019) | 63.0% | 29.6% | 4,669 |
| GM | 0.267 | 39.7% | 0.0024 (2012) | 63.5% | 27.6% | 3,167 |
| GW | 0.389 | 38.3% | none since 2006 | 74.9% | 61.1% | 2,814 |
| GN | 0.297 | 40.5% | 0.0103 (2014) | 79.2% | 47.4% | 4,217 |
| CV | 0.378 | 24.7% | 0.0227 (2018) | 34.3% | 9.2% | 10,396 |
| MR | **0.211** | 42.4% | 0.0052 (2019) | 53.3% | 32.1% | 6,559 |
| ML | 0.353 | 45.8% | 0.0045 (2015) | 75.8% | 63.0% | 2,993 |

- Mauritania is under the 0.25 bar: relax `jobs_per_resident` on its rows beforehand, as Afghanistan's.
- `NATIONAL_TERTIARY` entries to add:
  - LY 456,472 / 7,381,023 = 0.0618, 2023-24. Bureau of Statistics yearbook 2024: 404,970 in public universities and academies, 51,502 continuing
    in private ones. https://bsc.ly/wp-content/uploads/2026/05/%D8%A7%D9%84%D9%83%D8%AA%D8%A7%D8%A8-%D8%A7%D9%84%D8%A5%D8%AD%D8%B5%D8%A7%D8%A6%D9%8A-2024.pdf
  - GW 17,000 / 2,105,529 = 0.0081, 2022. The Portuguese-speaking countries' ARES study, which says "about 17,000" and that no recent official
    count exists. https://estudo-ares.cplp.org/sites/default/files/Relatorio_Fase%201_Guin%C3%A9-Bissau_0.pdf
  - GN 87,729 / 13,710,513 = 0.0064, 2021. UNESCO UIS, indicator 25053; the World Bank stops at 2014. Population is the World Bank's for 2021.
  - GM 27,304 / 2,759,988 = 0.0099, 2024. UNESCO UIS, indicator 25053; the World Bank stops at 2012.
- `hospital_beds.json`, `fareBits.json`, `holidays.json`, `continents.json` and `countryIncome.json` already hold all eight.

## Edits to make (text only, none applied)

`pipeline/country_rules.py`, `ZONE_RULES` (these gave the dry plan above):

```python
"LBY": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000), "reach_from_people": True, "join_km": 150.0,
        "fua_whole": 300_000, "plan_units": True, "task": "T-3764"},
"MRT": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000), "reach_from_people": True, "join_km": 150.0,
        "fua_whole": 300_000, "plan_units": True, "module": "admin_totals", "task": "T-3764"},
"MLI": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000), "reach_from_people": True, "join_km": 150.0,
        "fua_whole": 300_000, "group_level": 1, "plan_units": True, "module": "admin_totals", "task": "T-3764"},
"SEN": {"min_density": 0.0, "contiguous": True, "plan_units": True, "module": "admin_totals", "task": "T-3764"},
"GMB": {"min_density": 0.0, "contiguous": True, "plan_units": True, "module": "admin_totals", "task": "T-3764"},
"GIN": {"min_density": 0.0, "contiguous": True, "group_level": 1, "plan_units": True, "module": "admin_totals", "task": "T-3764"},
"CPV": {"min_density": 0.0, "contiguous": True, "module": "admin_totals", "task": "T-3764"},   # no metro row, so no plan_units
"GNB": {"min_density": 0.0, "contiguous": True, "task": "T-3764"},
```

`ARCHETYPE`: SEN, GMB, MRT, MLI, GIN and CPV `("C", "admin_totals")`. The metro rows dak, tob, ser, nou, bam and coy were planned before and carry
`module: None`: give them `admin_totals` and archetype C by hand under the plan lock. This matters most in Nouakchott and Conakry.

`ADMIN_TOTALS_CONFIGS`, one shape for SN, GM, MR, ML, GN and CV (polygons and totals are the same gpkg):

```python
"MR": {"source": "ANSADE, RGPH-5 2023 census by moughataa, on OCHA COD-AB moughataas",
       "polygons": {"file": "MR/mr_units.gpkg", "made_by": "tools/country/<new script>.py MR", "layer": "units", "code": "code", "name": "name"},
       "totals":   {"file": "MR/mr_units.gpkg", "made_by": "tools/country/<new script>.py MR", "layer": "units", "code": "code", "pop": "pop"},
       "parent": None, "national_total": (4_927_532, 0.0001), "mode": "factor"},
```

National totals: SN 18,126,390, GM 2,422,712, ML 23,143,455, GN 17,521,167, CV 491,233. The six files are in the kit's `units\`, made by `mkunits.py`, `compare.py` and `mkcv.py`;
the build needs a tracked script that makes them.

Why these rules (choices, not data):
- **Mali `group_level` 1** (communes grouped by the 50 old cercles). Without it: 21 zones that cut across cercles, led by villages
  (Kirane Kaniaga, Duguwolowula). With it: 18 zones on cercle lines with town names.
- **Guinea `group_level` 1** (sous-prefectures grouped by prefecture), as Mali: the census is by prefecture, so no zone cuts a counted unit.
  Conakry's row grows to 16 units: Conakry, Coyah and Dubreka's prefectures but for a few edges.
- **Reach of 50,000 people instead of 100,000 was tried and rejected.** Libya: Kufra, about 700 km away, joined Ajdabiya's zone. Mauritania:
  Zouerate, Atar and seven more made one zone across the whole north.
- **`fua_whole` 300,000**: Afghanistan's figure; the cities are of similar size.

`pipeline/borders.json`:
- `commute_reach_km`, all guesses (no commuting data found for any): SN GM GW MR ML GN CV 5, as Nigeria, Algeria and Morocco; LY 7, as Iraq
  (a car country, and her figure where there is no data).
- `vulnerable_at_home` 0.5 for all eight (each is at or over the 7% farm and family bar).
- `national`: DZ|LY 0, a judgement: the Debdeb-Ghadames crossing has mostly been shut since 2014, not checked in a source. Everything else keeps
  0.05. DZ|ML, DZ|MR and MA|MR have next to no one on either side, so their factor moves nothing. GM|SN at 0.05 is a guess that may be low.
  GN|SN, GN|GW and GN|ML also keep 0.05.

`app/src/game/realms.json`, after Anita's map of 12-24. Names are working names she has not seen. For this batch:

```json
{"id": "libya", "name": "Libya", "countries": ["LY"]},
{"id": "mauritania", "name": "Mauritania", "countries": ["MR"]},
{"id": "senegal", "name": "Senegal, Gambia and Cape Verde", "countries": ["SN", "GM", "CV"]},
{"id": "guinea", "name": "Guinea and Guinea-Bissau", "countries": ["GN", "GW"]},
{"id": "mali", "name": "Mali", "countries": ["ML"]},
```

Later, as countries are built (ids stay, so nothing moves for a player):
- `guinea` adds SL and LR and becomes "Guinea, Sierra Leone and Liberia"
- `mali` adds BF and becomes "Mali and Burkina Faso"
- new: `ivory-coast` "Ivory Coast" [CI]; `ghana` "Ghana, Togo and Benin" [GH TG BJ]; `niger` "Niger" [NE]
- `nigeria` [NG] stays as it is

Landmass: nothing to set. Seven are on Africa's main land (the Bijagos islands are off it, inside Bissau's zone). Cape Verde is all islands:
no shipped neighbour and no road between islands.

`zone_name()` could drop " Commune" (MLI) and "Setor de " (GNB). `zone-names.json` and origins, by the row's name in the dry plan. Every origin in
the batch was checked against GeoNames' country files (2026-12-24, `origins.py`) and against the people on GHSL's 1 km grid. **24 are in the wrong
town and move** (lon, lat):

| Dry plan | Name | Origin to | Where the plan had it |
|---|---|---|---|
| LY Al Zawiyah | Zawiya | 12.7278, 32.7522 | 36 km east, Tripoli's western suburbs |
| LY Misrata | Misrata | 15.0925, 32.3753 | 84 km west, in Khoms. Missed in the first pass |
| LY Ghadamis | Nalut | 10.9812, 31.8685 | 39 km off |
| SN Kolda | Kolda | -14.9413, 12.8939 | 94 km off, in Velingara |
| SN Toubakouta | Fatick | -16.4051, 14.3324 | 81 km off |
| MR Amourj | Nema | -7.2565, 16.6170 | 123 km off |
| MR Tintane | Aioun el Atrous | -9.6149, 16.6614 | 154 km off |
| MR R'Kiz | Rosso | -15.8050, 16.5138 | 75 km off |
| MR Basseknou | Bassikounou | -5.9460, 15.8665 | 57 km off, in Vassala |
| ML Segou | Segou | -6.2595, 13.4403 | 74 km off |
| ML Yanfolila | Bougouni | -7.4832, 11.4177 | 78 km off |
| ML Gao | Gao | -0.0447, 16.2717 | 122 km off |
| ML Menaka | Menaka | 2.3961, 15.9199 | 138 km off, nobody there |
| ML Diema | Nioro du Sahel (the zone's biggest town) | -9.5936, 15.2307 | 33 km off |
| ML Kita | Kita | -9.4882, 13.0389 | 30 km off |
| ML Dioila | Dioila | -6.8031, 12.4873 | 36 km off |
| ML Nara | Nara | -7.2899, 15.1693 | 45 km off |
| GN Siguiri | Siguiri | -9.1685, 11.4228 | 25 km off |
| GN Nzerekore | Nzerekore | -8.8179, 7.7562 | 139 km off, near Beyla |
| GN Kissidougou | Kissidougou | -10.0999, 9.1848 | 99 km off, in Macenta |
| GN Kamsar | Kamsar | -14.5483, 10.6548 (densest 1 km; GeoNames' point is 7 km west, in the port) | 94 km off, in Sangaredi |
| GN Kindia | Kindia | -12.8658, 10.0569 | 53 km off |
| GN Mandiana | Mandiana | -8.6941, 10.6258 | 52 km off |
| GN Forecariah | Forecariah | -13.0881, 9.4306 | 26 km off, in Maferinya |

New rows from the hand edits: Thies -16.9260, 14.7894; Zouerate -12.4713, 22.7354; Farafenni -15.6000, 13.5667; Praia -23.5125, 14.9315;
Mindelo -24.9804, 16.8901.

Names only, origin stays: LY Mizdah Gharyan, Al Butnan Tobruk, Surt Sirte; SN M'bour Mbour, Ogo Matam, Gniby Kaffrine; GW Bissau Autonomous Sector
Bissau, Setor de Gabv Gabu; GN Coyah **Conakry**. All other origins are within 3 km of the town, except four on the densest suburb, which
stay: Dakar 9 km, Conakry 11 km, Mopti 10 km (Sevare), Nouakchott 6 km. Matam's is 9 km off, in Ourossogui, the bigger town.

Hand edits after the real dry run (1-4 decided 12-24; 5 goes with adding Cape Verde):
1. **Banjul into Serrekunda.** Five of its wards are in no row (New Town East, Box Bar, Crab Island, Half Die, Jollof Town: too small to
   hold a 1 km pixel) and the other three joined the upriver zone across the water. All eight belong in `ser` (26,461 people in Banjul).
2. **Senegal's Mbour zone** holds 3.15M in two separate cities. Split off Mbour's departement (0.94M) and name the rest Thies.
3. **Zouerate as a zone of its own** (one moughataa, 698 km2, 62,380 people in 2023): the inland end of the iron ore railway to
   Nouadhibou, the region's best-known line. Without it that line has no inland end in the game.
4. **The Gambia upriver** is one zone 306 km long in 5 pieces. Split it at the last join: Farafenni 0.54M and Basse with Bansang 0.55M.
5. **Cape Verde in two**: its 7 dry-plan rows and 3 dead units become Praia and Mindelo (see "Cape Verde").

## Decided, and checks that go with it
- **Libya's two governments, Mali's armed groups**: both countries zoned whole, as Afghanistan and Syria. Kidal and Taoudenni fall out for lack of
  people.
- **Refugees**: as the census counts them. About 41,200 in the Mbera camp (UNHCR had 118,476 at the end of 2023) are residents of Bassikounou's zone.
  The census has 79,508 people in Vassala commune and 21,252 in Bassikounou's; the zone keeps the district seat's name.
- **Western Sahara**: stays as it is, all in Morocco's packs.
- **Nouadhibou's outline against Morocco's `oue`, checked on paper** (`nouadhibou.py`): it holds. `oue` takes 136 km2 with about 1,200 people:
  La Guera's side of the peninsula (50 km2, nearly all the people) and strips along the northern border. Nouadhibou keeps one piece of
  15,619 km2 with the town, Cansado and the ore port, about 197,000 people. Four slivers are left on the Atlantic side, 3.7 km2 in all with
  nobody: they are what the planner's "cut in pieces by a pack" means. Drop them; no regroup is needed. Zouerate's zone gives up empty desert only.
- Tunisia's `xan` overlaps Libya the same way (1,100 km2, about 440 people).
- **Libya's Sabha zone** is 429,000 km2, 969 by 855 km. Shipped packs with bigger boxes exist (Dammam, Tamanghasset), so it is allowed.

## Build and join
- **Download**: libya 76.8, senegal-and-gambia 105.9, guinea-bissau 11.2, mauritania 31.2, mali 174.2, guinea 118.7, cape-verde 11.7 MB: 530 MB,
  about 1.2 GB with caches. GHSL tiles under 150 MB. Nothing over 200 MB.
- **Build**: 73 rows. Batch 3 took 10 core-minutes a row (35 rows, 70 min on 5 cores); North Africa 4. On 6 cores: 50-120 minutes.
- **Join**: the eight countries are solved, one unit each. No shipped pack is solved again. These 13 lie within 150 km and are held fixed, though
  cross-border pairs rewrite their files: Morocco `lau oue gem trt`, Algeria `tmn ele adx tif`, Tunisia `xan xap xax`, Egypt `adk msr`.
  Senegal, The Gambia, Guinea-Bissau, Guinea and Cape Verde have no shipped neighbour.
- **Backup before the join**: every pack of MA DZ TN EG (39 + 55 + 16 + 73 = 183), about 1 GB going by North Africa's 1.37 GB for 247.
- **Join time**: 70-110 minutes on 7-8 cores, a guess. North Africa's took 61, batch 3's 98; most of it is the register and drives steps, which
  grow with the world.
- **Disk**: 4-6 GB in all. C: had 102 GB free (90% full).

## Guinea
13 rows. Census people: Conakry (with Coyah and Dubreka) 4.20M, Siguiri 1.72M, Nzerekore 1.70M, Kankan 1.59M, Labe 1.24M, Kissidougou 1.20M,
Kamsar 1.19M, Faranah 1.13M, Kindia 1.03M, Mamou 0.87M, Mandiana 0.80M, Gaoual 0.44M, Forecariah 0.41M. Nothing left out. Picture:
`pics\dry_gn_GIN.png`.
- No hand edit. Gaoual and Forecariah stay under the floor: the planner found no join that makes a compact zone.
- Kamsar's zone holds the whole bauxite railway (Kamsar, Boke, Sangaredi) and Fria.
- Preflight: 2 phantom flags, single dense pixels in Siguiri's zone (Kintinian, Franwalia) and Mandiana's (Kinieran). These are gold-mining places
  and the prefectures' totals come from the census. Relax both.
- Sources: https://www.citypopulation.de/en/guinea/admin/ (census figures); polygons `religiondots/data/raw/gn/gin_admin_boundaries.shp.zip`
  (OCHA COD-AB, admin 2).

## Cape Verde
Worth adding: 2 rows, 11.7 MB of map data, one more country in the join. Needs tiles R7_C16 and R8_C16.
- **Two zones, the country's own two island groups.** Praia, the leeward islands (Santiago, Fogo, Maio, Brava), 319,719. Mindelo, the windward
  islands (Sao Vicente, Santo Antao, Sao Nicolau, Sal, Boa Vista), 171,514.
- By the rules it comes out as 7 zones, five of them under 50,000 people, with Maio and Brava dead. One zone would be 290 by 270 km, with
  Praia to Mindelo (about 270 km, a flight) inside it. In two, the short ferry between Mindelo and Santo Antao stays inside a zone and the
  long hops between groups are trips between zones. Sal to Mindelo is also a flight, but Sal and Boa Vista alone are 46,413, under the 50,000 floor.
- The planner has no rule for this (geoBoundaries' first level is the concelho, not the group), so regroup by hand at the plan edit.
- **GHSL has Praia's people in the wrong place**: 14,876 in Praia (census 145,378) and 164,946 in Sao Lourenco dos Orgaos, a hill district with
  6,328. The census polygons are right: GeoNames' towns fall in the districts they should. So `admin_totals` by concelho is
  a must. Two things to look at in the build: whether the people inside Praia, scaled up 10 times, sit on its built land; and GHSL's city list, whose
  161,477-person centre "Joao Teves" is really Praia, so no place label or city figure should be taken from it.
- Sources: INE's 2021 census by concelho and COD-AB polygons, both in `religiondots/data/geo/cv/cv_concelhos.gpkg` (record:
  religiondots/sources/cv.md).

## Still guesses
Commute reach 5 (7 in Libya) and the 0.05 border factors; DZ|LY shut; Mali's Soumpi and Niafunke pair; Guinea-Bissau's population (no census since
2009); Guinea's preliminary census; the build and join times.

## Not fetched
- https://www.ansd.sn/donnees-recensements?field_liste_annee_value=2023 (2023 census localities; certificate not accepted by curl, not bypassed)
- https://www.ansd.sn/sites/default/files/2026-11/BASE%20SYSCOL_COMMUNES_19112024_decret_N2021_689_N2021_855.xlsx (the same)
- instat-mali.org's `repvil-rgph5_rgph.pdf` (Mali's 2022 village list): 404

Other sources: Senegal RGPH-5 report, Mauritania RGPH-5 theme 1 (table A.1.4), Mali RGPH5 report on state and structure, The Gambia's 2024
preliminary report, INE Guinea-Bissau projections 2014-2063, https://www.citypopulation.de (admin pages for SN GM MR ML GN), GeoNames country files (LY SN GM GW MR ML GN CV), World Bank API,
UNESCO UIS API, OCHA COD-AB (HDX), geoBoundaries gbOpen, Geofabrik.
