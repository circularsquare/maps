# T-3764 Sahel batch: plan for Libya, Senegal, The Gambia, Guinea-Bissau, Mauritania, Mali

Planned 2026-12-24 by agent sahel-plan. Nothing is built and no live file was changed. Kit (scripts, downloads, dry plans, pictures):
`C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t3764-sahel\`. Not planned here: Guinea (see "Guinea").

## Blocker: GHSL's server is closed until 4 January 2027
- Every tile URL on jeodpp.jrc.ec.europa.eu redirects to a "temporarily unavailable" page (until 3 January inclusive). On the last try, on
  12-24, there was no answer at all.
- Missing on disk: tiles R8_C17 and R8_C18 of all five products (POP E2020, BUILT_V, BUILT_V NRES, BUILT_S NRES, BUILT_S), about lat 8-16.3 N:
  Senegal, The Gambia, Guinea-Bissau, south Mali and south Mauritania. Also BUILT_S (total) R7_C18 to C21, which is wanted south of about 24.6 N.
- Only Libya has its people and jobs tiles. All of Libya but the south of Sabha's zone lies in row R6, which is complete.
- **Hazard**: `tier0._tile_path` does not check what it receives. A redirect that ends in a 200 page is saved as a tile .zip in the live cache
  and stays there. Don't start these rows before the server is back; check the first tile with `zipfile.is_zipfile`. A fix worth a task:
  the same zip check `admin_totals.source_path` already has.
- Recommended: build all six after 4 January with one join. Libya alone could go now, at the cost of a second join of the same neighbours.

## Rows in the dry plan (55, about 58 after the hand edits below)
| Country | Rows | People | Biggest | Smallest | Left out as dead space |
|---|---|---|---|---|---|
| Libya | Tripoli + 10 zones | 6.85M | Tripoli 1.51M | Nalut (Ghadamis) 0.12M | 3 districts, 150,926: Jufra 63,483, Kufra 58,970, Ghat 28,473 |
| Senegal | Dakar, Touba + 10 zones | 18.24M | Dakar 4.02M | Fatick (Toubakouta) 0.79M | none |
| The Gambia | Serrekunda + 1 zone | 2.78M | Serrekunda 1.70M | Basse 1.08M | none dead, but 5 Banjul wards are in no row (hand edit 1) |
| Guinea-Bissau | 2 zones, no metro | 2.25M | Bissau 1.63M | Gabu 0.62M | none |
| Mauritania | Nouakchott + 8 zones | 4.97M | Nouakchott 1.69M | Bassikounou 0.14M | 11 moughataas, 191,860: Zouerate 64,190, Atar 47,319, Akjoujt 23,544 and others |
| Mali | Bamako + 18 zones | 23.15M | Bamako 5.48M | Menaka 0.30M | 11 communes, 179,068: Salam 92,695 (all the far north), Kidal 26,167 and others |

Metro rows' people were counted on GHSL when first planned, so Dakar's and Serrekunda's are not the census's.
Final files: `plans\dry3_ly.json` (LY), `dry2a.json` (SN GM GW; its Libya is a rejected trial), `dry_ml.json` (MR; its Mali is a rejected trial),
`dry2b.json` (ML; its Mauritania is a rejected trial). Pictures: `pics\<plan>_<ISO>.png`, all but Mauritania in `pics\montage.png`.
They were run apart, so ids clash between files; the real dry run takes all six in one call.

How it was run: `dry.py` calls `plan_zones(..., out_path)` with the rules below added in memory (`rules.py`), geoBoundaries' files and caches
kept in the kit, and a hook that refuses Python writes outside the kit. The documented command would have written caches (and Guinea-Bissau's
files) into `data/raw/worldplan/geoboundaries`, and without tracked rules it can't show these zones. A dry run of all six takes about 25 minutes.
`checks/country_preflight.py` says "reads only" but refreshes `data/work/pack_boxes.json`; it was pointed at a copy.

Preflight: one flag. Menaka and Inekar each hold their people on one 1 km pixel (21,075 and 35,127 after scaling). Menaka region was counted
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
| ML | INSTAT 2023-07-01 on the 2022 census (RGPH5), 23,143,455 | 160 cercles | 1.07 | 6.8% | C: scale. Kidal 2.5, Menaka 0.35, Sikasso region 1.22 |

Weak spots:
- **Libya**: no census since 2006, non-Libyans (about 0.8-0.9M) not in the source, and only 22 districts, from Natural Earth. HDX lists a
  "Libya - Admin Level 3" set of about 100 municipalities (2015-2017); not opened.
- **Mali**: the 2022 census estimates 941,335 people in areas it could not reach (48 communes). COD-AB's cercle codes differ from
  citypopulation.de's, so the join is by name inside each region (whose codes agree). One pair is by elimination and unchecked: Soumpi with Niafunke.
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
| MR | **0.211** | 42.4% | 0.0052 (2019) | 53.3% | 32.1% | 6,559 |
| ML | 0.353 | 45.8% | 0.0045 (2015) | 75.8% | 63.0% | 2,993 |

- Mauritania is under the 0.25 bar: relax `jobs_per_resident` on its rows beforehand, as Afghanistan's.
- `NATIONAL_TERTIARY` entries to add:
  - LY 456,472 / 7,381,023 = 0.0618, 2023-24. Bureau of Statistics yearbook 2024: 404,970 in public universities and academies, 51,502 continuing
    in private ones. https://bsc.ly/wp-content/uploads/2026/05/%D8%A7%D9%84%D9%83%D8%AA%D8%A7%D8%A8-%D8%A7%D9%84%D8%A5%D8%AD%D8%B5%D8%A7%D8%A6%D9%8A-2024.pdf
  - GW 17,000 / 2,105,529 = 0.0081, 2022. The Portuguese-speaking countries' ARES study, which says "about 17,000" and that no recent official
    count exists. https://estudo-ares.cplp.org/sites/default/files/Relatorio_Fase%201_Guin%C3%A9-Bissau_0.pdf
  - GM 27,304 / 2,759,988 = 0.0099, 2024. UNESCO UIS, indicator 25053; the World Bank stops at 2012.
- `hospital_beds.json`, `fareBits.json`, `holidays.json`, `continents.json` and `countryIncome.json` already hold all six.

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
"GNB": {"min_density": 0.0, "contiguous": True, "task": "T-3764"},
```

`ARCHETYPE`: SEN, GMB, MRT and MLI `("C", "admin_totals")`. The metro rows dak, tob, ser, nou and bam were planned before and carry
`module: None`: give them `admin_totals` and archetype C by hand under the plan lock. This matters most in Nouakchott.

`ADMIN_TOTALS_CONFIGS`, one shape for SN, GM, MR and ML (polygons and totals are the same gpkg):

```python
"MR": {"source": "ANSADE, RGPH-5 2023 census by moughataa, on OCHA COD-AB moughataas",
       "polygons": {"file": "MR/mr_units.gpkg", "made_by": "tools/country/<new script>.py MR", "layer": "units", "code": "code", "name": "name"},
       "totals":   {"file": "MR/mr_units.gpkg", "made_by": "tools/country/<new script>.py MR", "layer": "units", "code": "code", "pop": "pop"},
       "parent": None, "national_total": (4_927_532, 0.0001), "mode": "factor"},
```

National totals: SN 18,126,390, GM 2,422,712, ML 23,143,455. The four files are in the kit's `units\`, made by `mkunits.py` and `compare.py`;
the build needs a tracked script that makes them.

Why these rules (choices, not data):
- **Mali `group_level` 1** (communes grouped by the 50 old cercles). Without it: 21 zones that cut across cercles, led by villages
  (Kirane Kaniaga, Duguwolowula). With it: 18 zones on cercle lines with town names.
- **Reach of 50,000 people instead of 100,000 was tried and rejected.** Libya: Kufra, about 700 km away, joined Ajdabiya's zone. Mauritania:
  Zouerate, Atar and seven more made one zone across the whole north.
- **`fua_whole` 300,000**: Afghanistan's figure; the cities are of similar size.

`pipeline/borders.json`:
- `commute_reach_km`, all guesses (no commuting data found for any): SN GM GW MR ML 5, as Nigeria, Algeria and Morocco; LY 7, as Iraq
  (a car country, and her figure where there is no data).
- `vulnerable_at_home` 0.5 for all six (each is at or over the 7% farm and family bar).
- `national`: DZ|LY 0, a judgement: the Debdeb-Ghadames crossing has mostly been shut since 2014, not checked in a source. Everything else keeps
  0.05. DZ|ML, DZ|MR and MA|MR have next to no one on either side, so their factor moves nothing. GM|SN at 0.05 is a guess that may be low.

`app/src/game/realms.json`: `libya` "Libya" [LY]; `west-africa` "Senegal, Mali and Mauritania" [SN GM GW MR ML]. A neutral name such as "West Sahel"
would let Guinea join later.

Landmass: nothing to set. All six are on Africa's main land; only the Bijagos islands are off it, inside Bissau's zone.

`zone_name()` could drop " Commune" (MLI) and "Setor de " (GNB). `zone-names.json` and origins, by the row's name in the dry plan:

| Dry plan | Name | Move origin to (lon, lat) |
|---|---|---|
| LY Al Zawiyah | Zawiya | 12.73, 32.76; it now sits in Tripoli's western suburbs |
| LY Mizdah / Al Butnan / Surt / Ghadamis | Gharyan / Tobruk / Sirte / Nalut | Nalut 10.98, 31.87 |
| SN M'bour / Ogo / Gniby / Toubakouta | Mbour / Matam / Kaffrine / Fatick | Fatick -16.41, 14.34 |
| SN Kolda | Kolda | -14.94, 12.89; it now sits in Velingara |
| GW Bissau Autonomous Sector / Setor de Gabv | Bissau / Gabu | |
| MR Amourj / Tintane / R'Kiz / Basseknou | Nema / Aioun el Atrous / Rosso / Bassikounou | Nema -7.25, 16.61; Aioun -9.61, 16.66; Rosso -15.80, 16.51; Bassikounou -5.95, 15.87 |
| ML Yanfolila | Bougouni | -7.48, 11.42 |
| ML Segou / Gao / Menaka | the same | Segou -6.27, 13.43; Gao -0.04, 16.27; Menaka 2.40, 15.92 |

Town coordinates are from memory: check each against the pack before moving an origin.

Hand edits after the real dry run, best first:
1. **Banjul into Serrekunda.** Five of its wards are in no row (New Town East, Box Bar, Crab Island, Half Die, Jollof Town: too small to
   hold a 1 km pixel) and the other three joined the upriver zone across the water. All eight belong in `ser` (26,461 people in Banjul).
2. **Senegal's Mbour zone** holds 3.15M in two separate cities. Split off Mbour's departement (0.94M) and name the rest Thies.
3. **Zouerate as a zone of its own** (one moughataa, 698 km2, 62,380 people in 2023): the inland end of the iron ore railway to
   Nouadhibou, the region's best-known line. Without it that line has no inland end in the game.
4. **The Gambia upriver** is one zone 306 km long in 5 pieces. Split it at the last join: Farafenni 0.54M and Basse with Bansang 0.55M.

## Decisions for the orchestrator or Anita
- **Libya's two governments, Mali's armed groups**: zone both countries whole, as Afghanistan and Syria. The house rule on de facto borders is
  about which country holds land; no other state holds any here. Kidal and Taoudenni fall out for lack of people.
- **Western Sahara**: nothing to decide again. Morocco's packs already hold it whole (Anita, 11-09). They overlap 1,900 km2 of Mauritania's
  border desert with about 800 people, on the Nouadhibou peninsula. The planner prints "cut in pieces by a pack" for Nouadhibou; look at that
  outline at its build. Tunisia's `xan` overlaps Libya the same way (1,100 km2, about 440 people).
- **Refugees**: Mauritania's census counts about 41,200 in the Mbera camp (UNHCR had 118,476 at the end of 2023), so Bassikounou's zone holds
  them as residents. Keep the census. Libya's non-Libyans: GHSL's total is about the 2020 count of Libyans alone; leave.
- **Libya's Sabha zone** is 429,000 km2, 969 by 855 km. Shipped packs with bigger boxes exist (Dammam, Tamanghasset), so it is allowed.

## Build and join
- **Download**: libya 76.8, senegal-and-gambia 105.9, guinea-bissau 11.2, mauritania 31.2, mali 174.2 MB: 399 MB, about 0.9 GB with caches.
  GHSL tiles under 100 MB. Nothing over 200 MB.
- **Build**: about 58 rows. Batch 3 took 10 core-minutes a row (35 rows, 70 min on 5 cores); North Africa 4. On 6 cores: 40-100 minutes.
- **Join**: the six countries are solved, one unit each. No shipped pack is solved again. These 13 lie within 150 km and are held fixed, though
  cross-border pairs rewrite their files: Morocco `lau oue gem trt`, Algeria `tmn ele adx tif`, Tunisia `xan xap xax`, Egypt `adk msr`.
  Senegal, The Gambia and Guinea-Bissau have no shipped neighbour.
- **Backup before the join**: every pack of MA DZ TN EG (39 + 55 + 16 + 73 = 183), about 1 GB going by North Africa's 1.37 GB for 247.
- **Join time**: 60-100 minutes on 7-8 cores. North Africa's took 61, batch 3's 98; most of it is the register and drives steps, which grow with
  the world.
- **Disk**: 3-5 GB in all. C: has 102 GB free (90% full).

## Guinea: yes, worth adding
- 33 prefectures and Conakry with a 2025 census (preliminary, 17,521,167 on citypopulation.de; not the 12.8M in the brief). Polygons are on disk
  in religiondots/data/raw/gn; extract 118.7 MB.
- It borders Senegal, Guinea-Bissau and Mali, so doing it later means joining those three again. GHSL reads 0.85 of the census and Conakry
  0.62, so it needs scaling. It also needs tiles R9_C17 and R9_C18.
- Best planned while the tile server is closed and built with this batch. A guess at its size: 12-15 rows.

## Not fetched
- https://www.ansd.sn/donnees-recensements?field_liste_annee_value=2023 (2023 census localities; certificate not accepted by curl, not bypassed)
- https://www.ansd.sn/sites/default/files/2026-11/BASE%20SYSCOL_COMMUNES_19112024_decret_N2021_689_N2021_855.xlsx (the same)
- instat-mali.org's `repvil-rgph5_rgph.pdf` (Mali's 2022 village list): 404

Other sources: Senegal RGPH-5 report, Mauritania RGPH-5 theme 1 (table A.1.4), Mali RGPH5 report on state and structure, The Gambia's 2024
preliminary report, INE Guinea-Bissau projections 2014-2063, https://www.citypopulation.de (admin pages for SN GM MR ML GN), World Bank API,
UNESCO UIS API, OCHA COD-AB (HDX), geoBoundaries gbOpen, Geofabrik.
