# T-3764 Himalaya batch: plan for Nepal and Bhutan (build next) and Sri Lanka (plan only)

Planned 2026-12-24 by agent himalaya-plan. Nothing is built and no live file was changed. Kit (scripts, downloads, dry plans, pictures):
`C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t3764-himalaya\`.

**Decided 2026-12-24 by the world-data orchestrator**: Bhutan is one zone. `IN|NP` commutes 0.07. No `border_floors` entry: longer trips between India and Nepal keep
today's income rule, since every change to trips abroad waits for Anita (T-6730). The Indian packs that hold Nepali and Bhutanese land are rebuilt later, as their own
task. The realm is written `"countries": ["NP", "BT"]`, since neither is split. Sri Lanka joins with the Africa batch after 4 January.

## Can it build now? GHSL tiles
Checked with a 30 km margin round each country, every zip tested (`logs\tilecheck.txt`):
- **Nepal and Bhutan: yes.** They need only R6_C26 and R6_C27, and all five E2020 products of both are on disk and whole.
- **Sri Lanka: no**, until the server is back (4 January 2027). R9_C27 (61,000 of its 110,000 km2 with the margin) lacks all five products; R8_C27 and R9_C26
  lack BUILT_S. Nothing may fetch a tile before then: `tier0._tile_path` saves whatever it receives (notes/T-3764-sahel.md, "Hazard").

## Rows in the dry plan
People are the census's, after the hand edits below. No density floor, so there is no dead space.

| | Rows | People | Biggest | Smallest | In no row |
|---|---|---|---|---|---|
| Nepal | Kathmandu + 17 zones | 28.88M | Kathmandu 3.24M, then Butwal 2.38M | Chautara 0.79M | Marchawari palika, 40,880 (all inside India's `nut`), and 9 park units |
| Bhutan | 1 zone, Thimphu | 0.78M | | | none |
| Sri Lanka | Colombo + 10 zones | 21.78M | Colombo 6.32M, then Matara 2.49M | Kegalle 0.94M | none |

Nepal's zones: Butwal 2.38, Kalaiya 2.07, Pokhara 2.05, Janakpur 1.84, Birendranagar 1.68, Bharatpur 1.62, Ghorahi 1.61, Itahari 1.51, Lahan 1.48,
Birgunj 1.47, Dhangadhi 1.45, Birtamod 1.36, Dipayal 1.23, Biratnagar 1.20, Nepalgunj 1.05, Triyuga 0.85, Chautara 0.79M.
Sri Lanka's: Matara 2.49, Kurunegala 2.33, Trincomalee 1.85, Kandy 1.71, Ratnapura 1.35, Batticaloa 1.34, Badulla 1.30, Jaffna 1.15, Nuwara Eliya 1.01, Kegalle 0.94M.

Files: `plans\dry2.json` is the planner's output; `plans\final.json` is that with this note's hand edits, for the pictures only. Pictures, all looked
at: `pics\final_NPL.png`, `final_BTN.png`, `final_LKA.png`.

How it was run: `dry.py` calls `plan_zones(..., out_path)` with the rules added in memory (`rules.py`), geoBoundaries' files and caches in the kit, and a
hook that refuses Python writes outside the kit. All three took about 25 minutes, two trials at once. `checks/country_preflight.py` was given a copy of `pack_boxes.json`.
The dry run used Bhutan's 2017 census; the 2024 figures chosen below change its people and not its one zone.

**Tried and rejected**: the default floor of 20 people a km2 (`plans\dry1.json`). It leaves 11 of Bhutan's 20 districts dead, with Punakha,
Wangdue, Bumthang and Trashigang, and splits the rest into four zones, three of them under 70,000 people.

## The high Himalaya: no dead space
The empty north joins the valley zone it travels to. Birendranagar's zone is 30,753 km2 (264 x 255 km) and Pokhara's 19,906 km2, both far under
shipped zones in Tibet or the Sahara. Leaving the high palikas out would lose Namche, Jomsom and Jumla, and the preflight has no complaint.

## Population

| | Source | Units | GHSL/source (E2020) | People in the wrong unit | Decision |
|---|---|---|---|---|---|
| NP | Census (NPHC) 2021, household population, 28,925,480 | 753 local levels (palikas) + 22 park units | 1.02 | 14.2% | **C: scale** |
| BT | National Statistics Bureau projection for 2024, 777,224, on the 2017 census (727,145) | 20 dzongkhags | 1.11 of the 2017 census | 11.0% | **C: scale** |
| LK | Census (CPH) 2024, 21,781,800 | 340 DS divisions | 0.99 (E2025) | 3.6% (E2025) | **C: scale** |

- **Nepal needs it most.** GHSL puts 9.1 times the census in Kalikamai, 5.0 in Duhabi, 4.3 in Rohini, and a fifth to a third of it in Siddharthanagar (0.20),
  Butwal (0.22), Janakpur (0.31), Dharan (0.32) and Birendranagar (0.33). Kathmandu city reads 1.62, Pokhara 0.65.
  Several of the bad ones are 1 km pixels of 40,000 to 82,000 people in villages by the Indian border. Scaling mends the totals by palika, not where people sit inside one.
- **Bhutan**: Thimphu 0.68, Chhukha 1.93 (Jaigaon's people, on the Indian side, spill over the line).
- **Sri Lanka**: good but for the former war zone and dense small towns: Mullaitivu 0.29, Kilinochchi 0.45, Eravur Town 0.13.

Weak spots:
- Nepal's palika figures leave out 239,098 people in institutions (full census 29,164,578), published only by district.
- Bhutan's 2024 figures are a ratio projection, not a count. 2017 counts by gewog (205) are in `tables\bhutan_admin.csv` if finer is ever wanted.
- Sri Lanka: OCHA's own codes disagree with the census's for 13 DS divisions. Never join by code; the script below goes through religiondots' join.
- HDX reissued all three COD-AB sets on 2026-12-18 with new p-codes. Use the copies in religiondots/data, as below.

All three configs pass `admin_totals.join_check` in the kit (`logs\cfgcheck.txt`).

## National figures (World Bank, 2025 unless said)

| | Workers a resident | Under 15 | Tertiary the build would read | Vulnerable | Farm | Income, purchasing power | Income, market rates |
|---|---|---|---|---|---|---|---|
| NP | **0.253** | 28.1% | 0.0154 (2019) | 77.0% | 22.9% | 5,277 | 1,536 |
| BT | 0.500 | 20.4% | 0.0159 (2020) | 69.0% | 42.4% | 16,744 | 4,493 |
| LK | 0.365 | 21.7% | 0.0149 (2019) | 39.2% | 25.9% | 14,583 | 5,002 |

- **Nepal's 0.253 is a hair over the gate's 0.25**: some rows will park on `jobs_per_resident`. Relax all 18 beforehand, as Afghanistan's and Tajikistan's.
  The low figure is probably the 2017 survey not counting people who farm for their own use (my inference; not confirmed).
- Newer student counts from UNESCO (indicator 25053): Nepal 633,053 in 2024 = 0.0214; Sri Lanka 456,156 in 2023 = 0.0207. Both are 40% above what the
  build would read, so entries are given below. Bhutan's 11,290 (2024) is close to the World Bank's: no entry.
- `countryIncome`, `fareBits`, `continents` and `hospital_beds` hold all three. **Sri Lanka's `holidays.json` entry is empty in every year**: fill it before its build.
- Nepal is 0.017 of the US at market rates, so it falls under T-7690's floor of 0.02.

## Terrain: what the game copes with
From the docs and code, nothing run.
- **Track cost: yes.** Ground classes come from a worldwide height model, and the blocks for all three countries are on disk (Mountains 262.5M a km at ground, 300 on viaduct,
  120 in bored tunnel). Grades do not slow trains, so a line up to Jomsom is dear but runs as if flat.
- **Trips between places: yes.** Their drives slow with slope and with how much road there is. Commutes and outings across a zone line don't (notes/T-7723.md).
- **Drives inside a zone: only partly.** Distance follows OSM's roads, so the winding is there. Speed ignores slope: 44 km/h on local roads, 88 on main roads
  and 110 km/h beyond the first 10 km of each end. Hill drives will be too fast, so cars beat trains by more than they should in Nepal's hills and Bhutan.
  Worth a task of its own; it is not a reason to wait.
- Expect parks on `drive_factor_median` (warns at 2.0, fails at 3.0 for zones, 2.0 for Kathmandu). Relax naming the ground, as `mdq` in batch 3.

## Borders and commuting

| Setting | Value | Data or guess |
|---|---|---|
| `commute_reach_km` NP | 5 | Analogy with India (5, fitted to its 2011 census). Kathmandu Valley's 2011 survey of 18,000 households has 5.4 km to work on average, which fits |
| `commute_reach_km` BT | 5 | Analogy with India, no data |
| `commute_reach_km` LK | 5 | Analogy with India. Colombo's 2013 survey has 10.0 km to work in Western Province, trains included, so 7 is worth a look on the first solve |
| `vulnerable_at_home` NP BT LK | 0.5 | The house rule: farm share over 7% of jobs |
| `national` `IN\|NP` | 0.07 | **Guess.** Europe's open land borders have 0.07. The 1950 treaty lets both peoples cross without a visa, live and work on either side. No count of daily commuters was found; press reports give 400 to 700 workers a day at single western crossings, most of them leaving for the season |
| `national` `BT\|IN` | leave at 0.05 | **Guess.** Partly open: Indian workers need permits. About 15,000 people a day use Phuentsholing's pedestrian gate, all purposes |
| `national` `BT\|CN` | 0 | No diplomatic relations, and Bhutan shut the border after 1959. Moves almost nobody |
| `national` `CN\|NP` | leave at 0.05 | Two or three road crossings, almost nobody near them |
| `national` `IN\|LK` | leave at 0.05 | Sea between them |

**Longer trips are separate** (docs/regional.md). By the income rule, trips between India and Nepal are cut to about 0.005 of what they would be with no border,
which is next to none, for a border with no visa and buses from Delhi. The only way round is a `border_floors` entry in `pipeline/longhaul.json`, which is empty today. Europe's open area gets
0.5. The treaty makes that the nearest case, so `"IN|NP": 0.5` is what I would set, and it is a guess. It must be in before the join, which writes the market packs.

## Land already inside shipped packs
Measured with OSM's own border (`held.py`, GHSL 2020):
- **Samdrup Jongkhar town is in India's `tmu`** (Tamulpur): 64 km2 and about 10,000 people. `gab` (Gabhoru) holds another 190 km2 and 3,500 people.
- **About 208,000 people of Nepal are in Indian packs**: `dap` 65,400 (Mechinagar, Bhadrapur), `nut` 36,000 (all of Marchawari), `nrp` 30,100 (Koshi), `dmr` 24,200
  (Malangawa), `khn` 20,400, `mhi` 15,800, `dhk` 7,100. That is 0.7% of the country.
- China's `tnr` (Tingri) holds 1,757 km2 of Nepal's high border land with about 2,700 people.
- A build cuts its outline along shipped packs, so all of this stays Indian or Chinese until those packs are rebuilt after Nepal and Bhutan are on the live plan.
  `osm_units.held_land` then gives back a unit's land where a pack holds a tenth of it or more. That covers Marchawari, Koshi, Mechinagar, Malangawa, Gulariya and Bhadrapur,
  and not Samdrup Jongkhar (6% of its district), which would need a hand fix.

## Edits: Nepal with Bhutan (text only, none applied)

`pipeline/country_rules.py`, `ZONE_RULES`:

```python
"NPL": {"min_density": 0.0, "contiguous": True, "plan_units": True, "module": "admin_totals", "task": "T-3764"},
"BTN": {"min_density": 0.0, "contiguous": True, "module": "admin_totals", "task": "T-3764"},   # no metro row, so no plan_units
```

`ARCHETYPE`: `"NPL": ("C", "admin_totals"), "BTN": ("C", "admin_totals"),`

`ADMIN_TOTALS_CONFIGS`:

```python
"NP": {"source": "National Statistics Office, NPHC 2021 household population by local level, on OCHA COD-AB",
       "polygons": {"file": "NP/np_units.gpkg", "made_by": "tools/country/himalaya_units.py NP", "layer": "units", "code": "code", "name": "name"},
       "totals":   {"file": "NP/np_units.gpkg", "made_by": "tools/country/himalaya_units.py NP", "layer": "units", "code": "code", "pop": "pop"},
       "parent": None, "national_total": (28_925_480, 0.0001), "mode": "factor"},
"BT": {"source": "National Statistics Bureau, 2024 projection by dzongkhag (HDX COD-PS), on OCHA COD-AB",
       "polygons": {"file": "BT/bt_dzongkhags.gpkg", "mirror": "religiondots/data/geo/bt/bt_dzongkhags.gpkg", "layer": "dzongkhags", "code": "unit", "name": "name"},
       "totals":   {"file": "BT/btn_admpop_adm1_2024.csv", "code": "ADM1_PCODE", "pop": "T_TL",
                    "url": "https://data.humdata.org/dataset/8ad894a9-631e-4247-918f-63b9dbc25002/resource/bb4f0db2-bfe9-4814-8a4e-fedddac1561c/download/btn_admpop_adm1_2024.csv"},
       "parent": None, "national_total": (777_224, 0.0001), "mode": "factor"},
```

New tracked script `tools/country/himalaya_units.py`: ready in the kit under that name. Run from the kit, it gave the same units and people as the comparison's files, for NP and LK. It has
not been run from `tools/country`.

`NATIONAL_TERTIARY`:

```python
"NP": (633_053 / 29_651_054, 2024, "UNESCO UIS, indicator 25053, students in tertiary education 2024, 633,053, over the World Bank's 2024 population, "
       "29,651,054 (T-3764)", "https://databrowser.uis.unesco.org/"),
```

`pipeline/borders.json`: `commute_reach_km` `"BT": 5, "NP": 5`; `vulnerable_at_home` `"BT": 0.5, "NP": 0.5`; `national` `"BT|CN": 0, "IN|NP": 0.07`.
`pipeline/longhaul.json`, if agreed: `"border_floors": {"IN|NP": 0.5}`.
`app/src/game/realms.json`: `{ "id": "himalaya", "name": "Nepal and Bhutan", "units": { "NP": "*", "BT": "*" } }`.

Hand edits on the live plan after the real `zones` step, keyed by unit because ids will differ:
1. **Bhutan: add Chukha `66845921B66499017593499` and Samdrup Jongkhar `66845921B95017424672663` to the zone.** The planner leaves both out: geoBoundaries' line runs into Jaigaon and
   Darranga, so over half of "their" people lie in Indian packs. Without this Phuentsholing, Bhutan's second city, is in no zone. Set the row's people to 777,224.
2. **Nepal: six palikas the planner drops for the same reason** (the plan's stored outlines reach over the line). By census people:

| Palika | Unit | Add to the row of | People |
|---|---|---|---|
| Manra Siswa | `92635248B69659339517271` | Janakpur | 52,191 |
| Koshi | `92635248B43751373518293` | Itahari | 48,804 |
| Chhipaharmai | `92635248B27047399240496` | Birgunj (Pokhariya) | 29,082 |
| Janaknandani | `92635248B6067966618118` | Lahan | 27,146 |
| Devtal | `92635248B87750745562907` | Kalaiya | 25,361 |
| Mahakali | `92635248B79204276349226` | Dipayal (Purchaudi) | 24,081 |

   Marchawari stays out: all of it is in `nut`.
3. **`kah` Kathmandu** was planned before the country had rules: give it module `admin_totals` and archetype C, and people 3,240,321 (its 17 units and the 12 the dry plan adds).
4. Names in `zone-names.json` and origins. Every origin was checked against GeoNames (`logs\origins.txt`); the others lie within 8 km of the town that names them:

| Dry plan | Name | Origin to set (lon, lat, GeoNames) |
|---|---|---|
| Pokhariya | Birgunj | 84.8805, 27.0174 |
| Purchaudi | Dipayal | 80.9400, 29.2608 |
| Triyuga | Triyuga | 86.6990, 26.7919 (now 9.8 km off) |
| Pokhara Lekhnath | Pokhara | keep |
| Chautara SangachokGadhi | Chautara | keep |
| Thimpu | Thimphu | keep: 3.8 km south of the centre, where GHSL has the people |

Before the gate, relax `jobs_per_resident` on Nepal's rows. Watch `pop_vs_fua` on Kathmandu, where GHSL reads 1.6 times the census.

## Edits: Sri Lanka (after 4 January)

```python
"LKA": {"min_density": 0.0, "contiguous": True, "plan_units": True, "module": "admin_totals", "task": "T-3764"},     # ZONE_RULES
"LKA": ("C", "admin_totals"),                                                                                        # ARCHETYPE
"LK": {"source": "Department of Census and Statistics, CPH 2024 by DS division, on OCHA COD-AB",                     # ADMIN_TOTALS_CONFIGS
       "polygons": {"file": "LK/lk_units.gpkg", "made_by": "tools/country/himalaya_units.py LK", "layer": "units", "code": "code", "name": "name"},
       "totals":   {"file": "LK/lk_units.gpkg", "made_by": "tools/country/himalaya_units.py LK", "layer": "units", "code": "code", "pop": "pop"},
       "parent": None, "national_total": (21_781_800, 0.0001), "mode": "factor"},
"LK": (456_156 / 22_037_000, 2023, "UNESCO UIS, indicator 25053, students in tertiary education 2023, 456,156, over the World Bank's 2023 "    # NATIONAL_TERTIARY
       "population, 22,037,000 (T-3764)", "https://databrowser.uis.unesco.org/"),
```

- `borders.json`: `commute_reach_km` `"LK": 5`, `vulnerable_at_home` `"LK": 0.5`. `realms.json`: `sri-lanka` "Sri Lanka" [LK]. Fill `holidays.json`.
- `coo`: module `admin_totals`, archetype C, name "Colombo", people 6,318,889 (its 37 units and the 6 the dry plan adds).
- Preflight flags Eravur Town (a 26,468-person pixel): a real, dense town that GHSL has at 0.13 of the census. Scaling handles it; relax.

| Dry plan | Name | Origin to set (lon, lat, GeoNames) |
|---|---|---|
| Jaffna | Jaffna | 80.0074, 9.6684; it now sits in Vavuniya, 114 km away |
| Embilipitiya | Ratnapura | 80.4036, 6.6858 |
| Pannala | Kurunegala | 80.3683, 7.4839 |
| Nuwara Eliya | Nuwara Eliya | 80.7829, 6.9708; it now sits in Hatton |
| Welimada | Badulla | 81.0577, 6.9802 |
| Mawanella | Kegalle | 80.3436, 7.2523 |
| Batticaloa | Batticaloa | 81.6924, 7.7102 |
| Town & Gravets | Trincomalee | keep |
| Matara Four Gravets | Matara | keep |

## Decisions
For the orchestrator:
- **Bhutan as one zone.** The planner's own answer and the doc's rule for small countries. East Bhutan (Trashigang and Mongar) has about 0.2M people, so splitting it off would make a zone far under the floor.
- **The Indian packs holding Nepali and Bhutanese towns**: ship first, then rebuild `dap nut nrp dmr mhi khn` in a later job, with a hand fix for `tmu`. They would be solved again
  with their Indian states, so it doesn't belong in this join.
- A new task for the build. The queue keeps one backup per task, and T-3764 has had one.

For Anita: whether trips between India and Nepal should count as crossing an open border like Europe's (`border_floors` 0.5, commutes 0.07).

## Build and join: Nepal with Bhutan
- **Before the build**: the code edits landed; the borders, realm and names set; the real `zones` step on the live plan and the hand edits; then a one-row job (`thp`) first.
- **Download**: Nepal's OSM extract is 415.6 MB (over my 200 MB limit, not fetched), Bhutan's 23.7 MB. `https://download.geofabrik.de/asia/nepal-latest.osm.pbf`
- **Build**: 19 rows. Batch 3 took 10 core-minutes a row (35 rows, 70 minutes on 5 cores), so about 35 minutes on 6 cores, more for Kathmandu's size and any rerun.
- **Join**: two solve units, Nepal and Bhutan. **No shipped pack is solved again.** 164 Indian, about 30 Bangladeshi and a few Chinese packs lie within 150 km (199 ids listed in
  `logs\overlap.txt`) and are held fixed, though cross-border pairs rewrite their files.
- **Join time**: 60 to 130 minutes. Batch 3 took 98 on 7 cores with 3,361 s of it in the drives and 1,375 s registering neighbours; Afghanistan 51 on 8; Pakistan with Bangladesh, which has India's packs
  for neighbours as here, 130.
- **Backup**: India, Bangladesh and China, 1,638 packs. Pakistan and Bangladesh's 1,985 packs came to 6.3 GB, so about 5 GB. `need_gb` 5 for the build and for the solve.
- **Disk**: about 8 GB in all, extract caches included (a guess on the caches). C: has 98 GB free (90% full).

Sri Lanka: extract 145.0 MB, 11 rows (about 20 minutes on 6 cores), 11 south Indian packs held fixed, one join of its own or with the Sahel's.

## Not fetched
- https://download.geofabrik.de/asia/nepal-latest.osm.pbf (415.6 MB, over the limit)
- https://asianews.network/automated-immigration-to-streamline-busiest-bhutan-india-border-crossing/ (403; the 15,000 a day is from its search result, not read on the page)

Sources: religiondots/data and its sources.md (NPHC 2021, PHCB 2017, CPH 2024, COD-AB); HDX COD-PS Bhutan 2024; citypopulation.de (Nepal's local units sum to 28,926,542, Sri Lanka's 340
divisions to the same total); World Bank API; UNESCO UIS API; GeoNames dumps NP, BT, LK; Geofabrik; JICA reports 12082459 (Kathmandu Valley 2012, table 6.1.6) and 12176681 (Colombo 2014, section 8.2.1);
https://en.wikipedia.org/wiki/Indo-Nepal_Treaty_of_Peace_and_Friendship; https://en.wikipedia.org/wiki/Bhutan%E2%80%93China_relations;
https://ekantipur.com/sudurpaschim-pradesh/2026/07/24/en/people-entering-india-in-search-of-work-in-the-border-area-38-25.html. The border sources were read as search results, not in full.
