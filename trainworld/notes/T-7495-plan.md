# T-7495 plan: people and jobs for Monaco, Liechtenstein, Gibraltar, San Marino and Andorra

Written 2026-12-22 from master's code. Nothing was built, solved or queued. Figures marked "estimate" come from
`artifacts/trainworld/scratch/microstates/plan/` (geo.py, grav.py, units3.py). Paths start at `trainworld/`.

**Andorra stays merged into Lleida.** It has 89,058 people, under the 100,000 at which a unit may stand alone. The
"travels with most" half of the rule is not proven: I found no published commuter count for Andorra.

## Where the brief was wrong or incomplete

1. **Monaco is not in the game at all.** Natural Earth's Monaco is a 12-point shape of 18.7 km² (the real one is about
   2 km²) lying mostly on French hills. The 16,869 people and "0.88 covered" are French communes. Five spots tested in
   Monaco are all outside Nice's outline. Natural Earth's Gibraltar is poor too (7 points, 3.7 km²). **Never measure or draw these five
   by Natural Earth**; `inside.py` must read the new outlines instead.
2. **Nice does not use `osm_units.build`.** The `france` module gives its own outline, people and jobs
   (`france.plan_hooks`), so two-country `units` alone would do nothing for Nice. The other four rows have no module:
   GHSL people as published, jobs by tier 0's proxy.
3. **Two-country `units` do reach the outline code** (`osm_units.plan_units`, `build`, `foreign_land` loop over the
   countries), but no such row was ever built. `foreign_land` needs no change: a country in the row's `units` is its own.
4. **San Marino is missing from both of Ravenna's extracts** (nord-est has two edge localities), and Geofabrik has no
   San Marino file. Gibraltar has none either, but Geofabrik's index puts it inside `andalucia`.

## 1. The model

**Invariant: a plan row may hold whole small countries ("guests"). A guest's land is in the zone's outline, exactly its
published people and jobs lie on that land, and the host's own cells get what they would get without it.**
Everything else (rates, commute reach, borders, money, name, id) treats the land as the host's.

One table, `pipeline/guests.csv`, one line per unit: `iso3, iso2, unit, people, jobs, year, source, url`. `jobs` is given once per
country, on its first line. A row is a host when its `units` name a country in the table. `lom` and `ndj` are not
affected. The next such place is table lines, a `unit_sources` entry and the plan row's `units` and `extracts`.

Why nothing simpler works:
- `admin_totals` could set people for the four rows with no module, but it cannot set jobs, and France's
  `population` hook overwrites it.
- Adding a guest inside each country module makes several special cases, and three of the hosts have no module.
- Outline alone gives GHSL people and proxy jobs: Monaco would get about 0.38 jobs a resident against a real 1.7.

Track rule rows added or removed: none. No goal becomes less true.

## 2. What changes, by file

- **`pipeline/guests.py` (new)**: reads the table; `of(row)`, `mask(sig, row)`, `people(...)`, `jobs(...)`. Spreading uses
  `england.spread_totals`: people by `pop_ghsl` in each unit, jobs over the whole guest by the proxy weight.
- **`pipeline/osm_units.py#_country_units`**: a new source kind, "geoBoundaries as drawn", read with
  `gb_file_units`. It must not go through `gb_source`: `fill_gaps` gives a country any Natural Earth land over 5 km² its
  units miss, which would hand Monaco about 17 km² of France.
- **`pipeline/osm_units.py#guest_outline` (new)**: the guests' units, cut to land and by other packs, for hosts whose module draws its own outline.
- **`pipeline/plan_config.py#with_country_keys`**: when a module supplies `boundary_file` and the row has guests, the
  outline is the module's joined with `guest_outline`. The file goes under a name in `row_caches.ROW_CACHES`, so a rebuild
  clears it. IGN's and OSM's lines differ by metres: close gaps under about 30 m so no slit shows in the outline.
- **`pipeline/tier0.py#signals`**: `cap_places` judges host places only, so guest shops do not move the host's jobs.
- **`pipeline/tier0.py#main`**, in this order:
  1. host people as now (France's hook included), with guest cells at 0;
  2. host jobs as now, from host people and host signals only;
  3. `airport_staff` for the host, skipping guest cells;
  4. guest people and jobs added;
  5. the header's `sources` name each guest's figures.
- **`pipeline/tier0.py#airport_staff`**: skips guest cells. Gibraltar's airport staff are already in its published jobs.
- **`pipeline/geofabrik.py#url`**: a short table of extracts hosted elsewhere: `europe/san-marino` from openstreetmap.fr.
- **`pipeline/airport_passengers.csv`**: Gibraltar (LXGB), 2025.
- **`pipeline/net_commuting.json`**: one row, Austria to `stg`, about 8,600 (Liechtenstein's workers living in Austria),
  beside the existing 7,985. An Italy to `nic` row (8% of Monaco's employees, about 5,200) is the same kind of line.
  `to_country` stays CH and FR, so the "no Monaco row" tests in `test_border_slice.py` and `border_slice.rs` stay true.
- **`pipeline/world_plan.json`** (has uncommitted changes: the orchestrator edits it, not a builder): on the five rows,
  `units` gains the guest, `extracts` gains its file, `people` gains its people; `unit_sources` gains five entries.
  `countries` and `iso2` do not change. All five guests lie inside the rows' present `bbox`.
- **Docs**: `docs/zones.md` 2 (the guest rule), `docs/demand-sources.md` 4.1, `docs/demand-worldwide.md` (the lines
  saying Gibraltar stays out of Spain and Monaco is inside Nice), `docs/data-register.md` (FR, CH, ES, IT).

## 3. Readers (one owner each)

| What moves | Read at | Owner after |
|---|---|---|
| row `units` | osm_units.py:155,176,190,454,490,662,685,717; plan_config.py:46; france.py:140; plan_zones.py and world_plan.py (by the host's iso) | the plan row |
| unit geometry | osm_units.py:130 `_country_units` | osm_units |
| `boundary_file` | tier0.py:526; france.py:143, england.py:277, germany.py:166 | plan_config |
| `sig["pop"]`, `jobs` | tier0.py:1240-1311; world_run gate through the pack | tier0.main |
| `cap_places` | tier0.py:716 | tier0.signals |
| extract URL | routes.py:98; osm_water.py:184; attractions_osm.py:156; world_run.py:1023 | geofabrik.url |

`plan_zones.py` indexes `r["units"][iso]` by the country being zoned, so a guest key is not read there. France, Switzerland,
Spain and Italy are not being replanned.

## 4. Published figures

| Place (zone) | People | Jobs | Source |
|---|---|---|---|
| Monaco (nic) | 38,857, 31 Dec 2025 | 65,117 employees, 2025 | IMSEE census, reported at https://www.monaco-tribune.com/2026/05/population-emploi-logement-ce-quil-faut-retenir-du-dernier-recensement-de-monaco/ ; jobs https://www.imsee.mc/content/download/527529/6055878/file/Observatoire%20Emploi%202024.pdf |
| Liechtenstein (stg) | 41,237, 31 Dec 2025, preliminary | 43,441, 31 Dec 2024, final | Amt für Statistik, https://www.statistikportal.li (population p42384, employment p32544; the site refused my reader, figures are from search results) |
| Gibraltar (cad) | 37,936, census Nov 2022 | 31,634 employee jobs, Oct 2024 | https://www.citypopulation.de/en/gibraltar/cities (Statistics Office); https://www.gibraltar.gov.gi/uploads/statistics/2024/Reports/Employment%20Survey%20Report%202024.pdf (read) |
| San Marino (rvn) | 34,172, 31 Dec 2025 | 24,467 (22,944 employees, 1,523 self-employed), 31 Dec 2025 | Ufficio di Statistica, https://www.statistica.sm/pub2/dam/jcr:de178c4f-bcc1-433b-aae8-a66007e46cf7/Comunicato_IV_Trim_2025.pdf (site timed out, from search results) |
| Andorra (lle) | 89,058, 31 Dec 2025 | 49,409 employees, Dec 2025 | Departament d'Estadística, https://www.altaveu.com/uploads/s1/23/30/72/4/poblacio-desembre-25.pdf (read); jobs https://www.altaveu.com/uploads/s1/23/87/71/1/a149-20260312-a.pdf (from search results) |

- **Choices.** Monaco's employment office also counts 78,364 jobs, which includes non-employee work and is a count of jobs,
  not workers. 65,117 is nearer to what INSEE counts next door. Liechtenstein's 2025 job figures disagree (43,330 and
  43,162), so the final 2024 one is used. Gibraltar's 2025 job total sits in a PDF too big for my reader.
- **Subdivisions.** People by unit are easy for three and go in the table:
  - Andorra's 7 parishes: Canillo 6,457, Encamp 13,520, Ordino 5,679, La Massana 12,148, Andorra la Vella 24,836,
    Sant Julià de Lòria 10,256, Escaldes-Engordany 16,162.
  - Liechtenstein's 11 communes: https://www.citypopulation.de/en/liechtenstein/communes/
  - San Marino's 9 castelli: https://www.citypopulation.de/en/sanmarino/
- Monaco and Gibraltar are one unit each, spread by GHSL: 2 km² and about 7 km². Jobs are one total each, spread by the proxy,
  since commune job tables were not easy to reach.

**Commuters that come out (estimate).** One pack at a time, no neighbours, no pull cap, guests as a few points.

| Place | In-commuters, model | Published | Reading |
|---|---|---|---|
| Monaco | 44,400 | "nearly nine in ten" of 65,117, about 58,000; France's census has 34,787 from France | between the two |
| Liechtenstein | 21,900, all from Switzerland | 24,943: about 15,300 Swiss, 8,600 Austrian | total close, origin wrong; the Austria row fixes it |
| Gibraltar | 18,300 | 16,083, Nov 2026 | close |
| San Marino | 13,000 | about 8,800 | 1.5 times too many |
| Andorra | 7,500 | none found | probably too many: few people live near the border |

Good enough: right direction and scale, no per-place fix. Side effect: commuters are shared evenly over a pack's people, so the
host's residents commute a little more: Nice 0.340 to 0.378 a resident (+11%), Liechtenstein's zone +5%, the others 2-4%.
For Nice this is a real gap being filled: the census jobs leave out people who work in Monaco.

## 5. What else a rebuild needs

- **Schools, hospitals, parks, shops, water, roads, place names**: all from the row's extracts, so they arrive with the extract. Pupils,
  students and hospital beds use the host's national rates.
- **Airports.** `airports_in` takes any airport inside the outline whatever its country, so Gibraltar's joins Cádiz by itself.
  Today no zone owns it (`owners_of`). It is not in `airport_passengers.csv`: without the row it may get no
  trips. 437,000 passengers in 2025 (https://www.chronicle.gi/?p=178069); the exact figure is in the Air Traffic Survey 2025.
- **Tourists**: nothing to do. `attractions.json` already holds sights in all five (11 around Monaco, 13 in Gibraltar, 4 in
  San Marino, 2 in Andorra, Vaduz and Gutenberg castles). `POOL_OF` needs no Gibraltar entry: with no World
  Bank figure it takes the nearest place's pool.
- **Country keys**: the pack, market file and registry carry the host's country, so no border factor applies inside the zone.
  `border_factors` counts cells inside the outline as home. The world field keeps its own country cells; the difference is
  too small to matter. Realms go by the zone's centre and do not move.

## 6. Files to download (none fetched; the orchestrator clears these first)

New:

| File | Size |
|---|---|
| https://download.geofabrik.de/europe/monaco-latest.osm.pbf | 0.7 MB |
| https://download.geofabrik.de/europe/liechtenstein-latest.osm.pbf | 3.5 MB |
| https://download.geofabrik.de/europe/andorra-latest.osm.pbf | 3.5 MB |
| https://download.openstreetmap.fr/extracts/europe/san_marino-latest.osm.pbf | 1.7 MB |
| https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/MCO/ADM1/geoBoundaries-MCO-ADM1_simplified.geojson | 1 KB |
| same folder pattern, LIE/ADM1, SMR/ADM1, AND/ADM1, GIB/ADM0 | 18, 8, 14, 2 KB |

Fetched again by any rebuild of these rows (the raw files are no longer on disk), all under
https://download.geofabrik.de/europe/ and ending `-latest.osm.pbf`: `switzerland` 554 MB, `spain/andalucia` 200 MB,
`spain/cataluna` 276 MB, `italy/centro` 389 MB, `italy/nord-est` 629 MB, `france/provence-alpes-cote-d-azur` 394 MB.
**Total about 2.45 GB.** Disk has 96 GB free.
Only if Gibraltar turns out thin in `andalucia`: https://download.openstreetmap.fr/extracts/europe/gibraltar-latest.osm.pbf, 0.8 MB.
Licences: OSM and four of the geoBoundaries files are ODbL or public domain; Gibraltar's is CC BY 4.0. All pass `fill_licence_ok`.

## 7. Order of runs

1. **Outlines only** (minutes, scratch tree): all five drawn, one picture each. The cheapest catch for the Monaco traps.
2. **Scratch builds, no solve** (`world_run.py build --root`): `stg` first (no module, eleven units, smallest solve group), then
   `nic` (the module path), then the other three. Check section 8's people, jobs and outline.
3. **Job A: `rebuild T-7495 stg`.** The smallest full test. Look at Liechtenstein's commuters before going on.
4. **Job B: `rebuild T-7495 nic,cad,lle,rvn`.** `cad` and `lle` share one solve.

| Solve group | Packs | Last solve |
|---|---|---|
| Switzerland (`stg`) | 10 | 326 s, 2026-12-13, 5 cores (batch with Luxembourg 65 min) |
| France (`nic`) | 54 | 629 s, 2026-12-15, 6 cores |
| Spain (`cad`, `lle`) | 40 | 1,392 s, 2026-12-14, 6 cores |
| Italy (`rvn`) | 54 | 1,156 s, 2026-12-14, 6 cores |

At 4 cores (estimates): solves about 7 min for A and 80 min for B. Each batch adds 50-60 min of market, drives, fit board and
freeze. Downloads, extract reading, builds and gates: about 20 min for A and 40 min for B, plus about 1 h of scratch builds.
**A about 1.4 h, B about 3 h, scratch 1 h: about 5.5 h, 22 core-hours.** All five in one job saves about 1 h but gives up the small test.

**Waiting for something else?** No. None of the 12 queued jobs names France, Switzerland, Spain or Italy. If another change
to those four countries is queued before job B, fold B into it.

## 8. Done when

Measured inside the new outlines, never Natural Earth's:

| | People | Jobs | Outline |
|---|---|---|---|
| Each of the five | within 1% of section 4 | within 1% of section 4 | at least 98% of the guest's land inside the host's outline |

- In-commuters, reported and not tuned: Monaco 35,000-58,000, Liechtenstein 20,000-30,000, Gibraltar 12,000-20,000,
  San Marino under 15,000, Andorra under 10,000. Outside these, stop and look before the next job.
- **Must not move** (cells inside the old outline): host people within 0.1%, host jobs within 0.5%.
  A bigger job change may be newer OSM data: build the same row without its guest from the same extracts and compare.
- The gate passes with no new relaxation. Nice's top 2 km zone holds about 10% of jobs, far below the 25% warning.
- Fit board: FR, CH, ES, IT get no new miss, and trips per person and share over 10 km move under 2%.
- Would a player see something wrong? Bubbles in Monte Carlo, Vaduz, Gibraltar town, San Marino and Andorra la Vella, no
  slit in the outlines, and Gibraltar's airport drawing trips.

## 9. Saves

Existing saves keep working. A save holds only what the player built; people, jobs and trips are read from the packs again at each load. The
five zones keep their ids, places and names, so no `zone-successors.json` entry is needed. What changes: riders on lines near these places, mostly up.
Track already built through them starts getting riders.

## Deletes

None: nothing is replaced. The "Gibraltar stays out" and "Monaco sits inside Nice" sentences in docs are rewritten.

## What the player will see

Monaco, Liechtenstein, Gibraltar, San Marino and Andorra have people, jobs and trips, and a station there gets riders. They
belong to the Nice, St. Gallen, Cádiz, Ravenna and Lleida zones, whose outlines grow to take them in. No new text or control.
One changelog item: "Added people and jobs for Andorra, Gibraltar, Liechtenstein, Monaco and San Marino".

## Not asked for

- Should search find these zones by the small country's name ("Andorra" finds Lleida)? A town in the zone's place list may
  already do part of it. I would add the five names as aliases: one line each in `zone-names.json`.

## Edit time and derived state

None. Pipeline only: no app or sim code, nothing worked out per edit, nothing to keep in sync at runtime.

## Production files

- `trainworld/pipeline/guests.py` (new)
- `trainworld/pipeline/guests.csv` (new)
- `trainworld/pipeline/osm_units.py`
- `trainworld/pipeline/plan_config.py`
- `trainworld/pipeline/tier0.py`
- `trainworld/pipeline/row_caches.py`
- `trainworld/pipeline/geofabrik.py`
- `trainworld/pipeline/airport_passengers.csv`
- `trainworld/pipeline/net_commuting.json`
- `trainworld/pipeline/test_guests.py` (new)
- `trainworld/docs/zones.md`
- `trainworld/docs/demand-sources.md`
- `trainworld/docs/demand-worldwide.md`
- `trainworld/docs/data-register.md`

`trainworld/pipeline/world_plan.json` is the orchestrator's edit, after the code lands.

## Tests

`python -m unittest test_guests test_osm_units_reclaim test_osm_units_held test_osm_units_cut_packs test_border_slice` from
`trainworld/pipeline`. `test_guests` must show, on made-up cells:
- guest cells sum to the table's people and jobs, with a module's `population` and `jobs` hooks and without;
- host cells are equal, cell by cell, with and without a guest, including when the guest holds the biggest OSM place
  and when it holds an airport;
- a guest unit is not grown by Natural Earth land around it;
- a row with two countries and no table entry (`lom`) comes out as before.

## Riskiest step

**Nice's outline**: it joins two sources, and Natural Earth's false Monaco sits on real French towns. Run 1 tests it in minutes: Monte Carlo,
Fontvieille and Monaco-Ville inside; Beausoleil's people still INSEE's; the outline grows by about 2 km², not 19.
Second: the host's jobs shifting through a shared total. The cell-by-cell test covers it without a build.

## Estimate

Code about 60-75 min for one agent (judged by size; T-4657's airport staff change in the same file took agents of 16
and 24 min), one landing. Opus: a leak between host and guest would look plausible. Runs: section 7.

VERDICT: simplest
